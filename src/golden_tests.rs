//! Golden-fixture tests: Rust implementations vs Python-computed values.
//!
//! The fixtures under `verification/fixtures/` are generated from real
//! datasets by `verification/generate_fixtures.py` (NumPy reference
//! computations, with SciPy `stats` moments and statsmodels
//! `adfuller` for the analytics cases; see
//! `docs/verification-harness.md`). They are embedded
//! here with `include_str!`, so neither the native nor the WASM test
//! run touches the filesystem or the network.
//!
//! Tolerances: native tests compare within 1e-8 (absolute and
//! relative); the WASM test compares the same cases within 1e-6. Both
//! read the tolerances from the fixture JSON and assert they equal
//! those stated here, so a regenerated fixture cannot silently loosen
//! them. Forecast cases (AirPassengers/CO2 only) carry documented
//! per-case relative tolerances instead — exact for seasonal-naive,
//! 1e-6 for OLS AR, and 6%/15% forecast/metric tolerances for the
//! optimised smoothers, whose Rust optimiser is not statsmodels'
//! (see `docs/data-contract.md` §10.3) — and always fit on the
//! case's training slice only (strict split, no leakage).

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use serde_json::Value;
use wasm_bindgen_test::wasm_bindgen_test;

use crate::arima::*;
use crate::calendar::*;
use crate::ets::*;
use crate::features::*;
use crate::forecast::*;
use crate::garch::*;
use crate::johansen::*;
use crate::missing::*;
use crate::multiseries::*;
use crate::resampling::*;
use crate::rolling::*;
use crate::stats::*;
use crate::uc::*;
use crate::validation::*;
use crate::var::*;
use crate::varmax::*;
use crate::vecm::*;

const NATIVE_TOLERANCE: f64 = 1e-8;
const WASM_TOLERANCE: f64 = 1e-6;

const AIR_PASSENGERS_JSON: &str = include_str!("../verification/fixtures/air_passengers.json");
const AIR_PASSENGERS_CSV: &str = include_str!("../verification/fixtures/air_passengers.csv");
const MAUNA_LOA_JSON: &str = include_str!("../verification/fixtures/mauna_loa_co2.json");
const MAUNA_LOA_CSV: &str = include_str!("../verification/fixtures/mauna_loa_co2.csv");
const SUNSPOTS_JSON: &str = include_str!("../verification/fixtures/sunspots.json");
const SUNSPOTS_CSV: &str = include_str!("../verification/fixtures/sunspots.csv");
const SYNTHETIC_JSON: &str = include_str!("../verification/fixtures/synthetic_seeded.json");
const SYNTHETIC_CSV: &str = include_str!("../verification/fixtures/synthetic_seeded.csv");
const CALENDAR_DST_JSON: &str =
    include_str!("../verification/fixtures/calendar_dst_business_day.json");
const CALENDAR_DST_CSV: &str =
    include_str!("../verification/fixtures/calendar_dst_business_day.csv");

/// Committed generated parity report (`docs/parity-report.json`), embedded
/// so the freshness test below can compare it against a fresh aggregation
/// over the golden fixtures without touching the filesystem at test time.
const PARITY_REPORT_JSON: &str = include_str!("../docs/parity-report.json");
/// Committed generated parity report (`docs/parity-report.md`).
const PARITY_REPORT_MD: &str = include_str!("../docs/parity-report.md");

/// Recorded parity comparisons: `(operation, actual, expected)`.
type ParityComparisons = Vec<(String, f64, f64)>;
/// Per-operation case counts for the parity report.
type ParityCounts = BTreeMap<String, usize>;

thread_local! {
    /// Whether the parity aggregator is recording comparisons.
    static PARITY_RECORDING: Cell<bool> = const { Cell::new(false) };
    /// Golden `operation` of the case currently running.
    static PARITY_OPERATION: RefCell<String> = const { RefCell::new(String::new()) };
    /// Recorded `(operation, actual, expected)` float comparisons.
    static PARITY_ERRORS: RefCell<ParityComparisons> = const { RefCell::new(Vec::new()) };
    /// Success-case counts per operation.
    static PARITY_SUCCESS_CASES: RefCell<ParityCounts> =
        const { RefCell::new(BTreeMap::new()) };
    /// `expect_error`-case counts per operation.
    static PARITY_ERROR_CASES: RefCell<ParityCounts> = const { RefCell::new(BTreeMap::new()) };
}

/// Record one float comparison for the parity report, when recording.
fn parity_record(actual: f64, expected: f64) {
    if PARITY_RECORDING.with(Cell::get) {
        let operation = PARITY_OPERATION.with(|current| current.borrow().clone());
        PARITY_ERRORS.with(|errors| errors.borrow_mut().push((operation, actual, expected)));
    }
}

/// Start recording a fresh parity aggregation.
fn parity_begin() {
    PARITY_RECORDING.with(|recording| recording.set(true));
    PARITY_OPERATION.with(|current| current.borrow_mut().clear());
    PARITY_ERRORS.with(|errors| errors.borrow_mut().clear());
    PARITY_SUCCESS_CASES.with(|counts| counts.borrow_mut().clear());
    PARITY_ERROR_CASES.with(|counts| counts.borrow_mut().clear());
}

/// Stop recording; return `(comparisons, success cases, error cases)`.
fn parity_finish() -> (ParityComparisons, ParityCounts, ParityCounts) {
    PARITY_RECORDING.with(|recording| recording.set(false));
    let errors = PARITY_ERRORS.with(|errors| errors.borrow_mut().split_off(0));
    let success_cases = PARITY_SUCCESS_CASES.with(|counts| counts.borrow_mut().clone());
    let error_cases = PARITY_ERROR_CASES.with(|counts| counts.borrow_mut().clone());
    (errors, success_cases, error_cases)
}

struct Fixture {
    id: String,
    dataset: Value,
    tolerances: Value,
    timestamps_ms: Vec<i64>,
    values: Vec<f64>,
    cases: Vec<Value>,
}

fn parse_csv(text: &str, fixture_id: &str) -> (Vec<i64>, Vec<f64>) {
    let mut lines = text.lines();
    let header = lines
        .next()
        .unwrap_or_else(|| panic!("{fixture_id}: empty CSV"));
    assert_eq!(header, "timestamp_ms,value", "{fixture_id}: CSV header");
    let mut timestamps_ms = Vec::new();
    let mut values = Vec::new();
    for (line_number, line) in lines.enumerate() {
        if line.is_empty() {
            continue;
        }
        let (ts_text, value_text) = line
            .split_once(',')
            .unwrap_or_else(|| panic!("{fixture_id}: CSV line {} has no comma", line_number + 2));
        let timestamp: i64 = ts_text
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("{fixture_id}: bad timestamp on line {}", line_number + 2));
        let value: f64 = value_text
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("{fixture_id}: bad value on line {}", line_number + 2));
        assert!(
            value.is_finite(),
            "{fixture_id}: non-finite value on line {}",
            line_number + 2
        );
        timestamps_ms.push(timestamp);
        values.push(value);
    }
    assert!(!values.is_empty(), "{fixture_id}: CSV has no rows");
    for pair in timestamps_ms.windows(2) {
        assert!(
            pair[1] > pair[0],
            "{fixture_id}: timestamps not strictly increasing"
        );
    }
    (timestamps_ms, values)
}

fn parse_fixture(json_text: &str, csv_text: &str) -> Fixture {
    let root: Value =
        serde_json::from_str(json_text).expect("fixture JSON must parse (regenerate fixtures?)");
    assert_eq!(
        root.get("schema_version").and_then(Value::as_i64),
        Some(1),
        "unsupported fixture schema_version"
    );
    let dataset = root
        .get("dataset")
        .cloned()
        .unwrap_or_else(|| panic!("fixture missing dataset block"));
    let id = dataset
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("fixture dataset missing id"))
        .to_owned();
    let (timestamps_ms, values) = parse_csv(csv_text, &id);
    let cases = root
        .get("cases")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_else(|| panic!("{id}: fixture missing cases array"));
    assert!(!cases.is_empty(), "{id}: fixture has no cases");
    let tolerances = root
        .get("tolerances")
        .cloned()
        .unwrap_or_else(|| panic!("{id}: fixture missing tolerances"));
    Fixture {
        id,
        dataset,
        tolerances,
        timestamps_ms,
        values,
        cases,
    }
}

fn fixtures() -> Vec<Fixture> {
    vec![
        parse_fixture(AIR_PASSENGERS_JSON, AIR_PASSENGERS_CSV),
        parse_fixture(MAUNA_LOA_JSON, MAUNA_LOA_CSV),
        parse_fixture(SUNSPOTS_JSON, SUNSPOTS_CSV),
        parse_fixture(SYNTHETIC_JSON, SYNTHETIC_CSV),
        parse_fixture(CALENDAR_DST_JSON, CALENDAR_DST_CSV),
    ]
}

fn required_u32(case: &Value, key: &str, context: &str) -> u32 {
    u32::try_from(required_i64(case, key, context))
        .unwrap_or_else(|_| panic!("{context}: field {key} does not fit in u32"))
}

fn required_i64(case: &Value, key: &str, context: &str) -> i64 {
    case.get(key)
        .and_then(Value::as_i64)
        .unwrap_or_else(|| panic!("{context}: missing/invalid integer field {key}"))
}

fn required_f64_array(case: &Value, key: &str, context: &str) -> Vec<f64> {
    case.get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{context}: missing array field {key}"))
        .iter()
        .map(|item| {
            item.as_f64()
                .unwrap_or_else(|| panic!("{context}: non-numeric entry in {key}"))
        })
        .collect()
}

fn required_i64_array(case: &Value, key: &str, context: &str) -> Vec<i64> {
    case.get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{context}: missing array field {key}"))
        .iter()
        .map(|item| {
            item.as_i64()
                .unwrap_or_else(|| panic!("{context}: non-integer entry in {key}"))
        })
        .collect()
}

fn required_f64_from(case: &Value, key: &str, context: &str) -> f64 {
    case.get(key)
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("{context}: missing/non-numeric field {key}"))
}

fn required_u32_array(case: &Value, key: &str, context: &str) -> Vec<u32> {
    case.get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{context}: missing array field {key}"))
        .iter()
        .map(|item| {
            u32::try_from(
                item.as_i64()
                    .unwrap_or_else(|| panic!("{context}: non-integer entry in {key}")),
            )
            .unwrap_or_else(|_| panic!("{context}: entry in {key} does not fit in u32"))
        })
        .collect()
}

/// The lag matrix a `scale_matrix` case scales: the past-only lag
/// matrix at the case's `source_max_lag`, with the first `fit_rows`
/// rows as the scaler's fit slice (fit-on-training-slice semantics).
fn case_scale_matrices(fixture: &Fixture, case: &Value, context: &str) -> (Vec<f64>, Vec<f64>) {
    let matrix = compute_lag_features(
        &fixture.timestamps_ms,
        &fixture.values,
        required_u32(case, "source_max_lag", context),
    )
    .unwrap_or_else(|error| panic!("{context}: lag matrix build failed: {error}"));
    let n_features = usize::try_from(required_u32(case, "n_features", context))
        .unwrap_or_else(|_| panic!("{context}: n_features does not fit in usize"));
    let fit_rows = required_i64(case, "fit_rows", context);
    let fit_len = usize::try_from(fit_rows)
        .unwrap_or_else(|_| panic!("{context}: fit_rows {fit_rows} does not fit in usize"))
        * n_features;
    let fit = matrix
        .get(..fit_len)
        .unwrap_or_else(|| panic!("{context}: fit_rows out of range"))
        .to_vec();
    (fit, matrix)
}

fn assert_close(actual: f64, expected: f64, tolerance: f64, context: &str) {
    parity_record(actual, expected);
    let allowed = tolerance + tolerance * expected.abs();
    assert!(
        (actual - expected).abs() <= allowed,
        "{context}: actual {actual} differs from Python expected {expected} \
         by more than tolerance {tolerance}"
    );
}

/// Pure-relative comparison for forecast cases whose reference is an
/// optimised statsmodels fit (see `docs/data-contract.md` §10.3): the
/// case carries its own documented relative tolerance instead of the
/// global 1e-8/1e-6 golden tolerance.
fn assert_close_rel(actual: f64, expected: f64, relative: f64, context: &str) {
    parity_record(actual, expected);
    let allowed = relative * expected.abs() + 1e-12;
    assert!(
        (actual - expected).abs() <= allowed,
        "{context}: actual {actual} differs from Python expected {expected} \
         by more than relative tolerance {relative}"
    );
}

fn assert_close_rel_slice(actual: &[f64], expected: &[f64], relative: f64, context: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{context}: length {} != expected {}",
        actual.len(),
        expected.len()
    );
    for (index, (actual_value, expected_value)) in actual.iter().zip(expected).enumerate() {
        assert_close_rel(
            *actual_value,
            *expected_value,
            relative,
            &format!("{context}[{index}]"),
        );
    }
}

fn assert_close_slice(actual: &[f64], expected: &[f64], tolerance: f64, context: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{context}: length {} != expected {}",
        actual.len(),
        expected.len()
    );
    for (index, (actual_value, expected_value)) in actual.iter().zip(expected).enumerate() {
        assert_close(
            *actual_value,
            *expected_value,
            tolerance,
            &format!("{context}[{index}]"),
        );
    }
}

fn required_str<'a>(case: &'a Value, key: &str, context: &str) -> &'a str {
    case.get(key)
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{context}: missing string field {key}"))
}

/// Optional integer field with the pre-option default (absent fields
/// in the historical cases mean the default option value).
fn optional_u32(case: &Value, key: &str, default: u32, context: &str) -> u32 {
    match case.get(key) {
        None => default,
        Some(value) => u32::try_from(
            value
                .as_i64()
                .unwrap_or_else(|| panic!("{context}: field {key} is not an integer")),
        )
        .unwrap_or_else(|_| panic!("{context}: field {key} does not fit in u32")),
    }
}

/// Optional boolean field with the pre-option default.
fn optional_bool(case: &Value, key: &str, default: bool, context: &str) -> bool {
    match case.get(key) {
        None => default,
        Some(value) => value
            .as_bool()
            .unwrap_or_else(|| panic!("{context}: field {key} is not a boolean")),
    }
}

/// Optional float field with the pre-option default.
fn optional_f64(case: &Value, key: &str, default: f64, context: &str) -> f64 {
    match case.get(key) {
        None => default,
        Some(value) => value
            .as_f64()
            .unwrap_or_else(|| panic!("{context}: field {key} is not numeric")),
    }
}

/// Optional string field with the pre-option default.
fn optional_str<'a>(case: &'a Value, key: &str, default: &'a str, context: &str) -> &'a str {
    match case.get(key) {
        None => default,
        Some(value) => value
            .as_str()
            .unwrap_or_else(|| panic!("{context}: field {key} is not a string")),
    }
}

/// Optional f64-array field with the empty default (absent exog
/// means `n_exog = 0`).
fn optional_f64_array(case: &Value, key: &str, context: &str) -> Vec<f64> {
    match case.get(key) {
        None => Vec::new(),
        Some(_) => required_f64_array(case, key, context),
    }
}

/// `(endog, n_series, exog, n_exog)` of a VAR case: the multi-column
/// matrix is embedded in the case (the fixture axis is unrelated) and
/// the exogenous columns default to none.
fn case_var_inputs(case: &Value, context: &str) -> (Vec<f64>, u32, Vec<f64>, u32) {
    (
        required_f64_array(case, "endog_values", context),
        required_u32(case, "n_series", context),
        optional_f64_array(case, "exog_values", context),
        optional_u32(case, "n_exog", 0, context),
    )
}

/// Assert a flat §10.13 forecast layout against a golden case:
/// `[forecasts, lower?, upper?, mae, rmse, mape, aic?, bic?,
/// selected?]` with the case's per-case relative tolerances
/// (forecasts / intervals / metrics / criteria, each falling back
/// to the next documented tolerance then the global one) and exact
/// selected orders when the layout carries them.
fn assert_flat_forecast(
    actual: &[f64],
    case: &Value,
    tolerance: f64,
    context: &str,
    has_criteria: bool,
    has_selected: bool,
) {
    let expected = case
        .get("expected")
        .unwrap_or_else(|| panic!("{context}: missing expected forecast"));
    let expected_forecasts = required_f64_array(expected, "forecasts", context);
    let horizon = expected_forecasts.len();
    let alpha = optional_f64(case, "alpha", 0.0, context);
    let has_intervals = alpha > 0.0;
    let forecast_tol = case
        .get("forecast_relative_tolerance")
        .and_then(Value::as_f64);
    let metric_tol = case
        .get("metric_relative_tolerance")
        .and_then(Value::as_f64);
    let assert_rel =
        |values: &[f64], expected_values: &[f64], rel: Option<f64>, label: &str| match rel {
            Some(relative) => assert_close_rel_slice(values, expected_values, relative, label),
            None => assert_close_slice(values, expected_values, tolerance, label),
        };
    assert_rel(
        &actual[..horizon],
        &expected_forecasts,
        forecast_tol,
        &format!("{context} forecasts"),
    );
    let mut index = horizon;
    if has_intervals {
        let interval_tol = case
            .get("interval_relative_tolerance")
            .and_then(Value::as_f64)
            .or(forecast_tol);
        let expected_lower = required_f64_array(expected, "lower", context);
        let expected_upper = required_f64_array(expected, "upper", context);
        // Interval bounds are compared through their half-widths:
        // a bound near zero makes bound-relative error meaningless
        // (the AP exog lower bound reaches ~50 under a ~355
        // forecast), while half-widths are the comparable quantity
        // across the CSS/MLE estimators. Ordering (lower <= point
        // forecast <= upper) is asserted structurally.
        let actual_lower = &actual[index..index + horizon];
        let actual_upper = &actual[index + horizon..index + 2 * horizon];
        for step in 0..horizon {
            assert!(
                actual_lower[step] <= actual[step] && actual[step] <= actual_upper[step],
                "{context}: interval ordering at step {step}"
            );
        }
        let actual_half: Vec<f64> = (0..horizon)
            .map(|step| (actual_upper[step] - actual_lower[step]) / 2.0)
            .collect();
        let expected_half: Vec<f64> = (0..horizon)
            .map(|step| (expected_upper[step] - expected_lower[step]) / 2.0)
            .collect();
        assert_rel(
            &actual_half,
            &expected_half,
            interval_tol,
            &format!("{context} interval half-widths"),
        );
        index += 2 * horizon;
    }
    for key in ["mae", "rmse", "mape"] {
        let expected_value = expected
            .get(key)
            .and_then(Value::as_f64)
            .unwrap_or_else(|| panic!("{context}: expected {key} not numeric"));
        match metric_tol {
            Some(relative) => assert_close_rel(
                actual[index],
                expected_value,
                relative,
                &format!("{context} {key}"),
            ),
            None => assert_close(
                actual[index],
                expected_value,
                tolerance,
                &format!("{context} {key}"),
            ),
        }
        index += 1;
    }
    if has_criteria {
        // The recorded aic/bic are the statsmodels MLE reference
        // values; the Rust CSS criteria are computed on the CSS
        // fitted window (a different observation count and
        // estimator), so they are not numerically comparable —
        // assert finiteness here and rely on the forecasts/metrics
        // tolerances plus exact selected orders (§10.13).
        for key in ["aic", "bic"] {
            assert!(
                actual[index].is_finite(),
                "{context}: {key} {} not finite",
                actual[index]
            );
            index += 1;
        }
    }
    if has_selected {
        for key in ["selected_p", "selected_q", "selected_P", "selected_Q"] {
            let expected_selected = expected
                .get(key)
                .and_then(Value::as_i64)
                .unwrap_or_else(|| panic!("{context}: expected {key} not integer"));
            #[allow(
                clippy::cast_precision_loss,
                reason = "selected orders are bounded by the search cap, far below 2^53"
            )]
            let expected_f = expected_selected as f64;
            assert_eq!(actual[index], expected_f, "{context}: {key}");
            index += 1;
        }
    }
    assert_eq!(actual.len(), index, "{context}: flat layout length");
}

/// Optional u32-array field with the empty default (absent period
/// candidates mean the no-search path).
fn optional_u32_array(case: &Value, key: &str, context: &str) -> Vec<u32> {
    match case.get(key) {
        None => Vec::new(),
        Some(_) => required_u32_array(case, key, context),
    }
}

/// STL options of a case: absent fields are the documented zero
/// sentinels (statsmodels defaults), `period` is always explicit.
fn case_stl_options(case: &Value, context: &str) -> StlOptions {
    StlOptions {
        period: required_u32(case, "period", context),
        seasonal: optional_u32(case, "seasonal", 0, context),
        trend: optional_u32(case, "trend", 0, context),
        low_pass: optional_u32(case, "low_pass", 0, context),
        robust: optional_bool(case, "robust", false, context),
        inner_iter: optional_u32(case, "inner_iter", 0, context),
        outer_iter: optional_u32(case, "outer_iter", 0, context),
    }
}

/// MSTL options of a case: `periods` is always explicit, absent window
/// fields are the documented zero sentinels (statsmodels defaults).
fn case_mstl_options(case: &Value, context: &str) -> MstlOptions {
    MstlOptions {
        periods: required_u32_array(case, "periods", context),
        seasonal: optional_u32_array(case, "seasonal", context),
        trend: optional_u32(case, "trend", 0, context),
        low_pass: optional_u32(case, "low_pass", 0, context),
        iterate: optional_u32(case, "iterate", 0, context),
        inner_iter: optional_u32(case, "inner_iter", 0, context),
        outer_iter: optional_u32(case, "outer_iter", 0, context),
    }
}

/// Box-Cox lambda field: absent means the NaN estimate sentinel
/// (§10.12); a recorded number is the caller-supplied lambda.
fn case_boxcox_lambda(case: &Value, context: &str) -> f64 {
    match case.get("boxcox_lambda") {
        None => f64::NAN,
        Some(value) => value
            .as_f64()
            .unwrap_or_else(|| panic!("{context}: boxcox_lambda is not numeric")),
    }
}

/// Flat `(timestamps, values, series_lengths)` partition built from a
/// multi-series case's `slices` (index ranges into the fixture series)
/// plus optional per-series `series_value_offsets`.
fn case_partition(
    fixture: &Fixture,
    case: &Value,
    context: &str,
) -> (Vec<i64>, Vec<f64>, Vec<u32>) {
    let slices = case
        .get("slices")
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("{context}: missing slices array"));
    let offsets: Vec<f64> = if case.get("series_value_offsets").is_some() {
        required_f64_array(case, "series_value_offsets", context)
    } else {
        vec![0.0; slices.len()]
    };
    assert_eq!(
        offsets.len(),
        slices.len(),
        "{context}: series_value_offsets/slices length mismatch"
    );
    let mut timestamps_ms = Vec::new();
    let mut values = Vec::new();
    let mut lengths = Vec::new();
    for (pair, offset) in slices.iter().zip(offsets.iter().copied()) {
        let bounds = pair
            .as_array()
            .unwrap_or_else(|| panic!("{context}: slice is not a [start, end] pair"));
        assert_eq!(bounds.len(), 2, "{context}: slice pair must have 2 entries");
        let start_value = bounds
            .first()
            .and_then(Value::as_i64)
            .unwrap_or_else(|| panic!("{context}: slice start is not an integer"));
        let start = usize::try_from(start_value)
            .unwrap_or_else(|_| panic!("{context}: slice start does not fit in usize"));
        let end_value = bounds
            .get(1)
            .and_then(Value::as_i64)
            .unwrap_or_else(|| panic!("{context}: slice end is not an integer"));
        let end = usize::try_from(end_value)
            .unwrap_or_else(|_| panic!("{context}: slice end does not fit in usize"));
        let slice_timestamps = fixture
            .timestamps_ms
            .get(start..end)
            .unwrap_or_else(|| panic!("{context}: slice [{start}, {end}) out of range"));
        let slice_values = fixture
            .values
            .get(start..end)
            .unwrap_or_else(|| panic!("{context}: slice [{start}, {end}) out of range"));
        timestamps_ms.extend_from_slice(slice_timestamps);
        values.extend(slice_values.iter().map(|value| value + offset));
        lengths.push(
            u32::try_from(end - start)
                .unwrap_or_else(|_| panic!("{context}: slice length does not fit in u32")),
        );
    }
    (timestamps_ms, values, lengths)
}

/// Case series `(timestamps, values)`: the fixture series, or the
/// case's recorded `values` override (a transformed/residual series,
/// like Granger's explicit columns) with the fixture's prefix
/// timestamps.
fn case_series(fixture: &Fixture, case: &Value, context: &str) -> (Vec<i64>, Vec<f64>) {
    let values = match case.get("values") {
        Some(_) => required_f64_array(case, "values", context),
        None => fixture.values.clone(),
    };
    let timestamps = fixture
        .timestamps_ms
        .get(..values.len())
        .unwrap_or_else(|| panic!("{context}: case values longer than the fixture axis"))
        .to_vec();
    (timestamps, values)
}

/// Case series for the Lomb-Scargle cases: a recorded `sample_indices`
/// gapped subset of the fixture (the AirPassengers gap case), otherwise
/// the ordinary [`case_series`] (fixture series or its `values`
/// override on the prefix timestamps).
fn lomb_case_series(fixture: &Fixture, case: &Value, context: &str) -> (Vec<i64>, Vec<f64>) {
    match case.get("sample_indices") {
        None => case_series(fixture, case, context),
        Some(_) => {
            let indices = required_i64_array(case, "sample_indices", context);
            let mut timestamps = Vec::with_capacity(indices.len());
            let mut values = Vec::with_capacity(indices.len());
            for index_value in indices {
                let index = usize::try_from(index_value).unwrap_or_else(|_| {
                    panic!("{context}: sample index {index_value} not in range")
                });
                timestamps.push(*fixture.timestamps_ms.get(index).unwrap_or_else(|| {
                    panic!("{context}: sample index {index_value} out of range")
                }));
                values.push(*fixture.values.get(index).unwrap_or_else(|| {
                    panic!("{context}: sample index {index_value} out of range")
                }));
            }
            (timestamps, values)
        }
    }
}

/// Fixture values with the case's recorded `missing_indices` set to
/// NaN (the opt-in missing marker; the indices and seed are
/// recorded in the case itself, never a stored NaN literal).
fn masked_case_values(fixture: &Fixture, case: &Value, context: &str) -> Vec<f64> {
    let mut values = fixture.values.clone();
    for index_value in required_i64_array(case, "missing_indices", context) {
        let index = usize::try_from(index_value)
            .unwrap_or_else(|_| panic!("{context}: missing index {index_value} not in range"));
        if let Some(slot) = values.get_mut(index) {
            *slot = f64::NAN;
        } else {
            panic!("{context}: missing index {index_value} out of range");
        }
    }
    values
}

/// Training-slice length of a forecast case (strict train/test split).
fn train_length(case: &Value, context: &str) -> usize {
    let train_n = required_i64(case, "train_n", context);
    usize::try_from(train_n)
        .unwrap_or_else(|_| panic!("{context}: train_n {train_n} does not fit in usize"))
}

fn run_error_case(fixture: &Fixture, case: &Value, context: &str) {
    let expected_error = case
        .get("expect_error")
        .and_then(Value::as_str)
        .unwrap_or_else(|| panic!("{context}: expect_error is not a string"));
    let timestamps = &fixture.timestamps_ms;
    let values = &fixture.values;
    let message = match case.get("operation").and_then(Value::as_str) {
        Some("downsample") => compute_downsample(
            timestamps,
            values,
            required_i64(case, "start_ms", context),
            required_i64(case, "end_ms", context),
            required_i64(case, "bucket_ms", context),
            case.get("aggregation")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing aggregation")),
        )
        .unwrap_err()
        .to_string(),
        Some("upsample_linear") => compute_upsample_linear(
            timestamps,
            values,
            required_i64(case, "grid_start_ms", context),
            required_i64(case, "grid_end_ms", context),
            required_i64(case, "grid_step_ms", context),
            required_i64(case, "max_gap_ms", context),
        )
        .unwrap_err()
        .to_string(),
        Some("acf") => compute_autocorrelation(
            timestamps,
            values,
            required_u32(case, "nlags", context),
            optional_bool(case, "adjusted", false, context),
            optional_bool(case, "fft", false, context),
            optional_f64(case, "alpha", 0.0, context),
            optional_bool(case, "bartlett_confint", true, context),
        )
        .unwrap_err()
        .to_string(),
        Some("seasonal_decompose") => compute_seasonal_decomposition_options(
            timestamps,
            values,
            required_u32(case, "period", context),
            case.get("model")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing model")),
            optional_bool(case, "two_sided", true, context),
            optional_str(case, "extrapolate_trend", "0", context),
            optional_str(case, "zone", "UTC", context),
        )
        .unwrap_err()
        .to_string(),
        Some("stl") => {
            compute_stl_decomposition(timestamps, values, case_stl_options(case, context))
                .unwrap_err()
                .to_string()
        }
        Some("arch_lm") => {
            let (case_timestamps, case_values) = case_series(fixture, case, context);
            compute_arch_lm(
                &case_timestamps,
                &case_values,
                required_u32(case, "lags", context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("garch") => {
            let (case_timestamps, case_values) = case_series(fixture, case, context);
            compute_garch_volatility(
                &case_timestamps,
                &case_values,
                required_u32(case, "horizon", context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("gjr_garch") => {
            let (case_timestamps, case_values) = case_series(fixture, case, context);
            compute_gjr_garch_volatility(
                &case_timestamps,
                &case_values,
                required_u32(case, "horizon", context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("egarch") => {
            let (case_timestamps, case_values) = case_series(fixture, case, context);
            compute_egarch_volatility(
                &case_timestamps,
                &case_values,
                required_u32(case, "horizon", context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("lag_features") => {
            compute_lag_features(timestamps, values, required_u32(case, "max_lag", context))
                .unwrap_err()
                .to_string()
        }
        Some("differenced") => {
            compute_differenced(timestamps, values, required_u32(case, "lag", context))
                .unwrap_err()
                .to_string()
        }
        Some("forecast_seasonal_naive") => {
            // Strict split: the model only ever sees the training
            // slice (no leakage from the held-out tail).
            let train_n = train_length(case, context);
            compute_seasonal_naive_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "period", context),
                required_u32(case, "horizon", context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("forecast_ar") => {
            let train_n = train_length(case, context);
            compute_ar_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "order", context),
                required_u32(case, "horizon", context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("forecast_theta") => {
            let train_n = train_length(case, context);
            compute_theta_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "period", context),
                required_u32(case, "horizon", context),
                optional_bool(case, "deseasonalize", true, context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("forecast_backtest") => compute_forecast_backtest(
            timestamps,
            values,
            required_str(case, "model", context),
            required_u32(case, "horizon", context),
            required_str(case, "mode", context),
            required_u32(case, "initial_train", context),
            required_u32(case, "step", context),
            optional_u32(case, "period", 0, context),
            optional_u32(case, "order", 1, context),
        )
        .unwrap_err()
        .to_string(),
        Some("forecast_ets") => {
            let train_n = train_length(case, context);
            compute_ets_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "period", context),
                required_u32(case, "horizon", context),
                optional_str(case, "criterion", "", context),
                optional_f64(case, "alpha", 0.0, context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("forecast_uc") => {
            let train_n = train_length(case, context);
            compute_uc_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_str(case, "model", context),
                required_u32(case, "seasonal_period", context),
                optional_bool(case, "cycle", false, context),
                required_u32(case, "ar_order", context),
                required_u32(case, "horizon", context),
                optional_f64(case, "alpha", 0.0, context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("forecast_ar_options") => {
            let train_n = train_length(case, context);
            compute_ar_forecast_options(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "order", context),
                required_u32(case, "horizon", context),
                optional_str(case, "criterion", "", context),
                optional_u32(case, "max_order", 0, context),
                optional_str(case, "transform", "", context),
                case_boxcox_lambda(case, context),
                optional_str(case, "scale", "", context),
                optional_bool(case, "detrend", false, context),
                optional_bool(case, "deseasonalise", false, context),
                optional_u32(case, "seasonal_period", 0, context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("forecast_arima") => {
            let train_n = train_length(case, context);
            compute_arima_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "p", context),
                required_u32(case, "d", context),
                required_u32(case, "q", context),
                required_u32(case, "big_p", context),
                required_u32(case, "big_d", context),
                required_u32(case, "big_q", context),
                optional_u32(case, "seasonal_period", 0, context),
                required_u32(case, "horizon", context),
                optional_str(case, "criterion", "", context),
                optional_u32(case, "max_order", 0, context),
                &optional_f64_array(case, "exog", context),
                &optional_f64_array(case, "future_exog", context),
                optional_u32(case, "n_exog", 0, context),
                optional_f64(case, "alpha", 0.0, context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("residual_diagnostics") => {
            let train_n = train_length(case, context);
            compute_residual_diagnostics(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "max_lag", context),
                required_u32(case, "model_df", context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("forecast_holt_winters_options") => {
            let train_n = train_length(case, context);
            compute_holt_winters_forecast_options(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "period", context),
                required_u32(case, "horizon", context),
                case.get("model")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing model")),
                optional_bool(case, "damped_trend", false, context),
                optional_str(case, "criterion", "", context),
                &optional_u32_array(case, "period_candidates", context),
                optional_str(case, "transform", "", context),
                case_boxcox_lambda(case, context),
                optional_str(case, "scale", "", context),
                optional_bool(case, "detrend", false, context),
                optional_bool(case, "deseasonalise", false, context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("forecast_holt_options") => {
            let train_n = train_length(case, context);
            compute_holt_forecast_options(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "horizon", context),
                optional_bool(case, "damped_trend", false, context),
                optional_str(case, "transform", "", context),
                case_boxcox_lambda(case, context),
                optional_str(case, "scale", "", context),
                optional_bool(case, "detrend", false, context),
                optional_bool(case, "deseasonalise", false, context),
                optional_u32(case, "seasonal_period", 0, context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("infer_frequency") => compute_infer_frequency(
            timestamps,
            case.get("zone")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing zone")),
        )
        .unwrap_err()
        .to_string(),
        Some("iso_to_epoch_ms") => compute_iso_timestamp_to_epoch_ms(
            case.get("text")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing text")),
        )
        .unwrap_err()
        .to_string(),
        Some("zoned_to_epoch_ms") => compute_zoned_timestamp_to_epoch_ms(
            case.get("text")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing text")),
            case.get("zone")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing zone")),
        )
        .unwrap_err()
        .to_string(),
        Some("resample_inferred") => compute_resample_onto_inferred_grid(
            timestamps,
            values,
            case.get("zone")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing zone")),
            case.get("mode")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing mode")),
            case.get("aggregation")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing aggregation")),
            required_i64(case, "max_gap_ms", context),
        )
        .unwrap_err()
        .to_string(),
        Some("deduplicate_series") => compute_deduplicated_series(
            &required_i64_array(case, "input_timestamps_ms", context),
            &required_f64_array(case, "input_values", context),
            required_str(case, "policy", context),
        )
        .unwrap_err()
        .to_string(),
        Some("merge_series") => {
            let (flat_ts, flat_values, lengths) = case_partition(fixture, case, context);
            compute_merged_series(
                &flat_ts,
                &flat_values,
                &lengths,
                required_str(case, "join_mode", context),
                required_str(case, "missing_policy", context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("align_series") => {
            let (flat_ts, flat_values, lengths) = case_partition(fixture, case, context);
            compute_aligned_series(
                &flat_ts,
                &flat_values,
                &lengths,
                &required_i64_array(case, "grid_timestamps_ms", context),
                required_str(case, "missing_policy", context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("align_inferred_series") => {
            let (flat_ts, flat_values, lengths) = case_partition(fixture, case, context);
            compute_aligned_onto_inferred_grid(
                &flat_ts,
                &flat_values,
                &lengths,
                required_str(case, "zone", context),
                required_str(case, "missing_policy", context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("impute_series") => compute_impute_series(
            timestamps,
            &masked_case_values(fixture, case, context),
            required_str(case, "method", context),
        )
        .unwrap_err()
        .to_string(),
        Some("interpolate_series") => compute_interpolate_series(
            timestamps,
            &masked_case_values(fixture, case, context),
            required_str(case, "kind", context),
            required_i64(case, "max_gap_ms", context),
        )
        .unwrap_err()
        .to_string(),
        Some("upsample_series") => compute_upsample_series(
            timestamps,
            &masked_case_values(fixture, case, context),
            required_i64(case, "grid_start_ms", context),
            required_i64(case, "grid_end_ms", context),
            required_i64(case, "grid_step_ms", context),
            required_i64(case, "max_gap_ms", context),
            required_str(case, "kind", context),
        )
        .unwrap_err()
        .to_string(),
        Some("rolling_mean_window") => compute_rolling_mean_window(
            timestamps,
            values,
            required_str(case, "kind", context),
            required_u32(case, "window", context),
            required_u32(case, "min_periods", context),
        )
        .unwrap_err()
        .to_string(),
        Some("ewma") => compute_ewma(
            timestamps,
            values,
            required_str(case, "mode", context),
            case.get("parameter")
                .and_then(Value::as_f64)
                .unwrap_or_else(|| panic!("{context}: missing parameter")),
            case.get("adjust")
                .and_then(Value::as_bool)
                .unwrap_or_else(|| panic!("{context}: missing adjust")),
        )
        .unwrap_err()
        .to_string(),
        Some("calendar_sine") => compute_calendar_sine(
            timestamps,
            required_str(case, "period", context),
            required_str(case, "zone", context),
        )
        .unwrap_err()
        .to_string(),
        Some("lag_lead_features") => compute_lag_lead_features(
            timestamps,
            values,
            &required_u32_array(case, "lags", context),
            &required_u32_array(case, "leads", context),
        )
        .unwrap_err()
        .to_string(),
        Some("calendar_features") => compute_calendar_features(
            timestamps,
            required_str(case, "features", context),
            required_str(case, "zone", context),
        )
        .unwrap_err()
        .to_string(),
        Some("rolling_features_selected") => compute_rolling_features_selected(
            timestamps,
            values,
            required_i64(case, "window_ms", context),
            required_str(case, "columns", context),
        )
        .unwrap_err()
        .to_string(),
        Some("welch_psd") => compute_welch_psd(
            timestamps,
            values,
            optional_f64(case, "fs", 1.0, context),
            required_str(case, "window", context),
            required_u32(case, "nperseg", context),
            required_u32(case, "noverlap", context),
            required_str(case, "scaling", context),
            optional_bool(case, "normalised", false, context),
        )
        .unwrap_err()
        .to_string(),
        Some("spectrogram") => compute_spectrogram(
            timestamps,
            values,
            optional_f64(case, "fs", 1.0, context),
            required_str(case, "window", context),
            required_u32(case, "nperseg", context),
            required_u32(case, "noverlap", context),
            required_str(case, "scaling", context),
            optional_bool(case, "normalised", false, context),
        )
        .unwrap_err()
        .to_string(),
        Some("scale_matrix") => {
            let (fit, matrix) = case_scale_matrices(fixture, case, context);
            compute_scale_matrix(
                &fit,
                &matrix,
                required_u32(case, "n_features", context),
                required_str(case, "method", context),
            )
            .unwrap_err()
            .to_string()
        }
        Some("var_fit") => {
            let (endog, n_series, exog, n_exog) = case_var_inputs(case, context);
            compute_var_fit(
                &endog,
                n_series,
                &exog,
                n_exog,
                required_u32(case, "order", context),
            )
            .map(|_| ())
            .unwrap_err()
            .to_string()
        }
        Some("johansen") => {
            let endog = required_f64_array(case, "endog_values", context);
            let n_series = required_u32(case, "n_series", context);
            let det_order = i32::try_from(required_i64(case, "det_order", context))
                .unwrap_or_else(|_| panic!("{context}: det_order is not an i32"));
            compute_johansen_cointegration(
                &endog,
                n_series,
                required_u32(case, "k_ar_diff", context),
                det_order,
            )
            .map(|_| ())
            .unwrap_err()
            .to_string()
        }
        Some("vecm_fit") => {
            let endog = required_f64_array(case, "endog_values", context);
            let exog = case
                .get("exog_values")
                .map(|_| required_f64_array(case, "exog_values", context))
                .unwrap_or_default();
            let n_exog = case
                .get("n_exog")
                .map(|_| required_u32(case, "n_exog", context))
                .unwrap_or(0);
            let deterministic = case
                .get("deterministic")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing deterministic"));
            compute_vecm_fit(
                &endog,
                required_u32(case, "n_series", context),
                &exog,
                n_exog,
                required_u32(case, "k_ar_diff", context),
                required_u32(case, "coint_rank", context),
                deterministic,
            )
            .map(|_| ())
            .unwrap_err()
            .to_string()
        }
        Some("vecm_forecast") => {
            let endog = required_f64_array(case, "endog_values", context);
            let exog = case
                .get("exog_values")
                .map(|_| required_f64_array(case, "exog_values", context))
                .unwrap_or_default();
            let n_exog = case
                .get("n_exog")
                .map(|_| required_u32(case, "n_exog", context))
                .unwrap_or(0);
            let exog_future = case
                .get("exog_future")
                .map(|_| required_f64_array(case, "exog_future", context))
                .unwrap_or_default();
            let deterministic = case
                .get("deterministic")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing deterministic"));
            compute_vecm_forecast(
                &endog,
                required_u32(case, "n_series", context),
                &exog,
                n_exog,
                required_u32(case, "k_ar_diff", context),
                required_u32(case, "coint_rank", context),
                deterministic,
                required_u32(case, "steps", context),
                &exog_future,
            )
            .map(|_| ())
            .unwrap_err()
            .to_string()
        }
        Some("varmax_fit") => {
            let endog = required_f64_array(case, "endog_values", context);
            let exog = case
                .get("exog_values")
                .map(|_| required_f64_array(case, "exog_values", context))
                .unwrap_or_default();
            let n_exog = case
                .get("n_exog")
                .map(|_| required_u32(case, "n_exog", context))
                .unwrap_or(0);
            compute_varmax_fit(
                &endog,
                required_u32(case, "n_series", context),
                &exog,
                n_exog,
                required_u32(case, "ar_order", context),
                required_u32(case, "ma_order", context),
                required_str(case, "trend", context),
            )
            .map(|_| ())
            .unwrap_err()
            .to_string()
        }
        Some("varmax_forecast") => {
            let endog = required_f64_array(case, "endog_values", context);
            let exog = case
                .get("exog_values")
                .map(|_| required_f64_array(case, "exog_values", context))
                .unwrap_or_default();
            let n_exog = case
                .get("n_exog")
                .map(|_| required_u32(case, "n_exog", context))
                .unwrap_or(0);
            let exog_future = case
                .get("exog_future")
                .map(|_| required_f64_array(case, "exog_future", context))
                .unwrap_or_default();
            compute_varmax_forecast(
                &endog,
                required_u32(case, "n_series", context),
                &exog,
                n_exog,
                required_u32(case, "ar_order", context),
                required_u32(case, "ma_order", context),
                required_str(case, "trend", context),
                required_u32(case, "steps", context),
                &exog_future,
                optional_f64(case, "alpha", 0.0, context),
            )
            .map(|_| ())
            .unwrap_err()
            .to_string()
        }
        other => panic!("{context}: error case for unsupported operation {other:?}"),
    };
    assert!(
        message.contains(expected_error),
        "{context}: error {message:?} does not contain {expected_error:?}"
    );
}

/// Assert a rolling-origin backtest's flat output against a golden
/// case: per-fold `[origin, one-step forecast/error, h-step
/// forecast/error]` blocks (origins exact, values under the case's
/// forecast relative tolerance or the global one) followed by the
/// pooled `[mae, rmse, mape]` aggregates (metric tolerance rule).
fn assert_backtest_result(output: &[f64], case: &Value, tolerance: f64, context: &str) {
    let expected = case
        .get("expected")
        .unwrap_or_else(|| panic!("{context}: missing expected backtest"));
    let origins = required_i64_array(expected, "origins", context);
    let folds = origins.len();
    assert_eq!(
        output.len(),
        folds * BACKTEST_FOLD_STRIDE + BACKTEST_AGGREGATE_COUNT,
        "{context}: flat layout length"
    );
    let forecast_tol = case
        .get("forecast_relative_tolerance")
        .and_then(Value::as_f64);
    let metric_tol = case
        .get("metric_relative_tolerance")
        .and_then(Value::as_f64);
    let compare =
        |actual: f64, expected_value: f64, relative: Option<f64>, label: &str| match relative {
            Some(relative) => assert_close_rel(actual, expected_value, relative, label),
            None => assert_close(actual, expected_value, tolerance, label),
        };
    // Errors are `actual - forecast`, so their own magnitude can be tiny
    // even when the forecast is large; a relative error tolerance is
    // therefore applied on the forecast's scale, not on the error's.
    let compare_error =
        |actual: f64, expected_value: f64, scale: f64, relative: Option<f64>, label: &str| {
            match relative {
                Some(relative) => {
                    // Not recorded in the parity report: an error can be
                    // near zero, so |actual - expected| / |expected|
                    // would dominate the operation's maximum without
                    // saying anything about parity. The forecasts it is
                    // derived from are recorded above.
                    let allowed = relative * scale.abs() + 1e-12;
                    assert!(
                        (actual - expected_value).abs() <= allowed,
                        "{label}: actual {actual} differs from Python expected \
                         {expected_value} by more than {relative} of {scale}"
                    );
                }
                None => assert_close(actual, expected_value, tolerance, label),
            }
        };
    for (forecast_key, error_key, forecast_offset, error_offset) in [
        ("one_step_forecasts", "one_step_errors", 1_usize, 2_usize),
        ("h_step_forecasts", "h_step_errors", 3, 4),
    ] {
        let expected_forecasts = required_f64_array(expected, forecast_key, context);
        let expected_errors = required_f64_array(expected, error_key, context);
        assert_eq!(
            expected_forecasts.len(),
            folds,
            "{context}: {forecast_key} length"
        );
        assert_eq!(
            expected_errors.len(),
            folds,
            "{context}: {error_key} length"
        );
        for (fold, (expected_forecast, expected_error)) in
            expected_forecasts.iter().zip(&expected_errors).enumerate()
        {
            let base = fold * BACKTEST_FOLD_STRIDE;
            compare(
                output[base + forecast_offset],
                *expected_forecast,
                forecast_tol,
                &format!("{context} {forecast_key}[{fold}]"),
            );
            compare_error(
                output[base + error_offset],
                *expected_error,
                *expected_forecast,
                forecast_tol,
                &format!("{context} {error_key}[{fold}]"),
            );
        }
    }
    for (fold, origin) in origins.iter().enumerate() {
        #[allow(
            clippy::cast_precision_loss,
            reason = "origin indices in the fixture are far below 2^53"
        )]
        let expected_origin = *origin as f64;
        assert_eq!(
            output[fold * BACKTEST_FOLD_STRIDE],
            expected_origin,
            "{context}: fold {fold} origin"
        );
    }
    let aggregates = &output[folds * BACKTEST_FOLD_STRIDE..];
    let actual_scale = required_f64_from(expected, "actual_scale", context);
    for (index, key) in ["mae", "rmse"].iter().enumerate() {
        let expected_value = required_f64_from(expected, key, context);
        match metric_tol {
            Some(relative) => {
                // Not recorded in the parity report: this rule is
                // relative to the series scale, not to the expected
                // metric, so |actual - expected| / |expected| would
                // misstate it (a small metric can carry a large ratio
                // while staying well inside the documented tolerance).
                let allowed = relative * actual_scale.abs() + 1e-12;
                assert!(
                    (aggregates[index] - expected_value).abs() <= allowed,
                    "{context} {key}: actual {} differs from Python expected \
                     {expected_value} by more than {relative} of {actual_scale}",
                    aggregates[index]
                );
            }
            None => assert_close(
                aggregates[index],
                expected_value,
                tolerance,
                &format!("{context} {key}"),
            ),
        }
    }
    // MAPE is a percentage, so a forecast relative tolerance of d maps
    // to roughly d percentage points. A relative tolerance on a small
    // pooled MAPE is unstable when the reference's one-step and h-step
    // errors partly cancel (Holt-Winters), so a case documenting a
    // forecast tolerance is judged in percentage points instead.
    let expected_mape = required_f64_from(expected, "mape", context);
    match forecast_tol {
        Some(forecast_tol) => {
            // Not recorded: MAPE is judged in percentage points here,
            // an absolute rule on a value that can be near zero.
            let allowed = 100.0 * forecast_tol + 1e-12;
            assert!(
                (aggregates[2] - expected_mape).abs() <= allowed,
                "{context} mape: actual {} differs from Python expected \
                 {expected_mape} by more than {allowed} percentage points",
                aggregates[2]
            );
        }
        None => compare(
            aggregates[2],
            expected_mape,
            metric_tol,
            &format!("{context} mape"),
        ),
    }
}

/// Assert one forecast result against a golden case. Cases without
/// per-case relative tolerances (seasonal-naive) use the global
/// native/WASM tolerance; optimised-smoother cases carry documented
/// `forecast_relative_tolerance` / `metric_relative_tolerance`
/// fields (comparison against statsmodels is by metrics/forecast
/// closeness, not exact optimiser parity — see §10.3).
fn assert_forecast_result(result: &ForecastResult, case: &Value, tolerance: f64, context: &str) {
    let expected = case
        .get("expected")
        .unwrap_or_else(|| panic!("{context}: missing expected forecast"));
    let expected_forecasts = required_f64_array(expected, "forecasts", context);
    match case
        .get("forecast_relative_tolerance")
        .and_then(Value::as_f64)
    {
        Some(relative) => assert_close_rel_slice(
            &result.forecasts,
            &expected_forecasts,
            relative,
            &format!("{context} forecasts"),
        ),
        None => assert_close_slice(
            &result.forecasts,
            &expected_forecasts,
            tolerance,
            &format!("{context} forecasts"),
        ),
    }
    for (actual_value, key) in [
        (result.mae, "mae"),
        (result.rmse, "rmse"),
        (result.mape, "mape"),
    ] {
        let expected_value = expected
            .get(key)
            .and_then(Value::as_f64)
            .unwrap_or_else(|| panic!("{context}: expected {key} not numeric"));
        match case
            .get("metric_relative_tolerance")
            .and_then(Value::as_f64)
        {
            Some(relative) => assert_close_rel(
                actual_value,
                expected_value,
                relative,
                &format!("{context} {key}"),
            ),
            None => assert_close(
                actual_value,
                expected_value,
                tolerance,
                &format!("{context} {key}"),
            ),
        }
    }
    // §10.12 auto-selection cases record the selected order/period;
    // selection is exact (recomputed search), not tolerance-based.
    for key in ["selected_order", "selected_period"] {
        if let Some(expected_selected) = expected.get(key) {
            let expected_i64 = expected_selected
                .as_i64()
                .unwrap_or_else(|| panic!("{context}: expected {key} not integer"));
            #[allow(
                clippy::cast_precision_loss,
                reason = "selected order/period bounded by the fixture length, far below 2^53"
            )]
            let expected_f = expected_i64 as f64;
            assert_eq!(result.selected, Some(expected_f), "{context}: {key}");
        }
    }
}

/// Assert one ETS selection result against its golden case: the
/// selected code exactly, and forecasts / interval half-widths / AIC /
/// BIC at the case's per-case relative tolerances (falling back to the
/// next documented tolerance, then the global one).
fn assert_ets_result(result: &EtsForecastResult, case: &Value, tolerance: f64, context: &str) {
    let expected = case
        .get("expected")
        .unwrap_or_else(|| panic!("{context}: missing expected ETS result"));
    let expected_forecasts = required_f64_array(expected, "forecasts", context);
    let horizon = expected_forecasts.len();
    let forecast_tol = case
        .get("forecast_relative_tolerance")
        .and_then(Value::as_f64);
    let metric_tol = case
        .get("metric_relative_tolerance")
        .and_then(Value::as_f64);
    let interval_tol = case
        .get("interval_relative_tolerance")
        .and_then(Value::as_f64)
        .or(forecast_tol);
    let assert_rel =
        |actual: &[f64], expected: &[f64], relative: Option<f64>, label: &str| match relative {
            Some(relative) => assert_close_rel_slice(actual, expected, relative, label),
            None => assert_close_slice(actual, expected, tolerance, label),
        };
    assert_rel(
        &result.forecasts,
        &expected_forecasts,
        forecast_tol,
        &format!("{context} forecasts"),
    );
    let expected_lower = required_f64_array(expected, "lower", context);
    let expected_upper = required_f64_array(expected, "upper", context);
    for step in 0..horizon {
        assert!(
            result.lower[step] <= result.forecasts[step]
                && result.forecasts[step] <= result.upper[step],
            "{context}: interval ordering at step {step}"
        );
    }
    let actual_half: Vec<f64> = (0..horizon)
        .map(|step| (result.upper[step] - result.lower[step]) / 2.0)
        .collect();
    let expected_half: Vec<f64> = (0..horizon)
        .map(|step| (expected_upper[step] - expected_lower[step]) / 2.0)
        .collect();
    assert_rel(
        &actual_half,
        &expected_half,
        interval_tol,
        &format!("{context} interval half-widths"),
    );
    let selected = expected
        .get("selected")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("{context}: expected selected code not integer"));
    assert_eq!(
        u64::from(result.selected),
        selected,
        "{context}: selected ETS code (label {} vs {})",
        EtsSpec {
            error: if result.selected / 6 == 0 {
                EtsError::Add
            } else {
                EtsError::Mul
            },
            trend: if result.selected % 6 / 3 == 0 {
                EtsTrend::None
            } else {
                EtsTrend::Add
            },
            seasonal: match result.selected % 3 {
                0 => EtsSeasonal::None,
                1 => EtsSeasonal::Add,
                _ => EtsSeasonal::Mul,
            },
        }
        .label(),
        expected
            .get("selected_label")
            .and_then(Value::as_str)
            .unwrap_or("?"),
    );
    let expected_aic = expected
        .get("aic")
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("{context}: expected aic not numeric"));
    let expected_bic = expected
        .get("bic")
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("{context}: expected bic not numeric"));
    assert_rel(
        &[result.aic, result.bic],
        &[expected_aic, expected_bic],
        metric_tol,
        &format!("{context} aic/bic"),
    );
}

/// Assert one unobserved-components result against its golden case:
/// forecasts and interval half-widths at their per-case relative
/// tolerances, log-likelihood/AIC/BIC at the criterion tolerance, and
/// the reported parameter vector at its (informational) tolerance.
fn assert_uc_result(result: &UcForecastResult, case: &Value, tolerance: f64, context: &str) {
    let expected = case
        .get("expected")
        .unwrap_or_else(|| panic!("{context}: missing expected UC result"));
    let expected_forecasts = required_f64_array(expected, "forecasts", context);
    let horizon = expected_forecasts.len();
    let forecast_tol = case
        .get("forecast_relative_tolerance")
        .and_then(Value::as_f64);
    let interval_tol = case
        .get("interval_relative_tolerance")
        .and_then(Value::as_f64)
        .or(forecast_tol);
    let criterion_tol = case
        .get("criterion_relative_tolerance")
        .and_then(Value::as_f64);
    let assert_rel =
        |actual: &[f64], expected: &[f64], relative: Option<f64>, label: &str| match relative {
            Some(relative) => assert_close_rel_slice(actual, expected, relative, label),
            None => assert_close_slice(actual, expected, tolerance, label),
        };
    assert_rel(
        &result.forecasts,
        &expected_forecasts,
        forecast_tol,
        &format!("{context} forecasts"),
    );
    let expected_lower = required_f64_array(expected, "lower", context);
    let expected_upper = required_f64_array(expected, "upper", context);
    for step in 0..horizon {
        assert!(
            result.lower[step] <= result.forecasts[step]
                && result.forecasts[step] <= result.upper[step],
            "{context}: interval ordering at step {step}"
        );
    }
    let actual_half: Vec<f64> = (0..horizon)
        .map(|step| (result.upper[step] - result.lower[step]) / 2.0)
        .collect();
    let expected_half: Vec<f64> = (0..horizon)
        .map(|step| (expected_upper[step] - expected_lower[step]) / 2.0)
        .collect();
    assert_rel(
        &actual_half,
        &expected_half,
        interval_tol,
        &format!("{context} interval half-widths"),
    );
    let expected_log_likelihood = required_f64_from(expected, "log_likelihood", context);
    let expected_aic = required_f64_from(expected, "aic", context);
    let expected_bic = required_f64_from(expected, "bic", context);
    assert_rel(
        &[result.log_likelihood, result.aic, result.bic],
        &[expected_log_likelihood, expected_aic, expected_bic],
        criterion_tol,
        &format!("{context} loglikelihood/aic/bic"),
    );
    let expected_parameters = required_f64_array(expected, "parameters", context);
    assert_eq!(
        result.parameters.len(),
        expected_parameters.len(),
        "{context}: parameter count"
    );
    // The parameter vector is part of the documented output but not part
    // of the acceptance parity: a variance at the boundary can move a lot
    // while the likelihood is flat. It is required to be finite and to
    // have the documented length; the Python values stay recorded in the
    // fixture for inspection.
    assert!(
        result.parameters.iter().all(|value| value.is_finite()),
        "{context}: non-finite fitted parameter"
    );
}

/// Compare one golden VARMAX output block: a per-case relative tolerance
/// when the case states one, otherwise the global golden tolerance. A
/// block explicitly marked inspection-only (`<key>: null`) is checked for
/// the documented length and finiteness but not for parity.
fn assert_varmax_block(
    actual: &[f64],
    expected: &[f64],
    case: &Value,
    key: &str,
    tolerance: f64,
    context: &str,
) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{context}: length {} != expected {}",
        actual.len(),
        expected.len()
    );
    match case.get(key) {
        Some(Value::Null) => {
            assert!(
                actual.iter().all(|value| value.is_finite()),
                "{context}: non-finite entry in an inspection-only block"
            );
        }
        Some(value) => {
            let relative = value
                .as_f64()
                .unwrap_or_else(|| panic!("{context}: {key} is not numeric"));
            assert_close_rel_slice(actual, expected, relative, context);
        }
        None => assert_close_slice(actual, expected, tolerance, context),
    }
}

/// Assert the flat `varmax_fit_series` layout
/// `[params, bse, log_likelihood, aic, bic, hqic]` against a golden case.
fn assert_varmax_fit(actual: &[f64], case: &Value, tolerance: f64, context: &str) {
    let expected = case
        .get("expected")
        .unwrap_or_else(|| panic!("{context}: missing expected VARMAX fit"));
    let expected_params = required_f64_array(expected, "params", context);
    let parameters = expected_params.len();
    assert_eq!(
        actual.len(),
        2 * parameters + 4,
        "{context}: fitted output length"
    );
    assert_varmax_block(
        &actual[..parameters],
        &expected_params,
        case,
        "parameter_relative_tolerance",
        tolerance,
        &format!("{context} params"),
    );
    assert_varmax_block(
        &actual[parameters..2 * parameters],
        &required_f64_array(expected, "bse", context),
        case,
        "bse_relative_tolerance",
        tolerance,
        &format!("{context} bse"),
    );
    let criteria = [
        required_f64_from(expected, "log_likelihood", context),
        required_f64_from(expected, "aic", context),
        required_f64_from(expected, "bic", context),
        required_f64_from(expected, "hqic", context),
    ];
    assert_varmax_block(
        &actual[2 * parameters..],
        &criteria,
        case,
        "criterion_relative_tolerance",
        tolerance,
        &format!("{context} loglikelihood/aic/bic/hqic"),
    );
}

/// Assert the flat `varmax_forecast_series` layout
/// `[forecasts, lower, upper]` (alpha in `(0, 1)`) against a golden case.
fn assert_varmax_forecast(actual: &[f64], case: &Value, tolerance: f64, context: &str) {
    let expected = case
        .get("expected")
        .unwrap_or_else(|| panic!("{context}: missing expected VARMAX forecast"));
    let expected_forecasts = required_f64_array(expected, "forecasts", context);
    let points = expected_forecasts.len();
    let alpha = optional_f64(case, "alpha", 0.0, context);
    let expected_length = if alpha > 0.0 { 3 * points } else { points };
    assert_eq!(
        actual.len(),
        expected_length,
        "{context}: forecast output length"
    );
    assert_varmax_block(
        &actual[..points],
        &expected_forecasts,
        case,
        "forecast_relative_tolerance",
        tolerance,
        &format!("{context} forecasts"),
    );
    if alpha <= 0.0 {
        return;
    }
    let expected_lower = required_f64_array(expected, "lower", context);
    let expected_upper = required_f64_array(expected, "upper", context);
    for step in 0..points {
        assert!(
            actual[points + step] <= actual[step] && actual[step] <= actual[2 * points + step],
            "{context}: interval ordering at step {step}"
        );
    }
    let actual_half: Vec<f64> = (0..points)
        .map(|step| (actual[2 * points + step] - actual[points + step]) / 2.0)
        .collect();
    let expected_half: Vec<f64> = (0..points)
        .map(|step| (expected_upper[step] - expected_lower[step]) / 2.0)
        .collect();
    assert_varmax_block(
        &actual_half,
        &expected_half,
        case,
        "interval_relative_tolerance",
        tolerance,
        &format!("{context} interval half-widths"),
    );
}

fn run_case(fixture: &Fixture, case: &Value, tolerance: f64) {
    let case_id = case
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("<missing id>");
    let context = format!("{} case {case_id}", fixture.id);
    // Parity-report bookkeeping: remember the operation and count the
    // case (success vs expected-error) for the aggregation. Counting is
    // unconditional but only read back while recording (parity_begin
    // clears both maps first), so normal test runs are unaffected.
    let operation = case
        .get("operation")
        .and_then(Value::as_str)
        .unwrap_or("<missing operation>")
        .to_owned();
    PARITY_OPERATION.with(|current| *current.borrow_mut() = operation.clone());
    if case.get("expect_error").is_some() {
        PARITY_ERROR_CASES.with(|counts| *counts.borrow_mut().entry(operation).or_default() += 1);
        run_error_case(fixture, case, &context);
        return;
    }
    PARITY_SUCCESS_CASES.with(|counts| *counts.borrow_mut().entry(operation).or_default() += 1);
    let timestamps = &fixture.timestamps_ms;
    let values = &fixture.values;
    match case.get("operation").and_then(Value::as_str) {
        Some("mean") => {
            let expected = case
                .get("expected")
                .and_then(Value::as_f64)
                .unwrap_or_else(|| panic!("{context}: expected mean is not numeric"));
            let actual = compute_mean(values)
                .unwrap_or_else(|error| panic!("{context}: compute_mean failed: {error}"));
            assert_close(actual, expected, tolerance, &context);
        }
        Some("summary") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected summary"));
            let actual = compute_summary(timestamps, values)
                .unwrap_or_else(|error| panic!("{context}: compute_summary failed: {error}"));
            assert_eq!(
                actual.count as i64,
                required_i64(expected, "count", &context),
                "{context}: summary count"
            );
            assert_eq!(
                actual.start_ms,
                required_i64(expected, "start_ms", &context),
                "{context}: summary start_ms"
            );
            assert_eq!(
                actual.end_ms,
                required_i64(expected, "end_ms", &context),
                "{context}: summary end_ms (last sample)"
            );
            for (actual_value, key) in [
                (actual.mean, "mean"),
                (actual.min, "min"),
                (actual.max, "max"),
            ] {
                let expected_value = expected
                    .get(key)
                    .and_then(Value::as_f64)
                    .unwrap_or_else(|| panic!("{context}: expected summary {key} not numeric"));
                assert_close(
                    actual_value,
                    expected_value,
                    tolerance,
                    &format!("{context} {key}"),
                );
            }
        }
        Some("count_in_window") => {
            let actual = count_in_window(
                timestamps,
                required_i64(case, "start_ms", &context),
                required_i64(case, "end_ms", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: count_in_window failed: {error}"));
            assert_eq!(
                actual as i64,
                required_i64(case, "expected", &context),
                "{context}: count in window"
            );
        }
        Some("largest_gap_ms") => {
            let actual = compute_largest_gap_ms(timestamps)
                .unwrap_or_else(|error| panic!("{context}: largest_gap failed: {error}"));
            assert_eq!(
                actual,
                required_i64(case, "expected_ms", &context),
                "{context}: largest gap"
            );
        }
        Some("count_gaps_over_ms") => {
            let actual =
                compute_gap_count_over(timestamps, required_i64(case, "threshold_ms", &context))
                    .unwrap_or_else(|error| panic!("{context}: gap count failed: {error}"));
            assert_eq!(
                actual as i64,
                required_i64(case, "expected", &context),
                "{context}: gaps over threshold"
            );
        }
        Some("rolling_mean") => {
            let actual = compute_rolling_mean(
                timestamps,
                values,
                required_i64(case, "window_ms", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: rolling mean failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("downsample") => {
            let actual = compute_downsample(
                timestamps,
                values,
                required_i64(case, "start_ms", &context),
                required_i64(case, "end_ms", &context),
                required_i64(case, "bucket_ms", &context),
                case.get("aggregation")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing aggregation")),
            )
            .unwrap_or_else(|error| panic!("{context}: downsample failed: {error}"));
            assert_eq!(
                actual.timestamps_ms,
                required_i64_array(case, "expected_bucket_starts_ms", &context),
                "{context}: bucket starts"
            );
            assert_close_slice(
                &actual.values,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("upsample_linear") => {
            let actual = compute_upsample_linear(
                timestamps,
                values,
                required_i64(case, "grid_start_ms", &context),
                required_i64(case, "grid_end_ms", &context),
                required_i64(case, "grid_step_ms", &context),
                required_i64(case, "max_gap_ms", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: upsample failed: {error}"));
            assert_eq!(
                actual.timestamps_ms,
                required_i64_array(case, "expected_grid_ms", &context),
                "{context}: grid timestamps"
            );
            assert_close_slice(
                &actual.values,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("descriptive_stats") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected descriptive stats"));
            let actual = compute_descriptive_stats(
                timestamps,
                values,
                optional_u32(case, "ddof", 0, &context),
                optional_bool(case, "bias_corrected", false, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: descriptive stats failed: {error}"));
            assert_eq!(
                actual.count as i64,
                required_i64(expected, "count", &context),
                "{context}: count"
            );
            for (actual_value, key) in [
                (actual.sum, "sum"),
                (actual.min, "min"),
                (actual.max, "max"),
                (actual.mean, "mean"),
                (actual.std, "std"),
                (actual.skew, "skew"),
                (actual.kurtosis_excess, "kurtosis_excess"),
            ] {
                let expected_value = expected
                    .get(key)
                    .and_then(Value::as_f64)
                    .unwrap_or_else(|| panic!("{context}: expected {key} not numeric"));
                assert_close(
                    actual_value,
                    expected_value,
                    tolerance,
                    &format!("{context} {key}"),
                );
            }
        }
        Some("rolling_std") => {
            let actual = compute_rolling_std(
                timestamps,
                values,
                required_i64(case, "window_ms", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: rolling std failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("acf") => {
            let actual = compute_autocorrelation(
                timestamps,
                values,
                required_u32(case, "nlags", &context),
                optional_bool(case, "adjusted", false, &context),
                optional_bool(case, "fft", false, &context),
                optional_f64(case, "alpha", 0.0, &context),
                optional_bool(case, "bartlett_confint", true, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: acf failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("pacf") => {
            let actual = compute_partial_autocorrelation(
                timestamps,
                values,
                required_u32(case, "nlags", &context),
                optional_str(case, "method", "ywadjusted", &context),
                optional_f64(case, "alpha", 0.0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: pacf failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("adf") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected ADF result"));
            let exog_values: Vec<f64> = match case.get("exog") {
                Some(_) => required_f64_array(case, "exog", &context),
                None => Vec::new(),
            };
            let actual = compute_augmented_dickey_fuller_options(
                timestamps,
                values,
                required_u32(case, "maxlag", &context),
                case.get("regression")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing regression")),
                optional_str(case, "autolag", "", &context),
                &exog_values,
                optional_u32(case, "n_exog", 0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: ADF failed: {error}"));
            assert_eq!(
                actual.observations as i64,
                required_i64(expected, "n_observations", &context),
                "{context}: ADF n_observations"
            );
            if let Some(used_lag) = expected.get("used_lag") {
                assert_eq!(
                    actual.used_lag as i64,
                    used_lag
                        .as_i64()
                        .unwrap_or_else(|| panic!("{context}: expected used_lag not integer")),
                    "{context}: ADF used_lag"
                );
            }
            for (actual_value, key) in [
                (actual.statistic, "statistic"),
                (actual.p_value, "p_value"),
                (actual.critical_1pct, "critical_1pct"),
                (actual.critical_5pct, "critical_5pct"),
                (actual.critical_10pct, "critical_10pct"),
            ] {
                let expected_value = expected
                    .get(key)
                    .and_then(Value::as_f64)
                    .unwrap_or_else(|| panic!("{context}: expected {key} not numeric"));
                assert_close(
                    actual_value,
                    expected_value,
                    tolerance,
                    &format!("{context} {key}"),
                );
            }
        }
        Some("seasonal_decompose") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected decomposition"));
            let actual = compute_seasonal_decomposition_options(
                timestamps,
                values,
                required_u32(case, "period", &context),
                case.get("model")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing model")),
                optional_bool(case, "two_sided", true, &context),
                optional_str(case, "extrapolate_trend", "0", &context),
                optional_str(case, "zone", "UTC", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: seasonal decompose failed: {error}"));
            assert_eq!(
                actual.trend_start_index as i64,
                required_i64(expected, "trend_start_index", &context),
                "{context}: trend_start_index"
            );
            for (actual_values, key) in [
                (&actual.seasonal, "seasonal"),
                (&actual.trend, "trend"),
                (&actual.resid, "resid"),
            ] {
                assert_close_slice(
                    actual_values,
                    &required_f64_array(expected, key, &context),
                    tolerance,
                    &format!("{context} {key}"),
                );
            }
        }
        Some("stl") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected STL components"));
            let actual =
                compute_stl_decomposition(timestamps, values, case_stl_options(case, &context))
                    .unwrap_or_else(|error| panic!("{context}: STL failed: {error}"));
            for (actual_values, key) in [
                (&actual.seasonal, "seasonal"),
                (&actual.trend, "trend"),
                (&actual.resid, "resid"),
            ] {
                assert_close_slice(
                    actual_values,
                    &required_f64_array(expected, key, &context),
                    tolerance,
                    &format!("{context} {key}"),
                );
            }
        }
        Some("mstl") => {
            let (case_timestamps, case_values) = case_series(fixture, case, &context);
            let actual = compute_mstl_decomposition(
                &case_timestamps,
                &case_values,
                case_mstl_options(case, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: MSTL failed: {error}"));
            let mut flat = actual.trend;
            for component in &actual.seasonal {
                flat.extend(component);
            }
            flat.extend(&actual.resid);
            assert_close_slice(
                &flat,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("kpss") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected KPSS result"));
            let actual = compute_kpss_test(
                timestamps,
                values,
                required_str(case, "regression", &context),
                optional_str(case, "nlags_mode", "", &context),
                optional_u32(case, "nlags", 0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: KPSS failed: {error}"));
            assert_eq!(
                actual.lags as i64,
                required_i64(expected, "lags", &context),
                "{context}: KPSS lags"
            );
            for (actual_value, key) in [
                (actual.statistic, "statistic"),
                (actual.p_value, "p_value"),
                (actual.critical_values[0], "critical_10pct"),
                (actual.critical_values[1], "critical_5pct"),
                (actual.critical_values[2], "critical_2p5pct"),
                (actual.critical_values[3], "critical_1pct"),
            ] {
                let expected_value = expected
                    .get(key)
                    .and_then(Value::as_f64)
                    .unwrap_or_else(|| panic!("{context}: expected KPSS {key} not numeric"));
                assert_close(
                    actual_value,
                    expected_value,
                    tolerance,
                    &format!("{context} {key}"),
                );
            }
        }
        Some("pp") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected Phillips-Perron result"));
            let actual = compute_phillips_perron(
                timestamps,
                values,
                required_str(case, "regression", &context),
                optional_str(case, "lags_mode", "", &context),
                optional_u32(case, "lags", 0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: Phillips-Perron failed: {error}"));
            assert_eq!(
                actual.lags as i64,
                required_i64(expected, "lags", &context),
                "{context}: PP lags"
            );
            let mut compared = vec![
                (actual.statistic, "statistic"),
                (actual.p_value, "p_value"),
                (actual.critical_values[0], "critical_10pct"),
                (actual.critical_values[1], "critical_5pct"),
                (actual.critical_values[2], "critical_2p5pct"),
                (actual.critical_values[3], "critical_1pct"),
            ];
            if expected.get("alpha_statistic").is_some() {
                compared.push((actual.alpha_statistic, "alpha_statistic"));
            }
            for (actual_value, key) in compared {
                let expected_value = expected
                    .get(key)
                    .and_then(Value::as_f64)
                    .unwrap_or_else(|| panic!("{context}: expected PP {key} not numeric"));
                assert_close(
                    actual_value,
                    expected_value,
                    tolerance,
                    &format!("{context} {key}"),
                );
            }
        }
        Some("za") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected Zivot-Andrews result"));
            let actual = compute_zivot_andrews(
                timestamps,
                values,
                required_u32(case, "maxlag", &context),
                required_str(case, "regression", &context),
                optional_str(case, "autolag", "", &context),
                optional_f64(case, "trim", 0.15, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: Zivot-Andrews failed: {error}"));
            assert_eq!(
                actual.used_lag as i64,
                required_i64(expected, "used_lag", &context),
                "{context}: ZA used_lag"
            );
            assert_eq!(
                actual.break_index as i64,
                required_i64(expected, "break_index", &context),
                "{context}: ZA break_index"
            );
            for (actual_value, key) in
                [(actual.statistic, "statistic"), (actual.p_value, "p_value")]
            {
                let expected_value = expected
                    .get(key)
                    .and_then(Value::as_f64)
                    .unwrap_or_else(|| panic!("{context}: expected ZA {key} not numeric"));
                assert_close(
                    actual_value,
                    expected_value,
                    tolerance,
                    &format!("{context} {key}"),
                );
            }
            // Critical values are exact table knots: assert bit equality
            // (still recording the comparison for the parity report).
            for (actual_value, key) in [
                (actual.critical_1pct, "critical_1pct"),
                (actual.critical_5pct, "critical_5pct"),
                (actual.critical_10pct, "critical_10pct"),
            ] {
                let expected_value = expected
                    .get(key)
                    .and_then(Value::as_f64)
                    .unwrap_or_else(|| panic!("{context}: expected ZA {key} not numeric"));
                parity_record(actual_value, expected_value);
                assert_eq!(
                    actual_value, expected_value,
                    "{context}: ZA {key} must match statsmodels exactly"
                );
            }
        }
        Some("arch_lm") => {
            let (case_timestamps, case_values) = case_series(fixture, case, &context);
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected ARCH-LM result"));
            let actual = compute_arch_lm(
                &case_timestamps,
                &case_values,
                optional_u32(case, "lags", 0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: ARCH-LM failed: {error}"));
            assert_eq!(
                actual.lags as i64,
                required_i64(expected, "lags", &context),
                "{context}: ARCH-LM lags"
            );
            for (actual_value, key) in [
                (actual.statistic, "lm"),
                (actual.p_value, "lmpval"),
                (actual.f_statistic, "fval"),
                (actual.f_p_value, "fpval"),
            ] {
                let expected_value = expected
                    .get(key)
                    .and_then(Value::as_f64)
                    .unwrap_or_else(|| panic!("{context}: expected ARCH-LM {key} not numeric"));
                assert_close(
                    actual_value,
                    expected_value,
                    tolerance,
                    &format!("{context} {key}"),
                );
            }
        }
        Some("garch") => {
            let (case_timestamps, case_values) = case_series(fixture, case, &context);
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected GARCH result"));
            let parameter_tolerance =
                optional_f64(case, "parameter_relative_tolerance", 0.02, &context);
            let variance_tolerance =
                optional_f64(case, "variance_relative_tolerance", 0.05, &context);
            let actual = compute_garch_volatility(
                &case_timestamps,
                &case_values,
                required_u32(case, "horizon", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: GARCH failed: {error}"));
            for (actual_value, key) in [
                (actual.mu, "mu"),
                (actual.omega, "omega"),
                (actual.alpha, "alpha"),
                (actual.beta, "beta"),
                (actual.persistence, "persistence"),
                (actual.log_likelihood, "loglikelihood"),
                (actual.aic, "aic"),
                (actual.bic, "bic"),
            ] {
                assert_close_rel(
                    actual_value,
                    required_f64_from(expected, key, &context),
                    parameter_tolerance,
                    &format!("{context} {key}"),
                );
            }
            assert_close_rel_slice(
                &actual.conditional_variance,
                &required_f64_array(expected, "conditional_variance", &context),
                variance_tolerance,
                &format!("{context} conditional_variance"),
            );
            assert_close_rel_slice(
                &actual.forecasts,
                &required_f64_array(expected, "forecasts", &context),
                variance_tolerance,
                &format!("{context} forecasts"),
            );
        }
        Some("gjr_garch") => {
            let (case_timestamps, case_values) = case_series(fixture, case, &context);
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected GJR-GARCH result"));
            let parameter_tolerance =
                optional_f64(case, "parameter_relative_tolerance", 0.02, &context);
            let variance_tolerance =
                optional_f64(case, "variance_relative_tolerance", 0.05, &context);
            let actual = compute_gjr_garch_volatility(
                &case_timestamps,
                &case_values,
                required_u32(case, "horizon", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: GJR-GARCH failed: {error}"));
            for (actual_value, key) in [
                (actual.mu, "mu"),
                (actual.omega, "omega"),
                (actual.alpha, "alpha"),
                (actual.gamma, "gamma"),
                (actual.beta, "beta"),
                (actual.persistence, "persistence"),
                (actual.log_likelihood, "loglikelihood"),
                (actual.aic, "aic"),
                (actual.bic, "bic"),
            ] {
                assert_close_rel(
                    actual_value,
                    required_f64_from(expected, key, &context),
                    parameter_tolerance,
                    &format!("{context} {key}"),
                );
            }
            assert_close_rel_slice(
                &actual.conditional_variance,
                &required_f64_array(expected, "conditional_variance", &context),
                variance_tolerance,
                &format!("{context} conditional_variance"),
            );
            assert_close_rel_slice(
                &actual.forecasts,
                &required_f64_array(expected, "forecasts", &context),
                variance_tolerance,
                &format!("{context} forecasts"),
            );
        }
        Some("egarch") => {
            let (case_timestamps, case_values) = case_series(fixture, case, &context);
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected EGARCH result"));
            let parameter_tolerance =
                optional_f64(case, "parameter_relative_tolerance", 0.02, &context);
            let variance_tolerance =
                optional_f64(case, "variance_relative_tolerance", 0.05, &context);
            let actual = compute_egarch_volatility(
                &case_timestamps,
                &case_values,
                required_u32(case, "horizon", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: EGARCH failed: {error}"));
            for (actual_value, key) in [
                (actual.mu, "mu"),
                (actual.omega, "omega"),
                (actual.alpha, "alpha"),
                (actual.gamma, "gamma"),
                (actual.beta, "beta"),
                (actual.persistence, "persistence"),
                (actual.log_likelihood, "loglikelihood"),
                (actual.aic, "aic"),
                (actual.bic, "bic"),
            ] {
                assert_close_rel(
                    actual_value,
                    required_f64_from(expected, key, &context),
                    parameter_tolerance,
                    &format!("{context} {key}"),
                );
            }
            assert_close_rel_slice(
                &actual.conditional_variance,
                &required_f64_array(expected, "conditional_variance", &context),
                variance_tolerance,
                &format!("{context} conditional_variance"),
            );
            assert_close_rel_slice(
                &actual.forecasts,
                &required_f64_array(expected, "forecasts", &context),
                variance_tolerance,
                &format!("{context} forecasts"),
            );
        }
        Some("granger") => {
            let y_values = match case.get("y_values") {
                Some(_) => required_f64_array(case, "y_values", &context),
                None => values.clone(),
            };
            let x_values = required_f64_array(case, "x_values", &context);
            let case_timestamps = timestamps
                .get(..y_values.len())
                .unwrap_or_else(|| panic!("{context}: y_values longer than the fixture axis"));
            let actual = compute_granger_causality(
                case_timestamps,
                &y_values,
                &x_values,
                required_u32(case, "max_lag", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: Granger failed: {error}"));
            let flat: Vec<f64> = actual.iter().flat_map(GrangerLagResult::flat).collect();
            assert_close_slice(
                &flat,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("lag_features") => {
            let actual =
                compute_lag_features(timestamps, values, required_u32(case, "max_lag", &context))
                    .unwrap_or_else(|error| panic!("{context}: lag features failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("rolling_features") => {
            let actual = compute_rolling_features(
                timestamps,
                values,
                required_i64(case, "window_ms", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: rolling features failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("rolling_mean_window") => {
            let actual = compute_rolling_mean_window(
                timestamps,
                values,
                required_str(case, "kind", &context),
                required_u32(case, "window", &context),
                required_u32(case, "min_periods", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: rolling mean window failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("rolling_std_window") => {
            let actual = compute_rolling_std_window(
                timestamps,
                values,
                required_str(case, "kind", &context),
                required_u32(case, "window", &context),
                required_u32(case, "min_periods", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: rolling std window failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("rolling_features_window") => {
            let actual = compute_rolling_features_window(
                timestamps,
                values,
                required_str(case, "kind", &context),
                required_u32(case, "window", &context),
                required_u32(case, "min_periods", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: rolling features window failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("ewma") => {
            let actual = compute_ewma(
                timestamps,
                values,
                required_str(case, "mode", &context),
                case.get("parameter")
                    .and_then(Value::as_f64)
                    .unwrap_or_else(|| panic!("{context}: missing parameter")),
                case.get("adjust")
                    .and_then(Value::as_bool)
                    .unwrap_or_else(|| panic!("{context}: missing adjust")),
            )
            .unwrap_or_else(|error| panic!("{context}: ewma failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("ewma_std") => {
            let actual = compute_ewma_std(
                timestamps,
                values,
                required_str(case, "mode", &context),
                case.get("parameter")
                    .and_then(Value::as_f64)
                    .unwrap_or_else(|| panic!("{context}: missing parameter")),
                case.get("adjust")
                    .and_then(Value::as_bool)
                    .unwrap_or_else(|| panic!("{context}: missing adjust")),
            )
            .unwrap_or_else(|error| panic!("{context}: ewma std failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("differenced") => {
            let actual =
                compute_differenced(timestamps, values, required_u32(case, "lag", &context))
                    .unwrap_or_else(|error| panic!("{context}: differenced failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("dominant_fft") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected FFT result"));
            let actual = compute_dominant_fft(timestamps, values)
                .unwrap_or_else(|error| panic!("{context}: dominant FFT failed: {error}"));
            assert_eq!(
                actual.bin_index as i64,
                required_i64(expected, "bin", &context),
                "{context}: FFT bin"
            );
            for (actual_value, key) in [
                (actual.period_samples, "period"),
                (actual.power, "power"),
                (actual.frequency, "frequency"),
            ] {
                let expected_value = expected
                    .get(key)
                    .and_then(Value::as_f64)
                    .unwrap_or_else(|| panic!("{context}: expected {key} not numeric"));
                assert_close(
                    actual_value,
                    expected_value,
                    tolerance,
                    &format!("{context} {key}"),
                );
            }
        }
        Some("feature_selection") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected selection"));
            let max_lag = required_u32(case, "max_lag", &context);
            // The candidate matrix is the past-only lag matrix and
            // the target is the current value: a leak-free pairing.
            let matrix = compute_lag_features(timestamps, values, max_lag)
                .unwrap_or_else(|error| panic!("{context}: lag matrix failed: {error}"));
            let lag_usize = usize::try_from(max_lag).expect("max_lag fits in usize on this target");
            let target = &values[lag_usize..];
            let actual = compute_feature_selection(
                &matrix,
                target,
                max_lag,
                case.get("method")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing method")),
            )
            .unwrap_or_else(|error| panic!("{context}: feature selection failed: {error}"));
            assert_close_slice(
                &actual.scores,
                &required_f64_array(expected, "scores", &context),
                tolerance,
                &format!("{context} scores"),
            );
            let actual_ranking: Vec<i64> =
                actual.ranking.iter().map(|&index| index as i64).collect();
            assert_eq!(
                actual_ranking,
                required_i64_array(expected, "ranking", &context),
                "{context}: ranking"
            );
        }
        Some("rfe") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected RFE"));
            let max_lag = required_u32(case, "max_lag", &context);
            // Same leak-free pairing as the univariate selection case:
            // the past-only lag matrix predicts the current value.
            let matrix = compute_lag_features(timestamps, values, max_lag)
                .unwrap_or_else(|error| panic!("{context}: lag matrix failed: {error}"));
            let lag_usize = usize::try_from(max_lag).expect("max_lag fits in usize on this target");
            let target = &values[lag_usize..];
            let actual = compute_recursive_feature_elimination(
                &matrix,
                target,
                max_lag,
                Some(required_u32(case, "k", &context)),
            )
            .unwrap_or_else(|error| panic!("{context}: RFE failed: {error}"));
            let actual_ranking: Vec<i64> = actual.ranking.iter().map(|&rank| rank as i64).collect();
            assert_eq!(
                actual_ranking,
                required_i64_array(expected, "ranking", &context),
                "{context}: ranking"
            );
            let support = actual
                .support
                .unwrap_or_else(|| panic!("{context}: requested k must emit support"));
            let actual_support: Vec<i64> = support
                .iter()
                .map(|&selected| if selected { 1 } else { 0 })
                .collect();
            assert_eq!(
                actual_support,
                required_i64_array(expected, "support", &context),
                "{context}: support"
            );
        }
        Some("calendar_sine") => {
            let actual = compute_calendar_sine(
                timestamps,
                required_str(case, "period", &context),
                required_str(case, "zone", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: calendar sine failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("lag_lead_features") => {
            let actual = compute_lag_lead_features(
                timestamps,
                values,
                &required_u32_array(case, "lags", &context),
                &required_u32_array(case, "leads", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: lag/lead features failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("calendar_features") => {
            let actual = compute_calendar_features(
                timestamps,
                required_str(case, "features", &context),
                required_str(case, "zone", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: calendar features failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("scale_matrix") => {
            let (fit, matrix) = case_scale_matrices(fixture, case, &context);
            let actual = compute_scale_matrix(
                &fit,
                &matrix,
                required_u32(case, "n_features", &context),
                required_str(case, "method", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: scale matrix failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("one_hot_encode") => {
            let matrix = compute_calendar_features(
                timestamps,
                required_str(case, "calendar_features", &context),
                "UTC",
            )
            .unwrap_or_else(|error| panic!("{context}: calendar matrix build failed: {error}"));
            let n_features = usize::try_from(required_u32(case, "n_features", &context))
                .unwrap_or_else(|_| panic!("{context}: n_features does not fit in usize"));
            let fit_rows = usize::try_from(required_i64(case, "fit_rows", &context))
                .unwrap_or_else(|_| panic!("{context}: fit_rows does not fit in usize"));
            let fit = matrix
                .get(..fit_rows * n_features)
                .unwrap_or_else(|| panic!("{context}: fit_rows out of range"))
                .to_vec();
            let actual =
                compute_one_hot_encode(&fit, &matrix, required_u32(case, "n_features", &context))
                    .unwrap_or_else(|error| panic!("{context}: one-hot encode failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("rolling_features_selected") => {
            let actual = compute_rolling_features_selected(
                timestamps,
                values,
                required_i64(case, "window_ms", &context),
                required_str(case, "columns", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: selected rolling features failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("rolling_features_window_selected") => {
            let actual = compute_rolling_features_window_selected(
                timestamps,
                values,
                required_str(case, "kind", &context),
                required_u32(case, "window", &context),
                required_u32(case, "min_periods", &context),
                required_str(case, "columns", &context),
            )
            .unwrap_or_else(|error| {
                panic!("{context}: selected count-window features failed: {error}")
            });
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("welch_psd") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected Welch result"));
            let frequencies = required_f64_array(expected, "frequencies", &context);
            let actual = compute_welch_psd(
                timestamps,
                values,
                required_f64_from(case, "fs", &context),
                required_str(case, "window", &context),
                required_u32(case, "nperseg", &context),
                required_u32(case, "noverlap", &context),
                required_str(case, "scaling", &context),
                optional_bool(case, "normalised", false, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: Welch PSD failed: {error}"));
            assert_eq!(
                actual.len(),
                2 * frequencies.len(),
                "{context}: Welch output length"
            );
            assert_close_slice(
                &actual[..frequencies.len()],
                &frequencies,
                tolerance,
                &format!("{context} frequencies"),
            );
            assert_close_slice(
                &actual[frequencies.len()..],
                &required_f64_array(expected, "psd", &context),
                tolerance,
                &format!("{context} psd"),
            );
        }
        Some("spectrogram") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected spectrogram result"));
            let frequencies = required_f64_array(expected, "frequencies", &context);
            let times = required_f64_array(expected, "times", &context);
            let sxx = required_f64_array(expected, "sxx", &context);
            let actual = compute_spectrogram(
                timestamps,
                values,
                required_f64_from(case, "fs", &context),
                required_str(case, "window", &context),
                required_u32(case, "nperseg", &context),
                required_u32(case, "noverlap", &context),
                required_str(case, "scaling", &context),
                optional_bool(case, "normalised", false, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: spectrogram failed: {error}"));
            assert_eq!(
                actual.len(),
                frequencies.len() + times.len() + sxx.len(),
                "{context}: spectrogram output length"
            );
            assert_close_slice(
                &actual[..frequencies.len()],
                &frequencies,
                tolerance,
                &format!("{context} frequencies"),
            );
            assert_close_slice(
                &actual[frequencies.len()..frequencies.len() + times.len()],
                &times,
                tolerance,
                &format!("{context} times"),
            );
            assert_close_slice(
                &actual[frequencies.len() + times.len()..],
                &sxx,
                tolerance,
                &format!("{context} sxx"),
            );
        }
        Some("dominant_windowed_fft") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected windowed FFT result"));
            let actual = compute_dominant_windowed_fft(
                timestamps,
                values,
                required_str(case, "window", &context),
                optional_bool(case, "normalised", false, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: windowed dominant FFT failed: {error}"));
            assert_eq!(actual.len(), 6, "{context}: windowed FFT output length");
            assert_eq!(
                actual[2],
                required_f64_from(expected, "bin", &context),
                "{context}: windowed FFT bin"
            );
            for (index, key) in [
                (0_usize, "period"),
                (1, "power"),
                (3, "frequency"),
                (4, "phase"),
                (5, "normalised_power"),
            ] {
                assert_close(
                    actual[index],
                    required_f64_from(expected, key, &context),
                    tolerance,
                    &format!("{context} {key}"),
                );
            }
        }
        Some("lomb_scargle") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected Lomb-Scargle result"));
            let (case_timestamps, case_values) = lomb_case_series(fixture, case, &context);
            let normalised = optional_bool(case, "normalised", false, &context);
            let include_peak = optional_bool(case, "include_peak", false, &context);
            let actual = compute_lomb_scargle(
                &case_timestamps,
                &case_values,
                &optional_f64_array(case, "frequencies", &context),
                optional_f64(case, "frequency_start", 0.0, &context),
                optional_f64(case, "frequency_end", 0.0, &context),
                optional_f64(case, "frequency_step", 0.0, &context),
                normalised,
                include_peak,
            )
            .unwrap_or_else(|error| panic!("{context}: Lomb-Scargle failed: {error}"));
            let expected_frequencies = required_f64_array(expected, "frequencies", &context);
            let expected_powers = required_f64_array(expected, "powers", &context);
            assert_eq!(
                expected_frequencies.len(),
                expected_powers.len(),
                "{context}: expected frequency/power length mismatch"
            );
            let bins = expected_frequencies.len();
            let peak_entries = if include_peak { 2 } else { 0 };
            assert_eq!(
                actual.len(),
                2 * bins + peak_entries,
                "{context}: Lomb-Scargle output length"
            );
            assert_close_slice(
                &actual[..bins],
                &expected_frequencies,
                tolerance,
                &format!("{context} frequencies"),
            );
            assert_close_slice(
                &actual[bins..2 * bins],
                &expected_powers,
                tolerance,
                &format!("{context} powers"),
            );
            if include_peak {
                assert_close(
                    actual[2 * bins],
                    required_f64_from(expected, "peak_frequency", &context),
                    tolerance,
                    &format!("{context} peak frequency"),
                );
                assert_close(
                    actual[2 * bins + 1],
                    required_f64_from(expected, "peak_power", &context),
                    tolerance,
                    &format!("{context} peak power"),
                );
            }
        }
        Some("multi_feature_selection") => {
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected selection"));
            let series = case
                .get("series")
                .and_then(Value::as_array)
                .unwrap_or_else(|| panic!("{context}: missing series array"));
            let columns: Vec<Vec<f64>> = series
                .iter()
                .map(|column| {
                    column
                        .as_array()
                        .unwrap_or_else(|| panic!("{context}: series entry is not an array"))
                        .iter()
                        .map(|item| {
                            item.as_f64()
                                .unwrap_or_else(|| panic!("{context}: non-numeric series entry"))
                        })
                        .collect()
                })
                .collect();
            let n_series = u32::try_from(columns.len())
                .unwrap_or_else(|_| panic!("{context}: series count does not fit in u32"));
            let rows = columns.first().map_or(0, Vec::len);
            let mut flat = Vec::with_capacity(rows * columns.len());
            for row in 0..rows {
                for column in &columns {
                    flat.push(column[row]);
                }
            }
            let actual = compute_multi_feature_selection(
                &flat,
                n_series,
                required_u32(case, "target_index", &context),
                required_str(case, "method", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: multi feature selection failed: {error}"));
            assert_close_slice(
                &actual.scores,
                &required_f64_array(expected, "scores", &context),
                tolerance,
                &format!("{context} scores"),
            );
            let actual_ranking: Vec<i64> =
                actual.ranking.iter().map(|&index| index as i64).collect();
            assert_eq!(
                actual_ranking,
                required_i64_array(expected, "ranking", &context),
                "{context}: ranking"
            );
        }
        Some("forecast_seasonal_naive") => {
            let train_n = train_length(case, &context);
            let result = compute_seasonal_naive_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "period", &context),
                required_u32(case, "horizon", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: seasonal naive failed: {error}"));
            assert_forecast_result(&result, case, tolerance, &context);
        }
        Some("forecast_ses") => {
            let train_n = train_length(case, &context);
            let result = compute_simple_exponential_smoothing_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "horizon", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: ses failed: {error}"));
            assert_forecast_result(&result, case, tolerance, &context);
        }
        Some("forecast_holt") => {
            let train_n = train_length(case, &context);
            let result = compute_holt_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "horizon", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: holt failed: {error}"));
            assert_forecast_result(&result, case, tolerance, &context);
        }
        Some("forecast_holt_winters") => {
            let train_n = train_length(case, &context);
            let result = compute_holt_winters_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "period", &context),
                required_u32(case, "horizon", &context),
                case.get("model")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing model")),
            )
            .unwrap_or_else(|error| panic!("{context}: holt-winters failed: {error}"));
            assert_forecast_result(&result, case, tolerance, &context);
        }
        Some("forecast_ar") => {
            let train_n = train_length(case, &context);
            let result = compute_ar_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "order", &context),
                required_u32(case, "horizon", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: ar failed: {error}"));
            assert_forecast_result(&result, case, tolerance, &context);
        }
        Some("forecast_theta") => {
            let train_n = train_length(case, &context);
            let result = compute_theta_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "period", &context),
                required_u32(case, "horizon", &context),
                optional_bool(case, "deseasonalize", true, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: theta failed: {error}"));
            assert_forecast_result(&result, case, tolerance, &context);
        }
        Some("forecast_backtest") => {
            let model = required_str(case, "model", &context);
            let mode = required_str(case, "mode", &context);
            let horizon = required_u32(case, "horizon", &context);
            let initial_train = required_u32(case, "initial_train", &context);
            let step = required_u32(case, "step", &context);
            let period = optional_u32(case, "period", 0, &context);
            let order = optional_u32(case, "order", 1, &context);
            let output = compute_forecast_backtest(
                timestamps,
                values,
                model,
                horizon,
                mode,
                initial_train,
                step,
                period,
                order,
            )
            .unwrap_or_else(|error| panic!("{context}: backtest failed: {error}"));
            assert_backtest_result(&output, case, tolerance, &context);
            // No fold may read post-origin data: perturbing every
            // sample at/after a fold's origin leaves that fold's
            // forecasts bit-identical (a leaked tail would change them).
            let origins = required_i64_array(
                case.get("expected")
                    .unwrap_or_else(|| panic!("{context}: missing expected")),
                "origins",
                &context,
            );
            for (fold, &origin) in origins.iter().enumerate() {
                let origin = usize::try_from(origin)
                    .unwrap_or_else(|_| panic!("{context}: origin does not fit usize"));
                let mut perturbed = values.clone();
                for value in &mut perturbed[origin..] {
                    *value += 1_000.0;
                }
                let perturbed_output = compute_forecast_backtest(
                    timestamps,
                    &perturbed,
                    model,
                    horizon,
                    mode,
                    initial_train,
                    step,
                    period,
                    order,
                )
                .unwrap_or_else(|error| panic!("{context}: perturbed backtest failed: {error}"));
                let base = fold * BACKTEST_FOLD_STRIDE;
                assert_eq!(
                    output[base + 1],
                    perturbed_output[base + 1],
                    "{context}: fold {fold} one-step forecast leaked post-origin data"
                );
                assert_eq!(
                    output[base + 3],
                    perturbed_output[base + 3],
                    "{context}: fold {fold} h-step forecast leaked post-origin data"
                );
            }
        }
        Some("forecast_ets") => {
            let train_n = train_length(case, &context);
            let result = compute_ets_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "period", &context),
                required_u32(case, "horizon", &context),
                optional_str(case, "criterion", "", &context),
                optional_f64(case, "alpha", 0.0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: ETS failed: {error}"));
            assert_ets_result(&result, case, tolerance, &context);
        }
        Some("forecast_uc") => {
            let train_n = train_length(case, &context);
            let result = compute_uc_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_str(case, "model", &context),
                required_u32(case, "seasonal_period", &context),
                optional_bool(case, "cycle", false, &context),
                required_u32(case, "ar_order", &context),
                required_u32(case, "horizon", &context),
                optional_f64(case, "alpha", 0.0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: UC failed: {error}"));
            assert_uc_result(&result, case, tolerance, &context);
        }
        Some("forecast_seasonal_naive_options") => {
            let train_n = train_length(case, &context);
            let result = compute_seasonal_naive_forecast_options(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "period", &context),
                required_u32(case, "horizon", &context),
                optional_str(case, "criterion", "", &context),
                &optional_u32_array(case, "period_candidates", &context),
                optional_str(case, "transform", "", &context),
                case_boxcox_lambda(case, &context),
                optional_str(case, "scale", "", &context),
                optional_bool(case, "detrend", false, &context),
                optional_bool(case, "deseasonalise", false, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: seasonal naive options failed: {error}"));
            assert_forecast_result(&result, case, tolerance, &context);
        }
        Some("forecast_ses_options") => {
            let train_n = train_length(case, &context);
            let result = compute_simple_exponential_smoothing_forecast_options(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "horizon", &context),
                optional_str(case, "transform", "", &context),
                case_boxcox_lambda(case, &context),
                optional_str(case, "scale", "", &context),
                optional_bool(case, "detrend", false, &context),
                optional_bool(case, "deseasonalise", false, &context),
                optional_u32(case, "seasonal_period", 0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: ses options failed: {error}"));
            assert_forecast_result(&result, case, tolerance, &context);
        }
        Some("forecast_holt_options") => {
            let train_n = train_length(case, &context);
            let result = compute_holt_forecast_options(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "horizon", &context),
                optional_bool(case, "damped_trend", false, &context),
                optional_str(case, "transform", "", &context),
                case_boxcox_lambda(case, &context),
                optional_str(case, "scale", "", &context),
                optional_bool(case, "detrend", false, &context),
                optional_bool(case, "deseasonalise", false, &context),
                optional_u32(case, "seasonal_period", 0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: holt options failed: {error}"));
            assert_forecast_result(&result, case, tolerance, &context);
        }
        Some("forecast_holt_winters_options") => {
            let train_n = train_length(case, &context);
            let result = compute_holt_winters_forecast_options(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "period", &context),
                required_u32(case, "horizon", &context),
                case.get("model")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing model")),
                optional_bool(case, "damped_trend", false, &context),
                optional_str(case, "criterion", "", &context),
                &optional_u32_array(case, "period_candidates", &context),
                optional_str(case, "transform", "", &context),
                case_boxcox_lambda(case, &context),
                optional_str(case, "scale", "", &context),
                optional_bool(case, "detrend", false, &context),
                optional_bool(case, "deseasonalise", false, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: holt-winters options failed: {error}"));
            assert_forecast_result(&result, case, tolerance, &context);
        }
        Some("forecast_ar_options") => {
            let train_n = train_length(case, &context);
            let result = compute_ar_forecast_options(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "order", &context),
                required_u32(case, "horizon", &context),
                optional_str(case, "criterion", "", &context),
                optional_u32(case, "max_order", 0, &context),
                optional_str(case, "transform", "", &context),
                case_boxcox_lambda(case, &context),
                optional_str(case, "scale", "", &context),
                optional_bool(case, "detrend", false, &context),
                optional_bool(case, "deseasonalise", false, &context),
                optional_u32(case, "seasonal_period", 0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: ar options failed: {error}"));
            assert_forecast_result(&result, case, tolerance, &context);
        }
        Some("forecast_arima") => {
            let train_n = train_length(case, &context);
            let result = compute_arima_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "p", &context),
                required_u32(case, "d", &context),
                required_u32(case, "q", &context),
                required_u32(case, "big_p", &context),
                required_u32(case, "big_d", &context),
                required_u32(case, "big_q", &context),
                optional_u32(case, "seasonal_period", 0, &context),
                required_u32(case, "horizon", &context),
                optional_str(case, "criterion", "", &context),
                optional_u32(case, "max_order", 0, &context),
                &optional_f64_array(case, "exog", &context),
                &optional_f64_array(case, "future_exog", &context),
                optional_u32(case, "n_exog", 0, &context),
                optional_f64(case, "alpha", 0.0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: arima failed: {error}"));
            assert_flat_forecast(&result, case, tolerance, &context, true, true);
        }
        Some("forecast_ar_exog") => {
            let train_n = train_length(case, &context);
            let result = compute_ar_exog_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "order", &context),
                required_u32(case, "horizon", &context),
                &optional_f64_array(case, "exog", &context),
                optional_u32(case, "n_exog", 0, &context),
                &optional_f64_array(case, "future_exog", &context),
                optional_f64(case, "alpha", 0.0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: ar exog failed: {error}"));
            assert_flat_forecast(&result, case, tolerance, &context, false, false);
        }
        Some("forecast_ar_direct") => {
            let train_n = train_length(case, &context);
            let result = compute_ar_direct_forecast(
                &timestamps[..train_n],
                &values[..train_n],
                required_u32(case, "order", &context),
                required_u32(case, "horizon", &context),
                &optional_f64_array(case, "exog", &context),
                optional_u32(case, "n_exog", 0, &context),
                &optional_f64_array(case, "future_exog", &context),
                optional_f64(case, "alpha", 0.0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: ar direct failed: {error}"));
            assert_flat_forecast(&result, case, tolerance, &context, false, false);
        }
        Some("residual_diagnostics") => {
            let residuals = required_f64_array(case, "residuals", &context);
            let actual = compute_residual_diagnostics(
                &timestamps[..residuals.len()],
                &residuals,
                required_u32(case, "max_lag", &context),
                required_u32(case, "model_df", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: residual diagnostics failed: {error}"));
            let expected = case
                .get("expected")
                .unwrap_or_else(|| panic!("{context}: missing expected diagnostics"));
            let max_lag = required_u32(case, "max_lag", &context) as usize;
            assert_close_slice(
                &actual[..max_lag],
                &required_f64_array(expected, "acf", &context),
                tolerance,
                &format!("{context} acf"),
            );
            for (slot, key) in [(max_lag, "lb_stat"), (max_lag + 1, "lb_pvalue")] {
                let expected_value = expected
                    .get(key)
                    .and_then(Value::as_f64)
                    .unwrap_or_else(|| panic!("{context}: expected {key} not numeric"));
                assert_close(
                    actual[slot],
                    expected_value,
                    tolerance,
                    &format!("{context} {key}"),
                );
            }
            let expected_df = expected
                .get("df")
                .and_then(Value::as_i64)
                .unwrap_or_else(|| panic!("{context}: expected df not integer"));
            #[allow(
                clippy::cast_precision_loss,
                reason = "df is a lag count bounded by the fixture length, far below 2^53"
            )]
            let expected_df_f = expected_df as f64;
            assert_eq!(actual[max_lag + 2], expected_df_f, "{context}: df");
        }
        Some("infer_frequency") => {
            let actual = compute_infer_frequency(
                timestamps,
                case.get("zone")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing zone")),
            )
            .unwrap_or_else(|error| panic!("{context}: infer_frequency failed: {error}"));
            let expected = case
                .get("expected")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: expected frequency is not a string"));
            assert_eq!(actual, expected, "{context}: inferred frequency");
        }
        Some("has_regular_grid") => {
            let actual = compute_has_regular_grid(
                timestamps,
                case.get("zone")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing zone")),
            )
            .unwrap_or_else(|error| panic!("{context}: has_regular_grid failed: {error}"));
            assert_eq!(
                actual as i64,
                required_i64(case, "expected", &context),
                "{context}: has_regular_grid"
            );
        }
        Some("iso_to_epoch_ms") => {
            let actual = compute_iso_timestamp_to_epoch_ms(
                case.get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing text")),
            )
            .unwrap_or_else(|error| panic!("{context}: iso_to_epoch_ms failed: {error}"));
            assert_eq!(
                actual,
                required_i64(case, "expected_ms", &context),
                "{context}: iso_to_epoch_ms"
            );
        }
        Some("zoned_to_epoch_ms") => {
            let actual = compute_zoned_timestamp_to_epoch_ms(
                case.get("text")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing text")),
                case.get("zone")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing zone")),
            )
            .unwrap_or_else(|error| panic!("{context}: zoned_to_epoch_ms failed: {error}"));
            assert_eq!(
                actual,
                required_i64(case, "expected_ms", &context),
                "{context}: zoned_to_epoch_ms"
            );
        }
        Some("epoch_to_iso") => {
            let actual = compute_epoch_ms_to_iso_timestamp(
                required_i64(case, "timestamp_ms", &context),
                case.get("zone")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing zone")),
            )
            .unwrap_or_else(|error| panic!("{context}: epoch_to_iso failed: {error}"));
            let expected = case
                .get("expected")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: expected ISO text is not a string"));
            assert_eq!(actual, expected, "{context}: epoch_to_iso");
        }
        Some("business_day_grid") => {
            let actual = compute_business_day_grid(
                required_i64(case, "start_ms", &context),
                required_i64(case, "end_ms", &context),
                case.get("zone")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing zone")),
            )
            .unwrap_or_else(|error| panic!("{context}: business_day_grid failed: {error}"));
            assert_eq!(
                actual,
                required_i64_array(case, "expected_ms", &context),
                "{context}: business_day_grid"
            );
        }
        Some("resample_inferred") => {
            let actual = compute_resample_onto_inferred_grid(
                timestamps,
                values,
                case.get("zone")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing zone")),
                case.get("mode")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing mode")),
                case.get("aggregation")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing aggregation")),
                required_i64(case, "max_gap_ms", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: resample_inferred failed: {error}"));
            assert_eq!(
                actual.timestamps_ms,
                required_i64_array(case, "expected_grid_ms", &context),
                "{context}: resample_inferred grid"
            );
            assert_close_slice(
                &actual.values,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("sort_series") => {
            let actual = compute_sorted_series(
                &required_i64_array(case, "input_timestamps_ms", &context),
                &required_f64_array(case, "input_values", &context),
                required_str(case, "direction", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: sort_series failed: {error}"));
            assert_eq!(
                actual.timestamps_ms,
                required_i64_array(case, "expected_timestamps_ms", &context),
                "{context}: sorted timestamps"
            );
            assert_close_slice(
                &actual.values,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("deduplicate_series") => {
            let actual = compute_deduplicated_series(
                &required_i64_array(case, "input_timestamps_ms", &context),
                &required_f64_array(case, "input_values", &context),
                required_str(case, "policy", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: deduplicate_series failed: {error}"));
            assert_eq!(
                actual.timestamps_ms,
                required_i64_array(case, "expected_timestamps_ms", &context),
                "{context}: deduplicated timestamps"
            );
            assert_close_slice(
                &actual.values,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("concat_series") => {
            let (flat_ts, flat_values, lengths) = case_partition(fixture, case, &context);
            let actual = compute_concatenated_series(&flat_ts, &flat_values, &lengths)
                .unwrap_or_else(|error| panic!("{context}: concat_series failed: {error}"));
            assert_eq!(
                actual.timestamps_ms,
                required_i64_array(case, "expected_timestamps_ms", &context),
                "{context}: concatenated timestamps"
            );
            assert_close_slice(
                &actual.values,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("merge_series") => {
            let (flat_ts, flat_values, lengths) = case_partition(fixture, case, &context);
            let actual = compute_merged_series(
                &flat_ts,
                &flat_values,
                &lengths,
                required_str(case, "join_mode", &context),
                required_str(case, "missing_policy", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: merge_series failed: {error}"));
            assert_eq!(
                actual.timestamps_ms,
                required_i64_array(case, "expected_timestamps_ms", &context),
                "{context}: merged row timestamps"
            );
            assert_close_slice(
                &actual.values,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("align_series") => {
            let (flat_ts, flat_values, lengths) = case_partition(fixture, case, &context);
            let actual = compute_aligned_series(
                &flat_ts,
                &flat_values,
                &lengths,
                &required_i64_array(case, "grid_timestamps_ms", &context),
                required_str(case, "missing_policy", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: align_series failed: {error}"));
            assert_eq!(
                actual.timestamps_ms,
                required_i64_array(case, "expected_timestamps_ms", &context),
                "{context}: aligned row timestamps"
            );
            assert_close_slice(
                &actual.values,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("align_inferred_series") => {
            let (flat_ts, flat_values, lengths) = case_partition(fixture, case, &context);
            let actual = compute_aligned_onto_inferred_grid(
                &flat_ts,
                &flat_values,
                &lengths,
                required_str(case, "zone", &context),
                required_str(case, "missing_policy", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: align_inferred failed: {error}"));
            assert_eq!(
                actual.timestamps_ms,
                required_i64_array(case, "expected_timestamps_ms", &context),
                "{context}: inferred-grid row timestamps"
            );
            assert_close_slice(
                &actual.values,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("impute_series") => {
            let actual = compute_impute_series(
                timestamps,
                &masked_case_values(fixture, case, &context),
                required_str(case, "method", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: impute_series failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("interpolate_series") => {
            let actual = compute_interpolate_series(
                timestamps,
                &masked_case_values(fixture, case, &context),
                required_str(case, "kind", &context),
                required_i64(case, "max_gap_ms", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: interpolate_series failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("upsample_series") => {
            let actual = compute_upsample_series(
                timestamps,
                &masked_case_values(fixture, case, &context),
                required_i64(case, "grid_start_ms", &context),
                required_i64(case, "grid_end_ms", &context),
                required_i64(case, "grid_step_ms", &context),
                required_i64(case, "max_gap_ms", &context),
                required_str(case, "kind", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: upsample_series failed: {error}"));
            assert_eq!(
                actual.timestamps_ms,
                required_i64_array(case, "expected_grid_ms", &context),
                "{context}: grid timestamps"
            );
            assert_close_slice(
                &actual.values,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("var_fit") => {
            let (endog, n_series, exog, n_exog) = case_var_inputs(case, &context);
            let fit = compute_var_fit(
                &endog,
                n_series,
                &exog,
                n_exog,
                required_u32(case, "order", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: VAR fit failed: {error}"));
            let mut flat = fit.params;
            flat.extend(fit.residuals);
            flat.extend(fit.sigma_u);
            flat.extend([fit.aic, fit.bic, fit.hqic, fit.fpe]);
            assert_close_slice(
                &flat,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("var_select_order") => {
            let (endog, n_series, exog, n_exog) = case_var_inputs(case, &context);
            let selection = compute_var_select_order(
                &endog,
                n_series,
                &exog,
                n_exog,
                required_u32(case, "maxlags", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: VAR order selection failed: {error}"));
            let mut flat = Vec::new();
            for row in &selection.criteria {
                flat.extend_from_slice(row);
            }
            for selected in selection.selected {
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "a selected lag order is at most maxlags (u32), exactly representable in f64"
                )]
                flat.push(selected as f64);
            }
            let expected = required_f64_array(case, "expected", &context);
            assert_close_slice(&flat, &expected, tolerance, &context);
            // Selected orders are integers and must match exactly.
            for (actual, want) in flat.iter().zip(expected.iter()).skip(flat.len() - 4) {
                assert_eq!(actual, want, "{context}: selected order");
            }
        }
        Some("var_forecast") => {
            let (endog, n_series, exog, n_exog) = case_var_inputs(case, &context);
            let actual = compute_var_forecast(
                &endog,
                n_series,
                &exog,
                n_exog,
                required_u32(case, "order", &context),
                required_u32(case, "steps", &context),
                &optional_f64_array(case, "exog_future", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: VAR forecast failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("var_irf_fevd") => {
            let (endog, n_series, exog, n_exog) = case_var_inputs(case, &context);
            let irfs = compute_var_irf_fevd(
                &endog,
                n_series,
                &exog,
                n_exog,
                required_u32(case, "order", &context),
                required_u32(case, "periods", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: VAR IRF/FEVD failed: {error}"));
            let mut flat = irfs.irfs;
            flat.extend(irfs.fevd);
            assert_close_slice(
                &flat,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("johansen") => {
            let endog = required_f64_array(case, "endog_values", &context);
            let n_series = required_u32(case, "n_series", &context);
            let det_order = i32::try_from(required_i64(case, "det_order", &context))
                .unwrap_or_else(|_| panic!("{context}: det_order is not an i32"));
            let actual = compute_johansen_cointegration(
                &endog,
                n_series,
                required_u32(case, "k_ar_diff", &context),
                det_order,
            )
            .unwrap_or_else(|error| panic!("{context}: Johansen test failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("vecm_fit") => {
            let endog = required_f64_array(case, "endog_values", &context);
            let exog = case
                .get("exog_values")
                .map(|_| required_f64_array(case, "exog_values", &context))
                .unwrap_or_default();
            let n_exog = case
                .get("n_exog")
                .map(|_| required_u32(case, "n_exog", &context))
                .unwrap_or(0);
            let deterministic = case
                .get("deterministic")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing deterministic"));
            let actual = compute_vecm_fit(
                &endog,
                required_u32(case, "n_series", &context),
                &exog,
                n_exog,
                required_u32(case, "k_ar_diff", &context),
                required_u32(case, "coint_rank", &context),
                deterministic,
            )
            .unwrap_or_else(|error| panic!("{context}: VECM fit failed: {error}"))
            .into_flat();
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("vecm_forecast") => {
            let endog = required_f64_array(case, "endog_values", &context);
            let exog = case
                .get("exog_values")
                .map(|_| required_f64_array(case, "exog_values", &context))
                .unwrap_or_default();
            let n_exog = case
                .get("n_exog")
                .map(|_| required_u32(case, "n_exog", &context))
                .unwrap_or(0);
            let exog_future = case
                .get("exog_future")
                .map(|_| required_f64_array(case, "exog_future", &context))
                .unwrap_or_default();
            let deterministic = case
                .get("deterministic")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing deterministic"));
            let actual = compute_vecm_forecast(
                &endog,
                required_u32(case, "n_series", &context),
                &exog,
                n_exog,
                required_u32(case, "k_ar_diff", &context),
                required_u32(case, "coint_rank", &context),
                deterministic,
                required_u32(case, "steps", &context),
                &exog_future,
            )
            .unwrap_or_else(|error| panic!("{context}: VECM forecast failed: {error}"));
            assert_close_slice(
                &actual,
                &required_f64_array(case, "expected", &context),
                tolerance,
                &context,
            );
        }
        Some("varmax_fit") => {
            let (endog, n_series, exog, n_exog) = case_var_inputs(case, &context);
            let actual = compute_varmax_fit(
                &endog,
                n_series,
                &exog,
                n_exog,
                required_u32(case, "ar_order", &context),
                required_u32(case, "ma_order", &context),
                required_str(case, "trend", &context),
            )
            .unwrap_or_else(|error| panic!("{context}: VARMAX fit failed: {error}"));
            assert_varmax_fit(&actual, case, tolerance, &context);
        }
        Some("varmax_forecast") => {
            let (endog, n_series, exog, n_exog) = case_var_inputs(case, &context);
            let actual = compute_varmax_forecast(
                &endog,
                n_series,
                &exog,
                n_exog,
                required_u32(case, "ar_order", &context),
                required_u32(case, "ma_order", &context),
                required_str(case, "trend", &context),
                required_u32(case, "steps", &context),
                &optional_f64_array(case, "exog_future", &context),
                optional_f64(case, "alpha", 0.0, &context),
            )
            .unwrap_or_else(|error| panic!("{context}: VARMAX forecast failed: {error}"));
            assert_varmax_forecast(&actual, case, tolerance, &context);
        }
        other => panic!("{context}: unsupported operation {other:?}"),
    }
}

fn assert_stated_tolerances(fixture: &Fixture) {
    for (path, tolerance) in [("native", NATIVE_TOLERANCE), ("wasm", WASM_TOLERANCE)] {
        for kind in ["absolute", "relative"] {
            let stated = fixture
                .tolerances
                .get(path)
                .and_then(|level| level.get(kind))
                .and_then(Value::as_f64)
                .unwrap_or_else(|| panic!("{}: missing tolerance {path}.{kind}", fixture.id));
            assert_eq!(
                stated, tolerance,
                "{}: tolerance {path}.{kind} must stay at {tolerance} (see docs/verification-harness.md)",
                fixture.id
            );
        }
    }
}

fn run_all_cases(tolerance: f64) {
    for fixture in fixtures() {
        assert_stated_tolerances(&fixture);
        for case in &fixture.cases {
            run_case(&fixture, case, tolerance);
        }
    }
}

#[test]
fn golden_provenance_is_recorded_for_every_dataset() {
    for fixture in fixtures() {
        let dataset = &fixture.dataset;
        for key in [
            "title",
            "description",
            "units",
            "frequency",
            "period",
            "timestamp_rule",
            "licence",
            "retrieved_via",
            "generated_by",
            "generated_on",
        ] {
            let text = dataset
                .get(key)
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{}: dataset.{key} missing", fixture.id));
            assert!(
                !text.trim().is_empty(),
                "{}: dataset.{key} is empty",
                fixture.id
            );
        }
        for key in ["name", "url", "citation"] {
            let text = dataset
                .get("source")
                .and_then(|source| source.get(key))
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{}: dataset.source.{key} missing", fixture.id));
            assert!(
                !text.trim().is_empty(),
                "{}: dataset.source.{key} is empty",
                fixture.id
            );
        }
        let sha = dataset
            .get("sha256_csv")
            .and_then(Value::as_str)
            .unwrap_or_else(|| panic!("{}: dataset.sha256_csv missing", fixture.id));
        assert_eq!(
            sha.len(),
            64,
            "{}: sha256_csv must be 64 hex chars",
            fixture.id
        );
        assert!(
            sha.chars().all(|ch| ch.is_ascii_hexdigit()),
            "{}: sha256_csv is not hex",
            fixture.id
        );
        assert_eq!(
            dataset.get("n_observations").and_then(Value::as_i64),
            Some(fixture.values.len() as i64),
            "{}: n_observations does not match the CSV",
            fixture.id
        );
        if fixture.id == "synthetic_seeded" {
            assert_eq!(
                dataset.get("seed").and_then(Value::as_i64),
                Some(42),
                "synthetic fixture must record the fixed seed 42"
            );
        } else {
            assert!(
                dataset.get("seed").is_some_and(Value::is_null),
                "{}: real-data fixture must record seed=null",
                fixture.id
            );
        }
    }
}

#[test]
fn golden_fixtures_match_python_reference_native() {
    run_all_cases(NATIVE_TOLERANCE);
}

#[wasm_bindgen_test]
fn golden_fixtures_match_python_reference_wasm() {
    run_all_cases(WASM_TOLERANCE);
}

/// Per-operation parity aggregate: native Rust actuals vs the
/// Python-computed golden `expected` values, over every fixture case.
struct ParityAggregate {
    operation: String,
    export: &'static str,
    success_cases: usize,
    error_cases: usize,
    float_comparisons: usize,
    max_abs_error: f64,
    max_rel_error: Option<f64>,
}

/// Exported function a golden `operation` exercises (see
/// `docs/api-reference.md` for the full operation-to-export mapping).
fn export_for_operation(operation: &str) -> &'static str {
    match operation {
        "mean" => "placeholder_mean",
        "summary" => "placeholder_summary",
        "count_in_window" => "placeholder_count_in_window",
        "largest_gap_ms" => "largest_gap_ms",
        "count_gaps_over_ms" => "count_gaps_over_ms",
        "rolling_mean" => "rolling_mean_series",
        "downsample" => "downsample_series",
        "upsample_linear" => "upsample_series_linear",
        "descriptive_stats" => "descriptive_stats_series",
        "rolling_std" => "rolling_std_series",
        "acf" => "autocorrelation_series",
        "pacf" => "partial_autocorrelation_series",
        "adf" => "augmented_dickey_fuller_series",
        "seasonal_decompose" => "seasonal_decompose_series",
        "stl" => "stl_decompose_series",
        "kpss" => "kpss_test_series",
        "pp" => "phillips_perron_series",
        "za" => "zivot_andrews_test_series",
        "arch_lm" => "arch_lm_test_series",
        "mstl" => "mstl_decompose_series",
        "garch" => "garch_volatility_series",
        "gjr_garch" => "gjr_garch_volatility_series",
        "egarch" => "egarch_volatility_series",
        "granger" => "granger_causality_series",
        "lag_features" => "lag_features_series",
        "rolling_features" => "rolling_features_series",
        "differenced" => "differenced_series",
        "dominant_fft" => "dominant_fft_series",
        "feature_selection" => "feature_selection_series",
        "multi_feature_selection" => "multi_series_feature_selection_series",
        "rfe" => "rfe_series",
        "calendar_sine" => "calendar_sine_series",
        "forecast_seasonal_naive" => "seasonal_naive_forecast_series",
        "forecast_ses" => "simple_exponential_smoothing_forecast_series",
        "forecast_holt" => "holt_forecast_series",
        "forecast_holt_winters" => "holt_winters_forecast_series",
        "forecast_ar" => "ar_forecast_series",
        "forecast_theta" => "theta_forecast_series",
        "forecast_backtest" => "forecast_backtest_series",
        "var_fit" => "var_fit_series",
        "var_select_order" => "var_select_order_series",
        "var_forecast" => "var_forecast_series",
        "var_irf_fevd" => "var_irf_fevd_series",
        "johansen" => "johansen_cointegration_series",
        "vecm_fit" => "vecm_fit_series",
        "vecm_forecast" => "vecm_forecast_series",
        "varmax_fit" => "varmax_fit_series",
        "varmax_forecast" => "varmax_forecast_series",
        "forecast_ets" => "ets_forecast_series",
        "forecast_uc" => "unobserved_components_forecast_series",
        "forecast_seasonal_naive_options" => "seasonal_naive_forecast_options_series",
        "forecast_ses_options" => "simple_exponential_smoothing_forecast_options_series",
        "forecast_holt_options" => "holt_forecast_options_series",
        "forecast_holt_winters_options" => "holt_winters_forecast_options_series",
        "forecast_ar_options" => "ar_forecast_options_series",
        "forecast_arima" => "arima_forecast_series",
        "forecast_ar_exog" => "ar_exog_forecast_series",
        "forecast_ar_direct" => "ar_direct_forecast_series",
        "residual_diagnostics" => "residual_diagnostics_series",
        "infer_frequency" => "infer_frequency_series",
        "has_regular_grid" => "has_regular_grid_series",
        "iso_to_epoch_ms" => "iso_timestamp_to_epoch_ms",
        "zoned_to_epoch_ms" => "zoned_timestamp_to_epoch_ms",
        "epoch_to_iso" => "epoch_ms_to_iso_timestamp",
        "business_day_grid" => "business_day_grid_series",
        "resample_inferred" => "resample_onto_inferred_grid_series",
        "sort_series" => "sort_series",
        "deduplicate_series" => "deduplicate_series",
        "concat_series" => "concat_series",
        "merge_series" => "merge_series",
        "align_series" => "align_series",
        "align_inferred_series" => "align_series_onto_inferred_grid",
        "impute_series" => "impute_series",
        "interpolate_series" => "interpolate_series",
        "upsample_series" => "upsample_series",
        "rolling_mean_window" => "rolling_mean_window_series",
        "rolling_std_window" => "rolling_std_window_series",
        "rolling_features_window" => "rolling_features_window_series",
        "ewma" => "ewma_series",
        "ewma_std" => "ewma_std_series",
        "lag_lead_features" => "lag_lead_features_series",
        "calendar_features" => "calendar_features_series",
        "scale_matrix" => "scale_matrix_series",
        "one_hot_encode" => "one_hot_encode_series",
        "rolling_features_selected" => "rolling_features_selected_series",
        "rolling_features_window_selected" => "rolling_features_window_selected_series",
        "welch_psd" => "welch_psd_series",
        "spectrogram" => "spectrogram_series",
        "dominant_windowed_fft" => "dominant_windowed_fft_series",
        "lomb_scargle" => "lomb_scargle_series",
        _ => "unknown",
    }
}

/// Run every golden case at the native tolerance while recording each
/// float comparison, then aggregate the maximum absolute/relative error
/// per operation. Integer-valued results are asserted exactly by
/// `run_case` and contribute no float comparisons (their max error is
/// therefore `0` by construction when this returns). Relative error is
/// `|actual - expected| / |expected|` over comparisons with a non-zero
/// expected value (`None` when there are none).
fn collect_parity_aggregates() -> Vec<ParityAggregate> {
    parity_begin();
    for fixture in fixtures() {
        assert_stated_tolerances(&fixture);
        for case in &fixture.cases {
            run_case(&fixture, case, NATIVE_TOLERANCE);
        }
    }
    let (comparisons, success_cases, error_cases) = parity_finish();
    let mut aggregates: BTreeMap<String, ParityAggregate> = BTreeMap::new();
    fn entry_for<'a>(
        aggregates: &'a mut BTreeMap<String, ParityAggregate>,
        operation: &str,
    ) -> &'a mut ParityAggregate {
        aggregates
            .entry(operation.to_owned())
            .or_insert_with(|| ParityAggregate {
                operation: operation.to_owned(),
                export: export_for_operation(operation),
                success_cases: 0,
                error_cases: 0,
                float_comparisons: 0,
                max_abs_error: 0.0,
                max_rel_error: None,
            })
    }
    for (operation, count) in &success_cases {
        entry_for(&mut aggregates, operation).success_cases = *count;
    }
    for (operation, count) in &error_cases {
        entry_for(&mut aggregates, operation).error_cases = *count;
    }
    for (operation, actual, expected) in &comparisons {
        let aggregate = entry_for(&mut aggregates, operation);
        aggregate.float_comparisons += 1;
        let abs_error = (actual - expected).abs();
        if abs_error > aggregate.max_abs_error {
            aggregate.max_abs_error = abs_error;
        }
        if *expected != 0.0 {
            let rel_error = abs_error / expected.abs();
            aggregate.max_rel_error = Some(match aggregate.max_rel_error {
                Some(current) if current >= rel_error => current,
                _ => rel_error,
            });
        }
    }
    aggregates.into_values().collect()
}

/// Render the parity aggregates as the committed JSON report
/// (`docs/parity-report.json`). Keys are sorted by `serde_json`'s
/// default map ordering and operations by name, so regeneration is
/// byte-stable for a given fixture set and implementation.
fn parity_report_json(aggregates: &[ParityAggregate]) -> String {
    let operations: Vec<Value> = aggregates
        .iter()
        .map(|aggregate| {
            serde_json::json!({
                "operation": aggregate.operation,
                "export": aggregate.export,
                "success_cases": aggregate.success_cases,
                "error_cases": aggregate.error_cases,
                "float_comparisons": aggregate.float_comparisons,
                "max_abs_error": aggregate.max_abs_error,
                "max_rel_error": aggregate.max_rel_error,
            })
        })
        .collect();
    let root = serde_json::json!({
        "schema_version": 1,
        "generated_by": "cargo test --locked generate_parity_report -- --ignored --nocapture (src/golden_tests.rs)",
        "scope": "Native Rust (rlib) actuals vs Python-computed golden fixture expected values, over verification/fixtures/*.json",
        "tolerances": {
            "native": { "absolute": NATIVE_TOLERANCE, "relative": NATIVE_TOLERANCE },
            "wasm": { "absolute": WASM_TOLERANCE, "relative": WASM_TOLERANCE },
            "forecast_exceptions": "seasonal-naive: global rule; AR: 1e-6 pure relative; optimised smoothers (SES/Holt/Holt-Winters): 0.06 forecasts / 0.15 metrics relative (see docs/data-contract.md section 10.3); ETS selection: 0.06 forecasts / 0.01 AIC-BIC / 0.15 simulated interval half-widths (1e-4 exact-form) relative, selected code exact (see docs/data-contract.md section 10.13); GARCH(1,1)/GJR-GARCH(1,1)/EGARCH(1,1): 0.02 parameters/persistence/log-likelihood/AIC-BIC and 0.05 conditional-variance path/forecasts relative (see docs/data-contract.md section 10.17)"
        },
        "operations": operations,
        "notes": [
            "Integer-valued results (counts, gaps, timestamps, rankings, indices) are compared exactly in the golden tests and contribute no float comparisons; their recorded max_abs_error is 0 by construction.",
            "Forecast rows pool the horizon forecasts and the mae/rmse/mape training metrics of that model over its golden cases.",
            "Rolling-origin backtest rows record only expected-relative comparisons: its mae/rmse are judged against the series scale and its mape in percentage points, so those are omitted instead of being reported as |actual - expected| / |expected|.",
            "crate_version has no golden case: it returns the exact CARGO_PKG_VERSION string, asserted by the native crate_version test.",
            "Regenerate with the command in generated_by, review the diff, and commit the regenerated docs/parity-report.json and docs/parity-report.md together."
        ],
    });
    let mut text = serde_json::to_string_pretty(&root).expect("parity report JSON must serialize");
    text.push('\n');
    text
}

/// Format a finite error magnitude for the Markdown table (full
/// precision stays in the JSON report).
fn format_error(error: f64) -> String {
    if error == 0.0 {
        "0".to_owned()
    } else {
        format!("{error:.6e}")
    }
}

/// Render the parity aggregates as the committed Markdown report
/// (`docs/parity-report.md`).
fn parity_report_markdown(aggregates: &[ParityAggregate]) -> String {
    let mut markdown = String::new();
    markdown.push_str(
        "# Parity / tolerance report (generated)\n\
         \n\
         GENERATED FILE — do not edit by hand. Regenerate with:\n\
         \n\
         ```sh\n\
         cargo test --locked generate_parity_report -- --ignored --nocapture\n\
         ```\n\
         \n\
         This writes `docs/parity-report.json` and this file from a native\n\
         Rust run (`src/golden_tests.rs`) over every case in\n\
         `verification/fixtures/*.json`: for each golden operation it\n\
         summarises the maximum absolute error (and maximum relative error\n\
         `|actual - expected| / |expected|` over non-zero expected values)\n\
         between the Rust actuals and the Python-computed `expected` values.\n\
         The `parity_report_matches_golden_fixtures` test fails if this\n\
         report is stale, and `verification/test_documentation.py` checks\n\
         the Markdown table against the JSON.\n\
         \n\
         ## How to read this report\n\
         \n\
         - **Tolerances.** Native golden comparisons use `1e-8` absolute +\n\
         \x20 `1e-8` relative; the same cases under WASM (`wasm-pack test\n\
         \x20 --node`) use `1e-6`. The one exception is forecasts (contract\n\
         \x20 §10.3): seasonal-naive uses the global rule, AR uses a pure\n\
         \x20 `1e-6` relative tolerance, and the optimised smoothers\n\
         \x20 (SES/Holt/Holt-Winters) use per-case `0.06` (forecasts) / `0.15`\n\
         \x20 (metrics) relative tolerances because the Rust Nelder-Mead\n\
         \x20 optimiser is not statsmodels' L-BFGS-B — their rows below are\n\
         \x20 therefore expected to show large max-abs/max-rel errors and are\n\
         \x20 bounded by those per-case tolerances, not by `1e-8`. ETS\n\
         \x20 selection uses per-case `0.06` (forecasts), `0.01` (AIC/BIC) and\n\
         \x20 `0.15` (simulated interval half-widths; exact-form intervals use\n\
         \x20 `1e-4`) relative tolerances, with the selected code exact, for\n\
         \x20 the same optimiser reason (contract §10.13). GARCH(1,1),\n\
         \x20 GJR-GARCH(1,1) and EGARCH(1,1) use `0.02` (parameters/\n\
         \x20 persistence/log-likelihood/AIC/BIC) and `0.05`\n\
         \x20 (conditional-variance path and forecasts) relative\n\
         \x20 tolerances against arch, also an optimiser difference\n\
         \x20 (contract §10.17).\n\
         - **Integer-exact rows.** Counts, gaps, timestamps, bucket/grid\n\
         \x20 starts, rankings, and indices are compared exactly and record\n\
         \x20 no float comparisons; `max_abs_error = 0` there is by\n\
         \x20 construction (the golden test would have failed otherwise).\n\
         - **Forecast rows** pool the horizon forecasts and the\n\
         \x20 `mae`/`rmse`/`mape` training metrics of that model across its\n\
         \x20 golden cases (AirPassengers and CO2 strict train/test splits).\n\
         - **`crate_version`** has no golden case: it returns the exact\n\
         \x20 `CARGO_PKG_VERSION` string, asserted by a native unit test.\n\
         - **Error cases** are the `expect_error` golden cases: the Rust\n\
         \x20 call must fail with an error containing the recorded substring.\n\
         \x20 They carry no numeric error.\n\
         \n\
         Full precision values live in `docs/parity-report.json`; the\n\
         Markdown table below rounds to 7 significant figures. The\n\
         freshness test compares regenerated values against the committed\n\
         ones with a `1e-9` relative allowance, absorbing last-ulp\n\
         codegen/layout variation (observed on the FFT power) without\n\
         masking any material drift; case/comparison counts are exact.\n\
         \n\
         ## Max error per function\n\
         \n\
         | Golden operation | Exported function | Success cases | Error cases | Float comparisons | Max abs error | Max rel error |\n\
         | --- | --- | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for aggregate in aggregates {
        let max_rel = aggregate
            .max_rel_error
            .map_or_else(|| "n/a".to_owned(), format_error);
        // Writing to a String never fails; the result is ignored.
        let _ = writeln!(
            markdown,
            "| `{}` | `{}` | {} | {} | {} | {} | {} |",
            aggregate.operation,
            aggregate.export,
            aggregate.success_cases,
            aggregate.error_cases,
            aggregate.float_comparisons,
            format_error(aggregate.max_abs_error),
            max_rel,
        );
    }
    markdown.push_str(
        "\n\
         ## Regeneration\n\
         \n\
         ```sh\n\
         cargo test --locked generate_parity_report -- --ignored --nocapture\n\
         git diff docs/parity-report.json docs/parity-report.md   # review\n\
         ```\n\
         \n\
         Regeneration is deterministic for a given fixture set and\n\
         implementation (operations sorted by name, no timestamps). Commit\n\
         the regenerated pair together with any code/fixture change that\n\
         moves the numbers; `cargo test --locked` (the local pre-commit\n\
         `cargo-test` hook) fails while the committed report is stale.\n",
    );
    markdown
}

/// Generate `docs/parity-report.json` and `docs/parity-report.md`.
///
/// Ignored by default (it writes files); run explicitly:
///
/// `cargo test --locked generate_parity_report -- --ignored --nocapture`
#[test]
#[ignore = "writes docs/parity-report.json/.md; run with --ignored"]
fn generate_parity_report() {
    let aggregates = collect_parity_aggregates();
    let docs = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs");
    std::fs::write(
        docs.join("parity-report.json"),
        parity_report_json(&aggregates),
    )
    .expect("write docs/parity-report.json");
    std::fs::write(
        docs.join("parity-report.md"),
        parity_report_markdown(&aggregates),
    )
    .expect("write docs/parity-report.md");
}

/// The committed parity report must match a fresh aggregation over the
/// golden fixtures, so docs cannot silently drift from measured errors.
#[test]
fn parity_report_matches_golden_fixtures() {
    let aggregates = collect_parity_aggregates();
    let committed: Value =
        serde_json::from_str(PARITY_REPORT_JSON).expect("committed parity-report.json parses");
    assert_eq!(
        committed.get("schema_version").and_then(Value::as_i64),
        Some(1),
        "parity report schema_version"
    );
    let tolerances = committed
        .get("tolerances")
        .and_then(|value| value.get("native"))
        .expect("parity report native tolerances");
    for kind in ["absolute", "relative"] {
        let stated = tolerances
            .get(kind)
            .and_then(Value::as_f64)
            .unwrap_or_else(|| panic!("parity report missing native.{kind}"));
        assert_eq!(stated, NATIVE_TOLERANCE, "parity report native.{kind}");
    }
    let operations = committed
        .get("operations")
        .and_then(Value::as_array)
        .expect("parity report operations array");
    assert_eq!(
        operations.len(),
        aggregates.len(),
        "parity report operation count (regenerate: cargo test --locked \
         generate_parity_report -- --ignored --nocapture)"
    );
    for (row, aggregate) in operations.iter().zip(&aggregates) {
        let context = format!("parity report operation {}", aggregate.operation);
        assert_eq!(
            row.get("operation").and_then(Value::as_str),
            Some(aggregate.operation.as_str()),
            "{context}: operation"
        );
        assert_eq!(
            row.get("export").and_then(Value::as_str),
            Some(aggregate.export),
            "{context}: export"
        );
        for (key, actual) in [
            ("success_cases", aggregate.success_cases),
            ("error_cases", aggregate.error_cases),
            ("float_comparisons", aggregate.float_comparisons),
        ] {
            assert_eq!(
                row.get(key).and_then(Value::as_i64),
                Some(i64::try_from(actual).expect("count fits in i64")),
                "{context}: {key}"
            );
        }
        let committed_max_abs = row
            .get("max_abs_error")
            .and_then(Value::as_f64)
            .unwrap_or_else(|| panic!("{context}: missing max_abs_error"));
        // Exact equality would be brittle: a 1-ulp codegen/layout shift
        // (observed on the FFT power across recompiles) must not fail
        // the freshness check, while any material drift must. Counts
        // above stay exact; error magnitudes get a 1e-9 relative
        // allowance (see the report's "How to read" section).
        fn assert_parity_close(committed: f64, fresh: f64, context: &str, field: &str) {
            let allowed = 1e-9 * committed.abs().max(fresh.abs());
            assert!(
                (committed - fresh).abs() <= allowed,
                "{context}: {field} committed {committed} vs fresh {fresh} \
                 (regenerate the parity report)"
            );
        }
        assert_parity_close(
            committed_max_abs,
            aggregate.max_abs_error,
            &context,
            "max_abs_error",
        );
        match (row.get("max_rel_error"), aggregate.max_rel_error) {
            (Some(Value::Null), None) => {}
            (Some(value), Some(expected_rel)) => {
                let committed_rel = value
                    .as_f64()
                    .unwrap_or_else(|| panic!("{context}: max_rel_error not numeric"));
                assert_parity_close(committed_rel, expected_rel, &context, "max_rel_error");
            }
            (value, expected_rel) => {
                panic!("{context}: max_rel_error {value:?} does not match fresh {expected_rel:?}")
            }
        }
        assert!(
            PARITY_REPORT_MD.contains(&format!("| `{}` |", aggregate.operation)),
            "{context}: missing from parity-report.md"
        );
        assert!(
            PARITY_REPORT_MD.contains(&format!("`{}`", aggregate.export)),
            "{context}: export missing from parity-report.md"
        );
    }
}
