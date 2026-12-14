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

use serde_json::Value;
use wasm_bindgen_test::wasm_bindgen_test;

use super::*;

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

fn assert_close(actual: f64, expected: f64, tolerance: f64, context: &str) {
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
        Some("acf") => {
            compute_autocorrelation(timestamps, values, required_u32(case, "nlags", context))
                .unwrap_err()
                .to_string()
        }
        Some("seasonal_decompose") => compute_seasonal_decomposition(
            timestamps,
            values,
            required_u32(case, "period", context),
            case.get("model")
                .and_then(Value::as_str)
                .unwrap_or_else(|| panic!("{context}: missing model")),
        )
        .unwrap_err()
        .to_string(),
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
        other => panic!("{context}: error case for unsupported operation {other:?}"),
    };
    assert!(
        message.contains(expected_error),
        "{context}: error {message:?} does not contain {expected_error:?}"
    );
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
}

fn run_case(fixture: &Fixture, case: &Value, tolerance: f64) {
    let case_id = case
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("<missing id>");
    let context = format!("{} case {case_id}", fixture.id);
    if case.get("expect_error").is_some() {
        run_error_case(fixture, case, &context);
        return;
    }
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
            let actual = compute_descriptive_stats(timestamps, values)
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
            let actual =
                compute_autocorrelation(timestamps, values, required_u32(case, "nlags", &context))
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
            let actual = compute_augmented_dickey_fuller(
                timestamps,
                values,
                required_u32(case, "maxlag", &context),
                case.get("regression")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing regression")),
            )
            .unwrap_or_else(|error| panic!("{context}: ADF failed: {error}"));
            assert_eq!(
                actual.observations as i64,
                required_i64(expected, "n_observations", &context),
                "{context}: ADF n_observations"
            );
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
            let actual = compute_seasonal_decomposition(
                timestamps,
                values,
                required_u32(case, "period", &context),
                case.get("model")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| panic!("{context}: missing model")),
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
