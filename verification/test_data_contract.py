"""Static checks for the core time-series data contract.

These tests need no Rust/WASM toolchain: they assert that
``docs/data-contract.md`` explicitly defines the UTC epoch-ms axis,
half-open windows, and the deterministic policies for missing samples,
duplicate/unsorted/all-equal timestamps, large gaps, single-point and
empty series; that it states the rolling/resampling rules (downsample
= aggregate, upsample = interpolate only when explicitly requested,
never silently invent data, no extrapolation); that it guarantees
finite outputs with division-by-zero guards; and that it documents
deviations from pandas/statsmodels conventions. They also assert the
contract is wired to the ``src/*.rs`` modules (canonical validation + primitives),
the README, and the Node example, and that the Rust test suite names
the edge cases.
Run with:  python3 -m pytest verification/test_data_contract.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = ROOT / "docs" / "data-contract.md"
API_REFERENCE = ROOT / "docs" / "api-reference.md"
# All Rust sources (production modules + test modules): implementation
# markers live in the production modules, edge-case test names in
# src/tests.rs / src/wasm_tests.rs.
LIB_RS = "\n".join(path.read_text() for path in sorted((ROOT / "src").glob("*.rs")))
README = (ROOT / "README.md").read_text()
NODE_EXAMPLE = (ROOT / "examples" / "node_placeholder.cjs").read_text()


def contract() -> str:
    assert CONTRACT.is_file(), "docs/data-contract.md is missing"
    # Collapse line wraps so phrase checks do not depend on wrapping.
    return " ".join(CONTRACT.read_text().split())


def test_contract_defines_time_axis_and_half_open_windows():
    text = contract()
    for phrase in [
        "UTC epoch milliseconds",
        "inclusive start, exclusive end",
        "[start_ms, end_ms)",
        "half-open",
        "No frequency/cadence is inferred",
    ]:
        assert phrase in text, f"contract missing: {phrase!r}"


def test_contract_defines_edge_case_policies():
    text = contract()
    for phrase in [
        "Empty series",
        "Single point",
        "Duplicate timestamps",
        "All-equal timestamps",
        "Unsorted input",
        "Missing samples",
        "Large gaps",
        "Length mismatch",
        "NaN",
        "Empty or reversed window",
        "`gap > threshold`",
    ]:
        assert phrase in text, f"edge-case policy missing: {phrase!r}"


def test_contract_defines_rolling_and_resampling_rules():
    text = contract()
    for phrase in [
        "Rolling rules",
        "(t_i - window_ms, t_i]",
        "never count-based",
        "Downsample = aggregate",
        "Upsample = interpolate only when explicitly requested",
        "No extrapolation",
        "max_gap_ms",
        "Never silently invent data",
        "labelled by its start",
    ]:
        assert phrase in text, f"rolling/resampling rule missing: {phrase!r}"


def test_contract_guarantees_finite_outputs_and_guards_division():
    text = contract()
    for phrase in [
        "Finite outputs, division by zero, overflow",
        "ZeroDivisor",
        "ZeroDuration",
        "before* any division happens",
        "non-finite result",
        "ArithmeticOverflow",
    ]:
        assert phrase in text, f"finite/division guarantee missing: {phrase!r}"


def test_contract_documents_pandas_statsmodels_deviations():
    text = contract()
    assert "deviations from pandas / statsmodels" in text.lower()
    for phrase in [
        "Duplicate timestamps",
        "Unsorted input",
        "Missing values",
        "Empty buckets/windows",
        "Empty series",
        "Rolling windows",
        "Upsampling/interpolation",
        "Frequency inference",
    ]:
        assert phrase in text, f"deviation row missing: {phrase!r}"


def test_implementation_enforces_the_contract():
    for name in [
        "fn validate_series(",
        "fn validate_timestamps(",
        "fn validate_window(",
        "DuplicateTimestamp",
        "UnsortedTimestamp",
        "fn compute_largest_gap_ms(",
        "fn compute_gap_count_over(",
        "fn compute_rolling_mean(",
        "fn compute_downsample(",
        "fn compute_upsample_linear(",
        "fn compute_descriptive_stats(",
        "fn compute_population_moments(",
        "fn compute_rolling_std(",
        "fn compute_autocorrelation(",
        "fn compute_partial_autocorrelation(",
        "fn compute_augmented_dickey_fuller(",
        "fn compute_seasonal_decomposition(",
        "fn compute_lag_features(",
        "fn compute_differenced(",
        "fn compute_rolling_features(",
        "fn compute_dominant_fft(",
        "fn compute_feature_selection(",
        "fn compute_seasonal_naive_forecast(",
        "fn compute_simple_exponential_smoothing_forecast(",
        "fn compute_holt_forecast(",
        "fn compute_holt_winters_forecast(",
        "fn compute_ar_forecast(",
        "fn compute_training_metrics(",
        "fn validate_forecast_horizon(",
        "fn nelder_mead<F>(",
        "fn parse_selection_method(",
        "struct Mt19937",
        "MAX_FEATURE_ENTRIES",
        "InvalidLag",
        "UnknownSelectionMethod",
        "ZeroVariance",
        "LagTooLarge",
        "InvalidPeriod",
        "EmptyBucket",
        "GridPointOutOfRange",
        "GapTooLarge",
        "ZeroDivisor",
        "ZeroDuration",
        "MAX_RESAMPLED_POINTS",
        "MAX_FORECAST_POINTS",
        "InvalidHorizon",
        "TooManyForecasts",
        "InvalidOrder",
        "InvalidForecastPeriod",
        "ZeroActualValue",
        "ForecastResult",
        "TooMuchWork",
        "MAX_FFT_POINTS",
        "MAX_ROLLING_WINDOW_SAMPLES",
        "MAX_AUTOCORRELATION_PAIR_VISITS",
        "MAX_PACF_LEVINSON_VISITS",
        "MAX_SEASONAL_FILTER_VISITS",
        "MAX_QR_WORK",
        "MAX_MUTUAL_INFO_PAIR_VISITS",
        "MAX_FORECAST_FIT_SAMPLE_VISITS",
        "fn checked_work(",
        "fn autocovariance_sums_fft(",
        "fn checked_forecast_fit_work(",
        "fn fft_power_spectrum(",
        "fn ses_sse(",
        "fn holt_sse(",
        "fn holt_winters_sse(",
    ]:
        assert name in LIB_RS, f"implementation missing: {name}"


def test_rust_tests_cover_the_named_edge_cases():
    for test_name in [
        "duplicate_and_unsorted_timestamps_are_distinct_errors",
        "count_in_window_is_half_open",
        "largest_gap_reports_intervals_and_single_point_zero",
        "gap_count_over_threshold_is_strict",
        "rolling_mean_trailing_window_excludes_exact_lower_bound",
        "downsample_aggregates_per_half_open_bucket",
        "downsample_empty_bucket_is_atomic_error_not_nan",
        "upsample_interpolates_only_between_samples",
        "upsample_never_extrapolates_and_never_bridges_large_gaps",
        "upsample_opposite_extremes_stay_finite",
        "mean_from_sum_guards_division_by_zero",
        "compute_summary_single_point",
        "descriptive_stats_match_scipy_population_moments",
        "descriptive_stats_reject_constant_single_and_invalid",
        "rolling_std_is_population_std_over_trailing_window",
        "autocorrelation_matches_statsmodels_adjusted_false",
        "autocorrelation_edge_cases_and_lag_domain",
        "pacf_matches_statsmodels_ywadjusted_default",
        "pacf_edge_cases_and_lag_domain",
        "adf_matches_statsmodels_for_each_regression",
        "adf_rejects_constant_singular_perfect_and_invalid",
        "seasonal_decomposition_additive_matches_statsmodels",
        "seasonal_decomposition_multiplicative_matches_statsmodels",
        "seasonal_decomposition_rejects_invalid_period_model_and_values",
        "normal_cdf_matches_known_values",
        "lag_features_are_strictly_past_only",
        "lag_features_reject_invalid_lag_and_series",
        "differenced_series_matches_definition_and_rejects_overflow",
        "rolling_features_match_definition_over_trailing_window",
        "rolling_features_fallbacks_and_invalid_inputs",
        "dominant_fft_matches_rfft_reference_cases",
        "dominant_fft_rejects_constant_single_and_invalid",
        "mt19937_matches_numpy_random_state42_gauss",
        "feature_selection_matches_scipy_and_sklearn_scores",
        "feature_selection_ranking_tie_breaks_by_lower_index",
        "feature_selection_rejects_shape_method_and_constant_inputs",
        "seasonal_naive_forecast_repeats_last_cycle_and_scores_window",
        "seasonal_naive_forecast_rejects_invalid_period_and_horizon",
        "forecast_training_metrics_match_definitions_and_reject_zero_actual",
        "nelder_mead_minimises_quadratic_and_sigmoid_logit_roundtrip",
        "simple_exponential_smoothing_forecasts_constant_and_linear_series",
        "holt_forecast_matches_perfect_linear_series",
        "holt_winters_additive_forecasts_exact_seasonal_pattern",
        "holt_winters_multiplicative_forecasts_exact_seasonal_pattern_and_rejects_nonpositive",
        "ar_forecast_recovers_perfect_ar2_recurrence",
        "ar_forecast_matches_ols_on_literal_series",
        "forecast_exports_reject_invalid_horizon_order_and_series",
        "fft_spectrum_matches_direct_dft_for_arbitrary_lengths",
        "dominant_fft_large_inputs_use_fft_path_with_known_bins",
        "dominant_fft_large_tie_breaks_to_smallest_bin",
        "dominant_fft_rejects_inputs_over_point_cap",
        "median_value_matches_sorted_definition",
        "rolling_features_reject_window_samples_over_budget",
        "rolling_mean_and_std_reject_window_samples_over_budget",
        "autocovariance_fft_matches_direct_sums",
        "autocorrelation_fft_path_matches_direct_spot_lags",
        "autocorrelation_rejects_direct_work_over_budget_for_long_series",
        "pacf_rejects_levinson_visits_over_budget",
        "partial_autocorrelation_fft_path_matches_direct_spot_lags",
        "seasonal_rejects_filter_visits_over_budget",
        "adf_rejects_qr_work_over_entry_capacity",
        "ar_rejects_qr_and_horizon_prediction_work",
        "mutual_info_rejects_pair_visits_over_budget",
        "optimised_smoothers_reject_fit_work_over_budget",
        "streaming_sse_matches_collecting_runners",
        "scale_timing_report",
    ]:
        assert test_name in LIB_RS, f"edge-case test missing: {test_name}"


def test_readme_and_node_example_are_wired_to_the_contract():
    assert "docs/data-contract.md" in README
    for name in [
        "largest_gap_ms",
        "count_gaps_over_ms",
        "rolling_mean_series",
        "downsample_series",
        "upsample_series_linear",
        "descriptive_stats_series",
        "rolling_std_series",
        "autocorrelation_series",
        "partial_autocorrelation_series",
        "augmented_dickey_fuller_series",
        "seasonal_decompose_series",
        "lag_features_series",
        "differenced_series",
        "rolling_features_series",
        "dominant_fft_series",
        "feature_selection_series",
        "seasonal_naive_forecast_series",
        "simple_exponential_smoothing_forecast_series",
        "holt_forecast_series",
        "holt_winters_forecast_series",
        "ar_forecast_series",
        "duplicate timestamp",
        "empty bucket",
        "max_gap_ms",
        "zero variance",
    ]:
        assert name in NODE_EXAMPLE, f"node example missing: {name}"


def test_contract_defines_analytics_observation_order_rules():
    text = contract()
    for phrase in [
        "Analytics exports: observation-order semantics",
        "count observations, not milliseconds",
        "population",
        "bias=True",
        "ZeroVariance",
        "adjusted=False",
        "ywadjusted",
        "Levinson-Durbin",
        "MacKinnon",
        "autolag",
        "at least two",
        "complete cycles",
        "edge indices",
        "filter_len / 2",
    ]:
        assert phrase in text, f"contract missing analytics phrase: {phrase!r}"


def test_contract_defines_feature_extraction_and_selection_rules():
    text = contract()
    for phrase in [
        "Feature extraction and selection semantics",
        "strictly past-only",
        "Leakage warning",
        "autocorr_lag1",
        "median",
        "dominant_fft_series",
        "periodogram",
        "pearsonr",
        "spearmanr",
        "f_regression",
        "mutual_info_regression",
        "Kraskov",
        "random_state=42",
        "MT19937",
        "tie-breaking",
        "SelectKBest",
        "MAX_FEATURE_ENTRIES",
        "InvalidFeatureShape",
    ]:
        assert phrase in text, f"contract missing feature phrase: {phrase!r}"


def test_contract_defines_work_budgets_and_complexity_limits():
    text = contract()
    for phrase in [
        "Work budgets for super-linear exports",
        "TooMuchWork",
        "MAX_FFT_POINTS",
        "MAX_ROLLING_WINDOW_SAMPLES",
        "MAX_AUTOCORRELATION_PAIR_VISITS",
        "MAX_PACF_LEVINSON_VISITS",
        "MAX_SEASONAL_FILTER_VISITS",
        "MAX_QR_WORK",
        "MAX_MUTUAL_INFO_PAIR_VISITS",
        "MAX_FORECAST_FIT_SAMPLE_VISITS",
        "16,000,000",
        "40,000,000",
        "Bluestein",
        "scale_timing_report",
    ]:
        assert phrase in text, f"contract missing work-budget phrase: {phrase!r}"
    # The same limits are stated in the README and the API reference
    # so the three documents cannot drift apart on the numbers.
    for name, doc in [
        ("README.md", " ".join(README.split())),
        ("api-reference.md", " ".join(API_REFERENCE.read_text().split())),
    ]:
        for phrase in [
            "TooMuchWork",
            "MAX_FFT_POINTS",
            "MAX_ROLLING_WINDOW_SAMPLES",
            "MAX_AUTOCORRELATION_PAIR_VISITS",
            "MAX_PACF_LEVINSON_VISITS",
            "MAX_SEASONAL_FILTER_VISITS",
            "MAX_QR_WORK",
            "MAX_MUTUAL_INFO_PAIR_VISITS",
            "MAX_FORECAST_FIT_SAMPLE_VISITS",
            "16,000,000",
            "40,000,000",
            "scale_timing_report",
        ]:
            assert phrase in doc, f"{name} missing work-budget phrase: {phrase!r}"


def test_contract_defines_prediction_rules():
    text = contract()
    for phrase in [
        "Prediction exports: fitted-window and leakage semantics",
        "seasonal-naive",
        "simple exponential smoothing",
        "Holt-Winters",
        "conditional OLS",
        "Nelder-Mead",
        "L-BFGS-B",
        "training slice only",
        "never shuffled",
        "MAPE",
        "ZeroActualValue",
        "InvalidHorizon",
        "MAX_FORECAST_POINTS",
        "AutoReg",
        "ARIMA(p, 0, 0)",
        "ExponentialSmoothing",
    ]:
        assert phrase in text, f"contract missing prediction phrase: {phrase!r}"
