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
        "No frequency/cadence is inferred by the pre-existing epoch-ms",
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
        "fn compute_multi_feature_selection(",
        "fn compute_calendar_sine(",
        "fn parse_calendar_period(",
        "UnknownCalendarPeriod",
        "TooFewSeries",
        "InvalidTargetIndex",
        "fn compute_seasonal_naive_forecast(",
        "fn compute_simple_exponential_smoothing_forecast(",
        "fn compute_holt_forecast(",
        "fn compute_holt_winters_forecast(",
        "fn compute_ar_forecast(",
        "fn compute_seasonal_naive_forecast_options(",
        "fn compute_simple_exponential_smoothing_forecast_options(",
        "fn compute_holt_forecast_options(",
        "fn compute_holt_winters_forecast_options(",
        "fn compute_ar_forecast_options(",
        "fn compute_arima_forecast(",
        "fn compute_ar_exog_forecast(",
        "fn compute_ar_direct_forecast(",
        "fn compute_residual_diagnostics(",
        "fn gamma_q(",
        "MAX_ARIMA_FIT_VISITS",
        "fn compute_ets_forecast(",
        "fn compute_arch_lm(",
        "fn compute_garch_volatility(",
        "fn compute_egarch_volatility(",
        "MAX_GARCH_FIT_VISITS",
        "GarchNonConvergence",
        "NonPositiveVariance",
        "fn kalman_filter(",
        "fn optimise_bounded<F>(",
        "MAX_ETS_FIT_VISITS",
        "MAX_STATESPACE_VISITS",
        "STEADY_STATE_TOLERANCE",
        "InvalidSeasonalArimaPeriod",
        "InvalidDifferencingOrder",
        "InvalidModelDf",
        "InvalidFutureExogShape",
        "fn compute_infer_frequency(",
        "fn compute_has_regular_grid(",
        "fn compute_iso_timestamp_to_epoch_ms(",
        "fn compute_zoned_timestamp_to_epoch_ms(",
        "fn compute_epoch_ms_to_iso_timestamp(",
        "fn compute_business_day_grid(",
        "fn compute_resample_onto_inferred_grid(",
        "fn compute_sorted_series(",
        "fn compute_deduplicated_series(",
        "fn compute_concatenated_series(",
        "fn compute_merged_series(",
        "fn compute_aligned_series(",
        "fn compute_aligned_onto_inferred_grid(",
        "fn compute_inferred_grid_timestamps(",
        "fn parse_sort_direction(",
        "fn parse_dedupe_policy(",
        "fn parse_join_mode(",
        "fn parse_missing_policy(",
        "fn compute_impute_series(",
        "fn compute_interpolate_series(",
        "fn compute_upsample_series(",
        "fn compute_rolling_mean_window(",
        "fn compute_rolling_std_window(",
        "fn compute_rolling_features_window(",
        "fn compute_ewma(",
        "fn compute_ewma_std(",
        "fn parse_rolling_kind(",
        "fn parse_ewma_mode(",
        "fn ewma_alpha(",
        "UnknownRollingKind",
        "InvalidRollingCount",
        "UnknownEwmaMode",
        "InvalidEwmaParameter",
        "MAX_EWMA_STD_VISITS",
        "fn parse_impute_method(",
        "fn parse_interpolation_kind(",
        "fn validate_missing_series(",
        "struct CubicSpline",
        "AllMissing",
        "UnresolvedMissing",
        "UnknownImputeMethod",
        "UnknownInterpolationKind",
        "MAX_MULTISERIES_ENTRIES",
        "UnknownSortDirection",
        "UnknownDedupePolicy",
        "UnknownJoinMode",
        "UnknownMissingPolicy",
        "InvalidSeriesPartition",
        "MissingSample",
        "EmptyResult",
        "TooManyEntries",
        "IrregularFrequency",
        "UnknownTimeZone",
        "AmbiguousLocalTime",
        "NonexistentLocalTime",
        "UnknownResampleMode",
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
        "MAX_JOHANSEN_VISITS",
        "MAX_VECM_VISITS",
        "MAX_VARMAX_FIT_VISITS",
        "fn kalman_filter_multivariate(",
        "fn solve_discrete_lyapunov(",
        "struct VarmaxLayout",
        "NonStationarySystem",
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
        "multi_feature_selection_ranks_other_entries_against_the_chosen_one",
        "multi_feature_selection_with_calendar_sine_finds_date_relevance",
        "multi_feature_selection_rejects_bad_shape_target_method_and_constants",
        "calendar_sine_matches_sin_pi_over_day_week_month_and_year",
        "calendar_sine_uses_zone_local_periods_across_dst",
        "calendar_sine_rejects_bad_period_zone_and_axis",
        "calendar_sine_export_end_to_end_in_wasm",
        "multi_feature_selection_export_end_to_end_in_wasm",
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
        "civil_from_days_round_trips_known_dates",
        "iso_timestamp_parsing_offsets_fractions_and_rejections",
        "zoned_timestamp_dst_gap_overlap_and_offsets",
        "epoch_ms_formats_back_with_dst_offset",
        "infer_frequency_labels_calendar_and_fixed_patterns",
        "infer_frequency_rejects_irregular_short_and_unknown_zone",
        "has_regular_grid_gate_distinguishes_complete_from_gappy",
        "business_day_grid_skips_weekends_and_tracks_dst",
        "resample_onto_inferred_grid_aggregate_gap_rules",
        "resample_onto_inferred_grid_interpolate_gap_rules",
        "resample_onto_inferred_grid_fixed_and_dst_business_lattices",
        "resample_onto_inferred_grid_rejects_bad_parameters_and_axis",
        "multiseries_error_codes_and_messages_are_stable",
        "sort_series_is_stable_in_both_directions",
        "sort_series_rejects_invalid_inputs_and_direction",
        "deduplicate_series_policies_match_groupby_semantics",
        "deduplicate_series_error_policy_and_overflow",
        "concat_series_stacks_strict_slices_and_rejects_bad_partitions",
        "merge_series_inner_outer_left_with_missing_policies",
        "merge_series_rejects_invalid_inputs_and_empty_results",
        "align_series_exact_grid_and_imputation_composition",
        "align_series_onto_inferred_grid_uses_common_lattice",
        "multiseries_pipeline_recovers_series_from_overlapping_slices",
        "multiseries_wrappers_ok_paths_run_natively",
        "missing_wrappers_ok_paths_run_natively",
        "multiseries_exports_end_to_end_in_wasm",
        "multiseries_errors_carry_stable_codes_in_wasm",
        "impute_fills_interior_and_edge_runs_per_method",
        "impute_all_missing_and_single_observed_semantics",
        "missing_mode_rejects_inf_duplicates_and_unsorted",
        "interpolate_linear_is_time_weighted_and_gap_gated",
        "interpolate_kinds_nearest_previous_next_and_edges",
        "interpolate_cubic_spline_matches_scipy_not_a_knot",
        "upsample_kinds_on_grid_with_nan_rows_dropped",
        "upsample_series_gates_range_gap_and_single_point",
        "all_missing_precedence_is_scalar_then_kind_then_all_missing",
        "upsample_linear_finite_input_matches_compute_upsample_linear_exactly",
        "missing_error_codes_and_messages_are_stable",
        "cubic_spline_defensive_branches_and_extremes",
        "missing_data_exports_end_to_end_in_wasm",
        "missing_data_errors_carry_stable_codes_in_wasm",
        "calendar_exports_end_to_end_in_wasm",
        "calendar_errors_carry_stable_codes_in_wasm",
        "parse_rolling_kind_and_ewma_mode_are_explicit",
        "ewma_alpha_resolution_matches_pandas_conversions",
        "rolling_mean_window_count_kinds_match_pandas",
        "rolling_std_window_is_population_and_validates_counts",
        "rolling_features_window_rows_match_kinds_and_columns",
        "rolling_window_exports_reject_over_budget_work",
        "ewma_mean_matches_pandas_for_both_adjust_rules",
        "ewma_std_matches_pandas_bias_corrected_values",
        "rolling_window_and_ewma_exports_end_to_end_in_wasm",
        "rolling_window_and_ewma_errors_carry_stable_codes_in_wasm",
        "lag_lead_features_select_non_contiguous_offsets_in_caller_order",
        "lag_lead_features_reject_bad_selections",
        "calendar_features_derive_zone_local_fields_and_cyclic_encodings",
        "calendar_features_reject_bad_lists_and_zones_in_order",
        "scale_matrix_matches_sklearn_standard_and_minmax",
        "scale_matrix_and_one_hot_reject_bad_shapes_methods_and_categories",
        "rolling_features_selected_picks_subset_in_caller_order",
        "rolling_features_selected_rejects_bad_column_lists",
        "spectral_window_values_match_scipy_periodic_definitions",
        "welch_and_spectrogram_match_scipy_segment_values",
        "spectral_exports_reject_bad_fs_windows_scalings_and_segments",
        "dominant_windowed_fft_reports_phase_and_normalised_power",
        "lomb_scargle_matches_scipy_reference_values",
        "lomb_scargle_range_mode_matches_an_explicit_grid",
        "lomb_scargle_rejects_bad_series_and_frequency_grids",
        "lomb_scargle_work_budget_and_output_cap",
        "forecast_options_parsers_are_explicit",
        "boxcox_roundtrip_and_lambda_estimate_match_scipy_mle",
        "damped_recursions_match_streaming_objectives_and_damp_the_trend",
        "ar_options_selects_order_matching_autoreg_search",
        "ar_selection_is_invariant_to_internal_scaling",
        "period_options_select_the_true_period",
        "transform_and_preprocessing_options_roundtrip_to_raw_scale",
        "forecast_options_reject_invalid_option_combinations",
        "ar_options_explicit_boxcox_estimation_is_budgeted",
        "seasonal_naive_options_period_search_is_budgeted",
        "seasonal_naive_period_search_defers_horizon_forecasts_to_winner",
        "holt_winters_period_search_budget_charges_winner_horizon",
        "seasonal_naive_options_deseasonalise_domain_is_enforced",
        "period_search_with_scale_and_deseasonalise_scores_on_common_scale",
        "holt_winters_period_search_defers_horizon_forecasts_to_winner",
        "period_candidate_duplicate_check_is_linear_and_reports_first_repeat",
        "forecast_options_validation_order_hw_ar_precedence",
        "arima_css_forecast_matches_statsmodels_on_constructed_arma",
        "arima_seasonal_css_forecasts_are_finite_and_integrated",
        "ar_exog_forecast_matches_autoreg_ols",
        "ar_direct_forecast_matches_direct_ols_and_differs_from_recursive",
        "arima_prediction_intervals_are_ordered_and_widen",
        "arima_search_winner_equals_explicit_fit_at_selected_orders",
        "residual_diagnostics_matches_statsmodels_ljungbox",
        "gamma_q_matches_chi_square_survival_values",
        "arima_family_rejects_invalid_specs_exog_and_intervals",
        "arima_error_codes_and_messages_are_stable",
        "arima_family_error_and_interval_branches",
        "arima_family_wrappers_ok_paths_run_natively",
        "arima_family_exports_end_to_end_in_wasm",
        "arima_family_errors_carry_stable_codes_in_wasm",
        "expanded_features_exports_end_to_end_in_wasm",
        "spectral_expanded_exports_end_to_end_in_wasm",
        "arch_lm_matches_statsmodels_on_a_literal_series",
        "arch_lm_and_garch_wrappers_ok_paths_run_natively",
        "arch_lm_rejects_oversized_design",
        "backcast_rejects_overflowing_residual_squares",
        "objective_and_path_guards_are_finite_or_error",
        "garch_rejects_underflowed_variance_scale",
        "path_reports_non_positive_variance",
        "garch_matches_arch_on_a_short_series",
        "garch_error_codes_are_stable",
        "garch_fit_work_budget_rejects_a_long_series",
        "egarch_matches_arch_on_a_short_series",
        "egarch_decode_enforces_stationarity_and_finiteness",
        "egarch_normal_exp_factor_matches_the_moment_definition",
        "egarch_forecasts_are_exact_expectations",
        "egarch_negative_loglikelihood_rejects_invalid_states",
        "egarch_path_reports_non_positive_variance_and_overflow",
        "egarch_forecast_errors_are_typed",
        "egarch_rejects_unrepresentable_scale",
        "egarch_rejects_degenerate_inputs",
        "johansen_matches_statsmodels_reference_values",
        "johansen_k_ar_diff_zero_follows_the_pinned_statsmodels_alignment",
        "johansen_critical_values_follow_the_rank_and_det_order",
        "johansen_rejects_invalid_inputs_with_stable_codes",
        "johansen_work_is_budgeted_before_allocating",
        "johansen_error_messages_and_codes_are_stable",
        "vecm_fit_and_forecast_match_the_statsmodels_reference",
        "vecm_rank_zero_reduces_to_differenced_var_ols",
        "vecm_deterministic_menu_maps_to_statsmodels_spellings",
        "vecm_rejects_invalid_inputs_with_stable_codes",
        "vecm_work_is_budgeted_before_allocating",
        "vecm_error_messages_and_codes_are_stable",
        "varmax_fit_returns_the_documented_layout",
        "varmax_forecast_returns_the_documented_layout",
        "varmax_rejects_invalid_inputs_with_stable_codes",
        "varmax_rejects_a_singular_starting_covariance",
        "varmax_rejects_a_non_stationary_fit",
        "varmax_work_is_budgeted_before_the_fit",
        "varmax_error_messages_and_codes_are_stable",
        "varmax_exports_report_documented_layouts_and_errors",
        "arch_and_garch_reject_degenerate_inputs",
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
        "stl_decompose_series",
        "mstl_decompose_series",
        "lag_features_series",
        "differenced_series",
        "rolling_features_series",
        "dominant_fft_series",
        "feature_selection_series",
        "multi_series_feature_selection_series",
        "calendar_sine_series",
        "seasonal_naive_forecast_series",
        "simple_exponential_smoothing_forecast_series",
        "holt_forecast_series",
        "holt_winters_forecast_series",
        "ar_forecast_series",
        "theta_forecast_series",
        "forecast_backtest_series",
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
        "impute_series",
        "interpolate_series",
        "upsample_series",
        "rolling_mean_window_series",
        "rolling_std_window_series",
        "rolling_features_window_series",
        "ewma_series",
        "ewma_std_series",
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
        "vecm_fit_series",
        "vecm_forecast_series",
        "arch_lm_test_series",
        "garch_volatility_series",
        "gjr_garch_volatility_series",
        "egarch_volatility_series",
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


def test_contract_defines_expanded_feature_rules():
    text = contract()
    for phrase in [
        "Expanded features: lag/lead, calendar features, scaling/encoding, selected rolling columns, spectral methods",
        "lag_lead_features_series",
        "leakage-prone by construction",
        "never contains a lead",
        "calendar_features_series",
        "dayofweek",
        "scale_matrix_series",
        "Fit-on-train leakage rule",
        "one_hot_encode_series",
        "UNKNOWN_CATEGORY",
        "rolling_features_selected_series",
        "rolling_features_window_selected_series",
        "Pinned PSD convention",
        "welch_psd_series",
        "spectrogram_series",
        "dominant_windowed_fft_series",
        "lomb_scargle_series",
        "MAX_SPECTRAL_VISITS",
        "MAX_LOMB_SCARGLE_VISITS",
    ]:
        assert phrase in text, f"contract missing expanded-feature phrase: {phrase!r}"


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
        "MAX_STL_VISITS",
        "MAX_QR_WORK",
        "MAX_JOHANSEN_VISITS",
        "MAX_VECM_VISITS",
        "MAX_VARMAX_FIT_VISITS",
        "MAX_MUTUAL_INFO_PAIR_VISITS",
        "MAX_FORECAST_FIT_SAMPLE_VISITS",
        "MAX_ETS_FIT_VISITS",
        "MAX_STATESPACE_VISITS",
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
            "MAX_STL_VISITS",
            "MAX_QR_WORK",
            "MAX_MUTUAL_INFO_PAIR_VISITS",
            "MAX_FORECAST_FIT_SAMPLE_VISITS",
            "MAX_ETS_FIT_VISITS",
            "MAX_VARMAX_FIT_VISITS",
            "MAX_STATESPACE_VISITS",
            "16,000,000",
            "40,000,000",
            "scale_timing_report",
        ]:
            assert phrase in doc, f"{name} missing work-budget phrase: {phrase!r}"


def test_contract_defines_count_and_ewma_rolling_rules():
    text = contract()
    for phrase in [
        "Count-based and exponentially-weighted rolling windows",
        "trailing_count",
        "centred",
        "forward",
        "min_periods",
        "UNKNOWN_ROLLING_KIND",
        "INVALID_ROLLING_COUNT",
        "UNKNOWN_EWMA_MODE",
        "INVALID_EWMA_PARAMETER",
        "halflife",
        "adjust = false",
        "adjust = true",
        "MAX_EWMA_STD_VISITS",
        "omitted",
        "centered",
    ]:
        assert phrase in text, f"contract missing §10.7 phrase: {phrase!r}"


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


def test_contract_defines_calendar_frequency_and_zone_rules():
    text = contract()
    for phrase in [
        "Calendar/frequency exports: inference, regular grids, zones",
        "Where the logic lives (decision)",
        "no new dependency",
        "America/New_York",
        "Europe/London",
        "UNKNOWN_TIME_ZONE",
        "IRREGULAR_FREQUENCY",
        "InsufficientSamples",
        "leap second",
        "Leap-second policy",
        "NONEXISTENT_LOCAL_TIME",
        "AMBIGUOUS_LOCAL_TIME",
        "has_regular_grid_series",
        "Regular-grid assumption",
        "Business-day grids",
        "CustomBusinessDay",
        "inferred_freq",
        "YS-JAN",
        "calendar_dst_business_day",
    ]:
        assert phrase in text, f"contract missing calendar phrase: {phrase!r}"


def test_contract_defines_multiseries_sort_dedupe_merge_align_rules():
    text = contract()
    for phrase in [
        "Sorting, deduplication, and multi-series merge/concat/alignment",
        "stable in both directions",
        'pandas `sort_index(kind="stable")`',
        "groupby(level=0)",
        "drop_duplicates",
        "series_lengths",
        "Flat partition encoding",
        '"inner"',
        '"outer"',
        '"left"',
        '"drop_row"',
        "MISSING_SAMPLE",
        "EMPTY_RESULT",
        "MAX_MULTISERIES_ENTRIES",
        "No operation here fills a gap",
        "reindex(grid)",
        "pooled",
    ]:
        assert phrase in text, f"contract missing multi-series phrase: {phrase!r}"


def test_contract_defines_missing_data_imputation_interpolation_rules():
    text = contract()
    for phrase in [
        "Missing data: NaN-as-missing, imputation, interpolation kinds",
        "forward_fill",
        "back_fill",
        "zero_fill",
        "ALL_MISSING",
        "UNRESOLVED_MISSING",
        "leading or trailing",
        "single observed",
        "not-a-knot",
        "CubicSpline",
        "interp1d",
        "missing_seed",
        "exact distance tie takes the **earlier** sample",
        "time-weighted",
        "positional",
        "No polynomial kind is offered",
        "UNKNOWN_INTERPOLATION_KIND",
        "only* ones treating NaN as a missing",
        # Validation precedence (review fix): `ALL_MISSING` is a
        # stage-2 domain check after scalar/method/kind parsing
        # and before the `TOO_MANY_POINTS` budget (§3 and §10.6
        # must both state it, identically).
        "`ALL_MISSING` sits after",
        "scalar/method/kind validation",
        "before `TOO_MANY_POINTS`",
        "stage-2 domain check",
    ]:
        assert phrase in text, f"contract missing missing-data phrase: {phrase!r}"


def test_contract_defines_arima_family_rules():
    text = contract()
    for phrase in [
        "ARIMA-family exports: ARIMA/SARIMA, exog regressors, prediction intervals, direct multi-step AR, residual diagnostics",
        "arima_forecast_series",
        "ar_exog_forecast_series",
        "ar_direct_forecast_series",
        "residual_diagnostics_series",
        "conditional sum of squares",
        "partial-autocorrelation",
        "MAX_ARIMA_FIT_VISITS",
        "InvalidSeasonalArimaPeriod",
        "InvalidDifferencingOrder",
        "InvalidModelDf",
        "InvalidFutureExogShape",
        "future_exog",
        "psi weights",
        "Ljung-Box",
        "acorr_ljungbox",
        "ETSModel",
        "ets_forecast_series",
        "state-space MLE core",
        "diffuse initialisation",
        "steady-state",
        "MAX_ETS_FIT_VISITS",
        "MAX_STATESPACE_VISITS",
        "selected_code",
        "researched follow-on",
        "direct multi-step",
    ]:
        assert phrase in text, f"contract missing §10.13 phrase: {phrase!r}"


def test_contract_defines_varmax_rules():
    text = contract()
    for phrase in [
        "VARMAX: vector ARMA fitting and forecasting by Kalman-filter MLE",
        "varmax_fit_series",
        "varmax_forecast_series",
        "VARMAX",
        "ar_order",
        "ma_order",
        "A(t)",
        "Sigma = L L'",
        "spectral-radius retraction",
        "bse",
        "log_likelihood, aic, bic, hqic",
        "UNKNOWN_TREND",
        "INVALID_VARMAX_ORDER",
        "NON_STATIONARY_SYSTEM",
        "MAX_VARMAX_FIT_VISITS",
        "INVALID_FUTURE_EXOG_SHAPE",
        "INVALID_CONFINT_ALPHA",
    ]:
        assert phrase in text, f"contract missing §10.20 phrase: {phrase!r}"


def test_contract_defines_volatility_rules():
    text = contract()
    for phrase in [
        "Conditional heteroskedasticity: ARCH-LM, GARCH(1,1), GJR-GARCH(1,1) and EGARCH(1,1)",
        "arch_lm_test_series",
        "garch_volatility_series",
        "gjr_garch_volatility_series",
        "egarch_volatility_series",
        "het_arch",
        "arch_model",
        "alpha + beta < 1",
        "alpha + beta + gamma/2 < 1",
        "0 <= beta < 1",
        "MAX_GARCH_FIT_VISITS",
        "NonPositiveVariance",
        "GarchNonConvergence",
        "2% for",
        "5% for",
        "rescale=False",
    ]:
        assert phrase in text, f"contract missing §10.17 phrase: {phrase!r}"


def test_contract_defines_vecm_rules():
    text = contract()
    for phrase in [
        "Vector error correction: VECM fitting and forecasting",
        "vecm_fit_series",
        "vecm_forecast_series",
        "VECM",
        "coint_rank",
        "det_coef_coint",
        "exog_coefs",
        "sigma_u",
        "aic, bic, hqic",
        "UNKNOWN_DETERMINISTIC",
        "INVALID_COINT_RANK",
        "MAX_VECM_VISITS",
        '`"co"`',
        '`"ci"`',
        "INVALID_FUTURE_EXOG_SHAPE",
    ]:
        assert phrase in text, f"contract missing §10.19 phrase: {phrase!r}"
