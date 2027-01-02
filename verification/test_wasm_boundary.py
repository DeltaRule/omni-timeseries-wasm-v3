"""Static checks for the typed, non-panicking WASM boundary.

These tests need no Rust/WASM toolchain: they assert that ``Cargo.toml``
declares the ``cdylib``+``rlib`` crate with only the pinned
``wasm-bindgen`` dependency, that ``src/lib.rs`` exports the small typed
placeholder + data-contract surface over flat inputs with private internal types and
``Result`` at the boundary (and no ``unwrap``/panic outside tests), that
a runnable JS example exercises the exports end-to-end, and that the
README documents the native + ``--node`` pipelines and the recorded
release artefact size.
Run with:  python3 -m pytest verification/test_wasm_boundary.py
"""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = (ROOT / "Cargo.toml").read_text()
LIB_RS = (ROOT / "src" / "lib.rs").read_text()
README = (ROOT / "README.md").read_text()
JS_EXAMPLE = ROOT / "examples" / "node_placeholder.cjs"
SWEEP_RS = ROOT / "src" / "boundary_sweep_tests.rs"
TEST_ONLY_SOURCE_NAMES = {
    "boundary_sweep_tests.rs",
    "golden_tests.rs",
    "tests.rs",
    "wasm_tests.rs",
}


def load_release_checker():
    """`verification/check_release_artefact.py` as a module."""
    path = ROOT / "verification" / "check_release_artefact.py"
    spec = importlib.util.spec_from_file_location("check_release_artefact", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def production_code() -> str:
    """All production `src/*.rs` files with test modules stripped off.

    The crate root (`src/lib.rs`) re-exports the `#[wasm_bindgen]`
    wrappers from `src/ffi.rs`; internal types live in their owning
    modules (`src/error.rs` and so on). Test-only source files are
    excluded, and each remaining file is cut at its first
    `#[cfg(test)]` module declaration (only `src/lib.rs` has any).
    """
    parts = []
    for path in sorted((ROOT / "src").glob("*.rs")):
        if path.name in TEST_ONLY_SOURCE_NAMES:
            continue
        parts.append(path.read_text().split("\n#[cfg(test)]", 1)[0])
    return "\n".join(parts)


PRODUCTION_RS = production_code()


def test_crate_types_and_single_pinned_dependency():
    assert 'crate-type = ["cdylib", "rlib"]' in CARGO_TOML
    deps = re.search(
        r"(?m)^\[dependencies\]\n(?P<body>.*?)(?=^\[|\Z)", CARGO_TOML, re.S
    )
    assert deps, "[dependencies] section not found"
    pinned = re.findall(r"(?m)^([A-Za-z0-9_-]+)\s*=", deps.group("body"))
    # No heavy dependencies: the scaffold ships wasm-bindgen alone.
    assert pinned == ["wasm-bindgen"], pinned
    assert re.search(
        r'(?m)^wasm-bindgen = \{ version = "=0\.2\.130", optional = true \}$',
        CARGO_TOML,
    )


def test_exports_are_the_small_typed_flat_surface():
    for signature in [
        "pub fn crate_version() -> String",
        "pub fn placeholder_summary(",
        "timestamps_ms: &[i64]",
        "values: &[f64]",
        "options: &str",
        "pub fn placeholder_mean(values: Vec<f64>) -> Result<f64, JsValue>",
        "pub fn placeholder_count_in_window(",
        "start_ms: i64",
        "end_ms: i64",
        "pub fn largest_gap_ms(timestamps_ms: &[i64]) -> Result<i64, JsValue>",
        "pub fn count_gaps_over_ms(",
        "threshold_ms: i64",
        "pub fn rolling_mean_series(",
        "window_ms: i64",
        "pub fn downsample_series(",
        "pub fn upsample_series_linear(",
        "aggregation: &str",
        "max_gap_ms: i64",
        "pub fn descriptive_stats_series(",
        "pub fn rolling_std_series(",
        "pub fn autocorrelation_series(",
        "pub fn partial_autocorrelation_series(",
        "pub fn augmented_dickey_fuller_series(",
        "pub fn seasonal_decompose_series(",
        "pub fn stl_decompose_series(",
        "pub fn mstl_decompose_series(",
        "periods: &[u32]",
        "pub fn lag_features_series(",
        "pub fn differenced_series(",
        "pub fn rolling_features_series(",
        "pub fn dominant_fft_series(",
        "pub fn feature_selection_series(",
        "pub fn seasonal_naive_forecast_series(",
        "pub fn simple_exponential_smoothing_forecast_series(",
        "pub fn holt_forecast_series(",
        "pub fn holt_winters_forecast_series(",
        "pub fn ar_forecast_series(",
        "pub fn forecast_backtest_series(",
        "initial_train: u32",
        "step: u32",
        "pub fn ets_forecast_series(",
        "pub fn arima_forecast_series(",
        "pub fn ar_exog_forecast_series(",
        "pub fn ar_direct_forecast_series(",
        "pub fn residual_diagnostics_series(",
        "pub fn infer_frequency_series(",
        "pub fn has_regular_grid_series(",
        "pub fn iso_timestamp_to_epoch_ms(",
        "pub fn zoned_timestamp_to_epoch_ms(",
        "pub fn epoch_ms_to_iso_timestamp(",
        "pub fn business_day_grid_series(",
        "pub fn resample_onto_inferred_grid_series(",
        "pub fn sort_series(",
        "pub fn deduplicate_series(",
        "pub fn concat_series(",
        "pub fn merge_series(",
        "pub fn align_series(",
        "pub fn align_series_onto_inferred_grid(",
        "pub fn impute_series(",
        "pub fn interpolate_series(",
        "pub fn upsample_series(",
        "pub fn rolling_mean_window_series(",
        "pub fn rolling_std_window_series(",
        "pub fn rolling_features_window_series(",
        "pub fn ewma_series(",
        "pub fn ewma_std_series(",
        "pub fn calendar_sine_series(",
        "pub fn multi_series_feature_selection_series(",
        "pub fn lag_lead_features_series(",
        "lags: &[u32]",
        "leads: &[u32]",
        "pub fn calendar_features_series(",
        "features: &str",
        "pub fn scale_matrix_series(",
        "fit_features: &[f64]",
        "pub fn one_hot_encode_series(",
        "fit_values: &[f64]",
        "pub fn rolling_features_selected_series(",
        "columns: &str",
        "pub fn rolling_features_window_selected_series(",
        "pub fn welch_psd_series(",
        "fs: f64",
        "nperseg: u32",
        "noverlap: u32",
        "scaling: &str",
        "normalised: bool",
        "pub fn spectrogram_series(",
        "pub fn dominant_windowed_fft_series(",
        "pub fn lomb_scargle_series(",
        "pub fn johansen_cointegration_series(",
        "pub fn vecm_fit_series(",
        "pub fn vecm_forecast_series(",
        "pub fn varmax_fit_series(",
        "pub fn varmax_forecast_series(",
        "coint_rank: u32",
        "deterministic: &str",
        "trend: &str",
        "pub fn arch_lm_test_series(",
        "pub fn garch_volatility_series(",
        "pub fn gjr_garch_volatility_series(",
        "pub fn egarch_volatility_series(",
        "target_index: u32",
        "series_lengths: &[u32]",
        "direction: &str",
        "policy: &str",
        "join_mode: &str",
        "missing_policy: &str",
        "grid_timestamps_ms: &[i64]",
        "zone: &str",
        "mode: &str",
        "features: &[f64]",
        "target: &[f64]",
        "max_lag: u32",
        "det_order: i32",
        "period: u32",
        "lag: u32",
        "n_features: u32",
        "horizon: u32",
        "order: u32",
        "regression: &str",
        "model: &str",
        "method: &str",
    ]:
        assert signature in PRODUCTION_RS, f"exported signature missing: {signature}"
    # Every fallible export returns Result at the boundary.
    fallible = [
        "placeholder_summary",
        "placeholder_mean",
        "placeholder_count_in_window",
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
        "granger_causality_series",
        "seasonal_decompose_series",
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
        "ets_forecast_series",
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
        "varmax_fit_series",
        "varmax_forecast_series",
        "arch_lm_test_series",
        "garch_volatility_series",
        "gjr_garch_volatility_series",
        "egarch_volatility_series",
        "mstl_decompose_series",
        "unobserved_components_forecast_series",
        "zivot_andrews_test_series",
        "rfe_series",
    ]
    for name in fallible:
        assert re.search(rf"pub fn {name}\b[^;]*?-> Result<", PRODUCTION_RS, re.S), name
    # Anchored attribute lines only (the crate doc mentions the attribute).
    assert len(re.findall(r"(?m)^#\[wasm_bindgen\]$", production_code())) == 91


def test_internal_types_stay_private_and_boundary_never_panics():
    code = production_code()
    # No internal type is part of the public (native or JS) surface.
    assert "pub struct" not in code
    assert "pub enum" not in code
    assert "pub trait" not in code
    for internal in [
        "SeriesError",
        "SeriesSummary",
        "SummaryMode",
        "Aggregation",
        "ResampledSeries",
        "DescriptiveStats",
        "PopulationMoments",
        "AdfRegression",
        "AdfResult",
        "SeasonalModel",
        "SeasonalDecomposition",
        "SelectionMethod",
        "FeatureSelection",
        "MultiFeatureSelection",
        "CalendarPeriod",
        "DominantFft",
        "ForecastResult",
        "HoltWintersInitialState",
        "Mt19937",
        "SortDirection",
        "DedupePolicy",
        "JoinMode",
        "MissingPolicy",
        "TransformedSeries",
        "AlignedSeries",
        "ImputeMethod",
        "InterpolationKind",
        "ObservedSeries",
        "CubicSpline",
        "RollingKind",
        "EwmaMode",
        "CalendarFeature",
        "RollingFeatureColumn",
        "ScalerMethod",
        "ScalerParams",
        "SpectralWindow",
        "SpectralScaling",
        "ForecastOptions",
        "ForecastPipeline",
        "ResolvedTransform",
    ]:
        assert f"enum {internal}" in code or f"struct {internal}" in code
    # Non-panicking boundary: no unwrap/expect/panic macros in production code.
    for forbidden in [".unwrap()", ".expect(", "panic!(", "todo!(", "unimplemented!("]:
        assert forbidden not in code, f"forbidden in production code: {forbidden}"


def test_js_example_calls_exports_end_to_end():
    assert JS_EXAMPLE.is_file(), "examples/node_placeholder.cjs is missing"
    script = JS_EXAMPLE.read_text()
    for name in [
        "crate_version",
        "placeholder_summary",
        "placeholder_mean",
        "placeholder_count_in_window",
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
        "granger_causality_series",
        "seasonal_decompose_series",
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
        "zivot_andrews_test_series",
    ]:
        assert name in script, name
    # i64 epoch-ms values must cross the JS boundary as bigint.
    assert "1700000000000n" in script
    assert "BigInt64Array" in script
    # The catchable-error path is demonstrated, not just the happy path.
    assert "assert.throws" in script
    assert "empty input" in script


def test_boundary_sweep_covers_every_export_deterministically():
    # The seeded boundary sweep (src/boundary_sweep_tests.rs) proves
    # the never-panic/finite-or-error contract at runtime; this
    # static guard keeps it wired into both test pipelines and
    # covering every export so it cannot silently shrink away.
    assert SWEEP_RS.is_file(), "src/boundary_sweep_tests.rs is missing"
    sweep = SWEEP_RS.read_text()
    assert "mod boundary_sweep_tests;" in LIB_RS
    # Fixed-seed generator in test code (no new dependency).
    assert "SWEEP_SEED" in sweep
    assert "struct XorShift64Star" in sweep
    # Runs natively and under `wasm-pack test --node`.
    assert "#[test]" in sweep
    assert "#[wasm_bindgen_test]" in sweep
    # Both outcomes were exercised for every fallible export.
    assert "assert_non_vacuous" in sweep
    for name in [
        "crate_version",
        "placeholder_summary",
        "placeholder_mean",
        "placeholder_count_in_window",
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
        "granger_causality_series",
        "seasonal_decompose_series",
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
        "var_fit_series",
        "var_select_order_series",
        "var_forecast_series",
        "var_irf_fevd_series",
        "vecm_fit_series",
        "vecm_forecast_series",
        "varmax_fit_series",
        "varmax_forecast_series",
        "zivot_andrews_test_series",
    ]:
        assert name in sweep, name
    # Adversarial corners the sweep must keep generating.
    for marker in [
        "i64::MIN",
        "i64::MAX",
        "u32::MAX",
        "f64::NAN",
        "f64::INFINITY",
        "1e308",
        "-0.0",
    ]:
        assert marker in sweep, marker


def _series_error_variants() -> list[str]:
    """Variant names declared by ``enum SeriesError`` in src/error.rs."""
    body = PRODUCTION_RS.split("enum SeriesError {", 1)[1].split("\n}\n", 1)[0]
    return re.findall(r"(?m)^    ([A-Z][A-Za-z]+)", body)


def _series_error_codes() -> dict[str, str]:
    """Variant → code arms of ``SeriesError::code()``."""
    body = PRODUCTION_RS.split("fn code(", 1)[1].split("fn boundary_message(", 1)[0]
    return dict(re.findall(r'Self::([A-Za-z]+)\b[^=]*=>\s*"([A-Z_]+)"', body))


def _snake_code(variant: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", variant).upper()


def test_every_series_error_variant_has_one_stable_documented_code():
    variants = _series_error_variants()
    codes = _series_error_codes()
    # The documented code table covers every variant exactly once, the
    # Rust match is exhaustive over the same set, and each code is the
    # variant's SCREAMING_SNAKE spelling (unique, never reused).
    assert len(variants) == 138, variants
    assert set(codes) == set(variants), (
        set(variants) - set(codes),
        set(codes) - set(variants),
    )
    assert len(set(codes.values())) == len(codes), "error codes must be unique"
    for variant, code in codes.items():
        assert code == _snake_code(variant), (variant, code)
    # Single source at the boundary: to_js_value renders `[CODE] message`
    # via boundary_message(), and Display stays the verbatim prose.
    assert "fn boundary_message(&self) -> String" in PRODUCTION_RS
    assert 'format!("[{}] {}", self.code(), self)' in PRODUCTION_RS
    assert "fn to_js_value(error: SeriesError) -> JsValue" in PRODUCTION_RS
    assert "error.boundary_message()" in PRODUCTION_RS
    # docs/api-reference.md §1.1 documents every variant and its code.
    api_reference = (ROOT / "docs" / "api-reference.md").read_text()
    for variant, code in codes.items():
        assert f"`{variant}`" in api_reference, variant
        assert f"`{code}`" in api_reference, code
    assert "[<CODE>] <human message>" in api_reference


def test_js_surfaces_document_and_use_error_codes():
    script = JS_EXAMPLE.read_text()
    for marker in ["errorCodeOf", "assertThrowsCode", "EMPTY_INPUT", "TOO_MUCH_WORK"]:
        assert marker in script, marker
    # The demo surfaces codes (parsed from the prefix) in its pure logic
    # and in the invalid-input table.
    demo_js = (ROOT / "demo" / "demo.js").read_text()
    assert "extractErrorCode" in demo_js
    assert "code: extractErrorCode(message)" in demo_js
    assert "row.code" in demo_js
    assert "Stable code" in (ROOT / "demo" / "index.html").read_text()
    demo_test = (ROOT / "demo" / "demo.test.mjs").read_text()
    for code in ["EMPTY_INPUT", "DUPLICATE_TIMESTAMP", "INVALID_HORIZON"]:
        assert code in demo_test, code
    # README documents the error-handling contract for JS callers.
    assert "### Error codes (stable, machine-readable)" in README
    assert "errorCodeOf" in README
    assert "TOO_MUCH_WORK" in README


def test_readme_documents_pipelines_and_release_size():
    for command in [
        "cargo test --locked",
        "cargo clippy --locked --all-targets -- -D warnings",
        "wasm-pack test --node",
        "wasm-pack build --release --locked --target web",
        "wasm-pack build --release --locked --target nodejs",
        "node examples/node_placeholder.cjs",
    ]:
        assert command in README, command
    # Release artefact size/SHA-256 are recorded. The values are not
    # pinned literally here: the pre-push release-artefact-check hook
    # measures the built .wasm and compares it against the record in
    # README.md/DOCKER.md (re-recorded in the same change when the
    # artefact moves, like the parity report), so this asserts only
    # that both documents currently agree on one well-formed record.
    assert re.search(r"time_series_wasm_v3_bg\.wasm` is \*\*\d[\d,]* bytes\*\*", README)
    recorded = load_release_checker().recorded_artefact_from_docs(ROOT)
    assert f"{recorded.size:,} bytes" in README
    assert recorded.sha256 in README
    assert "BigInt64Array" in README
