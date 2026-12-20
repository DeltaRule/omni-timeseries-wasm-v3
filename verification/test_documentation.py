"""Static checks for the completed documentation set.

These tests need no Rust/WASM toolchain and no network: they assert
that every exported function in the ``src/*.rs`` modules is documented in the
README, ``docs/api-reference.md``, the normative data contract, and
the generated parity report (``docs/parity-report.{json,md}``); that
the README and crate rustdoc state the project goals and non-goals
(including no CI/CD by owner decision), a Docker/native/WASM
quickstart, real-data sources with licences, an explicit unsupported
features list, and known deviations from
SciPy/statsmodels/scikit-learn; and that the parity report is
internally consistent (JSON vs Markdown table, case counts vs the
golden fixtures, operations sorted and covering every export except
the exact-string ``crate_version``).

Freshness of the parity *numbers* themselves is enforced natively by
``parity_report_matches_golden_fixtures`` in ``src/golden_tests.rs``
(run by ``cargo test --locked``); this file pins the report's shape
and its agreement with the committed fixtures and Markdown rendering.

Run with:  python3 -m pytest verification/test_documentation.py
"""

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIB_RS = ROOT / "src" / "lib.rs"
README_MD = ROOT / "README.md"
API_REFERENCE = ROOT / "docs" / "api-reference.md"
DATA_CONTRACT = ROOT / "docs" / "data-contract.md"
PARITY_JSON = ROOT / "docs" / "parity-report.json"
PARITY_MD = ROOT / "docs" / "parity-report.md"
FIXTURES_DIR = ROOT / "verification" / "fixtures"

EXPECTED_EXPORTS = {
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
    "kpss_test_series",
    "phillips_perron_series",
    "arch_lm_test_series",
    "garch_volatility_series",
    "gjr_garch_volatility_series",
    "egarch_volatility_series",
    "granger_causality_series",
    "seasonal_decompose_series",
    "stl_decompose_series",
    "mstl_decompose_series",
    "lag_features_series",
    "differenced_series",
    "rolling_features_series",
    "dominant_fft_series",
    "feature_selection_series",
    "multi_series_feature_selection_series",
    "rfe_series",
    "calendar_sine_series",
    "seasonal_naive_forecast_series",
    "forecast_backtest_series",
    "simple_exponential_smoothing_forecast_series",
    "holt_forecast_series",
    "holt_winters_forecast_series",
    "ar_forecast_series",
    "theta_forecast_series",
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
    "var_fit_series",
    "var_select_order_series",
    "var_forecast_series",
    "var_irf_fevd_series",
    "johansen_cointegration_series",
    "vecm_fit_series",
    "vecm_forecast_series",
    "varmax_fit_series",
    "varmax_forecast_series",
    "unobserved_components_forecast_series",
    "zivot_andrews_test_series",
}

# Golden operations whose results are integers compared exactly; they
# record no float comparisons in the parity report.
INTEGER_ONLY_OPERATIONS = {
    "count_in_window",
    "largest_gap_ms",
    "count_gaps_over_ms",
    "infer_frequency",
    "has_regular_grid",
    "iso_to_epoch_ms",
    "zoned_to_epoch_ms",
    "epoch_to_iso",
    "business_day_grid",
    "rfe",
}

SMOOTHER_OPERATIONS = {
    "forecast_ses",
    "forecast_holt",
    "forecast_holt_winters",
    "forecast_ses_options",
    "forecast_holt_options",
    "forecast_holt_winters_options",
}

FORECAST_OPERATIONS = {
    "forecast_seasonal_naive",
    "forecast_ses",
    "forecast_holt",
    "forecast_holt_winters",
    "forecast_ar",
    "forecast_theta",
    "forecast_ets",
    "forecast_uc",
}


def collapsed(path: Path) -> str:
    assert path.is_file(), f"{path.relative_to(ROOT)} is missing"
    # Collapse line wraps so phrase checks do not depend on wrapping.
    return " ".join(path.read_text().split())


def exported_functions() -> set[str]:
    # The #[wasm_bindgen] wrappers live in src/ffi.rs, re-exported by
    # src/lib.rs; scan every Rust source so the export set is complete.
    text = "\n".join(path.read_text() for path in sorted((ROOT / "src").glob("*.rs")))
    names = set(re.findall(r"#\[wasm_bindgen\]\s*\npub fn (\w+)", text))
    assert names == EXPECTED_EXPORTS, (
        f"exported functions drifted: {sorted(names ^ EXPECTED_EXPORTS)} "
        "(update docs/api-reference.md, README.md, and regenerate the "
        "parity report in the same change)"
    )
    return names


def parity_report() -> dict:
    assert PARITY_JSON.is_file(), "docs/parity-report.json is missing"
    return json.loads(PARITY_JSON.read_text())


def fixture_case_counts() -> dict[str, list[int]]:
    """operation -> [success_cases, error_cases] over all fixtures."""
    counts: dict[str, list[int]] = {}
    for path in sorted(FIXTURES_DIR.glob("*.json")):
        fixture = json.loads(path.read_text())
        for case in fixture["cases"]:
            entry = counts.setdefault(case["operation"], [0, 0])
            entry[1 if case.get("expect_error") else 0] += 1
    return counts


def test_every_export_is_documented_everywhere():
    exports = exported_functions()
    for path in [README_MD, API_REFERENCE, DATA_CONTRACT]:
        text = path.read_text()
        for name in sorted(exports):
            assert name in text, f"{path.relative_to(ROOT)} missing: {name}"
    # Parity report covers every export except crate_version (exact
    # string, no golden case).
    report_exports = {row["export"] for row in parity_report()["operations"]}
    assert report_exports == exports - {"crate_version"}
    parity_md = PARITY_MD.read_text()
    for name in sorted(exports - {"crate_version"}):
        assert f"`{name}`" in parity_md, f"parity report missing: {name}"


def test_readme_states_goals_quickstart_and_non_goals():
    text = collapsed(README_MD)
    for phrase in [
        "## Goals and non-goals",
        "No CI/CD test pipeline, by owner decision",
        ".github/workflows/pages.yml",
        "## Quickstart",
        "docker build -t time-series-wasm-v3:0.1.0",
        "docker build --target verify",
        "cargo test --locked",
        "wasm-pack build --release --locked --target nodejs",
        "node examples/node_placeholder.cjs",
        "wasm-pack test --node",
        "## Documentation map",
        "docs/api-reference.md",
        "docs/data-contract.md",
        "docs/parity-report.md",
        "generate_parity_report",
    ]:
        assert phrase in text, f"README missing: {phrase!r}"


def test_rustdoc_states_goals_quickstart_and_parity():
    lib = LIB_RS.read_text()
    crate_docs = lib.split("\nmod error;", 1)[0]
    stripped = "\n".join(
        line.removeprefix("//!").strip() for line in crate_docs.splitlines()
    )
    text = " ".join(stripped.split())
    for phrase in [
        "# Goals and non-goals",
        "no CI/CD test pipeline by owner decision",
        "GitHub Actions workflow",
        "# Quickstart",
        "docker build -t time-series-wasm-v3:0.1.0",
        "cargo test --locked",
        "wasm-pack test --node",
        "# Verification and parity report",
        "docs/parity-report.md",
        "generate_parity_report",
        "# Real-data sources and licences",
        "AirPassengers",
        "Mauna Loa",
        "sunspots",
        "public domain",
        "docs/api-reference.md",
    ]:
        assert phrase in text, f"crate rustdoc missing: {phrase!r}"


def test_api_reference_has_python_references_and_tolerances():
    text = collapsed(API_REFERENCE)
    for phrase in [
        "## 1. Global input contract",
        "UTC epoch **milliseconds**",
        "half-open `[start_ms, end_ms)`",
        "## 3. Per-function Python reference and tolerances",
        "scipy.stats.skew",
        "adfuller(autolag=None)",
        "seasonal_decompose",
        "mutual_info_regression",
        "ExponentialSmoothing",
        "AutoReg",
        "ARIMA(p,0,0)",
        "interp1d",
        "rfft",
        "1e-8",
        "1e-6",
        "forecasts 6% relative, metrics 15% relative",
        "## 4. Real-data sources and licences",
        "docs/data-contract.md",
    ]:
        assert phrase in text, f"api-reference missing: {phrase!r}"
    # Every export has an explicit Python-reference/tolerance row.
    for name in sorted(EXPECTED_EXPORTS):
        assert f"`{name}`" in text or f"`{name}(" in text, name


def test_unsupported_features_and_deviations_are_explicit():
    keywords = [
        "No CI/CD",
        "owner decision",
        "No automatic",
        "damped",
        "Box-Cox",
        "extrapolation",
        "autolag",
        "ddof=1",
        "count-based",
        "prediction intervals",
    ]
    for path in [README_MD, API_REFERENCE]:
        text = collapsed(path)
        for keyword in keywords:
            assert keyword in text, f"{path.name} unsupported list missing: {keyword!r}"
    readme = collapsed(README_MD)
    assert "## Unsupported features (explicit)" in readme
    assert "## Known deviations from SciPy / statsmodels / scikit-learn" in readme
    api = collapsed(API_REFERENCE)
    assert "## 5. Unsupported features (explicit)" in api
    assert (
        "## 6. Known deviations from SciPy / statsmodels / scikit-learn / pandas" in api
    )
    for library in ["SciPy", "statsmodels", "scikit-learn", "pandas"]:
        assert library in api, f"api-reference deviations missing: {library}"


def test_api_reference_section5_matches_calendar_exports():
    # Regression guard (review feedback on the calendar ticket): the
    # §5 "unsupported" list previously stated that no timezone /
    # calendar / frequency handling existed at all and that
    # ``upsample_series_linear`` was the only interpolating export,
    # contradicting the §2.7/§10.4 calendar exports. Pin the corrected
    # supported-set wording instead, so the normative list cannot
    # drift back to the stale blanket denial.
    api = collapsed(API_REFERENCE)
    assert "## 5. Unsupported features (explicit)" in api
    section5 = api.split("## 5. Unsupported features (explicit)", 1)[1].split(
        "## 6. Known deviations", 1
    )[0]
    for phrase in [
        "No general timezone database",
        "supported zone set",
        "UNKNOWN_TIME_ZONE",
        "INVALID_DATE_TIME",
        "no holidays or custom weekmask",
        "infer_frequency_series",
        "IRREGULAR_FREQUENCY",
        "never a guessed label",
        "has_regular_grid_series",
        "resample_onto_inferred_grid_series",
    ]:
        assert phrase in section5, f"api-reference §5 missing: {phrase!r}"
    for stale in [
        "No timezone, calendar, DST, leap-second, business-day, or "
        "date-string handling",
        "epoch-ms `i64` only, no frequency inference",
        "no interpolation except the explicit `upsample_series_linear`",
        "The **only** interpolating export",
    ]:
        assert stale not in api, f"api-reference still states stale claim: {stale!r}"
    contract = collapsed(DATA_CONTRACT)
    assert "**only** interpolating operation" not in contract, (
        "data-contract §8 still claims a single interpolating operation"
    )


def test_unsupported_list_scopes_optin_exports_and_keeps_future_work():
    # "Unsupported should not mean disabled": a capability that exists as
    # an explicit opt-in export must be named as such, never flatly denied.
    # Regression guard for the stale blanket claims left after the §10.7
    # count-window and §10.13 interval increments (the same class of drift
    # the calendar §5 guard above pins).
    readme = collapsed(README_MD)
    for stale in [
        "Everything in this list is unsupported by every export",
        "no count-based or centred rolling windows",
        "returned fitted values/parameters/intervals",
        "the future WASM/Python parity harness",
    ]:
        assert stale not in readme, f"README still states stale claim: {stale!r}"
    for phrase in [
        "Each entry states its scope",
        "does not mean the capability is disabled entirely",
        "§10.13 prediction intervals are the documented exceptions",
    ]:
        assert phrase in readme, (
            f"README missing scoped unsupported wording: {phrase!r}"
        )

    api = collapsed(API_REFERENCE)
    assert "The following are **not** supported by any export" not in api, (
        "api-reference §5 still claims every listed capability is unsupported everywhere"
    )
    section5 = api.split("## 5. Unsupported features (explicit)", 1)[1].split(
        "## 6. Known deviations", 1
    )[0]
    for phrase in [
        "Each entry below states its scope",
        'does not mean "disabled" where an opt-in exists',
        "Count-based",
        "Future work",
        "Phillips-Perron",
        "ETSModel",
        "VAR/VARMAX",
        "Kalman-filter",
    ]:
        assert phrase in section5, f"api-reference §5 missing: {phrase!r}"


def test_unsupported_list_scopes_interpolation_and_damped_trend():
    # Review feedback on this ticket: the remaining blanket claims must
    # name their scope too. The §10.4 ``upsample_series_linear`` and
    # inferred-grid ``"interpolate"`` mode fill samples like the §10.6
    # kinds, the §10.9 ``extrapolate_trend`` option fills trend/resid
    # edge lines, and damped trend exists as the §10.12 options-export
    # opt-in. Pin the scoped wording so none of the three can drift back
    # to a blanket denial.
    readme = collapsed(README_MD)
    for stale in [
        "no damped trend, Box-Cox or other transforms, and no scaling",
        "no extrapolation or missing-sample filling outside the explicit §10.6 calls",
    ]:
        assert stale not in readme, f"README still states stale claim: {stale!r}"
    for phrase in [
        "no interpolating call extrapolates",
        '`upsample_series_linear` / `resample_onto_inferred_grid_series` `"interpolate"` mode',
        "damped trend and log/Box-Cox transforms exist only as the §10.12 options-export opt-ins",
    ]:
        assert phrase in readme, f"README missing scoped wording: {phrase!r}"

    api = collapsed(API_REFERENCE)
    section5 = api.split("## 5. Unsupported features (explicit)", 1)[1].split(
        "## 6. Known deviations", 1
    )[0]
    stale = "No extrapolation in any export, including every §2.9 kind"
    assert stale not in section5, (
        f"api-reference §5 still states stale claim: {stale!r}"
    )
    for phrase in [
        "No interpolation or imputation extrapolates",
        "§10.9 seasonal-decompose `extrapolate_trend` option is the only edge fill",
    ]:
        assert phrase in section5, f"api-reference §5 missing: {phrase!r}"


def test_real_data_sources_and_licences_are_recorded():
    fixture_ids = {
        "air_passengers",
        "mauna_loa_co2",
        "sunspots",
        "synthetic_seeded",
        "calendar_dst_business_day",
    }
    licence_keywords = ["GPL-3", "Free public use", "Public domain"]
    for path in [README_MD, API_REFERENCE]:
        text = collapsed(path)
        for fixture_id in fixture_ids:
            assert fixture_id in text, f"{path.name} missing fixture: {fixture_id}"
        for keyword in licence_keywords:
            assert keyword in text, f"{path.name} missing licence phrase: {keyword!r}"
    # Licence wording matches the fixture manifests (drift guard).
    for path in sorted(FIXTURES_DIR.glob("*.json")):
        dataset = json.loads(path.read_text())["dataset"]
        assert dataset["licence"].strip(), f"{path.name}: empty licence"


def test_parity_report_matches_fixtures_and_markdown():
    report = parity_report()
    assert report["schema_version"] == 1
    assert "generate_parity_report" in report["generated_by"]
    tolerances = report["tolerances"]
    assert tolerances["native"] == {"absolute": 1e-8, "relative": 1e-8}
    assert tolerances["wasm"] == {"absolute": 1e-6, "relative": 1e-6}

    rows = report["operations"]
    operations = [row["operation"] for row in rows]
    assert operations == sorted(operations), "parity operations must be sorted"
    assert set(operations) == set(fixture_case_counts())

    counts = fixture_case_counts()
    for row in rows:
        operation = row["operation"]
        success, errors = counts[operation]
        assert row["success_cases"] == success, f"{operation}: success_cases"
        assert row["error_cases"] == errors, f"{operation}: error_cases"
        assert row["max_abs_error"] >= 0 and math.isfinite(row["max_abs_error"])
        if operation in INTEGER_ONLY_OPERATIONS:
            assert row["float_comparisons"] == 0, operation
            assert row["max_abs_error"] == 0.0, operation
            assert row["max_rel_error"] is None, operation
        else:
            assert row["float_comparisons"] > 0, operation
            assert row["max_rel_error"] is not None, operation
            assert 0 <= row["max_rel_error"] and math.isfinite(row["max_rel_error"])
        # Tolerance regimes recorded in the report must hold for the
        # measured maxima (the golden tests assert the per-value rule).
        max_rel_error = row["max_rel_error"]
        if operation in INTEGER_ONLY_OPERATIONS:
            pass  # exact integers; max_rel_error is None (checked above)
        elif operation in SMOOTHER_OPERATIONS:
            assert max_rel_error is not None, f"{operation}: missing max_rel_error"
            assert max_rel_error <= 0.15, f"{operation}: smoother metric bound"
        elif operation in (
            "forecast_ar",
            "forecast_ar_options",
            "forecast_seasonal_naive_options",
            "forecast_ar_exog",
            "forecast_ar_direct",
        ):
            assert max_rel_error is not None, f"{operation}: missing max_rel_error"
            assert max_rel_error <= 1e-6, f"{operation}: per-case bound"
        elif operation == "forecast_arima":
            # CSS-vs-MLE deviation is bounded by the per-case
            # tolerances (forecasts 6-10%, metrics 15%, interval
            # half-widths 15%); the parity maximum records all of
            # those comparisons, so 0.35 is a loose recorded bound.
            assert max_rel_error is not None, f"{operation}: missing max_rel_error"
            assert max_rel_error <= 0.35, f"{operation}: per-case bound"
        elif operation == "forecast_ets":
            # ETS selection: forecasts/intervals are compared against a
            # statsmodels heuristic-init fit with the documented
            # multi-start optimiser deviation; simulated intervals carry
            # the 15% allowance.
            assert max_rel_error is not None, f"{operation}: missing max_rel_error"
            assert max_rel_error <= 0.15, f"{operation}: per-case bound"
        elif operation == "forecast_uc":
            # Structural state-space MLE: forecasts (6%), interval
            # half-widths (15%) and criteria (1e-3) are compared against
            # a multi-start statsmodels UnobservedComponents fit. The
            # recorded maximum covers the forecast/interval comparisons.
            assert max_rel_error is not None, f"{operation}: missing max_rel_error"
            assert max_rel_error <= 0.15, f"{operation}: per-case bound"
        elif operation == "forecast_theta":
            # Per-case tolerances (1e-4 deseasonalised, 1e-3 at the
            # SES alpha = 1 boundary); the recorded maximum covers
            # both cases, so 1e-3 is the bound.
            assert max_rel_error is not None, f"{operation}: missing max_rel_error"
            assert max_rel_error <= 1e-3, f"{operation}: per-case bound"
        elif operation in ("garch", "gjr_garch", "egarch"):
            # Constant-mean GARCH(1,1)/GJR-GARCH(1,1)/EGARCH(1,1) against
            # arch: 2% relative on parameters/likelihood/criteria and 5%
            # on the conditional-variance path and forecasts (contract
            # §10.17).
            assert max_rel_error is not None, f"{operation}: missing max_rel_error"
            assert max_rel_error <= 0.05, f"{operation}: per-case bound"
        elif operation == "forecast_backtest":
            # Only expected-relative comparisons are recorded: per-fold
            # forecasts at each model's documented tolerance (AR 1e-6,
            # seasonal-naive global, Theta 1e-4, smoothers 6%). The
            # scale-relative MAE/RMSE and percentage-point MAPE are not
            # recorded, so the strictest documented bound (6%) applies.
            assert max_rel_error is not None, f"{operation}: missing max_rel_error"
            assert max_rel_error <= 0.06, f"{operation}: per-case bound"
        elif operation == "varmax_fit":
            # VARMAX against statsmodels VARMAX: per-metric relative
            # tolerances (parameters <= 0.3, standard errors <= 0.5,
            # criteria <= 1e-4; contract §10.20). The recorded maximum is
            # the standard-error comparison (OPG vs observed information).
            assert max_rel_error is not None, f"{operation}: missing max_rel_error"
            assert max_rel_error <= 0.5, f"{operation}: per-case bound"
        elif operation == "varmax_forecast":
            # VARMAX forecasts/intervals against statsmodels
            # get_forecast: 1e-3 relative for forecasts and up to 1e-2 for
            # interval half-widths (contract §10.20).
            assert max_rel_error is not None, f"{operation}: missing max_rel_error"
            assert max_rel_error <= 1e-2, f"{operation}: per-case bound"
        elif operation == "vecm_fit":
            # The fitted beta/det_coef_coint blocks contain structurally
            # zero entries (a normalised beta row is exactly the
            # identity), so a near-zero expected entry makes the relative
            # ratio meaningless even when the absolute error is ~1e-14.
            # The golden rule is absolute + relative at 1e-8 per value, so
            # bound the recorded absolute maximum here instead.
            assert row["max_abs_error"] <= 1e-8, operation
        elif operation not in FORECAST_OPERATIONS:
            # Global-rule operations: max relative error stays within
            # the 1e-8 native relative tolerance (scaled outputs such
            # as FFT power/F statistics are why this is relative).
            assert max_rel_error is not None, f"{operation}: missing max_rel_error"
            assert max_rel_error <= 1e-8, f"{operation}: global bound"

    markdown = PARITY_MD.read_text()
    assert "GENERATED FILE" in markdown and "do not edit by hand" in markdown
    md_rows = {}
    pattern = r"^\| `(\w+)` \| `(\w+)` \| (\d+) \| (\d+) \| (\d+) \| (\S+) \| (\S+) \|$"
    for match in re.finditer(pattern, markdown, flags=re.MULTILINE):
        md_rows[match.group(1)] = match.groups()
    assert set(md_rows) == set(operations)
    for row in rows:
        groups = md_rows[row["operation"]]
        assert groups[1] == row["export"], row["operation"]
        assert [int(groups[i]) for i in (2, 3, 4)] == [
            row["success_cases"],
            row["error_cases"],
            row["float_comparisons"],
        ]
        for rendered, measured in [(groups[5], row["max_abs_error"])]:
            value = 0.0 if rendered == "0" else float(rendered)
            allowed = 1e-6 * max(abs(value), abs(measured))
            assert abs(value - measured) <= allowed, (
                f"{row['operation']}: Markdown {rendered} vs JSON {measured}"
            )
        rendered_rel = groups[6]
        if row["max_rel_error"] is None:
            assert rendered_rel == "n/a", row["operation"]
        else:
            value = 0.0 if rendered_rel == "0" else float(rendered_rel)
            allowed = 1e-6 * max(abs(value), abs(row["max_rel_error"]))
            assert abs(value - row["max_rel_error"]) <= allowed, (
                f"{row['operation']}: Markdown rel {rendered_rel} vs JSON "
                f"{row['max_rel_error']}"
            )


def test_markdown_links_to_local_documents_exist():
    for path in [README_MD, API_REFERENCE, ROOT / "docs" / "verification-harness.md"]:
        for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text()):
            if "://" in target or target.startswith(("#", "mailto:")):
                continue
            file_part = target.split("#", 1)[0]
            if not file_part.endswith(".md"):
                continue
            resolved = (path.parent / file_part).resolve()
            assert resolved.is_file(), f"{path.name}: broken link {target!r}"
