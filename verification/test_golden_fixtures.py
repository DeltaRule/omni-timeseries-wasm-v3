"""Golden-fixture harness checks: provenance, integrity, recomputation.

These tests run offline against the committed fixtures in
``verification/fixtures/`` (regenerate them locally with
``verification/generate_fixtures.py``; see ``docs/verification-harness.md``).
For every dataset they assert:

* provenance and licence are recorded, the CSV is strictly increasing
  and finite, and its SHA-256 matches the manifest;
* the stated tolerances are exactly 1e-8 (native) / 1e-6 (WASM);
* every golden case is reproduced by an *independent* Python
  recomputation written differently from the generator: pandas
  time-based rolling and ``resample`` for rolling/downsampling, SciPy
  ``interp1d`` for upsampling and ``scipy.stats`` moments for
  descriptive statistics, statsmodels ``acf``/``pacf``/``adfuller``/
  ``seasonal_decompose`` for the analytics cases, an independent
  pure-Python port of the NETLIB STL algorithm for the STL cases,
  SciPy ``rfft`` and
  ``pearsonr``/``spearmanr`` plus scikit-learn
  ``f_regression``/``mutual_info_regression``, pandas rolling
  aggregates, ``polyfit`` slopes and statsmodels window ACF for the
  feature cases, NumPy reductions/searchsorted for the rest (the
  generator itself uses explicit NumPy loops/searchsorted and direct
  formulas, so Rust is the third implementation of every case);
* the synthetic fixture is exactly the seeded series it claims to be;
* the Rust golden tests use no network APIs, and this file imports
  only the pinned stack plus the standard library.

Run with:  python3 -m pytest verification/test_golden_fixtures.py
"""

import ast
import hashlib
import json
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest
from arch import arch_model
from arch.unitroot import PhillipsPerron
from arch.unitroot.unitroot import auto_bandwidth
from arch.unitroot.unitroot import mackinnonp as arch_mackinnonp
from scipy import stats as scipy_stats
from scipy.fft import rfft as scipy_rfft
from scipy.interpolate import CubicSpline, interp1d
from scipy.signal import get_window as scipy_get_window
from scipy.signal import lombscargle as scipy_lombscargle
from scipy.signal import spectrogram as scipy_spectrogram
from scipy.signal import welch as scipy_welch
from sklearn.feature_selection import (
    RFE,
    SelectKBest,
    f_regression,
    mutual_info_regression,
)
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    EstimationWarning,
    InterpolationWarning,
)
from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
from statsmodels.tsa.api import VAR
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.stattools import acf as sm_acf
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.tsa.stattools import kpss as sm_kpss
from statsmodels.tsa.stattools import pacf as sm_pacf
from statsmodels.tsa.stattools import zivot_andrews as sm_zivot_andrews
from statsmodels.tsa.tsatools import freq_to_period
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "verification" / "fixtures"
EXPECTED_IDS = {
    "air_passengers",
    "mauna_loa_co2",
    "sunspots",
    "synthetic_seeded",
    "calendar_dst_business_day",
}
REQUIRED_OPERATIONS = {
    "mean",
    "summary",
    "count_in_window",
    "largest_gap_ms",
    "count_gaps_over_ms",
    "rolling_mean",
    "downsample",
    "upsample_linear",
    "descriptive_stats",
    "rolling_std",
    "acf",
    "pacf",
    "adf",
    "kpss",
    "pp",
    "za",
    "arch_lm",
    "seasonal_decompose",
    "lag_features",
    "rolling_features",
    "rolling_mean_window",
    "rolling_std_window",
    "rolling_features_window",
    "ewma",
    "ewma_std",
    "differenced",
    "dominant_fft",
    "lag_lead_features",
    "calendar_features",
    "scale_matrix",
    "one_hot_encode",
    "rolling_features_selected",
    "rolling_features_window_selected",
    "welch_psd",
    "spectrogram",
    "dominant_windowed_fft",
    "lomb_scargle",
    "feature_selection",
    "rfe",
    "calendar_sine",
    "impute_series",
    "interpolate_series",
    "upsample_series",
}
CALENDAR_OPERATIONS = {
    "calendar_sine",
    "infer_frequency",
    "has_regular_grid",
    "iso_to_epoch_ms",
    "zoned_to_epoch_ms",
    "epoch_to_iso",
    "business_day_grid",
    "resample_inferred",
}
MULTISERIES_OPERATIONS = {
    "sort_series",
    "deduplicate_series",
    "concat_series",
    "merge_series",
    "align_series",
    "align_inferred_series",
}
RECOMPUTE_TOLERANCE = 1e-9
# Iteratively optimised statsmodels fits (L-BFGS-B) can drift at this
# level across BLAS builds; the fixture values were generated with
# the same pinned stack, so 1e-6 still pins them tightly while
# remaining portable. The Rust-vs-statsmodels comparisons use the
# much looser per-case tolerances recorded in the fixtures.
STATSMODELS_TOLERANCE = 1e-6
FORECAST_OPERATIONS = {
    "forecast_seasonal_naive",
    "forecast_ses",
    "forecast_holt",
    "forecast_holt_winters",
    "forecast_ar",
    "forecast_theta",
    "forecast_seasonal_naive_options",
    "forecast_ses_options",
    "forecast_holt_options",
    "forecast_holt_winters_options",
    "forecast_ar_options",
    "forecast_arima",
    "forecast_ar_exog",
    "forecast_ar_direct",
    "forecast_uc",
    # The rolling-origin backtest carries its own fold grid (asserted in
    # its own branch), but it still lives on the two real monthly
    # fixtures and must not silently disappear from them.
    "forecast_backtest",
}


def load_fixture(fixture_id: str) -> dict:
    payload = json.loads((FIXTURES_DIR / f"{fixture_id}.json").read_text())
    rows = [
        line.split(",")
        for line in (FIXTURES_DIR / f"{fixture_id}.csv").read_text().splitlines()[1:]
        if line.strip()
    ]
    payload["_timestamps_ms"] = np.asarray(
        [int(row[0]) for row in rows], dtype=np.int64
    )
    payload["_values"] = np.asarray([float(row[1]) for row in rows], dtype=float)
    return payload


def fixture_ids() -> list[str]:
    return sorted(path.stem for path in FIXTURES_DIR.glob("*.json"))


def assert_close(actual: float, expected: float, context: str) -> None:
    allowed = RECOMPUTE_TOLERANCE + RECOMPUTE_TOLERANCE * abs(expected)
    assert abs(actual - expected) <= allowed, (
        f"{context}: {actual!r} differs from fixture {expected!r} "
        f"by more than {RECOMPUTE_TOLERANCE}"
    )


def assert_close_list(actual, expected, context: str) -> None:
    assert len(actual) == len(expected), (
        f"{context}: length {len(actual)} != fixture {len(expected)}"
    )
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert_close(float(got), float(want), f"{context}[{index}]")


def pp_critical_2p5(regression: str, critical_1: float, critical_5: float) -> float:
    """The 0.025 crossing of arch's adf-t p-value surface.

    The finite-sample 1%/5% PP critical values seed the bracket, but the
    p-value surface is sample-size independent, so on short series both
    seeds can lie below 0.025 (e.g. n = 10 under "c"); widen the bracket
    until it straddles the target before bisecting.
    """

    def p_value(statistic: float) -> float:
        return float(
            arch_mackinnonp(
                statistic,
                regression=regression,
                num_unit_roots=1,
                dist_type="adf-t",
            )
        )

    low, high = sorted((critical_1, critical_5))
    step = max(high - low, 1.0)
    while p_value(high) <= 0.025:
        high += step
        step *= 2
    step = max(high - low, 1.0)
    while p_value(low) >= 0.025:
        low -= step
        step *= 2
    for _ in range(200):
        middle = (low + high) / 2
        if middle == low or middle == high:
            break
        if p_value(middle) > 0.025:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def assert_close_tol(
    actual: float, expected: float, context: str, tolerance: float
) -> None:
    allowed = tolerance + tolerance * abs(expected)
    assert abs(actual - expected) <= allowed, (
        f"{context}: {actual!r} differs from fixture {expected!r} "
        f"by more than {tolerance}"
    )


def assert_close_list_tol(actual, expected, context: str, tolerance: float) -> None:
    assert len(actual) == len(expected), (
        f"{context}: length {len(actual)} != fixture {len(expected)}"
    )
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert_close_tol(float(got), float(want), f"{context}[{index}]", tolerance)


def calendar_sine_reference(timestamps_ms, period: str, zone: str) -> list[float]:
    """zoneinfo/datetime reference for ``calendar_sine`` (independent
    of the generator's pandas path): local-midnight boundaries from
    local dates, epoch fraction between them."""
    tz = ZoneInfo(zone)
    expected: list[float] = []
    for ts in timestamps_ms:
        local = datetime.fromtimestamp(int(ts) / 1000, tz=tz)
        local_date = local.date()
        if period == "day":
            start_date, end_date = local_date, local_date + timedelta(days=1)
        elif period == "week":
            start_date = local_date - timedelta(days=local.weekday())
            end_date = start_date + timedelta(days=7)
        elif period == "month":
            start_date = local_date.replace(day=1)
            end_date = (
                start_date.replace(year=start_date.year + 1, month=1)
                if start_date.month == 12
                else start_date.replace(month=start_date.month + 1)
            )
        elif period == "year":
            start_date = local_date.replace(month=1, day=1)
            end_date = start_date.replace(year=start_date.year + 1)
        else:  # pragma: no cover
            raise AssertionError(f"unknown period {period!r}")
        start = datetime(start_date.year, start_date.month, start_date.day, tzinfo=tz)
        end = datetime(end_date.year, end_date.month, end_date.day, tzinfo=tz)
        fraction = (local.timestamp() - start.timestamp()) / (
            end.timestamp() - start.timestamp()
        )
        expected.append(float(np.sin(np.pi * fraction)))
    return expected


def calendar_features_reference(timestamps_ms, features: str, zone: str) -> list[float]:
    """zoneinfo/datetime reference for ``calendar_features``
    (independent of the generator's pandas path): plain datetime
    fields plus the documented cyclic formulas."""
    tz = ZoneInfo(zone)
    rows: list[list[float]] = []
    for ts in timestamps_ms:
        local = datetime.fromtimestamp(int(ts) / 1000, tz=tz)
        is_leap = local.year % 4 == 0 and (
            local.year % 100 != 0 or local.year % 400 == 0
        )
        days_in_year = 366.0 if is_leap else 365.0
        dayofyear = float(local.timetuple().tm_yday)
        fields = {
            "hour": float(local.hour),
            "minute": float(local.minute),
            "second": float(local.second),
            "millisecond": float(local.microsecond // 1000),
            "day": float(local.day),
            "month": float(local.month),
            "year": float(local.year),
            "dayofyear": dayofyear,
            "dayofweek": float(local.weekday()),
            "quarter": float((local.month - 1) // 3 + 1),
            "weekend": 1.0 if local.weekday() >= 5 else 0.0,
            "hour_sin": float(np.sin(2 * np.pi * local.hour / 24.0)),
            "hour_cos": float(np.cos(2 * np.pi * local.hour / 24.0)),
            "dayofweek_sin": float(np.sin(2 * np.pi * local.weekday() / 7.0)),
            "dayofweek_cos": float(np.cos(2 * np.pi * local.weekday() / 7.0)),
            "month_sin": float(np.sin(2 * np.pi * (local.month - 1) / 12.0)),
            "month_cos": float(np.cos(2 * np.pi * (local.month - 1) / 12.0)),
            "dayofyear_sin": float(
                np.sin(2 * np.pi * (dayofyear - 1.0) / days_in_year)
            ),
            "dayofyear_cos": float(
                np.cos(2 * np.pi * (dayofyear - 1.0) / days_in_year)
            ),
        }
        rows.append([fields[token.strip()] for token in features.split(",")])
    return [float(v) for row in rows for v in row]


ROLLING_COLUMN_ORDER = (
    "mean",
    "std",
    "min",
    "max",
    "median",
    "slope",
    "autocorr_lag1",
)


def _window_slope_autocorr(times, window):
    """polyfit slope + statsmodels window ACF (rolling_features arms)."""
    if len(window) < 2:
        return 0.0, 0.0
    slope = float(np.polyfit(times, window, 1)[0])
    if bool(np.all(window == window[0])):
        return slope, 0.0
    return slope, float(sm_acf(window, nlags=1, adjusted=False)[1])


def masked_values(fixture: dict, case: dict) -> np.ndarray:
    """Fixture values with the case's recorded missing indices as NaN."""
    masked = np.asarray(fixture["_values"], dtype=float).copy()
    masked[np.asarray(case["missing_indices"], dtype=int)] = np.nan
    return masked


def observed_arrays(fixture: dict, case: dict):
    """(timestamps, values) of the unmasked fixture samples."""
    keep = np.ones(len(fixture["_values"]), dtype=bool)
    keep[np.asarray(case["missing_indices"], dtype=int)] = False
    return fixture["_timestamps_ms"][keep], fixture["_values"][keep]


def reference_kind_values(kind: str, observed_ts, observed_values, eval_ts):
    """SciPy reference for one §10.6 interpolation kind over observed."""
    if kind == "cubic_spline":
        return CubicSpline(np.asarray(observed_ts, dtype=float), observed_values)(
            np.asarray(eval_ts, dtype=float)
        )
    return interp1d(
        np.asarray(observed_ts, dtype=float),
        observed_values,
        kind=kind,
        assume_sorted=True,
        bounds_error=True,
    )(np.asarray(eval_ts, dtype=float))


def options_pipeline_ref(train, case: dict, seasonal_period=None):
    """Independent §10.12 pipeline for recomputation: explicit
    ``lstsq`` trend on ``[1, t]``, phase-mean seasonal indices and
    manual population scaling (the generator uses ``polyfit``; both
    solve the same documented estimators). ``seasonal_period``
    overrides the case field (per-candidate deseasonalising)."""
    transform = case.get("transform", "")
    y = np.asarray(train, dtype=float).copy()
    lam = None
    if transform == "log":
        lam = 0.0
        y = np.log(y)
    elif transform == "boxcox":
        lam = case.get("boxcox_lambda")
        if lam is None:
            lam = float(scipy_stats.boxcox_normmax(y, method="mle"))
        else:
            lam = float(lam)
        y = np.log(train) if lam == 0.0 else (np.power(train, lam) - 1.0) / lam
    elif transform not in ("", "none"):
        raise AssertionError(f"unknown transform {transform!r}")  # pragma: no cover
    trend = None
    if case.get("detrend", False):
        design = np.column_stack([np.ones(len(y)), np.arange(len(y), dtype=float)])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        trend = (float(coef[0]), float(coef[1]))
        y = y - design @ coef
    seasonal = None
    if case.get("deseasonalise", False):
        m = int(
            seasonal_period if seasonal_period is not None else case["seasonal_period"]
        )
        grand = float(np.mean(y))
        indices = np.array([float(np.mean(y[j::m])) - grand for j in range(m)])
        indices = indices - float(np.mean(indices))
        seasonal = (m, indices)
        y = y - indices[np.arange(len(y)) % m]
    scale = None
    if case.get("scale", "") == "standard":
        scale = (float(np.mean(y)), float(np.std(y, ddof=0)))
        y = (y - scale[0]) / scale[1]
    elif case.get("scale", "") == "minmax":
        scale = (float(np.min(y)), float(np.max(y) - np.min(y)))
        y = (y - scale[0]) / scale[1]
    return y, {"lambda": lam, "trend": trend, "seasonal": seasonal, "scale": scale}


def options_invert_ref(values, params: dict, start_index: int):
    """Inverse-map core-scale values through ``options_pipeline_ref``."""
    out = np.asarray(values, dtype=float).copy()
    if params["scale"] is not None:
        offset, divisor = params["scale"]
        out = out * divisor + offset
    if params["seasonal"] is not None:
        m, indices = params["seasonal"]
        out = out + indices[np.arange(start_index, start_index + len(out)) % m]
    if params["trend"] is not None:
        intercept, slope = params["trend"]
        out = (
            out
            + intercept
            + slope * np.arange(start_index, start_index + len(out), dtype=float)
        )
    lam = params["lambda"]
    if lam is not None:
        out = np.exp(out) if lam == 0.0 else np.power(lam * out + 1.0, 1.0 / lam)
    return out


def metric_dict(actual, fitted) -> dict:
    errors = np.asarray(actual, dtype=float) - np.asarray(fitted, dtype=float)
    actual_arr = np.asarray(actual, dtype=float)
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors * errors))),
        "mape": float(100.0 * np.mean(np.abs(errors / actual_arr))),
    }


def assert_metrics_close(
    actual: dict, expected: dict, context: str, tolerance: float
) -> None:
    for key in ["mae", "rmse", "mape"]:
        assert_close_tol(actual[key], expected[key], f"{context} {key}", tolerance)


def pandas_series(fixture: dict) -> pd.Series:
    # Pin the ns unit explicitly: pandas 3 preserves the resolution
    # implied by ``unit="ms"`` (us here) instead of coercing every
    # DatetimeIndex to ns, so ``asi8`` values are no longer ns counts
    # unless the unit is normalised first (see the downsample case).
    index = pd.to_datetime(fixture["_timestamps_ms"], unit="ms", utc=True).as_unit("ns")
    return pd.Series(fixture["_values"], index=index)


def series_from_ms(timestamps_ms, values) -> pd.Series:
    index = pd.to_datetime(
        np.asarray(timestamps_ms, dtype=np.int64), unit="ms", utc=True
    ).as_unit("ns")
    return pd.Series(np.asarray(values, dtype=float), index=index)


def ms_index_list(index) -> list[int]:
    return [int(stamp.timestamp() * 1000) for stamp in index]


def case_series_list(fixture: dict, case: dict) -> list[pd.Series]:
    """Fixture sub-series named by a case's slices + value offsets."""
    offsets = case.get("series_value_offsets", [0.0] * len(case["slices"]))
    timestamps = fixture["_timestamps_ms"]
    values = fixture["_values"]
    return [
        series_from_ms(timestamps[start:end], values[start:end] + offset)
        for (start, end), offset in zip(case["slices"], offsets, strict=True)
    ]


def assert_frame_matches(frame, case: dict, context: str) -> None:
    assert ms_index_list(frame.index) == case["expected_timestamps_ms"], context
    assert_close_list(frame.to_numpy().ravel(), case["expected"], context)


def aligned_frame(series_list, row_index, missing_policy: str):
    """pandas reindex alignment (the merge/align reference path)."""
    frame = pd.DataFrame(
        {column: series for column, series in enumerate(series_list)}
    ).reindex(row_index)
    if missing_policy == "drop_row":
        frame = frame.dropna()
    return frame


def join_index(series_list, how: str):
    axes = [series.index for series in series_list]
    if how == "inner":
        result = axes[0]
        for axis in axes[1:]:
            result = result.intersection(axis)
        return result
    if how == "outer":
        result = axes[0]
        for axis in axes[1:]:
            result = result.union(axis)
        return result.sort_values()
    return axes[0]


def test_fixture_files_are_exactly_the_recorded_datasets():
    assert set(fixture_ids()) == EXPECTED_IDS
    for fixture_id in EXPECTED_IDS:
        json_path = FIXTURES_DIR / f"{fixture_id}.json"
        csv_path = FIXTURES_DIR / f"{fixture_id}.csv"
        assert json_path.is_file() and csv_path.is_file(), fixture_id


@pytest.mark.parametrize("fixture_id", sorted(EXPECTED_IDS))
def test_fixture_provenance_and_integrity(fixture_id: str):
    fixture = load_fixture(fixture_id)
    dataset = fixture["dataset"]
    assert fixture["schema_version"] == 1
    assert dataset["id"] == fixture_id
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
    ]:
        value = dataset[key]
        assert isinstance(value, str) and value.strip(), f"{fixture_id}: dataset.{key}"
    date.fromisoformat(dataset["generated_on"])
    for key in ["name", "url", "citation"]:
        value = dataset["source"][key]
        assert isinstance(value, str) and value.strip(), f"{fixture_id}: source.{key}"
    csv_bytes = (FIXTURES_DIR / f"{fixture_id}.csv").read_bytes()
    assert hashlib.sha256(csv_bytes).hexdigest() == dataset["sha256_csv"]
    timestamps = fixture["_timestamps_ms"]
    values = fixture["_values"]
    assert dataset["n_observations"] == len(values) > 0
    assert bool(np.all(np.diff(timestamps) > 0)), (
        f"{fixture_id}: not strictly increasing"
    )
    assert bool(np.all(np.isfinite(values))), f"{fixture_id}: non-finite values"
    assert fixture["tolerances"] == {
        "native": {"absolute": 1e-8, "relative": 1e-8},
        "wasm": {"absolute": 1e-6, "relative": 1e-6},
    }


@pytest.mark.parametrize("fixture_id", sorted(EXPECTED_IDS))
def test_cases_cover_every_operation_and_an_error_path(fixture_id: str):
    fixture = load_fixture(fixture_id)
    operations = {case["operation"] for case in fixture["cases"]}
    required = (
        CALENDAR_OPERATIONS
        if fixture_id == "calendar_dst_business_day"
        else REQUIRED_OPERATIONS | MULTISERIES_OPERATIONS
    )
    assert required <= operations, (
        f"{fixture_id}: missing operations {required - operations}"
    )
    assert any("expect_error" in case for case in fixture["cases"]), (
        f"{fixture_id}: needs at least one expect_error case"
    )
    ids = [case["id"] for case in fixture["cases"]]
    assert len(ids) == len(set(ids)), f"{fixture_id}: duplicate case ids"


def test_downsample_aggregations_cover_all_five_across_fixtures():
    aggregations = set()
    for fixture_id in EXPECTED_IDS:
        for case in load_fixture(fixture_id)["cases"]:
            if case["operation"] == "downsample" and "expected" in case:
                aggregations.add(case["aggregation"])
    assert aggregations == {"mean", "sum", "min", "max", "count"}


def test_multiseries_cases_cover_policies_across_fixtures():
    # Every dedupe policy (plus the error policy), both sort
    # directions, all join modes and both missing policies appear on
    # the multi-series fixtures; the inferred alignment succeeds on
    # the regular fixture axes and errors on the irregular one.
    dedupe_success: set[str] = set()
    directions: set[str] = set()
    join_modes: set[str] = set()
    missing_policies: set[str] = set()
    for fixture_id in EXPECTED_IDS - {"calendar_dst_business_day"}:
        for case in load_fixture(fixture_id)["cases"]:
            if case["operation"] == "deduplicate_series" and "expected" in case:
                dedupe_success.add(case["policy"])
            if case["operation"] == "sort_series":
                directions.add(case["direction"])
            if case["operation"] == "merge_series":
                join_modes.add(case["join_mode"])
                missing_policies.add(case["missing_policy"])
            if case["operation"] in {"align_series", "align_inferred_series"}:
                missing_policies.add(case["missing_policy"])
    assert dedupe_success == {"first", "last", "mean", "sum", "min", "max", "count"}
    assert directions == {"ascending", "descending"}
    assert join_modes == {"inner", "outer", "left"}
    assert missing_policies == {"error", "drop_row"}


def test_multi_feature_selection_cases_cover_methods_and_a_nonzero_target():
    # Multi-entry cases live on the synthetic fixture (stored
    # aligned entries): every selection method appears, and at
    # least one case targets a non-first entry so the
    # original-index ranking mapping is exercised.
    fixture = load_fixture("synthetic_seeded")
    cases = [
        case
        for case in fixture["cases"]
        if case["operation"] == "multi_feature_selection" and "expected" in case
    ]
    assert {case["method"] for case in cases} == {
        "pearson",
        "spearman",
        "f_regression",
        "mutual_info",
    }
    assert any(int(case["target_index"]) != 0 for case in cases)
    for case in cases:
        series = case["series"]
        assert len(series) >= 2
        assert len({len(column) for column in series}) == 1
        assert sorted(case["expected"]["ranking"]) == sorted(
            j for j in range(len(series)) if j != int(case["target_index"])
        )


def test_missing_data_cases_cover_methods_kinds_and_recorded_seed():
    # §10.6 cases: every fill method and interpolation kind appears
    # as a success case on the real fixtures plus the irregular
    # synthetic series; every case records the injected-missingness
    # seed (MISSING_SEED in generate_fixtures.py) and explicit,
    # sorted, in-range missing indices.
    methods: set[str] = set()
    interpolate_kinds: set[str] = set()
    upsample_kinds: set[str] = set()
    fixtures_seen: set[str] = set()
    for fixture_id in EXPECTED_IDS - {"calendar_dst_business_day"}:
        fixture = load_fixture(fixture_id)
        n = len(fixture["_values"])
        for case in fixture["cases"]:
            if case["operation"] not in {
                "impute_series",
                "interpolate_series",
                "upsample_series",
            }:
                continue
            fixtures_seen.add(fixture_id)
            assert case["missing_seed"] == 1234, case["id"]
            indices = case["missing_indices"]
            assert indices == sorted(set(indices)), case["id"]
            assert all(0 <= index < n for index in indices), case["id"]
            if "expect_error" in case:
                continue
            if case["operation"] == "impute_series":
                methods.add(case["method"])
            elif case["operation"] == "interpolate_series":
                interpolate_kinds.add(case["kind"])
            else:
                upsample_kinds.add(case["kind"])
    assert fixtures_seen == EXPECTED_IDS - {"calendar_dst_business_day"}
    assert methods == {"forward_fill", "back_fill", "zero_fill"}
    assert interpolate_kinds == {
        "linear",
        "nearest",
        "previous",
        "next",
        "cubic_spline",
    }
    assert upsample_kinds == interpolate_kinds


def test_air_and_co2_fixtures_cover_granger_cases():
    # The bivariate Granger cases pair the two real series on each
    # fixture, in both directions, with explicitly recorded columns.
    for fixture_id in ("air_passengers", "mauna_loa_co2"):
        fixture = load_fixture(fixture_id)
        cases = [case for case in fixture["cases"] if case["operation"] == "granger"]
        assert len(cases) >= 2, f"{fixture_id}: expected bivariate Granger cases"
        for case in cases:
            assert case["max_lag"] >= 1
            assert len(case["x_values"]) == len(
                case.get("y_values", fixture["_values"])
            )
            assert len(case["expected"]) == 9 * case["max_lag"]
        assert {case["id"] for case in cases} >= {
            "granger_y_fixture_x_other",
            "granger_y_other_x_fixture",
        }


def test_air_and_co2_fixtures_cover_every_forecast_model():
    # Prediction cases live on these two real monthly series only
    # (strict temporal splits); the other fixtures keep the common
    # REQUIRED_OPERATIONS coverage above.
    for fixture_id in ["air_passengers", "mauna_loa_co2"]:
        fixture = load_fixture(fixture_id)
        cases = [
            case
            for case in fixture["cases"]
            if case["operation"].startswith("forecast_") and "expected" in case
        ]
        operations = {case["operation"] for case in cases}
        assert FORECAST_OPERATIONS <= operations, (
            f"{fixture_id}: missing forecast operations {FORECAST_OPERATIONS - operations}"
        )
        backtests = [case for case in cases if case["operation"] == "forecast_backtest"]
        if fixture_id == "air_passengers":
            # Every §10.3 model selectable through the backtest is pinned
            # on the real monthly fixture, in both origin modes, so a
            # dropped model (e.g. one Holt-Winters flavour) cannot leave
            # its tolerance entry dead.
            assert {case["model"] for case in backtests} == {
                "ar",
                "seasonal_naive",
                "theta",
                "ses",
                "holt",
                "holt_winters_additive",
                "holt_winters_multiplicative",
            }
            assert {case["mode"] for case in backtests} == {
                "expanding",
                "sliding",
            }
        hw_models = {
            case["model"]
            for case in cases
            if case["operation"] == "forecast_holt_winters"
        }
        assert hw_models == {"additive", "multiplicative"}, fixture_id
        for case in cases:
            if case["operation"] == "forecast_backtest":
                # Its own branch asserts the fold grid and no leakage.
                continue
            # Strict split with no leakage: fit slice + horizon is
            # exactly the held-out slice, inside the fixture data.
            assert case["train_n"] + case["horizon"] <= len(fixture["_values"]), (
                f"{fixture_id} case {case['id']}: horizon exceeds held-out slice"
            )
            assert case["train_n"] > 2 * case.get("period", 1), (
                f"{fixture_id} case {case['id']}: training slice too short"
            )


def test_air_and_co2_fixtures_cover_every_forecast_option():
    # §10.12 options coverage on both real monthly series: damped
    # trend, log and Box-Cox transforms (fixed and estimated),
    # internal preprocessing, and AIC/BIC searches with recorded
    # selected order/period (exact-selection claims).
    for fixture_id in ["air_passengers", "mauna_loa_co2"]:
        fixture = load_fixture(fixture_id)
        cases = [
            case
            for case in fixture["cases"]
            if case["operation"].endswith("_options") and "expected" in case
        ]
        assert any(case.get("damped_trend") for case in cases), fixture_id
        assert any(case.get("transform") == "log" for case in cases), fixture_id
        assert any(
            case.get("transform") == "boxcox" and "boxcox_lambda" not in case
            for case in cases
        ), f"{fixture_id}: missing estimated-Box-Cox case"
        assert any(
            case["operation"] == "forecast_ar_options"
            and case.get("criterion") == "AIC"
            and "selected_order" in case["expected"]
            for case in cases
        ), f"{fixture_id}: missing AR AIC search case"
        assert any(
            case["operation"] == "forecast_holt_winters_options"
            and case.get("criterion") in ("AIC", "BIC")
            and "selected_period" in case["expected"]
            for case in cases
        ), f"{fixture_id}: missing Holt-Winters period search case"
        assert any(
            case["operation"] == "forecast_seasonal_naive_options"
            and case.get("criterion") in ("AIC", "BIC")
            and "selected_period" in case["expected"]
            for case in cases
        ), f"{fixture_id}: missing seasonal-naive period search case"
    # Fixed-lambda Box-Cox and the preprocessed AR/SES paths live on
    # AirPassengers; both criteria appear across the two fixtures.
    air = load_fixture("air_passengers")
    air_cases = [
        case
        for case in air["cases"]
        if case["operation"].endswith("_options") and "expected" in case
    ]
    assert any(
        case.get("transform") == "boxcox" and "boxcox_lambda" in case
        for case in air_cases
    ), "missing fixed-lambda Box-Cox case"
    assert any(
        case.get("detrend") and case.get("deseasonalise") for case in air_cases
    ), "missing detrended+deseasonalised case"
    # §10.12 review regression: an AR AIC search under internal
    # scaling selects the same order 8 as the unscaled search on
    # AirPassengers (the scaled-SSR criterion would pick 5).
    assert any(
        case["operation"] == "forecast_ar_options"
        and case.get("criterion") == "AIC"
        and case.get("scale") == "standard"
        and case["expected"].get("selected_order") == 8
        for case in air_cases
    ), "missing scaled AR AIC search case"
    criteria = {
        case.get("criterion", "")
        for fixture_id in ["air_passengers", "mauna_loa_co2"]
        for case in load_fixture(fixture_id)["cases"]
        if case["operation"].endswith("_options") and "expected" in case
    }
    assert {"AIC", "BIC"} <= criteria


def test_air_and_co2_fixtures_cover_arima_family():
    # §10.13 coverage: airline-form SARIMA with prediction
    # intervals, ARIMA with exog, AR-with-exog, direct multi-step
    # AR, residual diagnostics, and (CO2) an AIC search case.
    for fixture_id in ["air_passengers", "mauna_loa_co2"]:
        fixture = load_fixture(fixture_id)
        cases = fixture["cases"]
        assert any(
            case["operation"] == "forecast_arima"
            and case.get("alpha", 0) > 0
            and case["d"] == 1
            and case.get("big_q", 0) == 1
            and "lower" in case["expected"]
            for case in cases
        ), f"{fixture_id}: missing intervalled airline ARIMA case"
        assert any(
            case["operation"] == "forecast_arima" and case.get("n_exog", 0) > 0
            for case in cases
        ), f"{fixture_id}: missing ARIMA exog case"
        assert any(
            case["operation"] == "forecast_ar_exog" and case.get("n_exog", 0) > 0
            for case in cases
        ), f"{fixture_id}: missing AR exog case"
        assert any(case["operation"] == "forecast_ar_direct" for case in cases), (
            f"{fixture_id}: missing direct AR case"
        )
        assert any(
            case["operation"] == "residual_diagnostics" and case["expected"]["df"] > 0
            for case in cases
        ), f"{fixture_id}: missing residual diagnostics case"
    co2 = load_fixture("mauna_loa_co2")
    assert any(
        case["operation"] == "forecast_arima" and case.get("criterion") == "AIC"
        for case in co2["cases"]
    ), "mauna_loa_co2: missing ARIMA search case"


def _pandas_count_rolling(values, kind, window, min_periods, reducer):
    """Full-length pandas count-rolling array (NaN where unemitted).

    Forward windows are the reversed trailing rolling (pandas has
    no forward rolling); centred is ``center=True``. The reducer is
    a name ("mean"/"std"/"min"/"max"/"median"); std uses ddof=0.
    """

    def apply(series):
        rolling = series.rolling(window=window, min_periods=min_periods)
        if reducer == "std":
            return rolling.std(ddof=0).to_numpy()
        return getattr(rolling, reducer)().to_numpy()

    if kind == "forward":
        return apply(pd.Series(values[::-1]))[::-1].copy()
    series = pd.Series(values)
    if kind == "centred":
        rolling = series.rolling(window=window, min_periods=min_periods, center=True)
        if reducer == "std":
            return rolling.std(ddof=0).to_numpy()
        return getattr(rolling, reducer)().to_numpy()
    return apply(series)


def _emitted_ranges(n, kind, window, min_periods):
    """Nominal clipped emitted ranges, written out per anchor."""
    ranges = []
    for anchor in range(n):
        if kind == "trailing_count":
            lo, hi = anchor - window + 1, anchor + 1
        elif kind == "centred":
            lo, hi = anchor - window // 2, anchor - window // 2 + window
        elif kind == "forward":
            lo, hi = anchor, anchor + window
        else:  # pragma: no cover
            raise AssertionError(f"unknown kind {kind!r}")
        lo, hi = max(lo, 0), min(hi, n)
        if hi - lo >= min_periods:
            ranges.append((anchor, lo, hi))
    return ranges


def _ewma_alpha(mode, parameter):
    if mode == "alpha":
        return float(parameter)
    if mode == "span":
        return 2.0 / (float(parameter) + 1.0)
    if mode == "halflife":
        return 1.0 - 0.5 ** (1.0 / float(parameter))
    raise AssertionError(f"unknown EWMA mode {mode!r}")  # pragma: no cover


def _ewma_weights(anchor, alpha, adjust):
    """Normalised EWMA weights over j = 0..anchor (direct formula)."""
    if anchor == 0:
        return np.array([1.0])
    decay = 1.0 - alpha
    if adjust:
        weights = np.array([decay ** (anchor - j) for j in range(anchor + 1)])
        return weights / np.sum(weights)
    weights = np.array(
        [decay**anchor] + [alpha * decay ** (anchor - j) for j in range(1, anchor + 1)]
    )
    return weights


def _stl_est(y, n, window, xs, nleft, nright, w, userw, rw):
    """One local-linear LOESS fit (NETLIB ``est``, degree 1)."""
    span = n - 1.0
    h = float(max(xs - nleft, nright - xs))
    if window > n:
        h += (window - n) // 2
    near = 0.999 * h
    close = 0.001 * h
    total = 0.0
    for j in range(nleft - 1, nright):
        w[j] = 0.0
        distance = abs(j + 1 - xs)
        if distance <= near:
            if distance <= close:
                w[j] = 1.0
            else:
                w[j] = (1.0 - (distance / h) ** 3) ** 3
            if userw:
                w[j] *= rw[j]
            total += w[j]
    if total <= 0:
        return float("nan")
    for j in range(nleft - 1, nright):
        w[j] /= total
    if h > 0:
        mean = 0.0
        for j in range(nleft - 1, nright):
            mean += w[j] * (j + 1)
        offset = xs - mean
        spread = 0.0
        for j in range(nleft - 1, nright):
            spread += w[j] * (j + 1 - mean) ** 2
        if np.sqrt(spread) > 0.001 * span:
            offset /= spread
            for j in range(nleft - 1, nright):
                w[j] *= offset * (j + 1 - mean) + 1.0
    fitted = 0.0
    for j in range(nleft - 1, nright):
        fitted += w[j] * y[j]
    return fitted


def _stl_ess(y, n, window, njump, userw, rw, ys, offset, res):
    """LOESS smooth with edges/interpolation (NETLIB ``ess``)."""
    if n < 2:
        ys[offset] = y[0]
        return
    newnj = min(njump, n - 1)
    if window >= n:
        nleft, nright = 1, n
        i = 0
        while i < n:
            ys[offset + i] = _stl_est(
                y, n, window, i + 1, nleft, nright, res, userw, rw
            )
            if np.isnan(ys[offset + i]):
                ys[offset + i] = y[i]
            i += newnj
    elif newnj == 1:
        nsh = (window + 2) // 2
        nleft, nright = 1, window
        for i in range(n):
            if i + 1 > nsh and nright != n:
                nleft += 1
                nright += 1
            ys[offset + i] = _stl_est(
                y, n, window, i + 1, nleft, nright, res, userw, rw
            )
            if np.isnan(ys[offset + i]):
                ys[offset + i] = y[i]
    else:
        nsh = (window + 1) // 2
        i = 0
        while i < n:
            if i + 1 < nsh:
                nleft, nright = 1, window
            elif i + 1 >= n - nsh + 1:
                nleft, nright = n - window + 1, n
            else:
                nleft, nright = i + 1 - nsh + 1, window + i + 1 - nsh
            ys[offset + i] = _stl_est(
                y, n, window, i + 1, nleft, nright, res, userw, rw
            )
            if np.isnan(ys[offset + i]):
                ys[offset + i] = y[i]
            i += newnj
    if newnj == 1:
        return
    i = 0
    while i < n - newnj:
        delta = (ys[offset + i + newnj] - ys[offset + i]) / newnj
        for j in range(i, i + newnj):
            ys[offset + j] = ys[offset + i] + delta * ((j + 1) - (i + 1))
        i += newnj
    k = ((n - 1) // newnj) * newnj + 1
    if k != n:
        ys[offset + n - 1] = _stl_est(y, n, window, n, nleft, nright, res, userw, rw)
        if np.isnan(ys[offset + n - 1]):
            ys[offset + n - 1] = y[n - 1]
        if k != n - 1:
            delta = (ys[offset + n - 1] - ys[offset + k - 1]) / (n - k)
            for j in range(k, n):
                ys[offset + j] = ys[offset + k - 1] + delta * ((j + 1) - k)


def _stl_ma(x, n, window, average):
    """Centred moving average with an incremental sum (NETLIB ``ma``)."""
    length = float(window)
    total = 0.0
    for i in range(window):
        total += x[i]
    average[0] = total / length
    k, m = window, 0
    for j in range(1, n - window + 1):
        total += x[k] - x[m]
        average[j] = total / length
        k += 1
        m += 1


def _stl_ss(y, n, period, window, userw, rw, season, work1, work2, work3, res):
    """Per-phase seasonal smoothing (NETLIB ``ss``)."""
    for phase in range(period):
        points = (n - (phase + 1)) // period + 1
        for i in range(points):
            work1[i] = y[i * period + phase]
        if userw:
            for i in range(points):
                work3[i] = rw[i * period + phase]
        _stl_ess(work1, points, window, 1, userw, work3, work2, 1, res)
        nright = min(window, points)
        work2[0] = _stl_est(work1, points, window, 0, 1, nright, res, userw, work3)
        if np.isnan(work2[0]):
            work2[0] = work2[1]
        nleft = max(1, points - window + 1)
        work2[points + 1] = _stl_est(
            work1, points, window, points + 1, nleft, points, res, userw, work3
        )
        if np.isnan(work2[points + 1]):
            work2[points + 1] = work2[points]
        for m in range(points + 2):
            season[m * period + phase] = work2[m]


def _stl_fts(season, work, trend, n, period):
    """Low-pass filter of the raw seasonal (NETLIB ``fts``)."""
    big = n + 2 * period
    _stl_ma(season, big, period, trend)
    _stl_ma(trend, big - period + 1, period, work)
    _stl_ma(work, big - 2 * period + 2, 3, trend)


def _stl_rwts(y, fit, rw):
    """Bisquare robustness weights from |y - fit| (NETLIB ``rwts``)."""
    n = len(y)
    for i in range(n):
        rw[i] = abs(y[i] - fit[i])
    mid = np.array([n // 2, n - n // 2 - 1])
    partitioned = np.partition(np.asarray(rw, dtype=float), mid)
    cmad = 3.0 * (partitioned[mid[0]] + partitioned[mid[1]])
    if cmad == 0:
        for i in range(n):
            rw[i] = 1.0
        return
    high = 0.999 * cmad
    low = 0.001 * cmad
    for i in range(n):
        if rw[i] <= low:
            rw[i] = 1.0
        elif rw[i] <= high:
            rw[i] = (1.0 - (rw[i] / cmad) ** 2) ** 2
        else:
            rw[i] = 0.0


def stl_reference(
    values,
    period,
    *,
    seasonal=0,
    trend=0,
    low_pass=0,
    robust=False,
    inner_iter=0,
    outer_iter=0,
):
    """Pure-Python STL (a separate port of the NETLIB algorithm).

    Deliberately not statsmodels: the generator computes the golden
    expectations with ``statsmodels.STL``, so this independent port
    (written from the published algorithm, using ``np.partition`` for
    the robust median where the Rust side sorts) checks both the
    fixture and the Rust implementation against a third code path.
    """
    y = [float(v) for v in values]
    n = len(y)
    if period < 2 or n < 2 * period:
        raise AssertionError(f"invalid STL period {period} for n={n}")
    if seasonal == 0:
        seasonal = 7
    if trend == 0:
        trend = int(np.ceil(1.5 * period / (1 - 1.5 / seasonal)))
        trend += trend % 2 == 0
    if low_pass == 0:
        low_pass = period + 1
        low_pass += low_pass % 2 == 0
    if inner_iter == 0:
        inner_iter = 2 if robust else 5
    if outer_iter == 0:
        outer_iter = 15 if robust else 0
    work = [[0.0] * (n + 2 * period) for _ in range(5)]
    season = [0.0] * n
    trend_component = [0.0] * n
    rw = [1.0] * n
    use_rw = False
    passes = 0
    while True:
        for _ in range(inner_iter):
            for i in range(n):
                work[0][i] = y[i] - trend_component[i]
            _stl_ss(
                work[0],
                n,
                period,
                seasonal,
                use_rw,
                rw,
                work[1],
                work[2],
                work[3],
                work[4],
                season,
            )
            _stl_fts(work[1], work[0], work[2], n, period)
            _stl_ess(work[2], n, low_pass, 1, False, work[3], work[0], 0, work[4])
            for i in range(n):
                season[i] = work[1][period + i] - work[0][i]
                work[0][i] = y[i] - season[i]
            _stl_ess(work[0], n, trend, 1, use_rw, rw, trend_component, 0, work[2])
        passes += 1
        if passes > outer_iter:
            break
        for i in range(n):
            work[0][i] = trend_component[i] + season[i]
        _stl_rwts(y, work[0], rw)
        use_rw = True
    return {
        "seasonal": season,
        "trend": trend_component,
        "resid": [y[i] - season[i] - trend_component[i] for i in range(n)],
    }


def mstl_reference(
    values,
    periods,
    *,
    windows=None,
    iterate=0,
    trend=0,
    low_pass=0,
    inner_iter=0,
    outer_iter=0,
):
    """Pure-Python MSTL over the independent STL port above.

    Mirrors statsmodels 0.15 ``MSTL``: per-period STL fits, adding the
    current seasonal component back before each fit and subtracting the
    new one after, ``iterate`` full cycles (forced to one for a single
    period), default seasonal windows ``7 + 4 * (i + 1)``. Returns the
    flat ``[trend, seasonal_1, ..., seasonal_k, resid]`` layout.
    """
    y = [float(value) for value in values]
    n = len(y)
    k = len(periods)
    if windows is None or len(windows) == 0:
        windows = [7 + 4 * (index + 1) for index in range(k)]
    if len(windows) != k:
        raise AssertionError(f"{len(windows)} MSTL windows for {k} periods")
    iterate = 1 if k == 1 else (2 if iterate == 0 else int(iterate))
    seasonal = [[0.0] * n for _ in range(k)]
    deseas = list(y)
    trend_component = [0.0] * n
    for _ in range(iterate):
        for index in range(k):
            deseas = [deseas[j] + seasonal[index][j] for j in range(n)]
            result = stl_reference(
                deseas,
                periods[index],
                seasonal=windows[index],
                trend=trend,
                low_pass=low_pass,
                inner_iter=inner_iter,
                outer_iter=outer_iter,
            )
            seasonal[index] = list(result["seasonal"])
            deseas = [deseas[j] - seasonal[index][j] for j in range(n)]
            trend_component = list(result["trend"])
    resid = [deseas[j] - trend_component[j] for j in range(n)]
    flat = list(trend_component)
    for index in range(k):
        flat.extend(seasonal[index])
    flat.extend(resid)
    return flat


def recompute_case(fixture_id: str, fixture: dict, case: dict) -> None:
    timestamps = fixture["_timestamps_ms"]
    values = fixture["_values"]
    context = f"{fixture_id} case {case['id']}"
    operation = case["operation"]

    if "expect_error" in case:
        recompute_error_case(fixture, case, context)
        return

    if operation == "mean":
        assert_close(float(np.mean(values)), case["expected"], context)
    elif operation == "summary":
        expected = case["expected"]
        assert expected["count"] == len(values)
        assert expected["start_ms"] == int(timestamps[0])
        assert expected["end_ms"] == int(timestamps[-1])
        assert_close(float(np.mean(values)), expected["mean"], context)
        assert_close(float(np.min(values)), expected["min"], context)
        assert_close(float(np.max(values)), expected["max"], context)
    elif operation == "count_in_window":
        lo = int(np.searchsorted(timestamps, case["start_ms"], side="left"))
        hi = int(np.searchsorted(timestamps, case["end_ms"], side="left"))
        assert case["expected"] == hi - lo, context
    elif operation == "largest_gap_ms":
        expected = 0 if len(timestamps) == 1 else int(np.max(np.diff(timestamps)))
        assert case["expected_ms"] == expected, context
    elif operation == "count_gaps_over_ms":
        assert case["expected"] == int(
            np.sum(np.diff(timestamps) > case["threshold_ms"])
        ), context
    elif operation == "rolling_mean":
        # pandas time-based rolling, closed right: (t - window, t].
        series = pandas_series(fixture)
        result = (
            series.rolling(
                window=pd.Timedelta(milliseconds=case["window_ms"]), min_periods=1
            )
            .mean()
            .to_numpy()
        )
        assert_close_list(result, case["expected"], context)
    elif operation == "downsample":
        # Restrict to [start, end) first: pandas resample alone would
        # let the final (truncated) bucket absorb samples at/after end.
        mask = (timestamps >= case["start_ms"]) & (timestamps < case["end_ms"])
        series = pandas_series(fixture).iloc[mask]
        start = pd.Timestamp(case["start_ms"], unit="ms", tz="UTC")
        end = pd.Timestamp(case["end_ms"], unit="ms", tz="UTC")
        resampled = series.resample(
            pd.Timedelta(milliseconds=case["bucket_ms"]),
            origin=start,
            closed="left",
            label="left",
        )
        grouped = getattr(resampled, case["aggregation"])()
        grouped = grouped[grouped.index < end]
        assert grouped.index[0] == start, context
        # ``asi8`` counts in the index's own resolution (pandas 3 no
        # longer normalises every DatetimeIndex to ns), so convert to
        # ns first; dividing by 10**6 then yields epoch milliseconds.
        starts = (grouped.index.as_unit("ns").asi8 // 10**6).tolist()
        assert starts == case["expected_bucket_starts_ms"], context
        assert not grouped.isna().any(), f"{context}: success case has an empty bucket"
        assert_close_list(grouped.to_numpy(), case["expected"], context)
    elif operation == "upsample_linear":
        grid = np.arange(
            case["grid_start_ms"], case["grid_end_ms"], case["grid_step_ms"]
        )
        assert grid.tolist() == case["expected_grid_ms"], context
        interpolator = interp1d(
            timestamps.astype(float),
            values,
            kind="linear",
            assume_sorted=True,
            bounds_error=True,
        )
        assert_close_list(interpolator(grid.astype(float)), case["expected"], context)
    elif operation == "descriptive_stats":
        expected = case["expected"]
        assert expected["count"] == len(values), context
        assert_close(float(np.sum(values)), expected["sum"], context)
        assert_close(float(np.min(values)), expected["min"], context)
        assert_close(float(np.max(values)), expected["max"], context)
        assert_close(float(np.mean(values)), expected["mean"], context)
        # Explicit moment options: NumPy std(ddof=case ddof), SciPy
        # skew/kurtosis(bias=False iff bias_corrected). Absent fields
        # are the defaults (ddof=0, biased).
        ddof = case.get("ddof", 0)
        bias = not case.get("bias_corrected", False)
        assert_close(float(np.std(values, ddof=ddof)), expected["std"], context)
        assert_close(
            float(scipy_stats.skew(values, bias=bias)), expected["skew"], context
        )
        assert_close(
            float(scipy_stats.kurtosis(values, bias=bias)),
            expected["kurtosis_excess"],
            context,
        )
    elif operation == "rolling_std":
        # pandas time-based rolling with ddof=0 (the contract's choice;
        # pandas defaults to the sample std ddof=1).
        series = pandas_series(fixture)
        result = (
            series.rolling(
                window=pd.Timedelta(milliseconds=case["window_ms"]), min_periods=1
            )
            .std(ddof=0)
            .to_numpy()
        )
        assert_close_list(result, case["expected"], context)
    elif operation == "acf":
        # statsmodels acf under the case's explicit options (absent
        # fields are the defaults: adjusted/fft False, no bands).
        # With alpha > 0 the expected flat layout is
        # [acf, lower, upper]; result_object=True is the 0.15
        # spelling of that return.
        alpha = case.get("alpha", 0.0)
        result = sm_acf(
            values,
            nlags=case["nlags"],
            adjusted=case.get("adjusted", False),
            fft=case.get("fft", False),
            alpha=alpha if alpha > 0 else None,
            bartlett_confint=case.get("bartlett_confint", True),
            result_object=True,
        )
        flat = [float(v) for v in result.acf]
        if alpha > 0:
            flat.extend(float(v) for v in result.confint[:, 0])
            flat.extend(float(v) for v in result.confint[:, 1])
        assert_close_list(flat, case["expected"], context)
    elif operation == "pacf":
        # statsmodels pacf under the case's explicit method/alpha
        # (absent fields are the ywadjusted/no-bands defaults).
        alpha = case.get("alpha", 0.0)
        result = sm_pacf(
            values,
            nlags=case["nlags"],
            method=case.get("method", "ywadjusted"),
            alpha=alpha if alpha > 0 else None,
            result_object=True,
        )
        flat = [float(v) for v in result.pacf]
        if alpha > 0:
            flat.extend(float(v) for v in result.confint[:, 0])
            flat.extend(float(v) for v in result.confint[:, 1])
        assert_close_list(flat, case["expected"], context)
    elif operation == "adf":
        expected = case["expected"]
        if "exog" in case:
            # Documented exog extension (statsmodels adfuller has no
            # exog parameter): independent NumPy lstsq on the
            # documented design + statsmodels MacKinnon surfaces.
            exog = np.asarray(case["exog"], dtype=float).reshape(-1, case["n_exog"])
            maxlag = case["maxlag"]
            rows, target = [], []
            for index in range(maxlag + 1, len(values)):
                row = [float(values[index - 1])]
                row += [
                    float(values[index - j] - values[index - j - 1])
                    for j in range(1, maxlag + 1)
                ]
                trend = float(index - maxlag)
                if case["regression"] in ("c", "ct", "ctt"):
                    row.append(1.0)
                if case["regression"] in ("ct", "ctt"):
                    row.append(trend)
                if case["regression"] == "ctt":
                    row.append(trend * trend)
                row += [float(v) for v in exog[index]]
                rows.append(row)
                target.append(float(values[index] - values[index - 1]))
            design = np.array(rows, dtype=float)
            outcome = np.array(target, dtype=float)
            beta, _, _, _ = np.linalg.lstsq(design, outcome, rcond=None)
            resid = outcome - design @ beta
            dof = len(outcome) - design.shape[1]
            sigma_sq = float(resid @ resid) / dof
            xtx_inv_00 = float(np.linalg.inv(design.T @ design)[0, 0])
            statistic = float(beta[0] / np.sqrt(sigma_sq * xtx_inv_00))
            crit = mackinnoncrit(1, regression=case["regression"], nobs=len(outcome))
            assert len(outcome) == expected["n_observations"], context
            assert_close(statistic, expected["statistic"], context)
            assert_close(
                float(mackinnonp(statistic, regression=case["regression"], N=1)),
                expected["p_value"],
                context,
            )
            assert_close(float(crit[0]), expected["critical_1pct"], context)
            assert_close(float(crit[1]), expected["critical_5pct"], context)
            assert_close(float(crit[2]), expected["critical_10pct"], context)
            assert int(case["maxlag"]) == expected["used_lag"], context
            return
        # result_object=True opts into the ADFullerResult return now:
        # statsmodels 0.15 deprecates the plain-tuple default (a
        # FutureWarning that becomes the default in 0.16), and the
        # result-object fields carry exactly the former tuple values.
        # The flat boundary's autolag ``maxlag=0`` is statsmodels'
        # inferred cap (``maxlag=None``); ``""``/``"none"`` is
        # statsmodels' ``autolag=None``.
        autolag_field = case.get("autolag", "")
        autolag = None if autolag_field in ("", "none") else autolag_field
        sm_maxlag = (
            None if (autolag is not None and case["maxlag"] == 0) else case["maxlag"]
        )
        adf_result = adfuller(
            values,
            maxlag=sm_maxlag,
            regression=case["regression"],
            autolag=autolag,
            result_object=True,
        )
        assert adf_result.nobs == expected["n_observations"], context
        assert adf_result.lags == expected["used_lag"], context
        assert_close(float(adf_result.statistic), expected["statistic"], context)
        assert_close(float(adf_result.pvalue), expected["p_value"], context)
        assert_close(
            float(adf_result.critical_values["1%"]),
            expected["critical_1pct"],
            context,
        )
        assert_close(
            float(adf_result.critical_values["5%"]),
            expected["critical_5pct"],
            context,
        )
        assert_close(
            float(adf_result.critical_values["10%"]),
            expected["critical_10pct"],
            context,
        )
    elif operation == "kpss":
        expected = case["expected"]
        mode = case.get("nlags_mode", "")
        nlags_arg = (
            "auto"
            if mode in ("", "auto")
            else "legacy"
            if mode == "legacy"
            else case["nlags"]
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=InterpolationWarning,
                message="The test statistic is outside of the range of p-values available in the look-up table.*",
            )
            kpss_result = sm_kpss(
                values,
                regression=case["regression"],
                nlags=nlags_arg,
                result_object=True,
            )
        assert kpss_result.lags == expected["lags"], context
        assert_close(float(kpss_result.statistic), expected["statistic"], context)
        assert_close(float(kpss_result.pvalue), expected["p_value"], context)
        assert_close(
            float(kpss_result.critical_values["10%"]),
            expected["critical_10pct"],
            context,
        )
        assert_close(
            float(kpss_result.critical_values["5%"]),
            expected["critical_5pct"],
            context,
        )
        assert_close(
            float(kpss_result.critical_values["2.5%"]),
            expected["critical_2p5pct"],
            context,
        )
        assert_close(
            float(kpss_result.critical_values["1%"]),
            expected["critical_1pct"],
            context,
        )
    elif operation == "pp":
        expected = case["expected"]
        regression = case["regression"]
        mode = case.get("lags_mode", "")
        n = len(values)
        centred = values - values.mean()
        nobs = n - 1
        pp_columns = [centred[:-1], np.ones(nobs)]
        if regression == "ct":
            pp_columns.append(np.arange(1, nobs + 1, dtype=float))
        design = np.column_stack(pp_columns)
        beta, *_ = np.linalg.lstsq(design, centred[1:], rcond=None)
        residuals = centred[1:] - design @ beta
        if mode in ("", "auto"):
            resolved = int(min(float(auto_bandwidth(residuals, kernel="ba")), n - 1))
        elif mode == "legacy":
            resolved = min(int(np.ceil(12 * (n / 100) ** 0.25)), n - 1)
        else:
            resolved = int(case["lags"])
        tau = PhillipsPerron(values, lags=resolved, trend=regression)
        rho = PhillipsPerron(values, lags=resolved, trend=regression, test_type="rho")
        assert tau.lags == expected["lags"], context
        assert_close(float(tau.stat), expected["statistic"], context)
        assert_close(float(rho.stat), expected["alpha_statistic"], context)
        assert_close(float(tau.pvalue), expected["p_value"], context)
        for key, label in (
            ("10%", "critical_10pct"),
            ("5%", "critical_5pct"),
            ("1%", "critical_1pct"),
        ):
            assert_close(
                float(tau.critical_values[key]), expected[label], f"{context} {label}"
            )
        crossing = pp_critical_2p5(
            regression,
            float(tau.critical_values["1%"]),
            float(tau.critical_values["5%"]),
        )
        assert_close(
            crossing, expected["critical_2p5pct"], f"{context} critical_2p5pct"
        )
    elif operation == "za":
        # Zivot-Andrews structural-break unit root via statsmodels
        # zivot_andrews: one up-front ADF lag selection (constant+trend
        # model) then a break regression per trimmed candidate.
        expected = case["expected"]
        statistic, p_value, critical, baselag, bpidx = sm_zivot_andrews(
            values,
            trim=case.get("trim", 0.15),
            maxlag=case["maxlag"],
            regression=case["regression"],
            autolag=case.get("autolag") or None,
        )
        assert int(baselag) == expected["used_lag"], context
        assert int(bpidx) == expected["break_index"], context
        assert_close(float(statistic), expected["statistic"], context)
        assert_close(float(p_value), expected["p_value"], context)
        for key, label in (
            ("1%", "critical_1pct"),
            ("5%", "critical_5pct"),
            ("10%", "critical_10pct"),
        ):
            assert_close(float(critical[key]), expected[label], f"{context} {label}")
    elif operation == "arch_lm":
        # Engle's ARCH-LM via statsmodels het_arch (the reference the
        # contract names); the case may carry an explicit residual series.
        series = np.asarray(case["values"], dtype=float) if "values" in case else values
        lags = case.get("lags", 0)
        lm, lm_p, f_value, f_p = het_arch(
            series,
            nlags=None if lags == 0 else lags,
            result_object=True,
        )[:4]
        expected = case["expected"]
        assert expected["lags"] == (min(10, len(series) // 5) if lags == 0 else lags), (
            context
        )
        assert_close(float(lm), expected["lm"], context)
        assert_close(float(lm_p), expected["lmpval"], context)
        assert_close(float(f_value), expected["fval"], context)
        assert_close(float(f_p), expected["fpval"], context)
    elif operation == "garch":
        # Constant-mean GARCH(1,1) from arch on the recorded series
        # (rescale=False keeps likelihood/criteria on the input scale).
        series = np.asarray(case["values"], dtype=float) if "values" in case else values
        fit = arch_model(
            series, mean="Constant", vol="GARCH", p=1, q=1, rescale=False
        ).fit(disp="off")
        forecasts = fit.forecast(
            horizon=case["horizon"], reindex=False
        ).variance.values[0]
        expected = case["expected"]
        parameters = [float(value) for value in np.asarray(fit.params)]
        for key, actual in [
            ("mu", parameters[0]),
            ("omega", parameters[1]),
            ("alpha", parameters[2]),
            ("beta", parameters[3]),
            ("persistence", parameters[2] + parameters[3]),
            ("loglikelihood", float(fit.loglikelihood)),
            ("aic", float(fit.aic)),
            ("bic", float(fit.bic)),
        ]:
            assert_close_tol(actual, expected[key], context, STATSMODELS_TOLERANCE)
        assert_close_list_tol(
            [float(value) ** 2 for value in np.asarray(fit.conditional_volatility)],
            expected["conditional_variance"],
            context,
            STATSMODELS_TOLERANCE,
        )
        assert_close_list_tol(
            [float(value) for value in forecasts],
            expected["forecasts"],
            context,
            STATSMODELS_TOLERANCE,
        )
    elif operation == "gjr_garch":
        # Constant-mean GJR-GARCH(1,1) from arch on the recorded series
        # (rescale=False keeps likelihood/criteria on the input scale).
        series = np.asarray(case["values"], dtype=float) if "values" in case else values
        fit = arch_model(
            series, mean="Constant", vol="GARCH", p=1, o=1, q=1, rescale=False
        ).fit(disp="off")
        forecasts = fit.forecast(
            horizon=case["horizon"], reindex=False
        ).variance.values[0]
        expected = case["expected"]
        parameters = [float(value) for value in np.asarray(fit.params)]
        for key, actual in [
            ("mu", parameters[0]),
            ("omega", parameters[1]),
            ("alpha", parameters[2]),
            ("gamma", parameters[3]),
            ("beta", parameters[4]),
            ("persistence", parameters[2] + parameters[4] + parameters[3] / 2.0),
            ("loglikelihood", float(fit.loglikelihood)),
            ("aic", float(fit.aic)),
            ("bic", float(fit.bic)),
        ]:
            assert_close_tol(actual, expected[key], context, STATSMODELS_TOLERANCE)
        assert_close_list_tol(
            [float(value) ** 2 for value in np.asarray(fit.conditional_volatility)],
            expected["conditional_variance"],
            context,
            STATSMODELS_TOLERANCE,
        )
        assert_close_list_tol(
            [float(value) for value in forecasts],
            expected["forecasts"],
            context,
            STATSMODELS_TOLERANCE,
        )
    elif operation == "egarch":
        # Constant-mean EGARCH(1,1) from arch on the recorded series
        # (rescale=False keeps likelihood/criteria on the input scale).
        # arch's analytic EGARCH forecast is one-step only, so the
        # multi-step reference is its seeded simulation mean, replayed
        # with the seed/path count recorded in the case.
        series = np.asarray(case["values"], dtype=float) if "values" in case else values
        fit = arch_model(
            series, mean="Constant", vol="EGARCH", p=1, o=1, q=1, rescale=False
        ).fit(disp="off")
        rng = np.random.default_rng(int(case["simulation_seed"]))
        forecasts = fit.forecast(
            horizon=case["horizon"],
            method="simulation",
            simulations=int(case["simulations"]),
            rng=rng.standard_normal,
            reindex=False,
        ).variance.values[0]
        expected = case["expected"]
        parameters = [float(value) for value in np.asarray(fit.params)]
        for key, actual in [
            ("mu", parameters[0]),
            ("omega", parameters[1]),
            ("alpha", parameters[2]),
            ("gamma", parameters[3]),
            ("beta", parameters[4]),
            ("persistence", parameters[4]),
            ("loglikelihood", float(fit.loglikelihood)),
            ("aic", float(fit.aic)),
            ("bic", float(fit.bic)),
        ]:
            assert_close_tol(actual, expected[key], context, STATSMODELS_TOLERANCE)
        assert_close_list_tol(
            [float(value) ** 2 for value in np.asarray(fit.conditional_volatility)],
            expected["conditional_variance"],
            context,
            STATSMODELS_TOLERANCE,
        )
        assert_close_list_tol(
            [float(value) for value in forecasts],
            expected["forecasts"],
            context,
            STATSMODELS_TOLERANCE,
        )
    elif operation == "granger":
        # Both columns are recorded in the case (the candidate cause and
        # sometimes the target override the fixture series); recompute
        # statsmodels' four tests per lag through a fresh call.
        y = np.asarray(case.get("y_values", values), dtype=float)
        x = np.asarray(case["x_values"], dtype=float)
        assert len(y) == len(x), context
        results = grangercausalitytests(np.column_stack([y, x]), case["max_lag"])
        granger_flat: list[float] = []
        for lag in range(1, case["max_lag"] + 1):
            tests = results[lag][0]
            granger_flat.append(float(lag))
            for key in ("ssr_ftest", "ssr_chi2test", "lrtest", "params_ftest"):
                granger_flat.extend([float(tests[key][0]), float(tests[key][1])])
        assert_close_list(granger_flat, case["expected"], context)
    elif operation == "johansen":
        # Multi-column Johansen cases embed their own flat row-major
        # matrix; statsmodels coint_johansen is the independent
        # reference for the eigenvalues, eigenvectors, statistics and
        # critical values.
        johansen_endog = np.asarray(case["endog_values"], dtype=float).reshape(
            -1, case["n_series"]
        )
        # statsmodels casts the (exactly real) complex eigenvalues
        # LAPACK returns under NumPy 2.5, which warns; record rather
        # than filter so the harness still treats every other warning
        # as an error, and assert only that known category was raised.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            johansen_result = coint_johansen(
                johansen_endog, case["det_order"], case["k_ar_diff"]
            )
        assert all(
            issubclass(entry.category, np.exceptions.ComplexWarning) for entry in caught
        ), [entry.category.__name__ for entry in caught]
        johansen_k = johansen_endog.shape[1]
        # Per-column sign pin (statsmodels only flips the whole matrix).
        johansen_evec = np.array(np.real(johansen_result.evec), dtype=float, copy=True)
        for johansen_column in range(johansen_k):
            johansen_entries = johansen_evec[:, johansen_column]
            johansen_non_zero = np.flatnonzero(johansen_entries != 0)
            if johansen_non_zero.size and johansen_entries[johansen_non_zero[0]] < 0:
                johansen_evec[:, johansen_column] = -johansen_entries
        johansen_flat = np.concatenate(
            [
                np.real(johansen_result.eig),
                johansen_evec.ravel(),
                johansen_result.lr1,
                johansen_result.lr2,
                johansen_result.cvt.ravel(),
                johansen_result.cvm.ravel(),
            ]
        )
        assert_close_list_tol(
            johansen_flat,
            np.asarray(case["expected"], dtype=float),
            context,
            STATSMODELS_TOLERANCE,
        )
    elif operation in ("vecm_fit", "vecm_forecast"):
        # Multi-column VECM cases embed their own flat row-major matrix;
        # statsmodels VECM is the independent reference for alpha, beta
        # (normalised), the short-run Gamma matrices, sigma_u, the
        # criteria derived from its log-likelihood, and the level
        # forecasts of the VECM recursion.
        vecm_endog = np.asarray(case["endog_values"], dtype=float).reshape(
            -1, case["n_series"]
        )
        vecm_n_exog = case.get("n_exog", 0)
        vecm_exog = (
            np.asarray(case["exog_values"], dtype=float).reshape(-1, vecm_n_exog)
            if vecm_n_exog
            else None
        )
        vecm_result = VECM(
            vecm_endog,
            exog=vecm_exog,
            k_ar_diff=case["k_ar_diff"],
            coint_rank=case["coint_rank"],
            deterministic=case["deterministic"],
        ).fit()
        expected = np.asarray(case["expected"], dtype=float)
        if operation == "vecm_forecast":
            vecm_future = (
                np.asarray(case["exog_future"], dtype=float).reshape(-1, vecm_n_exog)
                if vecm_n_exog
                else None
            )
            forecasts = vecm_result.predict(case["steps"], exog_fc=vecm_future)
            assert_close_list_tol(
                forecasts.ravel(), expected, context, STATSMODELS_TOLERANCE
            )
        else:
            vecm_k = vecm_endog.shape[1]
            vecm_t = vecm_result.nobs
            vecm_rank = case["coint_rank"]
            vecm_inside = vecm_result.det_coef_coint.shape[0]
            # statsmodels' det_coef stacks the deterministic terms and the
            # exogenous coefficients; this contract splits them (the exog
            # block is returned separately as exog_coefs).
            vecm_outside = vecm_result.det_coef.shape[1] - vecm_n_exog
            # The VECM results expose no information criteria; derive
            # them from the statsmodels likelihood exactly as the
            # contract defines them: ln|sigma_u| = -2/T (llf + K T/2
            # ln(2 pi) + K T/2), then ln|sigma_u| + c*m/T with the
            # reduced-rank free-parameter count m.
            vecm_llf = float(np.real(vecm_result.llf))
            vecm_log_det = -(2.0 / vecm_t) * (
                vecm_llf + vecm_k * vecm_t / 2 * np.log(2 * np.pi) + vecm_k * vecm_t / 2
            )
            vecm_free = (
                case["k_ar_diff"] * vecm_k * vecm_k
                + vecm_k * (vecm_outside + vecm_n_exog)
                + 2 * vecm_k * vecm_rank
                - vecm_rank * vecm_rank
                + vecm_inside * vecm_rank
            )
            vecm_criteria = [
                vecm_log_det + 2.0 * vecm_free / vecm_t,
                vecm_log_det + np.log(vecm_t) * vecm_free / vecm_t,
                vecm_log_det + 2.0 * np.log(np.log(vecm_t)) * vecm_free / vecm_t,
            ]
            vecm_flat = np.concatenate(
                [
                    vecm_result.beta.ravel(),
                    vecm_result.det_coef_coint.ravel(),
                    vecm_result.alpha.ravel(),
                    vecm_result.gamma.ravel(),
                    vecm_result.det_coef[:, :vecm_outside].ravel(),
                    vecm_result.exog_coefs.ravel(),
                    vecm_result.sigma_u.ravel(),
                    vecm_criteria,
                ]
            )
            assert vecm_flat.size == expected.size, context
            assert_close_list_tol(vecm_flat, expected, context, STATSMODELS_TOLERANCE)
    elif operation in ("varmax_fit", "varmax_forecast"):
        # VARMAX cases embed their own flat row-major matrix. The golden
        # values come from statsmodels VARMAX(...).fit(); refitting the
        # pinned reference here independently checks the recorded
        # parameter vector (with a positive Cholesky diagonal), its
        # standard errors, the likelihood/criteria and the forecast
        # intervals (lower/upper split out of conf_int).
        from statsmodels.tsa.statespace.varmax import VARMAX

        varmax_endog = np.asarray(case["endog_values"], dtype=float).reshape(
            -1, case["n_series"]
        )
        varmax_n_exog = case.get("n_exog", 0)
        varmax_exog = (
            np.asarray(case["exog_values"], dtype=float).reshape(-1, varmax_n_exog)
            if varmax_n_exog
            else None
        )
        with warnings.catch_warnings():
            # VARMA identification is a documented statsmodels caveat, not
            # a failure of this check.
            warnings.filterwarnings(
                "ignore",
                message="Estimation of VARMA",
                category=EstimationWarning,
            )
            varmax_model = VARMAX(
                varmax_endog,
                exog=varmax_exog,
                order=(case["ar_order"], case["ma_order"]),
                trend=case["trend"],
            )
            varmax_result = varmax_model.fit(disp=False, maxiter=3000)
        varmax_expected = case["expected"]
        if operation == "varmax_fit":
            varmax_k = varmax_endog.shape[1]
            varmax_p = case["ar_order"]
            varmax_q = case["ma_order"]
            varmax_d = len(
                {"": [], "n": [], "c": [0], "t": [1], "ct": [0, 1], "tc": [0, 1]}[
                    case["trend"]
                ]
            )
            varmax_params = np.array(varmax_result.params, dtype=float)
            varmax_offset = (
                varmax_k * varmax_d
                + varmax_p * varmax_k * varmax_k
                + varmax_q * varmax_k * varmax_k
                + varmax_n_exog * varmax_k
            )
            for varmax_column in range(varmax_k):
                varmax_diagonal = (
                    varmax_offset
                    + varmax_column * (varmax_column + 1) // 2
                    + varmax_column
                )
                if varmax_params[varmax_diagonal] < 0:
                    # Sigma = L L' is invariant under L -> L D (column
                    # flips), not under row flips.
                    for varmax_row in range(varmax_column, varmax_k):
                        varmax_params[
                            varmax_offset
                            + varmax_row * (varmax_row + 1) // 2
                            + varmax_column
                        ] *= -1
            assert_close_list_tol(
                varmax_params,
                np.asarray(varmax_expected["params"], dtype=float),
                context,
                STATSMODELS_TOLERANCE,
            )
            assert_close_list_tol(
                np.asarray(varmax_result.bse, dtype=float),
                np.asarray(varmax_expected["bse"], dtype=float),
                context,
                STATSMODELS_TOLERANCE,
            )
            for varmax_key, varmax_value in [
                ("log_likelihood", varmax_result.llf),
                ("aic", varmax_result.aic),
                ("bic", varmax_result.bic),
                ("hqic", varmax_result.hqic),
            ]:
                varmax_reference = float(varmax_expected[varmax_key])
                assert abs(float(varmax_value) - varmax_reference) <= (
                    STATSMODELS_TOLERANCE * max(1.0, abs(varmax_reference))
                ), f"{context}: {varmax_key} {varmax_value} != {varmax_reference}"
        else:
            varmax_future = (
                np.asarray(case["exog_future"], dtype=float).reshape(-1, varmax_n_exog)
                if varmax_n_exog
                else None
            )
            varmax_forecast = varmax_result.get_forecast(
                case["steps"], exog=varmax_future
            )
            varmax_interval = np.asarray(
                varmax_forecast.conf_int(case["alpha"]), dtype=float
            )
            varmax_k = varmax_endog.shape[1]
            assert_close_list_tol(
                np.asarray(varmax_forecast.predicted_mean).ravel(),
                np.asarray(varmax_expected["forecasts"], dtype=float),
                context,
                STATSMODELS_TOLERANCE,
            )
            assert_close_list_tol(
                varmax_interval[:, :varmax_k].ravel(),
                np.asarray(varmax_expected["lower"], dtype=float),
                context,
                STATSMODELS_TOLERANCE,
            )
            assert_close_list_tol(
                varmax_interval[:, varmax_k:].ravel(),
                np.asarray(varmax_expected["upper"], dtype=float),
                context,
                STATSMODELS_TOLERANCE,
            )
    elif operation.startswith("var_"):
        # Multi-column VAR cases embed their own flat row-major matrix;
        # statsmodels VAR is the independent reference for the fitted
        # coefficients (with intercept/exog rows), residuals, covariance,
        # information criteria, forecasts and orth IRF/FEVD.
        endog = np.asarray(case["endog_values"], dtype=float).reshape(
            -1, case["n_series"]
        )
        n_exog = case.get("n_exog", 0)
        exog = (
            np.asarray(case["exog_values"], dtype=float).reshape(-1, n_exog)
            if n_exog
            else None
        )
        model = VAR(endog, exog=exog)
        expected = np.asarray(case["expected"], dtype=float)
        if operation == "var_fit":
            order = case["order"]
            result = model.fit(order)
            k = endog.shape[1]
            parameters = 1 + n_exog + k * order
            flat = np.concatenate(
                [
                    result.params.ravel(),
                    result.resid.ravel(),
                    result.sigma_u.ravel(),
                    [result.aic, result.bic, result.hqic, result.fpe],
                ]
            )
            assert flat.size == parameters * k + (len(endog) - order) * k + k * k + 4
            assert_close_list_tol(flat, expected, context, STATSMODELS_TOLERANCE)
        elif operation == "var_select_order":
            selection = model.select_order(case["maxlags"])
            criteria = np.column_stack(
                [
                    np.asarray(selection.ics[key])[1:]
                    for key in ("aic", "bic", "hqic", "fpe")
                ]
            )
            flat = np.concatenate([criteria.ravel(), criteria.argmin(axis=0) + 1])
            assert_close_list_tol(flat, expected, context, STATSMODELS_TOLERANCE)
            # Selected orders are integers: exact.
            assert flat[-4:].tolist() == expected[-4:].tolist(), context
        elif operation == "var_forecast":
            order = case["order"]
            future = (
                np.asarray(case["exog_future"], dtype=float).reshape(-1, n_exog)
                if n_exog
                else None
            )
            flat = model.fit(order).forecast(
                endog[-order:], case["steps"], exog_future=future
            )
            assert_close_list_tol(
                flat.ravel(), expected, context, STATSMODELS_TOLERANCE
            )
        elif operation == "var_irf_fevd":
            periods = case["periods"]
            result = model.fit(case["order"])
            orth = result.irf(periods).orth_irfs
            decomp = result.fevd(periods).decomp
            flat = np.concatenate([orth.ravel(), decomp.ravel()])
            assert_close_list_tol(flat, expected, context, STATSMODELS_TOLERANCE)
            # FEVD shares sum to one per response/horizon.
            totals = decomp.sum(axis=2)
            assert np.allclose(totals, 1.0, atol=1e-9), context
        else:  # pragma: no cover - guarded by the fixture operation set
            raise AssertionError(f"{context}: unknown VAR operation {operation}")
    elif operation == "seasonal_decompose":
        expected = case["expected"]
        extrapolate_field = case.get("extrapolate_trend", "0")
        if extrapolate_field in ("", "0"):
            extrapolate_arg = 0
        elif extrapolate_field in ("period", "freq"):
            extrapolate_arg = extrapolate_field
        else:
            extrapolate_arg = int(extrapolate_field)
        decompose_kwargs = {
            "model": case["model"],
            "two_sided": case.get("two_sided", True),
            "extrapolate_trend": extrapolate_arg,
        }
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=FutureWarning,
                message=".*extrapolate_trend='freq'.*deprecated.*",
            )
            if case["period"] == 0:
                # Period inference: let statsmodels infer it from a
                # pandas DatetimeIndex (its own period=None path).
                with pd.option_context("future.infer_freq_returns_offset", False):
                    index = pd.DatetimeIndex(
                        pd.to_datetime(timestamps, unit="ms", utc=True)
                    )
                    series = pd.Series(values, index=index)
                    result = seasonal_decompose(series, period=None, **decompose_kwargs)
            else:
                result = seasonal_decompose(
                    values, period=case["period"], **decompose_kwargs
                )
        trend_values = np.asarray(result.trend, dtype=float)
        valid = ~np.isnan(trend_values)
        assert int(np.argmax(valid)) == expected["trend_start_index"], context
        assert_close_list(result.seasonal, expected["seasonal"], context)
        assert_close_list(trend_values[valid], expected["trend"], context)
        assert_close_list(
            np.asarray(result.resid, dtype=float)[valid], expected["resid"], context
        )
    elif operation == "stl":
        expected = case["expected"]
        result = stl_reference(
            values,
            case["period"],
            seasonal=case.get("seasonal", 0),
            trend=case.get("trend", 0),
            low_pass=case.get("low_pass", 0),
            robust=case.get("robust", False),
            inner_iter=case.get("inner_iter", 0),
            outer_iter=case.get("outer_iter", 0),
        )
        for key in ("seasonal", "trend", "resid"):
            assert_close_list(result[key], expected[key], context)
    elif operation == "mstl":
        # Cases may embed their own series (the synthetic two-period
        # one); otherwise the fixture series is decomposed.
        case_values = np.asarray(case.get("values", values), dtype=float)
        result = mstl_reference(
            case_values,
            case["periods"],
            windows=case.get("seasonal"),
            iterate=case.get("iterate", 0),
            trend=case.get("trend", 0),
            low_pass=case.get("low_pass", 0),
            inner_iter=case.get("inner_iter", 0),
            outer_iter=case.get("outer_iter", 0),
        )
        assert_close_list(result, case["expected"], context)
    elif operation == "lag_features":
        # Column-sliced lag matrix (generator walks t/lag explicitly).
        max_lag = case["max_lag"]
        matrix = np.column_stack(
            [values[max_lag - lag : len(values) - lag] for lag in range(1, max_lag + 1)]
        )
        assert_close_list(matrix.ravel(), case["expected"], context)
    elif operation == "rolling_features":
        # pandas rolling aggregates for mean/std/min/max/median;
        # polyfit (lstsq) for slope and statsmodels acf per window
        # for autocorr — all different paths from the generator's
        # direct centred formulas.
        series = pandas_series(fixture)
        timed = series.rolling(
            window=pd.Timedelta(milliseconds=case["window_ms"]), min_periods=1
        )
        means = timed.mean().to_numpy()
        stds = timed.std(ddof=0).to_numpy()
        mins = timed.min().to_numpy()
        maxs = timed.max().to_numpy()
        medians = timed.median().to_numpy()
        expected_rows: list[float] = []
        for index, anchor in enumerate(timestamps):
            lo = int(
                np.searchsorted(timestamps, anchor - case["window_ms"], side="right")
            )
            window = values[lo : index + 1]
            if len(window) < 2:
                slope = 0.0
                autocorr = 0.0
            else:
                times = (timestamps[lo : index + 1] - anchor).astype(float)
                slope = float(np.polyfit(times, window, 1)[0])
                if bool(np.all(window == window[0])):
                    autocorr = 0.0
                else:
                    autocorr = float(sm_acf(window, nlags=1, adjusted=False)[1])
            expected_rows.extend(
                [
                    float(means[index]),
                    float(stds[index]),
                    float(mins[index]),
                    float(maxs[index]),
                    float(medians[index]),
                    slope,
                    autocorr,
                ]
            )
        assert_close_list(expected_rows, case["expected"], context)
    elif operation in ("rolling_mean_window", "rolling_std_window"):
        # pandas count rolling (forward via the reversed series),
        # NaN edges dropped exactly where the contract omits them;
        # std is ddof=0, not the pandas ddof=1 default.
        reducer = "mean" if operation == "rolling_mean_window" else "std"
        full = _pandas_count_rolling(
            values, case["kind"], case["window"], case["min_periods"], reducer
        )
        emitted = [float(v) for v in full if not np.isnan(v)]
        assert_close_list(emitted, case["expected"], context)
    elif operation == "rolling_features_window":
        # Aggregates from the pandas arrays at each emitted anchor;
        # polyfit slope and statsmodels window ACF per window (the
        # generator uses direct centred formulas instead).
        columns = {
            name: _pandas_count_rolling(
                values, case["kind"], case["window"], case["min_periods"], name
            )
            for name in ("mean", "std", "min", "max", "median")
        }
        feature_rows: list[float] = []
        for anchor, lo, hi in _emitted_ranges(
            len(values), case["kind"], case["window"], case["min_periods"]
        ):
            window = values[lo:hi]
            if len(window) < 2:
                slope = 0.0
                autocorr = 0.0
            else:
                times = (timestamps[lo:hi] - timestamps[hi - 1]).astype(float)
                slope = float(np.polyfit(times, window, 1)[0])
                if bool(np.all(window == window[0])):
                    autocorr = 0.0
                else:
                    autocorr = float(sm_acf(window, nlags=1, adjusted=False)[1])
            feature_rows.extend(
                [
                    float(columns["mean"][anchor]),
                    float(columns["std"][anchor]),
                    float(columns["min"][anchor]),
                    float(columns["max"][anchor]),
                    float(columns["median"][anchor]),
                    slope,
                    autocorr,
                ]
            )
        assert_close_list(feature_rows, case["expected"], context)
    elif operation == "ewma":
        # Direct normalised-weight formula (the generator uses
        # pandas ewm; Rust uses convex recurrences).
        alpha = _ewma_alpha(case["mode"], case["parameter"])
        direct = [
            float(np.dot(_ewma_weights(t, alpha, case["adjust"]), values[: t + 1]))
            for t in range(len(values))
        ]
        assert_close_list(direct, case["expected"], context)
    elif operation == "ewma_std":
        # Direct bias-corrected weighted variance around the direct
        # weighted mean; index 0 is the contract's 0.0 (pandas NaN).
        alpha = _ewma_alpha(case["mode"], case["parameter"])
        direct_std = [0.0]
        for t in range(1, len(values)):
            weights = _ewma_weights(t, alpha, case["adjust"])
            mean = float(np.dot(weights, values[: t + 1]))
            var_pop = float(np.dot(weights, (values[: t + 1] - mean) ** 2))
            direct_std.append(
                float(np.sqrt(var_pop / (1.0 - np.dot(weights, weights))))
            )
        assert_close_list(direct_std, case["expected"], context)
    elif operation == "differenced":
        result = pd.Series(values).diff(periods=case["lag"]).dropna().to_numpy()
        assert_close_list(result, case["expected"], context)
    elif operation == "dominant_fft":
        expected = case["expected"]
        n = len(values)
        # scipy.fft.rfft vs the generator's NumPy rfft.
        powers = np.abs(scipy_rfft(values - np.mean(values))) ** 2
        bin_index = 1 + int(np.argmax(powers[1:]))
        assert bin_index == expected["bin"], context
        assert_close(n / bin_index, expected["period"], context)
        assert_close(float(powers[bin_index]), expected["power"], context)
        assert_close(bin_index / n, expected["frequency"], context)
    elif operation == "lag_lead_features":
        # Explicit-offset walks (generator uses the same loops; this
        # recomputation slices columns from the series instead).
        lags = case["lags"]
        leads = case["leads"]
        max_lag = max(lags, default=0)
        max_lead = max(leads, default=0)
        offset_columns = [
            values[max_lag - lag : len(values) - max_lead - lag] for lag in lags
        ] + [values[max_lag + lead : len(values) - max_lead + lead] for lead in leads]
        matrix = np.column_stack(offset_columns)
        assert_close_list(matrix.ravel(), case["expected"], context)
    elif operation == "calendar_features":
        expected_calendar = calendar_features_reference(
            timestamps, case["features"], case.get("zone", "UTC")
        )
        assert_close_list(expected_calendar, case["expected"], context)
    elif operation == "scale_matrix":
        # Lag matrix built by column slicing (independent of the
        # generator's reshape), scaler fitted on the first fit_rows.
        source_max_lag = case["source_max_lag"]
        matrix = np.column_stack(
            [
                values[source_max_lag - lag : len(values) - lag]
                for lag in range(1, source_max_lag + 1)
            ]
        )
        fit_rows = case["fit_rows"]
        scaler = StandardScaler() if case["method"] == "standard" else MinMaxScaler()
        transformed = scaler.fit(matrix[:fit_rows]).transform(matrix)
        assert_close_list(transformed.ravel(), case["expected"], context)
    elif operation == "one_hot_encode":
        flat = calendar_features_reference(timestamps, case["calendar_features"], "UTC")
        matrix = np.asarray(flat, dtype=float).reshape(-1, case["n_features"])
        fit_rows = case["fit_rows"]
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="error")
        encoded = encoder.fit(matrix[:fit_rows]).transform(matrix)
        assert_close_list(np.asarray(encoded).ravel(), case["expected"], context)
    elif operation == "rolling_features_selected":
        # pandas timed rolling for the aggregates; polyfit/statsmodels
        # ACF per window for slope/autocorr (as the rolling_features
        # arm), then the caller's column subset in caller order.
        series = pandas_series(fixture)
        timed = series.rolling(
            window=pd.Timedelta(milliseconds=case["window_ms"]), min_periods=1
        )
        wanted = [token.strip() for token in case["columns"].split(",")]
        selected_columns: dict[str, list[float]] = {}
        if "mean" in wanted:
            selected_columns["mean"] = [float(v) for v in timed.mean().to_numpy()]
        if "std" in wanted:
            selected_columns["std"] = [float(v) for v in timed.std(ddof=0).to_numpy()]
        if "min" in wanted:
            selected_columns["min"] = [float(v) for v in timed.min().to_numpy()]
        if "max" in wanted:
            selected_columns["max"] = [float(v) for v in timed.max().to_numpy()]
        if "median" in wanted:
            selected_columns["median"] = [float(v) for v in timed.median().to_numpy()]
        if "slope" in wanted or "autocorr_lag1" in wanted:
            slopes: list[float] = []
            autocorrs: list[float] = []
            for index, anchor in enumerate(timestamps):
                lo = int(
                    np.searchsorted(
                        timestamps, anchor - case["window_ms"], side="right"
                    )
                )
                slope, autocorr = _window_slope_autocorr(
                    (timestamps[lo : index + 1] - anchor).astype(float),
                    values[lo : index + 1],
                )
                slopes.append(slope)
                autocorrs.append(autocorr)
            selected_columns["slope"] = slopes
            selected_columns["autocorr_lag1"] = autocorrs
        selected_rows: list[float] = []
        for index in range(len(values)):
            for name in wanted:
                selected_rows.append(selected_columns[name][index])
        assert_close_list(selected_rows, case["expected"], context)
    elif operation == "rolling_features_window_selected":
        wanted = [token.strip() for token in case["columns"].split(",")]
        aggregates = {
            name: _pandas_count_rolling(
                values, case["kind"], case["window"], case["min_periods"], name
            )
            for name in ("mean", "std", "min", "max", "median")
            if name in wanted
        }
        selected_rows = []
        for anchor, lo, hi in _emitted_ranges(
            len(values), case["kind"], case["window"], case["min_periods"]
        ):
            slope, autocorr = _window_slope_autocorr(
                (timestamps[lo:hi] - timestamps[hi - 1]).astype(float), values[lo:hi]
            )
            extra = {"slope": slope, "autocorr_lag1": autocorr}
            for name in wanted:
                if name in extra:
                    selected_rows.append(extra[name])
                else:
                    selected_rows.append(float(aggregates[name][anchor]))
        assert_close_list(selected_rows, case["expected"], context)
    elif operation == "welch_psd":
        expected = case["expected"]
        frequencies, psd = scipy_welch(
            values,
            fs=float(case["fs"]),
            window=case["window"],
            nperseg=int(case["nperseg"]),
            noverlap=int(case["noverlap"]),
            nfft=int(case["nperseg"]),
            detrend="constant",
            scaling=case["scaling"],
            average="mean",
        )
        if case.get("normalised", False):
            psd = psd / float(np.sum(psd))
        assert_close_list(
            frequencies, expected["frequencies"], f"{context} frequencies"
        )
        assert_close_list(psd, expected["psd"], f"{context} psd")
    elif operation == "spectrogram":
        expected = case["expected"]
        frequencies, times, sxx = scipy_spectrogram(
            values,
            fs=float(case["fs"]),
            window=case["window"],
            nperseg=int(case["nperseg"]),
            noverlap=int(case["noverlap"]),
            nfft=int(case["nperseg"]),
            detrend="constant",
            scaling=case["scaling"],
        )
        if case.get("normalised", False):
            sxx = sxx / np.sum(sxx, axis=0, keepdims=True)
        assert_close_list(
            frequencies, expected["frequencies"], f"{context} frequencies"
        )
        assert_close_list(times, expected["times"], f"{context} times")
        assert_close_list(sxx.ravel(), expected["sxx"], f"{context} sxx")
    elif operation == "dominant_windowed_fft":
        expected = case["expected"]
        n = len(values)
        window_values = scipy_get_window(case["window"], n)
        spectrum = scipy_rfft((values - np.mean(values)) * window_values)
        powers = np.abs(spectrum) ** 2
        searched = powers[1 : n // 2 + 1]
        bin_index = 1 + int(np.argmax(searched))
        assert bin_index == expected["bin"], context
        power = (
            float(searched[bin_index - 1] / np.sum(searched))
            if case.get("normalised", False)
            else float(powers[bin_index])
        )
        assert_close(power, expected["power"], context)
        assert_close(float(np.angle(spectrum[bin_index])), expected["phase"], context)
        assert_close(
            float(searched[bin_index - 1] / np.sum(searched)),
            expected["normalised_power"],
            context,
        )
    elif operation == "lomb_scargle":
        expected = case["expected"]
        case_timestamps = timestamps
        case_values = values
        if "sample_indices" in case:
            indices = np.asarray(case["sample_indices"], dtype=int)
            case_timestamps = timestamps[indices]
            case_values = values[indices]
        x = (case_timestamps - case_timestamps[0]).astype(np.float64) / 1000.0
        if case["frequencies"]:
            frequencies = np.asarray(case["frequencies"], dtype=np.float64)
        else:
            start = float(case["frequency_start"])
            end = float(case["frequency_end"])
            step = float(case["frequency_step"])
            count = int(np.ceil((end - start) / step))
            frequencies = np.asarray(
                [start + index * step for index in range(count)], dtype=np.float64
            )
        powers = scipy_lombscargle(
            x, case_values, frequencies, normalize=case.get("normalised", False)
        )
        assert_close_list(frequencies, expected["frequencies"], context)
        assert_close_list(powers, expected["powers"], context)
        peak = int(np.argmax(powers))
        assert_close(float(frequencies[peak]), expected["peak_frequency"], context)
        assert_close(float(powers[peak]), expected["peak_power"], context)
    elif operation == "feature_selection":
        expected = case["expected"]
        max_lag = case["max_lag"]
        matrix = np.column_stack(
            [values[max_lag - lag : len(values) - lag] for lag in range(1, max_lag + 1)]
        )
        target = values[max_lag:]
        method = case["method"]
        if method == "pearson":
            scores = [
                float(scipy_stats.pearsonr(matrix[:, j], target).statistic)
                for j in range(max_lag)
            ]
            criterion = [abs(score) for score in scores]
        elif method == "spearman":
            scores = [
                float(scipy_stats.spearmanr(matrix[:, j], target).statistic)
                for j in range(max_lag)
            ]
            criterion = [abs(score) for score in scores]
        elif method == "f_regression":
            scores = [float(v) for v in f_regression(matrix, target)[0]]
            criterion = list(scores)
            # The ranking prefix is SelectKBest(f_regression, k=1)'s
            # support (unique maxima on these fixtures, wide margins).
            selector = SelectKBest(f_regression, k=1).fit(matrix, target)
            assert np.where(selector.get_support())[0].tolist() == [
                int(np.argmax(criterion))
            ], context
        elif method == "mutual_info":
            scores = [
                float(v)
                for v in mutual_info_regression(
                    matrix, target, n_neighbors=3, random_state=42
                )
            ]
            criterion = list(scores)
        else:  # pragma: no cover
            raise AssertionError(f"{context}: unknown method {method!r}")
        assert_close_list(scores, expected["scores"], context)
        ranking = sorted(range(max_lag), key=lambda j: (-criterion[j], j))
        assert ranking == expected["ranking"], context
    elif operation == "rfe":
        expected = case["expected"]
        max_lag = case["max_lag"]
        matrix = np.column_stack(
            [values[max_lag - lag : len(values) - lag] for lag in range(1, max_lag + 1)]
        )
        target = values[max_lag:]
        selector = RFE(
            LinearRegression(), n_features_to_select=int(case["k"]), step=1
        ).fit(matrix, target)
        assert [int(rank) for rank in selector.ranking_] == expected["ranking"], context
        assert [int(flag) for flag in selector.support_] == expected["support"], context
        # The recorded mask is exactly the rank-1 prefix, so a fixture can
        # never claim support inconsistent with its ranking.
        assert expected["support"] == [
            1 if rank == 1 else 0 for rank in expected["ranking"]
        ], context
    elif operation == "calendar_sine":
        expected_sine = calendar_sine_reference(
            timestamps, case["period"], case.get("zone", "UTC")
        )
        assert_close_list(expected_sine, case["expected"], context)
    elif operation == "multi_feature_selection":
        # Stored aligned entries scored with SciPy/scikit-learn
        # directly (the generator path shares the formulas, this
        # recomputation builds the candidate matrix from the stored
        # columns independently).
        expected_multi = case["expected"]
        series_columns = [np.asarray(column, dtype=float) for column in case["series"]]
        target_index = int(case["target_index"])
        candidates = [j for j in range(len(series_columns)) if j != target_index]
        matrix = np.column_stack([series_columns[j] for j in candidates])
        target_values = series_columns[target_index]
        method = case["method"]
        if method == "pearson":
            scores = [
                float(scipy_stats.pearsonr(matrix[:, j], target_values).statistic)
                for j in range(len(candidates))
            ]
            criterion = [abs(score) for score in scores]
        elif method == "spearman":
            scores = [
                float(scipy_stats.spearmanr(matrix[:, j], target_values).statistic)
                for j in range(len(candidates))
            ]
            criterion = [abs(score) for score in scores]
        elif method == "f_regression":
            scores = [float(v) for v in f_regression(matrix, target_values)[0]]
            criterion = list(scores)
        elif method == "mutual_info":
            scores = [
                float(v)
                for v in mutual_info_regression(
                    matrix, target_values, n_neighbors=3, random_state=42
                )
            ]
            criterion = list(scores)
        else:  # pragma: no cover
            raise AssertionError(f"{context}: unknown method {method!r}")
        assert_close_list(scores, expected_multi["scores"], context)
        ranking = sorted(
            range(len(candidates)), key=lambda j: (-criterion[j], candidates[j])
        )
        assert [candidates[j] for j in ranking] == expected_multi["ranking"], context
    elif operation == "infer_frequency":
        zone = case.get("zone", "UTC")
        with pd.option_context("future.infer_freq_returns_offset", False):
            index = pd.DatetimeIndex(pd.to_datetime(timestamps, unit="ms", utc=True))
            if zone != "UTC":
                index = index.tz_convert(zone)
            inferred = index.inferred_freq
        assert case["expected"] == (None if inferred is None else str(inferred)), (
            context
        )
    elif operation == "has_regular_grid":
        zone = case.get("zone", "UTC")
        with pd.option_context("future.infer_freq_returns_offset", False):
            index = pd.DatetimeIndex(pd.to_datetime(timestamps, unit="ms", utc=True))
            if zone != "UTC":
                index = index.tz_convert(zone)
            inferred = index.inferred_freq
        assert case["expected"] == (1 if inferred is not None else 0), context
    elif operation == "iso_to_epoch_ms":
        stamp = pd.Timestamp(case["text"])
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        assert case["expected_ms"] == int(stamp.timestamp() * 1000), context
    elif operation == "zoned_to_epoch_ms":
        stamp = pd.Timestamp(case["text"]).tz_localize(case["zone"])
        assert case["expected_ms"] == int(stamp.timestamp() * 1000), context
    elif operation == "epoch_to_iso":
        stamp = pd.to_datetime(case["timestamp_ms"], unit="ms", utc=True).tz_convert(
            case["zone"]
        )
        assert case["expected"] == stamp.isoformat(), context
    elif operation == "business_day_grid":
        zone = case["zone"]
        start = pd.to_datetime(case["start_ms"], unit="ms", utc=True).tz_convert(zone)
        end = pd.to_datetime(case["end_ms"], unit="ms", utc=True).tz_convert(zone)
        expected = [
            int(stamp.timestamp() * 1000)
            for stamp in pd.bdate_range(start, end)
            if case["start_ms"] <= int(stamp.timestamp() * 1000) < case["end_ms"]
        ]
        assert case["expected_ms"] == expected, context
    elif operation == "resample_inferred":
        zone = case["zone"]
        with pd.option_context("future.infer_freq_returns_offset", False):
            index = pd.DatetimeIndex(
                pd.to_datetime(timestamps, unit="ms", utc=True)
            ).tz_convert(zone)
            inferred = index.inferred_freq
        assert inferred is not None, context
        grid_index = pd.date_range(index[0], index[-1], freq=str(inferred))
        grid_ms = [int(stamp.timestamp() * 1000) for stamp in grid_index]
        assert case["expected_grid_ms"] == grid_ms, context
        if case["mode"] == "interpolate":
            expected_values = np.interp(grid_ms, timestamps, values)
        else:
            offset = pd.tseries.frequencies.to_offset(str(inferred))
            boundaries = grid_ms + [int((grid_index[-1] + offset).timestamp() * 1000)]
            expected_values = []
            for bucket in range(len(grid_ms)):
                lo = int(np.searchsorted(timestamps, boundaries[bucket], side="left"))
                hi = int(
                    np.searchsorted(timestamps, boundaries[bucket + 1], side="left")
                )
                expected_values.append(float(np.mean(values[lo:hi])))
        assert_close_list(expected_values, case["expected"], context)
    elif operation == "sort_series":
        series = series_from_ms(case["input_timestamps_ms"], case["input_values"])
        ordered = series.sort_index(
            kind="stable", ascending=(case["direction"] == "ascending")
        )
        assert ms_index_list(ordered.index) == case["expected_timestamps_ms"], context
        assert_close_list(ordered.to_numpy(), case["expected"], context)
    elif operation == "deduplicate_series":
        series = series_from_ms(case["input_timestamps_ms"], case["input_values"])
        ordered = series.sort_index(kind="stable")
        aggregated = getattr(ordered.groupby(level=0), case["policy"])()
        assert ms_index_list(aggregated.index) == case["expected_timestamps_ms"], (
            context
        )
        assert_close_list(aggregated.to_numpy(), case["expected"], context)
    elif operation == "concat_series":
        combined = pd.concat(case_series_list(fixture, case))
        assert ms_index_list(combined.index) == case["expected_timestamps_ms"], context
        assert_close_list(combined.to_numpy(), case["expected"], context)
    elif operation == "merge_series":
        series_list = case_series_list(fixture, case)
        frame = aligned_frame(
            series_list,
            join_index(series_list, case["join_mode"]),
            case["missing_policy"],
        )
        assert_frame_matches(frame, case, context)
    elif operation == "align_series":
        series_list = case_series_list(fixture, case)
        grid = series_from_ms(
            case["grid_timestamps_ms"], np.zeros(len(case["grid_timestamps_ms"]))
        ).index
        frame = aligned_frame(series_list, grid, case["missing_policy"])
        assert_frame_matches(frame, case, context)
    elif operation == "align_inferred_series":
        series_list = case_series_list(fixture, case)
        pooled = join_index(series_list, "outer")
        with pd.option_context("future.infer_freq_returns_offset", False):
            inferred = pooled.inferred_freq
        assert inferred is not None, context
        grid = pd.date_range(pooled[0], pooled[-1], freq=str(inferred))
        frame = aligned_frame(series_list, grid, case["missing_policy"])
        assert_frame_matches(frame, case, context)
    elif operation == "impute_series":
        # pandas fillna references on the seeded masked series.
        series = pd.Series(masked_values(fixture, case))
        if case["method"] == "forward_fill":
            result = series.ffill()
        elif case["method"] == "back_fill":
            result = series.bfill()
        else:
            result = series.fillna(0.0)
        assert_close_list(result.to_numpy(), case["expected"], context)
    elif operation == "interpolate_series":
        # SciPy interp1d kinds / CubicSpline over the observed
        # samples (time-weighted; pandas `interpolate` is the
        # positional deviation documented in the contract).
        observed_ts, observed_values = observed_arrays(fixture, case)
        result = reference_kind_values(
            case["kind"], observed_ts, observed_values, timestamps
        )
        assert_close_list(result, case["expected"], context)
    elif operation == "upsample_series":
        observed_ts, observed_values = observed_arrays(fixture, case)
        grid = np.arange(
            case["grid_start_ms"], case["grid_end_ms"], case["grid_step_ms"]
        )
        assert grid.tolist() == case["expected_grid_ms"], context
        result = reference_kind_values(case["kind"], observed_ts, observed_values, grid)
        assert_close_list(result, case["expected"], context)
    elif operation == "residual_diagnostics":
        # §10.13: ACF (adjusted=False) + Ljung-Box via statsmodels
        # on the recorded residuals; df = max_lag - model_df.
        residuals = np.asarray(case["residuals"], dtype=float)
        expected = case["expected"]
        assert_close_list(
            sm_acf(residuals, nlags=case["max_lag"], fft=False)[1:],
            expected["acf"],
            context,
        )
        lb = acorr_ljungbox(
            residuals,
            lags=[case["max_lag"]],
            model_df=case["model_df"],
            return_df=True,
        )
        assert_close(float(lb.iloc[0, 0]), expected["lb_stat"], context)
        assert_close(float(lb.iloc[0, 1]), expected["lb_pvalue"], context)
        assert case["max_lag"] - case["model_df"] == expected["df"], context
    elif operation == "forecast_backtest":
        # Rolling-origin backtest: origins from TimeSeriesSplit in the
        # documented equivalent configuration, each fold refit on its
        # own training slice only, scored against the held-out targets.
        horizon = int(case["horizon"])
        initial_train = int(case["initial_train"])
        step = int(case["step"])
        mode = case["mode"]
        model = case["model"]
        period = int(case["period"])
        order = int(case["order"])
        expected = case["expected"]
        forecast_tol = float(
            case.get("forecast_relative_tolerance", RECOMPUTE_TOLERANCE)
        )
        metric_tol = float(case.get("metric_relative_tolerance", RECOMPUTE_TOLERANCE))
        assert step == horizon, context
        n_splits = (len(values) - initial_train) // horizon
        splitter = TimeSeriesSplit(
            n_splits=n_splits,
            test_size=horizon,
            max_train_size=initial_train if mode == "sliding" else None,
        )
        origins = []
        one_step_forecasts = []
        h_step_forecasts = []
        for train_index, test_index in splitter.split(values):
            origin = int(test_index[0])
            assert int(train_index[-1]) + 1 == origin, context
            assert max(train_index) < origin, context  # no leakage
            origins.append(origin)
            train = values[train_index]
            if model == "seasonal_naive":
                forecasts = [
                    float(train[-period + (h % period)]) for h in range(horizon)
                ]
            elif model == "ar":
                autoreg = AutoReg(train, lags=order, trend="c").fit()
                forecasts = [
                    float(v) for v in np.asarray(autoreg.forecast(horizon), dtype=float)
                ]
            elif model == "theta":
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        category=ConvergenceWarning,
                        message="Optimization failed to converge.*",
                    )
                    theta_results = ThetaModel(
                        train, period=period, deseasonalize=True, use_test=False
                    ).fit()
                forecasts = [
                    float(v)
                    for v in np.asarray(theta_results.forecast(horizon), dtype=float)
                ]
            elif model in (
                "ses",
                "holt",
                "holt_winters_additive",
                "holt_winters_multiplicative",
            ):
                seasonal = {
                    "holt_winters_additive": "add",
                    "holt_winters_multiplicative": "mul",
                }.get(model)
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        category=ConvergenceWarning,
                        message="Optimization failed to converge.*",
                    )
                    smoother_fit = ExponentialSmoothing(
                        train,
                        trend=None if model == "ses" else "add",
                        seasonal=seasonal,
                        seasonal_periods=(period if seasonal is not None else None),
                        initialization_method="heuristic",
                    ).fit(optimized=True)
                forecasts = [
                    float(v)
                    for v in np.asarray(smoother_fit.forecast(horizon), dtype=float)
                ]
            else:  # pragma: no cover
                raise AssertionError(f"unknown backtest model {model}")
            one_step_forecasts.append(forecasts[0])
            h_step_forecasts.append(forecasts[-1])
        assert origins == expected["origins"], context
        assert_close_list_tol(
            one_step_forecasts,
            expected["one_step_forecasts"],
            f"{context} one-step forecasts",
            forecast_tol,
        )
        assert_close_list_tol(
            h_step_forecasts,
            expected["h_step_forecasts"],
            f"{context} h-step forecasts",
            forecast_tol,
        )
        one_step_errors = [
            float(values[origin]) - forecast
            for origin, forecast in zip(origins, one_step_forecasts, strict=True)
        ]
        h_step_errors = [
            float(values[origin + horizon - 1]) - forecast
            for origin, forecast in zip(origins, h_step_forecasts, strict=True)
        ]
        # Errors are differences of actual and forecast: judge their
        # agreement on the forecast's scale, not the error's own.
        for label, got_errors, want_errors, scale_forecasts in [
            (
                "one-step errors",
                one_step_errors,
                expected["one_step_errors"],
                one_step_forecasts,
            ),
            (
                "h-step errors",
                h_step_errors,
                expected["h_step_errors"],
                h_step_forecasts,
            ),
        ]:
            for index, (got, want, scale) in enumerate(
                zip(got_errors, want_errors, scale_forecasts, strict=True)
            ):
                allowed = forecast_tol * abs(scale) + 1e-12
                assert abs(got - want) <= allowed, (
                    f"{context} {label}[{index}]: {got!r} differs from "
                    f"fixture {want!r} by more than {forecast_tol} of {scale}"
                )
        actuals = []
        for origin in origins:
            actuals.extend([float(values[origin]), float(values[origin + horizon - 1])])
        pooled_errors = []
        for one_error, h_error in zip(one_step_errors, h_step_errors, strict=True):
            pooled_errors.extend([one_error, h_error])
        errors = np.asarray(pooled_errors, dtype=float)
        actual_scale = float(np.mean(np.abs(np.asarray(actuals, dtype=float))))
        mae = float(np.mean(np.abs(errors)))
        rmse = float(np.sqrt(np.mean(errors * errors)))
        mape = float(100.0 * np.mean(np.abs(errors / np.asarray(actuals))))
        metric_abs = metric_tol * actual_scale + 1e-12
        assert abs(mae - expected["mae"]) <= metric_abs, (
            f"{context} mae: {mae!r} differs from fixture {expected['mae']!r}"
        )
        assert abs(rmse - expected["rmse"]) <= metric_abs, (
            f"{context} rmse: {rmse!r} differs from fixture {expected['rmse']!r}"
        )
        # MAPE is a percentage: with a documented forecast tolerance it
        # is judged in percentage points (a small pooled MAPE is
        # unstable when the reference's one-step/h-step errors cancel).
        if "forecast_relative_tolerance" in case:
            mape_allowed = 100.0 * forecast_tol + 1e-12
        else:
            mape_allowed = metric_tol * abs(expected["mape"]) + 1e-12
        assert abs(mape - expected["mape"]) <= mape_allowed, (
            f"{context} mape: {mape!r} differs from fixture {expected['mape']!r}"
        )
    elif operation.startswith("forecast_"):
        # Strict temporal split: every fit below sees the training
        # slice only; the held-out slice is used solely to recompute
        # the recorded test metrics from the reference forecasts.
        train_n = case["train_n"]
        horizon = case["horizon"]
        train = values[:train_n]
        test = values[train_n : train_n + horizon]
        assert len(test) == horizon, context
        expected = case["expected"]
        if operation == "forecast_seasonal_naive":
            period = case["period"]
            forecasts = [
                float(train[-period + (step % period)]) for step in range(horizon)
            ]
            assert_close_list(forecasts, expected["forecasts"], context)
            assert_metrics_close(
                metric_dict(train[period:], train[:-period]),
                expected,
                context,
                RECOMPUTE_TOLERANCE,
            )
            assert_metrics_close(
                metric_dict(test, forecasts),
                case["test_metrics"],
                context,
                RECOMPUTE_TOLERANCE,
            )
        elif operation == "forecast_ar":
            order = case["order"]
            with warnings.catch_warnings():
                # Only ARIMA's maximum-likelihood optimiser may
                # legitimately stop short of strict convergence.
                # statsmodels 0.15's default statespace MLE (no exog,
                # gls unused on this path) emits ConvergenceWarning
                # "Maximum Likelihood optimization failed to
                # converge. Check mle_retvals" -- that exact message,
                # not ExponentialSmoothing's "Optimization failed to
                # converge..." wording; the GLS estimator's message
                # is scoped too for that estimator path. AutoReg's
                # OLS emits no warning on these fits. The assertions
                # below still pin the fitted values/forecasts
                # (tightly for AutoReg, by bounds for ARIMA), so
                # those specific warnings are not failures -- every
                # other warning must surface (pytest's
                # filterwarnings=error turns it into a test error).
                warnings.filterwarnings(
                    "ignore",
                    category=ConvergenceWarning,
                    message="Maximum Likelihood optimization failed to converge.*",
                )
                warnings.filterwarnings(
                    "ignore",
                    category=ConvergenceWarning,
                    message="Feasible GLS failed to converge.*",
                )
                # Conditional OLS via AutoReg (pinv path) vs the
                # generator's lstsq reference: independent solvers,
                # same estimator, tight tolerance.
                autoreg = AutoReg(train, lags=order, trend="c").fit()
                fitted = np.asarray(autoreg.fittedvalues, dtype=float)
                ar_forecasts = np.asarray(autoreg.forecast(horizon), dtype=float)
                # ARIMA(p, 0, 0) by Kalman-filter maximum likelihood
                # is a different estimator (diffuse initialisation,
                # likelihood over all observations): only loose
                # metric/forecast comparability is expected.
                arima = ARIMA(train, order=(order, 0, 0), trend="c").fit()
                arima_fitted = np.asarray(arima.fittedvalues, dtype=float)[order:]
                arima_forecasts = np.asarray(arima.forecast(horizon), dtype=float)
            assert_close_list(ar_forecasts, expected["forecasts"], context)
            assert_metrics_close(
                metric_dict(train[order:], fitted),
                expected,
                context,
                RECOMPUTE_TOLERANCE,
            )
            assert_metrics_close(
                metric_dict(test, ar_forecasts),
                case["test_metrics"],
                context,
                RECOMPUTE_TOLERANCE,
            )
            arima_rmse = metric_dict(train[order:], arima_fitted)["rmse"]
            assert expected["rmse"] <= 1.10 * arima_rmse, (
                f"{context}: OLS train RMSE {expected['rmse']} is more than "
                f"10% above ARIMA({order},0,0) RMSE {arima_rmse}"
            )
            max_rel = float(
                np.max(np.abs(ar_forecasts - arima_forecasts) / np.abs(arima_forecasts))
            )
            # `ar_forecasts` here is AutoReg's; compare the fixture
            # forecasts against ARIMA with the documented 15% bound.
            fixture_max_rel = float(
                np.max(
                    np.abs(
                        np.asarray(expected["forecasts"], dtype=float) - arima_forecasts
                    )
                    / np.abs(arima_forecasts)
                )
            )
            assert fixture_max_rel <= 0.15, (
                f"{context}: max forecast deviation from ARIMA is "
                f"{fixture_max_rel:.3f} (AutoReg path {max_rel:.3f}), bound 0.15"
            )
        elif operation == "forecast_theta":
            # Theta model: statsmodels ThetaModel (no ACF seasonality
            # test; the explicit deseasonalize flag decides), then the
            # fitted-window metrics through the public
            # ExponentialSmoothing API at the fitted alpha (the
            # generator recurses by hand instead).
            period = case["period"]
            deseasonalize = case["deseasonalize"]
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=ConvergenceWarning,
                    message="Optimization failed to converge.*",
                )
                theta_model = ThetaModel(
                    train,
                    period=period,
                    deseasonalize=deseasonalize,
                    use_test=False,
                )
                theta_results = theta_model.fit()
            theta_forecasts = np.asarray(theta_results.forecast(horizon), dtype=float)
            assert_close_list(theta_forecasts, expected["forecasts"], context)
            alpha = float(theta_results.params["alpha"])
            multiplicative = theta_model.method.startswith("mul")
            if deseasonalize:
                theta_decomposition = seasonal_decompose(
                    train,
                    model=("mul" if multiplicative else "add"),
                    period=period,
                )
                theta_seasonal = np.asarray(theta_decomposition.seasonal, dtype=float)
                theta_adjusted = (
                    train / theta_seasonal if multiplicative else train - theta_seasonal
                )
            else:
                theta_seasonal = None
                theta_adjusted = np.asarray(train, dtype=float)
            ses_fit = ExponentialSmoothing(
                theta_adjusted,
                initialization_method="known",
                initial_level=theta_adjusted[0],
            ).fit(smoothing_level=alpha, optimized=False)
            theta_fitted = np.asarray(ses_fit.fittedvalues, dtype=float)
            if theta_seasonal is not None:
                theta_fitted = (
                    theta_fitted * theta_seasonal
                    if multiplicative
                    else theta_fitted + theta_seasonal
                )
            assert_metrics_close(
                metric_dict(train[1:], theta_fitted[1:]),
                expected,
                context,
                RECOMPUTE_TOLERANCE,
            )
            assert_metrics_close(
                metric_dict(test, theta_forecasts),
                case["test_metrics"],
                context,
                RECOMPUTE_TOLERANCE,
            )
        elif operation == "forecast_ets":
            # ETS selection: statsmodels ETSModel with heuristic
            # initialisation and the documented multi-start grid per
            # candidate, independently re-run here; the selected
            # code/label must match the fixture exactly and the
            # forecasts/criteria are compared at a tight relative
            # tolerance (the optimiser may land a hair apart).
            train = fixture["_values"][: case["train_n"]]
            period = case["period"]
            horizon = case["horizon"]
            criterion = case["criterion"]
            alpha = case["alpha"]
            series = pd.Series(train, index=pd.RangeIndex(len(train)))
            starts = (
                (0.1, 0.01, 0.01),
                (0.5, 0.1, 0.1),
                (0.9, 0.5, 0.5),
                (0.999, 0.9, 0.9),
                (0.2, 0.05, 0.05),
                (0.7, 0.3, 0.3),
            )
            fits = []
            with warnings.catch_warnings():
                # Only the ETS optimiser's convergence note is filtered;
                # every other warning still surfaces (pytest errors on
                # warnings by default in this harness).
                warnings.filterwarnings(
                    "ignore",
                    category=ConvergenceWarning,
                    message="Optimization failed to converge.*",
                )
                with np.errstate(all="ignore"):
                    for error in ("add", "mul"):
                        for trend_kind in (None, "add"):
                            for seasonal in (
                                (None, "add", "mul") if period >= 2 else (None,)
                            ):
                                if (error == "mul" or seasonal == "mul") and np.any(
                                    train <= 0
                                ):
                                    continue
                                model = ETSModel(
                                    series,
                                    error=error,
                                    trend=trend_kind,
                                    seasonal=seasonal,
                                    seasonal_periods=period if seasonal else None,
                                    initialization_method="heuristic",
                                )
                                best = None
                                for start in starts:
                                    by_name = dict(
                                        zip(
                                            (
                                                "smoothing_level",
                                                "smoothing_trend",
                                                "smoothing_seasonal",
                                            ),
                                            start,
                                            strict=True,
                                        )
                                    )
                                    start_params = [
                                        by_name[name] for name in model.param_names
                                    ]
                                    try:
                                        results = model.fit(
                                            start_params=start_params, disp=False
                                        )
                                    except (ValueError, np.linalg.LinAlgError):
                                        continue
                                    if best is None or results.llf > best.llf:
                                        best = results
                                assert best is not None, f"{context}: no ETS start"
                                fits.append((error, trend_kind, seasonal, best))
            key = {"AIC": "aic", "AICc": "aicc", "BIC": "bic"}[criterion]
            fits.sort(key=lambda item: float(getattr(item[3], key)))
            winner_error, winner_trend, winner_seasonal, winner = fits[0]
            code = (
                (0 if winner_error == "add" else 1) * 6
                + (0 if winner_trend is None else 1) * 3
                + {None: 0, "add": 1, "mul": 2}[winner_seasonal]
            )
            label = "A" if winner_error == "add" else "M"
            label += "N" if winner_trend is None else "A"
            label += {None: "N", "add": "A", "mul": "M"}[winner_seasonal]
            assert code == expected["selected"], f"{context}: selected code"
            assert label == expected["selected_label"], f"{context}: selected label"
            for name in ("aic", "aicc", "bic"):
                reference_value = float(getattr(winner, name))
                recorded = float(expected[name])
                assert abs(reference_value - recorded) <= 1e-3 * abs(recorded) + 1e-6, (
                    f"{context}: {name} {reference_value} vs {recorded}"
                )
            reference_forecasts = np.asarray(winner.forecast(horizon), dtype=float)
            assert np.allclose(
                reference_forecasts, expected["forecasts"], rtol=1e-3, atol=1e-6
            ), f"{context}: forecasts"
            reference_prediction = winner.get_prediction(
                start=len(train),
                end=len(train) + horizon - 1,
                simulate_repetitions=2000,
                rng=np.random.default_rng(999),
            )
            reference_interval = np.asarray(
                reference_prediction.pred_int(alpha=alpha), dtype=float
            )
            expected_half = (
                np.asarray(expected["upper"], dtype=float)
                - np.asarray(expected["lower"], dtype=float)
            ) / 2.0
            reference_half = (reference_interval[:, 1] - reference_interval[:, 0]) / 2.0
            interval_rtol = 1e-3 if expected["interval_method"] == "exact" else 0.15
            assert np.allclose(
                reference_half, expected_half, rtol=interval_rtol, atol=1e-6
            ), f"{context}: interval half-widths"
            assert np.all(reference_interval[:, 0] <= reference_forecasts)
            assert np.all(reference_forecasts <= reference_interval[:, 1])
        elif operation == "forecast_uc":
            # §10.16 structural state-space: rebuild the statsmodels
            # UnobservedComponents model from the recorded specification,
            # evaluate the exact diffuse likelihood at the recorded
            # parameter vector, and recompute forecasts, intervals and the
            # criteria from first principles (k = fitted parameters +
            # diffuse states, the statsmodels df_model convention).
            expected = case["expected"]
            train = fixture["_values"][: case["train_n"]]
            horizon = case["horizon"]
            series = pd.Series(train, index=pd.RangeIndex(len(train)))
            uc_model = UnobservedComponents(
                series,
                level=case["model"],
                seasonal=case["seasonal_period"] or None,
                cycle=bool(case["cycle"]),
                stochastic_cycle=bool(case["cycle"]),
                damped_cycle=bool(case["cycle"]),
                autoregressive=case["ar_order"] or None,
                use_exact_diffuse=True,
            )
            params = np.asarray(expected["parameters"], dtype=float)
            assert list(uc_model.param_names) == expected["parameter_names"]
            loglike = float(uc_model.loglike(params))
            assert abs(loglike - expected["log_likelihood"]) <= (
                STATSMODELS_TOLERANCE * max(1.0, abs(expected["log_likelihood"]))
            ), f"{context}: loglikelihood {loglike} vs {expected['log_likelihood']}"
            filtered = uc_model.filter(params)
            forecasts = np.asarray(filtered.forecast(horizon), dtype=float)
            assert np.allclose(
                forecasts, expected["forecasts"], rtol=1e-6, atol=1e-6
            ), f"{context}: forecasts"
            interval = np.asarray(
                filtered.get_forecast(horizon).conf_int(alpha=case["alpha"]),
                dtype=float,
            )
            assert np.allclose(
                interval[:, 0], expected["lower"], rtol=1e-6, atol=1e-6
            ), f"{context}: lower bounds"
            assert np.allclose(
                interval[:, 1], expected["upper"], rtol=1e-6, atol=1e-6
            ), f"{context}: upper bounds"
            pure_irregular = (
                case["model"] == "irregular"
                and case["seasonal_period"] == 0
                and not case["cycle"]
                and case["ar_order"] == 0
            )
            diffuse = uc_model.k_states - case["ar_order"] - int(pure_irregular)
            k = len(params) + diffuse
            assert int(filtered.df_model) == k, (
                f"{context}: statsmodels df_model {filtered.df_model} != {k}"
            )
            assert abs((-2.0 * loglike + 2.0 * k) - expected["aic"]) <= (
                STATSMODELS_TOLERANCE * max(1.0, abs(expected["aic"]))
            ), f"{context}: aic"
            assert abs(
                (-2.0 * loglike + k * float(np.log(len(train)))) - expected["bic"]
            ) <= STATSMODELS_TOLERANCE * max(1.0, abs(expected["bic"])), (
                f"{context}: bic"
            )
        elif operation == "forecast_ar_options":
            # §10.12 AR: AutoReg AIC/BIC search recomputed exactly
            # (selected order must match), conditional-OLS forecasts
            # on the independently rebuilt pipeline. Scores use each
            # candidate's SSR on the common pre-scale scale
            # (``divisor^2 * SSR_scaled``) in the ``AutoReg``
            # own-window criterion (``K = p + 2``) — never the scaled
            # ``fit.aic``/``fit.bic`` directly, whose
            # ``nobs * ln(divisor^2)`` shift varies with the order
            # and would let internal scaling change the selection
            # (AirPassengers train-120 AIC: 8 pre-scale, 5 standard /
            # 2 minmax on the scaled SSR). A zero SSR scores -inf.
            prepped, params = options_pipeline_ref(train, case)
            criterion = case.get("criterion", "")
            if criterion in ("", "none"):
                selected = int(case["order"])
            else:
                feasible_max = (len(train) - 2) // 2
                cap = min(int(case["max_order"]), feasible_max)
                divisor = params["scale"][1] if params["scale"] is not None else 1.0
                ar_scores = {}
                for candidate in range(1, cap + 1):
                    fit = AutoReg(prepped, lags=candidate, trend="c").fit()
                    ssr = float(fit.ssr) * divisor**2
                    if ssr == 0.0:
                        ar_scores[candidate] = float("-inf")
                    else:
                        nobs = len(train) - candidate
                        k = candidate + 2
                        llf = -(nobs / 2) * (float(np.log(2 * np.pi * ssr / nobs)) + 1)
                        ar_scores[candidate] = -2 * llf + (
                            2.0 * k if criterion == "AIC" else k * float(np.log(nobs))
                        )
                selected = min(ar_scores, key=lambda candidate: ar_scores[candidate])
            assert selected == expected["selected_order"], (
                f"{context}: selected order {selected} != fixture "
                f"{expected['selected_order']}"
            )
            autoreg = AutoReg(prepped, lags=selected, trend="c").fit()
            fitted_raw = options_invert_ref(
                np.asarray(autoreg.fittedvalues, dtype=float), params, selected
            )
            ar_forecasts = options_invert_ref(
                np.asarray(autoreg.forecast(horizon), dtype=float), params, len(train)
            )
            assert_close_list(ar_forecasts, expected["forecasts"], context)
            assert_metrics_close(
                metric_dict(train[selected:], fitted_raw),
                expected,
                context,
                RECOMPUTE_TOLERANCE,
            )
            assert_metrics_close(
                metric_dict(test, ar_forecasts),
                case["test_metrics"],
                context,
                RECOMPUTE_TOLERANCE,
            )
        elif operation == "forecast_seasonal_naive_options":
            # Common-window criterion selection (k = period) over
            # per-candidate pipelines (deseasonalise would use the
            # candidate's own period; the scale, fit on each
            # candidate's deseasonalised series, is likewise
            # candidate-dependent, so SSEs are compared on the
            # common pre-scale scale, ``divisor^2 * SSE_scaled``);
            # exact selected-period match.
            criterion = case.get("criterion", "")
            candidates = case.get("period_candidates") or [case["period"]]
            n = len(train)
            selected = int(case["period"])
            pipelines = {}
            if criterion not in ("", "none"):
                common_start = max(candidates)
                best_score = None
                for candidate in candidates:
                    cand_prepped, cand_params = options_pipeline_ref(
                        train, case, seasonal_period=candidate
                    )
                    pipelines[candidate] = (cand_prepped, cand_params)
                    actual = cand_prepped[common_start:]
                    fitted = cand_prepped[common_start - candidate : n - candidate]
                    divisor = (
                        cand_params["scale"][1]
                        if cand_params["scale"] is not None
                        else 1.0
                    )
                    sse = float(np.sum((actual - fitted) ** 2)) * divisor**2
                    n_common = n - common_start
                    score = n_common * float(np.log(sse / n_common)) + (
                        2.0 * candidate
                        if criterion == "AIC"
                        else candidate * np.log(n_common)
                    )
                    if best_score is None or score < best_score:
                        best_score = score
                        selected = int(candidate)
            assert selected == expected["selected_period"], (
                f"{context}: selected period {selected} != fixture "
                f"{expected['selected_period']}"
            )
            prepped, params = pipelines.get(selected, options_pipeline_ref(train, case))
            forecasts_prepped = [
                float(prepped[n - selected + (step % selected)])
                for step in range(horizon)
            ]
            naive_forecasts = options_invert_ref(
                np.asarray(forecasts_prepped, dtype=float), params, n
            )
            naive_fitted = options_invert_ref(prepped[: n - selected], params, selected)
            assert_close_list(naive_forecasts, expected["forecasts"], context)
            assert_metrics_close(
                metric_dict(train[selected:], naive_fitted),
                expected,
                context,
                RECOMPUTE_TOLERANCE,
            )
            assert_metrics_close(
                metric_dict(test, naive_forecasts),
                case["test_metrics"],
                context,
                RECOMPUTE_TOLERANCE,
            )
        elif operation == "forecast_arima":
            # §10.13 ARIMA/SARIMA: statsmodels SARIMAX MLE
            # recomputation (trend constant exactly when nothing is
            # differenced; arima_exog reshaped from the flat case fields;
            # fitted window = differencing lag + max expanded
            # degree). Search cases recompute the MLE grid winner
            # over the same candidate grid. The Rust CSS estimator
            # is checked against these values with the per-case
            # tolerances recorded in the fixture.
            p0, d0, q0 = case["p"], case["d"], case["q"]
            big_p0 = case.get("big_p", 0)
            big_d0 = case.get("big_d", 0)
            big_q0 = case.get("big_q", 0)
            period0 = case.get("seasonal_period", 0)
            n_exog = case.get("n_exog", 0)
            arima_exog = (
                np.asarray(case["exog"], dtype=float).reshape(len(train), n_exog)
                if n_exog
                else None
            )
            arima_future_exog = (
                np.asarray(case["future_exog"], dtype=float).reshape(horizon, n_exog)
                if n_exog
                else None
            )
            trend0 = "c" if d0 == 0 and big_d0 == 0 else "n"
            criterion = case.get("criterion", "")
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=ConvergenceWarning,
                    message="Maximum Likelihood optimization failed to converge.*",
                )
                warnings.filterwarnings(
                    "ignore",
                    category=EstimationWarning,
                    message="Non-.* starting .* parameters found.*",
                )
                if criterion in ("AIC", "BIC"):
                    cap = min(case.get("max_order", 0), 10)
                    big_cap = 1 if period0 >= 2 else 0
                    arima_best = None
                    for cand_p in range(cap + 1):
                        for cand_q in range(cap + 1):
                            for cand_bp in range(big_cap + 1):
                                for cand_bq in range(big_cap + 1):
                                    cand_fit = SARIMAX(
                                        train,
                                        order=(cand_p, d0, cand_q),
                                        seasonal_order=(
                                            cand_bp,
                                            big_d0,
                                            cand_bq,
                                            period0,
                                        ),
                                        exog=arima_exog,
                                        trend=trend0,
                                    ).fit(disp=False)
                                    cand_score = float(
                                        cand_fit.aic
                                        if criterion == "AIC"
                                        else cand_fit.bic
                                    )
                                    if arima_best is None or cand_score < arima_best[0]:
                                        arima_best = (
                                            cand_score,
                                            cand_p,
                                            cand_q,
                                            cand_bp,
                                            cand_bq,
                                            cand_fit,
                                        )
                    assert arima_best is not None, context
                    _score, sel_p, sel_q, sel_bp, sel_bq, fit = arima_best
                else:
                    sel_p, sel_q, sel_bp, sel_bq = p0, q0, big_p0, big_q0
                    fit = SARIMAX(
                        train,
                        order=(p0, d0, q0),
                        seasonal_order=(big_p0, big_d0, big_q0, period0),
                        exog=arima_exog,
                        trend=trend0,
                    ).fit(disp=False)
                arima_forecasts = np.asarray(
                    fit.forecast(steps=horizon, exog=arima_future_exog),
                    dtype=float,
                )
                fitted = np.asarray(fit.fittedvalues, dtype=float)
            fitted_start = (
                d0
                + big_d0 * period0
                + max(sel_p + sel_bp * period0, sel_q + sel_bq * period0)
            )
            assert (sel_p, sel_q, sel_bp, sel_bq) == (
                expected["selected_p"],
                expected["selected_q"],
                expected["selected_P"],
                expected["selected_Q"],
            ), f"{context}: selected orders differ from fixture"
            assert_close_list_tol(
                arima_forecasts,
                expected["forecasts"],
                context,
                STATSMODELS_TOLERANCE,
            )
            assert_metrics_close(
                metric_dict(train[fitted_start:], fitted[fitted_start:]),
                expected,
                context,
                STATSMODELS_TOLERANCE,
            )
            assert_metrics_close(
                metric_dict(test, arima_forecasts),
                case["test_metrics"],
                context,
                STATSMODELS_TOLERANCE,
            )
            assert_close_tol(
                float(fit.aic), expected["aic"], context, STATSMODELS_TOLERANCE
            )
            assert_close_tol(
                float(fit.bic), expected["bic"], context, STATSMODELS_TOLERANCE
            )
            alpha = case.get("alpha", 0.0)
            if alpha and alpha > 0:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore",
                        category=ConvergenceWarning,
                        message="Maximum Likelihood optimization failed to converge.*",
                    )
                    warnings.filterwarnings(
                        "ignore",
                        category=EstimationWarning,
                        message="Non-.* starting .* parameters found.*",
                    )
                    ci = np.asarray(
                        fit.get_forecast(
                            steps=horizon, exog=arima_future_exog
                        ).conf_int(alpha=alpha),
                        dtype=float,
                    )
                assert_close_list_tol(
                    ci[:, 0], expected["lower"], context, STATSMODELS_TOLERANCE
                )
                assert_close_list_tol(
                    ci[:, 1], expected["upper"], context, STATSMODELS_TOLERANCE
                )
        elif operation == "forecast_ar_exog":
            # §10.13 AR with ar_exog_mat: AutoReg conditional OLS (exact).
            order = case["order"]
            n_exog = case.get("n_exog", 0)
            ar_exog_mat = (
                np.asarray(case["exog"], dtype=float).reshape(len(train), n_exog)
                if n_exog
                else None
            )
            ar_future_exog = (
                np.asarray(case["future_exog"], dtype=float).reshape(horizon, n_exog)
                if n_exog
                else None
            )
            autoreg = AutoReg(train, lags=order, exog=ar_exog_mat, trend="c").fit()
            fitted = np.asarray(autoreg.fittedvalues, dtype=float)
            exog_forecasts = np.asarray(
                autoreg.forecast(horizon, exog=ar_future_exog), dtype=float
            )
            assert_close_list(exog_forecasts, expected["forecasts"], context)
            assert_metrics_close(
                metric_dict(train[order:], fitted),
                expected,
                context,
                RECOMPUTE_TOLERANCE,
            )
            assert_metrics_close(
                metric_dict(test, exog_forecasts),
                case["test_metrics"],
                context,
                RECOMPUTE_TOLERANCE,
            )
        elif operation == "forecast_ar_direct":
            # §10.13 direct multi-step AR: independent NumPy OLS
            # recomputation of the documented per-step design.
            order = case["order"]
            n_exog = case.get("n_exog", 0)
            direct_exog = (
                np.asarray(case["exog"], dtype=float).reshape(len(train), n_exog)
                if n_exog
                else None
            )
            direct_future_exog = (
                np.asarray(case["future_exog"], dtype=float).reshape(horizon, n_exog)
                if n_exog
                else None
            )
            n_train = len(train)
            direct_forecasts = []
            fitted_one = None
            for h in range(1, horizon + 1):
                start_t = h + order - 1
                rows = []
                targets = []
                for t in range(start_t, n_train):
                    row = [1.0] + [float(train[t - h - j]) for j in range(order)]
                    if direct_exog is not None:
                        row += [float(v) for v in direct_exog[t]]
                    rows.append(row)
                    targets.append(float(train[t]))
                design = np.asarray(rows, dtype=float)
                beta, *_ = np.linalg.lstsq(
                    design, np.asarray(targets, dtype=float), rcond=None
                )
                if h == 1:
                    fitted_one = design @ beta
                row = [1.0] + [float(train[n_train - 1 - j]) for j in range(order)]
                if direct_future_exog is not None:
                    row += [float(v) for v in direct_future_exog[h - 1]]
                direct_forecasts.append(
                    float(np.dot(beta, np.asarray(row, dtype=float)))
                )
            assert fitted_one is not None, context
            assert_close_list(direct_forecasts, expected["forecasts"], context)
            assert_metrics_close(
                metric_dict(train[order:], fitted_one),
                expected,
                context,
                RECOMPUTE_TOLERANCE,
            )
            assert_metrics_close(
                metric_dict(test, np.asarray(direct_forecasts, dtype=float)),
                case["test_metrics"],
                context,
                RECOMPUTE_TOLERANCE,
            )
        elif operation in (
            "forecast_ses_options",
            "forecast_holt_options",
            "forecast_holt_winters_options",
        ):
            # §10.12 smoother options, recomputed two independent
            # ways where applicable: transform cases go through
            # statsmodels' own use_boxcox handling on the raw series
            # (lambda 0.0 for log, caller lambda, or True for the
            # estimated-lambda MLE); the other cases rebuild the
            # pipeline here and fit statsmodels on the result.
            if operation == "forecast_ses_options":
                smoother_trend, smoother_seasonal, fitted_start = None, None, 1
            elif operation == "forecast_holt_options":
                smoother_trend, smoother_seasonal, fitted_start = "add", None, 1
            else:
                smoother_trend = "add"
                smoother_seasonal = "add" if case["model"] == "additive" else "mul"
                fitted_start = 0
            damped = bool(case.get("damped_trend", False))
            criterion = case.get("criterion", "")
            transform = case.get("transform", "")
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=ConvergenceWarning,
                    message="Optimization failed to converge.*",
                )
                if operation == "forecast_holt_winters_options" and criterion not in (
                    "",
                    "none",
                ):
                    # Period search: per-candidate pipelines (the
                    # deseasonalising period, and with scale on the
                    # scale divisor fit on the deseasonalised
                    # series, are candidate-dependent) and
                    # per-candidate statsmodels fits scored on the
                    # common pre-scale scale
                    # (``divisor^2 * SSE_scaled``) with the
                    # documented k = period + 4 + damped count;
                    # selected period must match.
                    n = len(train)
                    best = None
                    for candidate in case["period_candidates"]:
                        cand_prepped, cand_params = options_pipeline_ref(
                            train, case, seasonal_period=candidate
                        )
                        cand_fit = ExponentialSmoothing(
                            cand_prepped,
                            trend="add",
                            seasonal=smoother_seasonal,
                            seasonal_periods=candidate,
                            damped_trend=damped,
                            initialization_method="heuristic",
                        ).fit(optimized=True)
                        cand_fitted = np.asarray(cand_fit.fittedvalues, dtype=float)
                        divisor = (
                            cand_params["scale"][1]
                            if cand_params["scale"] is not None
                            else 1.0
                        )
                        sse = (
                            float(np.sum((cand_prepped - cand_fitted) ** 2))
                            * divisor**2
                        )
                        k = candidate + 4 + (1 if damped else 0)
                        score = n * float(np.log(sse / n)) + (
                            2.0 * k if criterion == "AIC" else k * np.log(n)
                        )
                        if best is None or score < best[0]:
                            best = (score, candidate, cand_fit, cand_params)
                    assert best is not None, context
                    _score, selected_period, fit, params = best
                    assert selected_period == expected["selected_period"], (
                        f"{context}: selected period {selected_period} != "
                        f"fixture {expected['selected_period']}"
                    )
                    fitted_raw = options_invert_ref(
                        np.asarray(fit.fittedvalues, dtype=float), params, 0
                    )
                    smoother_forecasts = options_invert_ref(
                        np.asarray(fit.forecast(horizon), dtype=float), params, n
                    )
                    assert_close_list_tol(
                        smoother_forecasts,
                        expected["forecasts"],
                        context,
                        STATSMODELS_TOLERANCE,
                    )
                    assert_metrics_close(
                        metric_dict(train, fitted_raw),
                        expected,
                        context,
                        STATSMODELS_TOLERANCE,
                    )
                    assert_metrics_close(
                        metric_dict(test, smoother_forecasts),
                        case["test_metrics"],
                        context,
                        STATSMODELS_TOLERANCE,
                    )
                elif transform in ("log", "boxcox") and not (
                    case.get("detrend", False)
                    or case.get("deseasonalise", False)
                    or case.get("scale", "")
                ):
                    # statsmodels' own transform handling on the raw
                    # training series (independent of the pipeline).
                    if transform == "log":
                        use_boxcox: object = 0.0
                    elif "boxcox_lambda" in case:
                        use_boxcox = float(case["boxcox_lambda"])
                    else:
                        use_boxcox = True
                    kwargs = {
                        "trend": smoother_trend,
                        "seasonal": smoother_seasonal,
                        "damped_trend": damped,
                        "use_boxcox": use_boxcox,
                        "initialization_method": "heuristic",
                    }
                    if smoother_seasonal is not None:
                        kwargs["seasonal_periods"] = case["period"]
                    fit = ExponentialSmoothing(train, **kwargs).fit(optimized=True)
                    if "estimated_lambda" in expected:
                        assert_close(
                            float(scipy_stats.boxcox_normmax(train, method="mle")),
                            expected["estimated_lambda"],
                            context,
                        )
                    fitted = np.asarray(fit.fittedvalues, dtype=float)
                    smoother_forecasts = np.asarray(fit.forecast(horizon), dtype=float)
                    assert_close_list_tol(
                        smoother_forecasts,
                        expected["forecasts"],
                        context,
                        STATSMODELS_TOLERANCE,
                    )
                    assert_metrics_close(
                        metric_dict(train[fitted_start:], fitted[fitted_start:]),
                        expected,
                        context,
                        STATSMODELS_TOLERANCE,
                    )
                    assert_metrics_close(
                        metric_dict(test, smoother_forecasts),
                        case["test_metrics"],
                        context,
                        STATSMODELS_TOLERANCE,
                    )
                else:
                    # Damped / preprocessed cases: rebuild the
                    # pipeline independently and fit statsmodels on
                    # the preprocessed series.
                    prepped, params = options_pipeline_ref(train, case)
                    kwargs = {
                        "trend": smoother_trend,
                        "seasonal": smoother_seasonal,
                        "damped_trend": damped,
                        "initialization_method": "heuristic",
                    }
                    if smoother_seasonal is not None:
                        kwargs["seasonal_periods"] = case["period"]
                    fit = ExponentialSmoothing(prepped, **kwargs).fit(optimized=True)
                    fitted_raw = options_invert_ref(
                        np.asarray(fit.fittedvalues, dtype=float)[fitted_start:],
                        params,
                        fitted_start,
                    )
                    smoother_forecasts = options_invert_ref(
                        np.asarray(fit.forecast(horizon), dtype=float),
                        params,
                        len(train),
                    )
                    assert_close_list_tol(
                        smoother_forecasts,
                        expected["forecasts"],
                        context,
                        STATSMODELS_TOLERANCE,
                    )
                    assert_metrics_close(
                        metric_dict(train[fitted_start:], fitted_raw),
                        expected,
                        context,
                        STATSMODELS_TOLERANCE,
                    )
                    assert_metrics_close(
                        metric_dict(test, smoother_forecasts),
                        case["test_metrics"],
                        context,
                        STATSMODELS_TOLERANCE,
                    )
        else:
            # SES / Holt / Holt-Winters: statsmodels heuristic-init
            # fit (the generator's reference). The Rust optimiser
            # differs (fixed heuristic inits, Nelder-Mead over the
            # smoothing parameters only), so Rust is checked against
            # these values with the per-case 6%/15% tolerances; here
            # we pin the statsmodels reference itself and bound its
            # distance to statsmodels' default estimated-init fit.
            if operation == "forecast_ses":
                smoother_trend, smoother_seasonal, fitted_start = None, None, 1
            elif operation == "forecast_holt":
                smoother_trend, smoother_seasonal, fitted_start = "add", None, 1
            else:
                smoother_trend = "add"
                smoother_seasonal = "add" if case["model"] == "additive" else "mul"
                fitted_start = 0
            kwargs = {"trend": smoother_trend, "seasonal": smoother_seasonal}
            if smoother_seasonal is not None:
                kwargs["seasonal_periods"] = case["period"]
            with warnings.catch_warnings():
                # Only ExponentialSmoothing's optimiser may
                # legitimately stop short of strict convergence
                # (statsmodels ConvergenceWarning from its L-BFGS-B
                # fit). The assertions below still pin the fitted
                # values/forecasts, so that specific warning is not a
                # failure -- every other warning must surface (pytest's
                # filterwarnings=error turns it into a test error).
                warnings.filterwarnings(
                    "ignore",
                    category=ConvergenceWarning,
                    message="Optimization failed to converge.*",
                )
                fit = ExponentialSmoothing(
                    train, initialization_method="heuristic", **kwargs
                ).fit(optimized=True)
                fitted = np.asarray(fit.fittedvalues, dtype=float)
                smoother_forecasts = np.asarray(fit.forecast(horizon), dtype=float)
                estimated = ExponentialSmoothing(
                    train, initialization_method="estimated", **kwargs
                ).fit(optimized=True)
                est_fitted = np.asarray(estimated.fittedvalues, dtype=float)
                est_forecasts = np.asarray(estimated.forecast(horizon), dtype=float)
            assert_close_list_tol(
                smoother_forecasts,
                expected["forecasts"],
                context,
                STATSMODELS_TOLERANCE,
            )
            assert_metrics_close(
                metric_dict(train[fitted_start:], fitted[fitted_start:]),
                expected,
                context,
                STATSMODELS_TOLERANCE,
            )
            assert_metrics_close(
                metric_dict(test, smoother_forecasts),
                case["test_metrics"],
                context,
                STATSMODELS_TOLERANCE,
            )
            est_rmse = metric_dict(train[fitted_start:], est_fitted[fitted_start:])[
                "rmse"
            ]
            assert expected["rmse"] <= 1.10 * est_rmse, (
                f"{context}: heuristic-init train RMSE {expected['rmse']} is "
                f"more than 10% above the estimated-init fit {est_rmse}"
            )
            fixture_max_rel = float(
                np.max(
                    np.abs(
                        np.asarray(expected["forecasts"], dtype=float) - est_forecasts
                    )
                    / np.abs(est_forecasts)
                )
            )
            assert fixture_max_rel <= 0.10, (
                f"{context}: max forecast deviation from the estimated-init "
                f"fit is {fixture_max_rel:.3f}, bound 0.10"
            )
    else:  # pragma: no cover - a new operation must extend this recomputation
        raise AssertionError(f"{context}: unknown operation {operation!r}")


def reference_count_in_bucket(timestamps: np.ndarray, start: int, case: dict) -> int:
    end = min(start + case["bucket_ms"], case["end_ms"])
    lo = int(np.searchsorted(timestamps, start, side="left"))
    hi = int(np.searchsorted(timestamps, end, side="left"))
    return hi - lo


def recompute_error_case(fixture: dict, case: dict, context: str) -> None:
    timestamps = fixture["_timestamps_ms"]
    if case["operation"] == "downsample":
        # pandas resample emits no buckets beyond the data extent, so
        # count samples per bucket directly: an empty bucket is why
        # Rust errors atomically on this range.
        bucket_starts = range(case["start_ms"], case["end_ms"], case["bucket_ms"])
        assert any(
            reference_count_in_bucket(timestamps, bucket_start, case) == 0
            for bucket_start in bucket_starts
        ), f"{context}: expected an empty bucket"
    elif case["operation"] == "upsample_linear":
        grid = np.arange(
            case["grid_start_ms"], case["grid_end_ms"], case["grid_step_ms"]
        )
        outside = grid[0] < timestamps[0] or grid[-1] > timestamps[-1]
        interior = grid[(grid > timestamps[0]) & (grid < timestamps[-1])]
        gap_too_large = False
        for point in interior:
            pos = int(np.searchsorted(timestamps, point, side="left"))
            if timestamps[pos] != point and (
                int(timestamps[pos] - timestamps[pos - 1]) > case["max_gap_ms"]
            ):
                gap_too_large = True
        if "outside the observed range" in case["expect_error"]:
            assert outside, f"{context}: grid is not outside the data"
        else:
            assert gap_too_large, f"{context}: no bracketing gap exceeds max_gap_ms"
    elif case["operation"] == "acf":
        # Rust errors for nlags >= n (statsmodels would truncate).
        assert case["nlags"] >= len(timestamps), f"{context}: lag is within domain"
    elif case["operation"] == "seasonal_decompose":
        if case["period"] == 0:
            # Inferred yearly period 1: below the contract's
            # period >= 2 domain (statsmodels decomposes trivially).
            with pd.option_context("future.infer_freq_returns_offset", False):
                index = pd.DatetimeIndex(
                    pd.to_datetime(timestamps, unit="ms", utc=True)
                )
                assert freq_to_period(index.inferred_freq) == 1, (
                    f"{context}: inferred period is not yearly"
                )
        else:
            # Rust (and statsmodels) require two complete cycles.
            assert 2 * case["period"] > len(timestamps), (
                f"{context}: period has two complete cycles"
            )
    elif case["operation"] == "rolling_mean_window":
        assert case["window"] == 0 or not (
            1 <= case["min_periods"] <= case["window"]
        ), f"{context}: count window is within domain"
    elif case["operation"] == "ewma":
        alpha = _ewma_alpha(case["mode"], case["parameter"])
        assert not (0.0 < alpha <= 1.0), f"{context}: EWMA alpha is within domain"
    elif case["operation"] == "lag_features":
        # Rust requires max_lag < n (at least one complete row).
        assert case["max_lag"] >= len(timestamps), f"{context}: lag is within domain"
    elif case["operation"] == "var_fit":
        # A fitted VAR requires order >= 1.
        assert case["order"] == 0, f"{context}: VAR order is within domain"
    elif case["operation"] == "johansen":
        # Critical values are only tabulated for det_order -1/0/1.
        assert case["det_order"] not in (-1, 0, 1), (
            f"{context}: det_order is within domain"
        )
    elif case["operation"] == "vecm_fit":
        # One of: rank outside 0..=k, an undocumented deterministic
        # spelling, or no estimation row beyond the short-run
        # regressors.
        vecm_rows = len(case["endog_values"]) // case["n_series"]
        vecm_k_ar = case["k_ar_diff"] + 1
        vecm_regressors = (
            case["k_ar_diff"] * case["n_series"]
            + int("co" in case["deterministic"])
            + int("lo" in case["deterministic"])
            + case.get("n_exog", 0)
        )
        assert (
            case["coint_rank"] > case["n_series"]
            or case["deterministic"]
            not in (
                "",
                "n",
                "nc",
                "co",
                "ci",
                "lo",
                "li",
                "coli",
                "cili",
                "colo",
                "cilo",
            )
            or vecm_rows - vecm_k_ar <= vecm_regressors
        ), f"{context}: VECM inputs are within domain"
    elif case["operation"] == "differenced":
        assert case["lag"] >= len(timestamps), f"{context}: lag is within domain"
    elif case["operation"] == "forecast_seasonal_naive":
        assert case["horizon"] == 0, f"{context}: horizon is within domain"
    elif case["operation"] == "forecast_ar":
        # Rust requires more regression observations than parameters.
        assert case["train_n"] - case["order"] <= case["order"] + 1, (
            f"{context}: AR order is within domain"
        )
    elif case["operation"] == "forecast_theta":
        if case["horizon"] == 0:
            pass  # zero horizon is the documented error
        else:
            # Deseasonalising requires period >= 2 with two cycles.
            assert case["deseasonalize"] and (
                case["period"] < 2 or 2 * case["period"] > case["train_n"]
            ), f"{context}: theta period is within domain"
    elif case["operation"] == "forecast_backtest":
        # Too short for even the first fold's full test block.
        assert case["initial_train"] + case["horizon"] > len(timestamps), (
            f"{context}: fold grid fits the series"
        )
    elif case["operation"] == "forecast_ets":
        # Fewer than ten observations (the ETS minimum) or a seasonal
        # period without two complete cycles.
        if case.get("period", 0) >= 2:
            assert case["train_n"] < max(
                2 * case["period"], 10 + 2 * (case["period"] // 2)
            ), f"{context}: ETS seasonal domain is satisfied"
        else:
            assert case["train_n"] < 10, f"{context}: ETS length is within domain"
    elif case["operation"] == "arch_lm":
        # Rust requires lags < n.
        assert case["lags"] >= len(timestamps), f"{context}: lag is within domain"
    elif case["operation"] in ("garch", "gjr_garch", "egarch"):
        if "values" in case:
            assert len(set(case["values"])) == 1, (
                f"{context}: overridden series is not constant"
            )
        else:
            assert case["horizon"] == 0, f"{context}: horizon is within domain"
    elif case["operation"] == "forecast_uc":
        if case["model"] not in (
            "irregular",
            "local level",
            "local linear trend",
            "smooth trend",
        ):
            pass  # unknown model name is the documented error
        elif case["ar_order"] > 3:
            pass  # AR order outside 0..=3
        else:
            # Fewer than ten observations (the structural minimum).
            assert case["train_n"] < 10, f"{context}: UC length is within domain"
    elif case["operation"] == "forecast_ar_options":
        # A search over orders 1..=max_order needs max_order >= 1.
        assert case.get("criterion", "") in ("AIC", "BIC"), (
            f"{context}: not a search case"
        )
        assert case.get("max_order", 0) == 0, f"{context}: max_order is within domain"
    elif case["operation"] == "forecast_arima":
        # Future exog must carry exactly horizon x n_exog entries
        # (training exog is well-formed, so the future shape alone
        # is the documented error).
        assert len(case.get("exog", [])) == case["train_n"] * case["n_exog"], context
        assert len(case.get("future_exog", [])) != case["horizon"] * case["n_exog"], (
            f"{context}: future exog shape is within domain"
        )
    elif case["operation"] == "residual_diagnostics":
        # Ljung-Box df = max_lag - model_df must be positive.
        assert case["model_df"] >= case["max_lag"], (
            f"{context}: model_df leaves positive df"
        )
    elif case["operation"] == "forecast_holt_winters_options":
        candidates = case.get("period_candidates", [])
        assert len(candidates) != len(set(candidates)), (
            f"{context}: period candidates are distinct"
        )
    elif case["operation"] == "forecast_holt_options":
        assert case.get("transform", "") not in ("", "none", "log", "boxcox"), (
            f"{context}: transform is documented"
        )
    elif case["operation"] == "infer_frequency":
        # pandas inferred_freq is None exactly where Rust refuses to guess.
        with pd.option_context("future.infer_freq_returns_offset", False):
            index = pd.DatetimeIndex(pd.to_datetime(timestamps, unit="ms", utc=True))
            if case.get("zone", "UTC") != "UTC":
                index = index.tz_convert(case["zone"])
            assert index.inferred_freq is None, f"{context}: inferred_freq is not None"
    elif case["operation"] == "iso_to_epoch_ms":
        # pandas rejects the leap-second text Rust rejects (second 60).
        with pytest.raises((ValueError, OverflowError)):
            pd.Timestamp(case["text"])
    elif case["operation"] == "zoned_to_epoch_ms":
        # pandas tz_localize raises on the DST gap Rust rejects.
        with pytest.raises(ValueError):
            pd.Timestamp(case["text"]).tz_localize(case["zone"])
    elif case["operation"] == "deduplicate_series":
        series = series_from_ms(case["input_timestamps_ms"], case["input_values"])
        assert bool(series.index.duplicated().any()), f"{context}: no duplicates"
    elif case["operation"] == "merge_series":
        series_list = case_series_list(fixture, case)
        frame = aligned_frame(
            series_list,
            join_index(series_list, case["join_mode"]),
            case["missing_policy"],
        )
        assert bool(frame.isna().any().any()), f"{context}: no missing sample"
    elif case["operation"] == "align_series":
        series_list = case_series_list(fixture, case)
        grid = series_from_ms(
            case["grid_timestamps_ms"], np.zeros(len(case["grid_timestamps_ms"]))
        ).index
        frame = aligned_frame(series_list, grid, case["missing_policy"])
        assert bool(frame.isna().any().any()), f"{context}: no missing sample"
    elif case["operation"] == "align_inferred_series":
        series_list = case_series_list(fixture, case)
        pooled = join_index(series_list, "outer")
        with pd.option_context("future.infer_freq_returns_offset", False):
            inferred = pooled.inferred_freq
        if "irregular frequency" in case["expect_error"]:
            assert inferred is None, f"{context}: pooled axis is regular"
        else:
            assert inferred is not None, context
            grid = pd.date_range(pooled[0], pooled[-1], freq=str(inferred))
            frame = aligned_frame(series_list, grid, case["missing_policy"])
            assert bool(frame.isna().any().any()), f"{context}: no missing sample"
    elif case["operation"] == "impute_series":
        indices = case["missing_indices"]
        n = len(fixture["_values"])
        if "all values are missing" in case["expect_error"]:
            assert sorted(indices) == list(range(n)), f"{context}: not all missing"
        else:
            # Unresolved: forward fill with a leading run, or back
            # fill with a trailing run (pandas would leave NaN).
            leading = case["method"] == "forward_fill" and 0 in indices
            trailing = case["method"] == "back_fill" and (n - 1) in indices
            assert leading or trailing, f"{context}: no unresolved edge run"
    elif case["operation"] == "interpolate_series":
        indices = case["missing_indices"]
        n = len(fixture["_values"])
        if "all values are missing" in case["expect_error"]:
            assert sorted(indices) == list(range(n)), f"{context}: not all missing"
        elif "unresolved missing" in case["expect_error"]:
            assert 0 in indices or (n - 1) in indices, (
                f"{context}: no leading/trailing missing run"
            )
        else:
            # Gap gate: some masked index's bracketing observed
            # gap exceeds the case max_gap_ms.
            observed_ts, _ = observed_arrays(fixture, case)
            exceeding = False
            for index in indices:
                pos = int(np.searchsorted(observed_ts, timestamps[index], side="left"))
                if (
                    0 < pos < len(observed_ts)
                    and int(observed_ts[pos] - observed_ts[pos - 1])
                    > case["max_gap_ms"]
                ):
                    exceeding = True
            assert exceeding, f"{context}: no bracketing gap exceeds max_gap_ms"
    elif case["operation"] == "upsample_series":
        observed_ts, _ = observed_arrays(fixture, case)
        grid = np.arange(
            case["grid_start_ms"], case["grid_end_ms"], case["grid_step_ms"]
        )
        if "outside the observed range" in case["expect_error"]:
            assert grid[0] < observed_ts[0] or grid[-1] > observed_ts[-1], (
                f"{context}: grid is inside the observed range"
            )
        else:
            exceeding = False
            for point in grid[(grid > observed_ts[0]) & (grid < observed_ts[-1])]:
                pos = int(np.searchsorted(observed_ts, point, side="left"))
                if (
                    observed_ts[pos] != point
                    and int(observed_ts[pos] - observed_ts[pos - 1])
                    > case["max_gap_ms"]
                ):
                    exceeding = True
            assert exceeding, f"{context}: no bracketing gap exceeds max_gap_ms"
    elif case["operation"] == "calendar_sine":
        assert case["period"] not in {"day", "week", "month", "year"}, (
            f"{context}: period is within the documented set"
        )
    elif case["operation"] == "lag_lead_features":
        offsets = list(case["lags"]) + list(case["leads"])
        assert len(offsets) != len(set(offsets)) or 0 in offsets, (
            f"{context}: lag/lead selection is within domain"
        )
    elif case["operation"] == "calendar_features":
        documented = {
            "hour",
            "minute",
            "second",
            "millisecond",
            "day",
            "month",
            "year",
            "dayofyear",
            "dayofweek",
            "quarter",
            "weekend",
            "hour_sin",
            "hour_cos",
            "dayofweek_sin",
            "dayofweek_cos",
            "month_sin",
            "month_cos",
            "dayofyear_sin",
            "dayofyear_cos",
        }
        assert any(
            token.strip() not in documented for token in case["features"].split(",")
        ), f"{context}: calendar feature is within the documented set"
    elif case["operation"] == "rolling_features_selected":
        assert any(
            token.strip() not in ROLLING_COLUMN_ORDER
            for token in case["columns"].split(",")
        ), f"{context}: rolling column is within the documented set"
    elif case["operation"] == "welch_psd":
        assert (
            case["nperseg"] < 2
            or case["nperseg"] > len(timestamps)
            or (case["noverlap"] >= case["nperseg"])
        ), f"{context}: spectral segment is within domain"
    elif case["operation"] == "scale_matrix":
        assert case["method"] not in {"standard", "minmax"}, (
            f"{context}: scaler method is within the documented set"
        )
    elif case["operation"] == "spectrogram":
        assert case["window"] not in {
            "boxcar",
            "hann",
            "hamming",
            "blackman",
            "bartlett",
            "flattop",
        }, f"{context}: spectral window is within the documented set"
    elif case["operation"] == "varmax_fit":
        if "invalid VARMAX order" in case["expect_error"]:
            assert case["ar_order"] == 0, f"{context}: order is within domain"
        elif "unknown trend" in case["expect_error"]:
            assert case["trend"] not in {"", "n", "c", "t", "ct", "tc"}, (
                f"{context}: trend is within the documented set"
            )
        else:  # pragma: no cover
            raise AssertionError(f"{context}: unexpected VARMAX error case")
    else:  # pragma: no cover
        raise AssertionError(f"{context}: error case for unknown operation")


@pytest.mark.parametrize("fixture_id", sorted(EXPECTED_IDS))
def test_cases_match_independent_python_recomputation(fixture_id: str):
    fixture = load_fixture(fixture_id)
    for case in fixture["cases"]:
        recompute_case(fixture_id, fixture, case)


@pytest.mark.parametrize(("n", "regression"), [(10, "c"), (15, "ct")])
def test_phillips_perron_2p5_critical_value_brackets_short_series(n, regression):
    # Regression guard: the finite-sample 1%/5% critical values seed the
    # crossing search, but the adf-t p-value surface is sample-size
    # independent, so for short series both seeds lie below 0.025; the
    # search must widen its bracket instead of returning the 5% value.
    values = 2.0 + np.sin(np.arange(n, dtype=float) * 0.7)
    short = PhillipsPerron(values, lags=1, trend=regression)
    critical_1 = float(short.critical_values["1%"])
    critical_5 = float(short.critical_values["5%"])
    assert (
        arch_mackinnonp(
            critical_5, regression=regression, num_unit_roots=1, dist_type="adf-t"
        )
        < 0.025
    )
    crossing = pp_critical_2p5(regression, critical_1, critical_5)
    assert arch_mackinnonp(
        crossing, regression=regression, num_unit_roots=1, dist_type="adf-t"
    ) == pytest.approx(0.025, abs=1e-12)
    # The crossing is a property of the p-value surface alone, so a
    # long-series bracket finds the same value.
    long_values = (
        2.0 + np.sin(np.arange(500, dtype=float) * 0.7) + 0.01 * np.arange(500)
    )
    longer = PhillipsPerron(long_values, lags=1, trend=regression)
    assert pp_critical_2p5(
        regression,
        float(longer.critical_values["1%"]),
        float(longer.critical_values["5%"]),
    ) == pytest.approx(crossing, abs=1e-12)


def test_garch_cases_live_on_the_volatility_fixtures():
    # GARCH is only asserted on the two real series with stable per-case
    # tolerances (see garch_cases in the generator); every other fixture
    # still carries the ARCH-LM test.
    for fixture_id in ("air_passengers", "sunspots"):
        operations = {case["operation"] for case in load_fixture(fixture_id)["cases"]}
        assert "garch" in operations, fixture_id
        assert "gjr_garch" in operations, fixture_id
    # arch's AirPassengers fit sits numerically on the IGARCH boundary
    # (persistence 1.0000000000000002), so it is a documented boundary
    # comparison against the enforced-stationary Rust fit, not an
    # interior MLE.
    air = next(
        case
        for case in load_fixture("air_passengers")["cases"]
        if case["operation"] == "garch" and "expected" in case
    )
    assert air["expected"]["persistence"] >= 1.0
    # The sunspots prefix is an interior MLE.
    sunspots = next(
        case
        for case in load_fixture("sunspots")["cases"]
        if case["operation"] == "garch" and "expected" in case
    )
    assert sunspots["expected"]["persistence"] < 1.0
    # The GJR cases are boundary comparisons too: AirPassengers sits on
    # the IGARCH boundary (persistence ~1), and arch's sunspots fit puts
    # alpha and gamma on their box bounds (alpha = 1, gamma = -1), so only
    # its persistence (0.61) is interior.
    air_gjr = next(
        case
        for case in load_fixture("air_passengers")["cases"]
        if case["operation"] == "gjr_garch" and "expected" in case
    )
    assert air_gjr["expected"]["persistence"] > 0.99
    sunspots_gjr = next(
        case
        for case in load_fixture("sunspots")["cases"]
        if case["operation"] == "gjr_garch" and "expected" in case
    )
    assert sunspots_gjr["expected"]["alpha"] == pytest.approx(1.0)
    assert sunspots_gjr["expected"]["gamma"] == pytest.approx(-1.0)
    assert sunspots_gjr["expected"]["persistence"] < 1.0
    # EGARCH is asserted only where arch's fit is interior: on Mauna
    # Loa CO2 and a Sunspots prefix (the AirPassengers difference drives
    # arch's beta to its upper bound 1 or to a worse local optimum,
    # where the enforced beta < 1 fit is not a stable parity target).
    for fixture_id in ("mauna_loa_co2", "sunspots"):
        egarch = next(
            case
            for case in load_fixture(fixture_id)["cases"]
            if case["operation"] == "egarch" and "expected" in case
        )
        assert 0.0 <= egarch["expected"]["beta"] < 0.9, fixture_id
        assert egarch["expected"]["persistence"] == egarch["expected"]["beta"]
        assert len(egarch["expected"]["forecasts"]) == egarch["horizon"]
        assert all(
            value > 0.0 for value in egarch["expected"]["conditional_variance"]
        ), fixture_id


def test_adf_recomputation_emits_no_warnings():
    # Regression guard for the statsmodels 0.15 adfuller deprecation:
    # without result_object=True the recomputation emits a
    # FutureWarning (the plain-tuple return it warns about is removed
    # as the default in 0.16). Recording every warning here makes a
    # reintroduction fail with the warning text, even though the
    # values asserted by recompute_case would still match.
    fixture = load_fixture("air_passengers")
    case = next(c for c in fixture["cases"] if c["operation"] == "adf")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        recompute_case("air_passengers", fixture, case)
    assert not caught, [f"{w.category.__name__}: {w.message}" for w in caught]


def test_synthetic_fixture_is_exactly_the_seeded_series():
    fixture = load_fixture("synthetic_seeded")
    assert fixture["dataset"]["seed"] == 42
    # Mirror of synthetic_series() in generate_fixtures.py; the draw
    # order and dropped indices are part of the pinned definition.
    rng = np.random.default_rng(42)
    steps = rng.integers(400, 1601, size=25)
    start = 1_700_000_000_000
    timestamps = np.concatenate(([start], start + np.cumsum(steps))).astype(np.int64)
    values = np.round(rng.normal(50.0, 10.0, size=26), 4)
    keep = [index for index in range(26) if index not in (11, 12, 13)]
    assert timestamps[keep].tolist() == fixture["_timestamps_ms"].tolist()
    assert values[keep].tolist() == fixture["_values"].tolist()
    # The deliberate gap is the largest gap and exceeds every ordinary step.
    gaps = np.diff(fixture["_timestamps_ms"])
    assert int(np.max(gaps)) > 2000
    assert int(np.sum(gaps > 2000)) == 1


def test_rust_golden_tests_use_no_network():
    rust_source = (ROOT / "src" / "golden_tests.rs").read_text()
    for forbidden in [
        "TcpStream",
        "UdpSocket",
        "std::net",
        "reqwest",
        "http://",
        "https://",
    ]:
        assert forbidden not in rust_source, forbidden


def test_this_test_file_imports_only_the_pinned_stack_and_stdlib():
    tree = ast.parse(Path(__file__).read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    allowed = {
        "ast",
        "hashlib",
        "json",
        "warnings",
        "datetime",
        "pathlib",
        "zoneinfo",
        "numpy",
        "pandas",
        "pytest",
        "scipy",
        "sklearn",
        "statsmodels",
        "arch",
    }
    assert imported <= allowed, imported - allowed


def test_harness_warning_policy_is_scoped_and_pytest_surfaces_warnings():
    # Policy guard (AST, so the check itself needs no forbidden call):
    # neither harness file may blanket-suppress warnings around the
    # statsmodels fits -- any "ignore" filterwarnings call must name
    # both a specific category (ConvergenceWarning) and a specific
    # non-empty message= (the scoped optimiser filters at the fit
    # sites do; a category alone would hide every convergence
    # message) -- and both adfuller sites must use the result
    # object, not the deprecated plain-tuple return.
    harness_files = [Path(__file__), ROOT / "verification" / "generate_fixtures.py"]
    ignored_messages: set[str] = set()
    for path in harness_files:
        tree = ast.parse(path.read_text())
        adfuller_calls = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "adfuller":
                adfuller_calls.append(node)
                continue
            if not isinstance(node.func, ast.Attribute):
                continue
            first_arg = (
                node.args[0].value
                if node.args and isinstance(node.args[0], ast.Constant)
                else None
            )
            if node.func.attr == "simplefilter" and first_arg == "ignore":
                raise AssertionError(f"{path.name}: blanket warning suppression")
            if node.func.attr == "filterwarnings" and first_arg == "ignore":
                keywords = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                assert "category" in keywords, (
                    f"{path.name}: warning suppression without a category"
                )
                category = keywords["category"]
                assert isinstance(category, ast.Name) and category.id in (
                    "ConvergenceWarning",
                    "EstimationWarning",
                    "InterpolationWarning",
                    "FutureWarning",
                ), f"{path.name}: warning suppression for an unscoped category"
                assert "message" in keywords, (
                    f"{path.name}: warning suppression without a message="
                )
                message = keywords["message"]
                assert (
                    isinstance(message, ast.Constant)
                    and isinstance(message.value, str)
                    and message.value.strip()
                ), f"{path.name}: warning suppression without a specific message"
                ignored_messages.add(message.value.removesuffix(".*"))
        assert len(adfuller_calls) == 1, f"{path.name}: adfuller call sites"
        assert any(
            kw.arg == "result_object"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is True
            for kw in adfuller_calls[0].keywords
        ), f"{path.name}: adfuller without result_object=True"
    # pytest itself must turn unexpected warnings into errors, with
    # only the mirrored message-specific ConvergenceWarning
    # exceptions: every pyproject ignore must name a non-empty
    # message and the ConvergenceWarning category, and the set of
    # pyproject messages must exactly mirror the scoped harness
    # filters (so a new local tolerance cannot land without its
    # pytest mirror, or vice versa -- the ARIMA MLE message was
    # previously missing from both).
    pyproject = (ROOT / "pyproject.toml").read_text()
    assert "[tool.pytest.ini_options]" in pyproject
    filterwarnings_block = pyproject.split("[tool.pytest.ini_options]", 1)[1]
    pyproject_messages: set[str] = set()
    saw_error = False
    for raw_line in filterwarnings_block.splitlines():
        line = raw_line.strip().rstrip(",")
        if line == '"error"':
            saw_error = True
            continue
        if not line.startswith('"ignore:'):
            continue
        entry = line.strip('"')
        parts = entry.split(":")
        assert len(parts) == 3, entry
        filter_action, filter_message, filter_category = parts
        assert filter_action == "ignore" and filter_message, entry
        assert filter_category in (
            "statsmodels.tools.sm_exceptions.ConvergenceWarning",
            "statsmodels.tools.sm_exceptions.EstimationWarning",
            "statsmodels.tools.sm_exceptions.InterpolationWarning",
            "FutureWarning",
        ), entry
        pyproject_messages.add(filter_message)
    assert saw_error, 'pyproject filterwarnings must start from "error"'
    assert pyproject_messages == ignored_messages, (
        pyproject_messages,
        ignored_messages,
    )
    # Behavioural mirror: the exact optimiser messages statsmodels
    # 0.15 emits must be tolerated by pytest's filters (an
    # optimiser tolerance stop that still lands within the asserted
    # tolerances is not a failure). Emitting them here turns a
    # missing or mistyped pyproject entry into an error in this
    # test, since the leading "error" filter would otherwise raise.
    for message_text in (
        "Optimization failed to converge. Check mle_retvals.",
        "Maximum Likelihood optimization failed to converge. Check mle_retvals",
        "Feasible GLS failed to converge in 100 iterations.",
    ):
        warnings.warn(message_text, ConvergenceWarning, stacklevel=2)
