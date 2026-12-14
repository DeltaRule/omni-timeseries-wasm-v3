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
  ``seasonal_decompose`` for the analytics cases, SciPy ``rfft`` and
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
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats
from scipy.fft import rfft as scipy_rfft
from scipy.interpolate import interp1d
from sklearn.feature_selection import (
    SelectKBest,
    f_regression,
    mutual_info_regression,
)
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf as sm_acf
from statsmodels.tsa.stattools import adfuller, pacf as sm_pacf

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "verification" / "fixtures"
EXPECTED_IDS = {"air_passengers", "mauna_loa_co2", "sunspots", "synthetic_seeded"}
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
    "seasonal_decompose",
    "lag_features",
    "rolling_features",
    "differenced",
    "dominant_fft",
    "feature_selection",
}
RECOMPUTE_TOLERANCE = 1e-9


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


def pandas_series(fixture: dict) -> pd.Series:
    index = pd.to_datetime(fixture["_timestamps_ms"], unit="ms", utc=True)
    return pd.Series(fixture["_values"], index=index)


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
    assert REQUIRED_OPERATIONS <= operations, (
        f"{fixture_id}: missing operations {REQUIRED_OPERATIONS - operations}"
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
        starts = (grouped.index.asi8 // 10**6).tolist()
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
        # Population moments: NumPy std (ddof=0), SciPy skew/kurtosis defaults.
        assert_close(float(np.std(values)), expected["std"], context)
        assert_close(float(scipy_stats.skew(values)), expected["skew"], context)
        assert_close(
            float(scipy_stats.kurtosis(values)), expected["kurtosis_excess"], context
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
        # statsmodels acf (fft path by default) vs the generator's
        # direct adjusted=False formula.
        assert_close_list(
            sm_acf(values, nlags=case["nlags"]), case["expected"], context
        )
    elif operation == "pacf":
        # statsmodels pacf default method="ywadjusted" vs the
        # generator's Levinson-Durbin recursion on adjusted acovf.
        assert_close_list(
            sm_pacf(values, nlags=case["nlags"]), case["expected"], context
        )
    elif operation == "adf":
        expected = case["expected"]
        statistic, p_value, _used_lag, n_observations, critical = adfuller(
            values,
            maxlag=case["maxlag"],
            regression=case["regression"],
            autolag=None,
        )
        assert n_observations == expected["n_observations"], context
        assert_close(float(statistic), expected["statistic"], context)
        assert_close(float(p_value), expected["p_value"], context)
        assert_close(float(critical["1%"]), expected["critical_1pct"], context)
        assert_close(float(critical["5%"]), expected["critical_5pct"], context)
        assert_close(float(critical["10%"]), expected["critical_10pct"], context)
    elif operation == "seasonal_decompose":
        expected = case["expected"]
        result = seasonal_decompose(values, model=case["model"], period=case["period"])
        trend = np.asarray(result.trend, dtype=float)
        valid = ~np.isnan(trend)
        assert int(np.argmax(valid)) == expected["trend_start_index"], context
        assert_close_list(result.seasonal, expected["seasonal"], context)
        assert_close_list(trend[valid], expected["trend"], context)
        assert_close_list(
            np.asarray(result.resid, dtype=float)[valid], expected["resid"], context
        )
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
        # Rust (and statsmodels) require two complete cycles.
        assert 2 * case["period"] > len(timestamps), (
            f"{context}: period has two complete cycles"
        )
    elif case["operation"] == "lag_features":
        # Rust requires max_lag < n (at least one complete row).
        assert case["max_lag"] >= len(timestamps), f"{context}: lag is within domain"
    elif case["operation"] == "differenced":
        assert case["lag"] >= len(timestamps), f"{context}: lag is within domain"
    else:  # pragma: no cover
        raise AssertionError(f"{context}: error case for unknown operation")


@pytest.mark.parametrize("fixture_id", sorted(EXPECTED_IDS))
def test_cases_match_independent_python_recomputation(fixture_id: str):
    fixture = load_fixture(fixture_id)
    for case in fixture["cases"]:
        recompute_case(fixture_id, fixture, case)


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
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    allowed = {
        "ast",
        "hashlib",
        "json",
        "datetime",
        "pathlib",
        "numpy",
        "pandas",
        "pytest",
        "scipy",
        "sklearn",
        "statsmodels",
    }
    assert imported <= allowed, imported - allowed
