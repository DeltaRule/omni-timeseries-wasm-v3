"""Generate the real-data golden fixtures used by the Rust test suites.

This is a *local, manual* regeneration script -- it is not CI/CD and
nothing runs it automatically. It is the only part of the verification
harness that touches the network: two of the four datasets are
downloaded here (AirPassengers via statsmodels/Rdatasets, Mauna Loa
monthly CO2 directly from NOAA GML), while the test suites that consume
the committed fixtures run fully offline.

Usage (from the repository root, inside the pinned verification
environment -- see ``requirements-verification.txt``)::

    python3 verification/generate_fixtures.py [--output-dir PATH]
    python3 verification/generate_fixtures.py --accept-new-upstream-data

The SHA-256 of every generated CSV is pinned in
``EXPECTED_CSV_SHA256`` below -- independently of the ``sha256_csv``
recorded in each fixture JSON, which is computed from whatever was
downloaded and is therefore self-consistent by construction. All
datasets are loaded and their generated CSV bytes are checked
against the pins *before any fixture file is overwritten*, so a
silent upstream revision (Rdatasets CSVs can change, and NOAA
publishes revised values for historical months) -- including a
same-shape value revision that passes the shape/range/continuity
checks in the loaders -- fails regeneration loudly with nothing
written. The pins cover the two network-fetched datasets
(AirPassengers, Mauna Loa CO2) taken from the committed fixtures,
and also ``sunspots`` and ``synthetic_seeded``: neither is fetched
over the network, but sunspots is bundled with the pinned
statsmodels (a stack bump could change the bundled bytes) and the
synthetic series depends on the pinned NumPy RNG stream and draw
code, so pinning all four keeps every regeneration honest; there
are no exempt datasets.

Accepting genuinely new upstream data is a deliberate, explicit
opt-in: pass ``--accept-new-upstream-data`` *and*, in the same
change, update the ``EXPECTED_CSV_SHA256`` pin(s) to the new
hash(es) printed by the run, the regenerated fixtures, ``NOTICE``
(CSV SHA-256 lines, plus any source/citation/licence change), the
parity report (``docs/parity-report.json`` / ``.md``), and
``demo/air_passengers.csv`` if AirPassengers itself changed. The
flag alone never updates a pin by itself.

Each dataset produces a pair of files under ``verification/fixtures/``:

* ``<id>.csv`` -- ``timestamp_ms,value`` rows on the contract's UTC
  epoch-millisecond axis (monthly/yearly period starts; see the
  per-dataset ``timestamp_rule`` in the JSON).
* ``<id>.json`` -- recorded provenance and licence, the SHA-256 of the
  CSV, the comparison tolerances, and the golden cases. Every
  ``expected`` value is computed here from the CSV data (NumPy
  explicit formulas, SciPy ``stats`` moments and correlations, SciPy
  FFT, scikit-learn ``f_regression``/``mutual_info_regression``,
  statsmodels ``adfuller``/``het_arch`` and arch ``arch_model``),
  implementing the contract semantics of
  ``docs/data-contract.md`` (half-open windows, trailing
  ``(t - window, t]`` rolling statistics, aggregate-only
  downsampling, explicit linear upsampling, observation-lag ACF/PACF
  and seasonal decomposition, past-only lag features, time-windowed
  rolling feature rows, differencing, dominant FFT period/power,
  univariate feature-selection rankings against the current value, and
  recursive feature elimination (scikit-learn ``RFE`` with an OLS base
  estimator) on the same lag matrix).
  The Rust suites and ``verification/test_golden_fixtures.py`` are
  independent implementations that compare against these numbers.
"""

import argparse
import hashlib
import json
import sys
import urllib.request
import warnings
from datetime import date
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
from arch import arch_model
from arch.unitroot import PhillipsPerron
from arch.unitroot.unitroot import auto_bandwidth
from arch.unitroot.unitroot import mackinnoncrit as arch_mackinnoncrit
from arch.unitroot.unitroot import mackinnonp as arch_mackinnonp
from scipy import stats as scipy_stats
from scipy.fft import rfft as scipy_rfft
from scipy.signal import get_window as scipy_get_window
from scipy.signal import lombscargle as scipy_lombscargle
from scipy.signal import spectrogram as scipy_spectrogram
from scipy.signal import welch as scipy_welch
from sklearn.feature_selection import RFE, f_regression, mutual_info_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from statsmodels.datasets.sunspots import data as sunspots_data
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    EstimationWarning,
    InterpolationWarning,
)
from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import MSTL as sm_mstl
from statsmodels.tsa.seasonal import STL as sm_stl
from statsmodels.tsa.seasonal import seasonal_decompose as sm_seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.stattools import acf as sm_acf
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.tsa.stattools import kpss as sm_kpss
from statsmodels.tsa.stattools import pacf as sm_pacf
from statsmodels.tsa.stattools import zivot_andrews as sm_zivot_andrews

SEED = 42
# Seed for the deterministic missingness injected into the §10.6
# golden cases (seeded choice of interior indices; recorded in
# every missing-data case alongside its explicit indices). Kept
# distinct from SEED so the synthetic series definition above and
# the missingness draws cannot interact.
MISSING_SEED = 1234
DAY_MS = 86_400_000
TOLERANCES = {
    "native": {"absolute": 1e-8, "relative": 1e-8},
    "wasm": {"absolute": 1e-6, "relative": 1e-6},
}
AIR_PASSENGERS_URL = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
    "master/csv/datasets/AirPassengers.csv"
)
MAUNA_LOA_URL = "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.txt"
MAUNA_LOA_FIRST = (1959, 1)
MAUNA_LOA_LAST = (1997, 12)

# Independent expected SHA-256 pins for the *generated CSV bytes* of
# every fixture (the exact bytes ``write_fixture`` writes). These are
# deliberately NOT read from the fixture JSON manifests: the
# ``sha256_csv`` recorded there is computed from whatever was
# downloaded, so it cannot catch a silent upstream revision. The
# values below were taken from the currently committed fixtures
# (``verification/test_fixture_hash_pins.py`` asserts pin == committed
# CSV == manifest ``sha256_csv`` for every dataset, offline).
#
# ``air_passengers`` and ``mauna_loa_co2`` are the network-fetched
# datasets (Rdatasets / NOAA GML): both upstreams can publish revised
# values for historical periods, and a same-shape revision would pass
# every loader shape/range/continuity check. ``sunspots`` (bundled
# offline with the pinned statsmodels) and ``synthetic_seeded``
# (pinned ``SEED``/NumPy RNG) are pinned too rather than exempted: a
# stack bump can change the bundled sunspots bytes or the RNG stream,
# and a pin costs nothing -- regeneration then fails loudly and the
# same explicit opt-in below applies.
#
# To accept new upstream data: re-run with
# ``--accept-new-upstream-data``, update the affected pin(s) here to
# the new hash(es) printed by that run, and commit the pin update in
# the same change as the regenerated fixtures, the regenerated
# parity report (``docs/parity-report.json`` / ``.md``), the updated
# ``NOTICE`` CSV SHA-256 line(s), and ``demo/air_passengers.csv`` if
# AirPassengers changed.
EXPECTED_CSV_SHA256 = {
    "air_passengers": "2065b059540aa317aa7199b315605542ca017e053f9d6336e84715153887df4d",
    "mauna_loa_co2": "b68550dff6638190f929a6026414a7d9ff725c7e1a1b9e96e3d79726ffd46141",
    "sunspots": "b60ba9560ea2cf1706d7a2d27bbb707fe1abd5e6b408524658730e6f60ff548d",
    "synthetic_seeded": "c4ab08f319c67f649c398e89586ec1cf69b2f41dd26989ceef314426dae13fb5",
    "calendar_dst_business_day": "afbefa91b2e1664cc86bf9feb92764cb1bb497176e227e3f65f7fb7794a5fdf5",
}
# The two datasets fetched over the network at regeneration time.
# Kept as an explicit set (a subset of the pinned ids) so the
# network/offline split stays greppable and testable.
NETWORK_FETCHED_DATASET_IDS = frozenset({"air_passengers", "mauna_loa_co2"})

ACCEPT_NEW_FLAG = "--accept-new-upstream-data"


class PinnedHashMismatchError(ValueError):
    """Generated CSV bytes do not match the pinned expected SHA-256.

    Raised before any fixture file is overwritten (unless the caller
    explicitly opted in via ``--accept-new-upstream-data``).
    """


def _hash_mismatch_message(dataset_id: str, expected: str, actual: str) -> str:
    return (
        f"{dataset_id}: generated CSV SHA-256 {actual} does not match "
        f"the pinned expected hash {expected} in EXPECTED_CSV_SHA256 "
        "(verification/generate_fixtures.py). This is the signature of "
        "a silent upstream data revision (or a changed bundled/RNG "
        "source): no fixture file has been overwritten. If the new "
        f"data is genuinely intended, re-run with {ACCEPT_NEW_FLAG}, "
        "update the pin(s) above to the new hash(es), and commit that "
        "pin update in the same change as the regenerated fixtures, "
        "the regenerated parity report (docs/parity-report.json/.md), "
        "the updated NOTICE CSV SHA-256 line(s), and "
        "demo/air_passengers.csv if AirPassengers changed."
    )


def verify_pinned_csv_hash(
    dataset_id: str, csv_bytes: bytes, *, accept_new_upstream_data: bool = False
) -> str:
    """Return the SHA-256 of ``csv_bytes``, checking it against the pin.

    Raises :class:`PinnedHashMismatchError` on a mismatch (or a
    missing pin) unless ``accept_new_upstream_data`` is set -- the
    explicit opt-in -- in which case a loud warning is printed to
    stderr and the actual hash is returned. The pin itself is never
    updated by this function; accepting new data requires editing
    ``EXPECTED_CSV_SHA256`` in the same change (see its comment).
    """
    actual = hashlib.sha256(csv_bytes).hexdigest()
    expected = EXPECTED_CSV_SHA256.get(dataset_id)
    if expected is None:
        message = (
            f"{dataset_id}: no entry in EXPECTED_CSV_SHA256 "
            "(verification/generate_fixtures.py); an unpinned fixture "
            f"must not be generated silently (actual SHA-256 {actual}). "
            f"Add a pin for it (or re-run with {ACCEPT_NEW_FLAG} only if "
            "this new dataset is deliberate, then add the pin in the "
            "same change)."
        )
        if not accept_new_upstream_data:
            raise PinnedHashMismatchError(message)
        print(f"WARNING: {message}", file=sys.stderr)
        return actual
    if actual != expected:
        message = _hash_mismatch_message(dataset_id, expected, actual)
        if not accept_new_upstream_data:
            raise PinnedHashMismatchError(message)
        print(f"WARNING: accepting new upstream data: {message}", file=sys.stderr)
    return actual


def verify_pinned_csv_hashes(
    csv_bytes_by_dataset: dict[str, bytes],
    *,
    accept_new_upstream_data: bool = False,
) -> dict[str, str]:
    """Check every generated CSV against its pin; return actual hashes.

    All mismatches are collected and reported in a single error so a
    regeneration with several revised datasets fails once, loudly,
    and -- because :func:`build_fixtures` runs this before writing
    anything -- with no fixture file overwritten. With the explicit
    opt-in, each mismatch is warned about on stderr instead.
    """
    failures: list[str] = []
    actual_by_dataset: dict[str, str] = {}
    for dataset_id in sorted(csv_bytes_by_dataset):
        csv_bytes = csv_bytes_by_dataset[dataset_id]
        actual = hashlib.sha256(csv_bytes).hexdigest()
        actual_by_dataset[dataset_id] = actual
        expected = EXPECTED_CSV_SHA256.get(dataset_id)
        if expected is None:
            failures.append(
                f"{dataset_id}: no entry in EXPECTED_CSV_SHA256 "
                f"(actual SHA-256 {actual})"
            )
        elif actual != expected:
            failures.append(_hash_mismatch_message(dataset_id, expected, actual))
    if failures:
        if not accept_new_upstream_data:
            raise PinnedHashMismatchError(
                "pinned fixture hash mismatch:\n" + "\n".join(failures)
            )
        for failure in failures:
            print(
                f"WARNING: accepting new upstream data: {failure}",
                file=sys.stderr,
            )
    return actual_by_dataset


def require(condition: bool, message: str) -> None:
    """Fail regeneration loudly (never silently write a bad fixture)."""
    if not condition:
        raise ValueError(message)


def epoch_ms(year: int, month: int, day: int = 1) -> int:
    """UTC epoch milliseconds for a calendar date (period start)."""
    # Pin the ns unit explicitly: pandas 3 defaults Timestamp to the
    # coarser us resolution (``.value`` still reports ns today, but
    # depending on that undocumented-in-resolution behaviour is
    # fragile); ns counts divided by 10**6 are epoch milliseconds.
    return pd.Timestamp(year, month, day, tz="UTC").as_unit("ns").value // 10**6


def check_series(timestamps_ms: np.ndarray, values: np.ndarray) -> None:
    require(timestamps_ms.ndim == 1 and values.ndim == 1, "series must be 1-D")
    require(
        len(timestamps_ms) == len(values) and len(values) > 0,
        "timestamps/values length mismatch or empty",
    )
    require(
        bool(np.all(np.diff(timestamps_ms) > 0)),
        "timestamps are not strictly increasing",
    )
    require(bool(np.all(np.isfinite(values))), "non-finite value in dataset")


# ---------------------------------------------------------------------------
# Reference computations (NumPy), mirroring docs/data-contract.md.
# ---------------------------------------------------------------------------


def reference_summary(timestamps_ms: np.ndarray, values: np.ndarray) -> dict:
    return {
        "count": int(len(values)),
        "start_ms": int(timestamps_ms[0]),
        "end_ms": int(timestamps_ms[-1]),
        "mean": float(np.mean(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def reference_count_in_window(
    timestamps_ms: np.ndarray, start_ms: int, end_ms: int
) -> int:
    lo = int(np.searchsorted(timestamps_ms, start_ms, side="left"))
    hi = int(np.searchsorted(timestamps_ms, end_ms, side="left"))
    return hi - lo


def reference_largest_gap_ms(timestamps_ms: np.ndarray) -> int:
    if len(timestamps_ms) == 1:
        return 0
    return int(np.max(np.diff(timestamps_ms)))


def reference_gap_count_over(timestamps_ms: np.ndarray, threshold_ms: int) -> int:
    return int(np.sum(np.diff(timestamps_ms) > threshold_ms))


def reference_rolling_mean(
    timestamps_ms: np.ndarray, values: np.ndarray, window_ms: int
) -> list[float]:
    """Trailing mean over ``(t - window_ms, t]`` for every sample."""
    output = []
    for index, anchor in enumerate(timestamps_ms):
        lo = int(np.searchsorted(timestamps_ms, anchor - window_ms, side="right"))
        output.append(float(np.mean(values[lo : index + 1])))
    return output


def reference_downsample(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    start_ms: int,
    end_ms: int,
    bucket_ms: int,
    aggregation: str,
) -> tuple[list[int], list[float]]:
    """Aggregate ``[start, end)`` into half-open buckets of ``bucket_ms``."""
    require(start_ms < end_ms and bucket_ms > 0, "invalid downsample range")
    starts: list[int] = []
    aggregated: list[float] = []
    bucket_start = start_ms
    while bucket_start < end_ms:
        bucket_end = min(bucket_start + bucket_ms, end_ms)
        lo = int(np.searchsorted(timestamps_ms, bucket_start, side="left"))
        hi = int(np.searchsorted(timestamps_ms, bucket_end, side="left"))
        require(
            hi > lo,
            f"empty bucket [{bucket_start}, {bucket_end}) in success case",
        )
        window = values[lo:hi]
        if aggregation == "mean":
            result = float(np.mean(window))
        elif aggregation == "sum":
            result = float(np.sum(window))
        elif aggregation == "min":
            result = float(np.min(window))
        elif aggregation == "max":
            result = float(np.max(window))
        elif aggregation == "count":
            result = float(len(window))
        else:
            raise ValueError(f"unknown aggregation {aggregation!r}")
        starts.append(int(bucket_start))
        aggregated.append(result)
        bucket_start += bucket_ms
    return starts, aggregated


def reference_descriptive(
    values: np.ndarray, ddof: int = 0, bias_corrected: bool = False
) -> dict:
    """Moments matching ``scipy.stats`` under the explicit options.

    The defaults are the population (``ddof=0``) standard deviation
    and SciPy's biased estimators (``bias=True``, Fisher excess
    kurtosis) — the Rust contract's default-preserving choices.
    ``ddof=1`` is the sample standard deviation and
    ``bias_corrected=True`` is SciPy's ``bias=False``.
    """
    return {
        "count": int(len(values)),
        "sum": float(np.sum(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=ddof)),
        "skew": float(scipy_stats.skew(values, bias=not bias_corrected)),
        "kurtosis_excess": float(scipy_stats.kurtosis(values, bias=not bias_corrected)),
    }


def reference_acf_flat(
    values: np.ndarray,
    nlags: int,
    *,
    adjusted: bool = False,
    fft: bool = False,
    alpha: float = 0.0,
    bartlett_confint: bool = True,
) -> list[float]:
    """Flat statsmodels ``acf`` output under its explicit options.

    With ``alpha > 0`` the flat layout is ``[acf, confint_lower,
    confint_upper]`` (the Rust contract's documented alignment);
    with ``alpha == 0.0`` it is the bare ACF. ``result_object=True``
    is the statsmodels 0.15 spelling of the legacy confint return.
    """
    result = sm_acf(
        values,
        nlags=nlags,
        adjusted=adjusted,
        fft=fft,
        alpha=alpha if alpha > 0 else None,
        bartlett_confint=bartlett_confint,
        result_object=True,
    )
    flat = [float(v) for v in result.acf]
    if alpha > 0:
        flat.extend(float(v) for v in result.confint[:, 0])
        flat.extend(float(v) for v in result.confint[:, 1])
    return flat


def reference_pacf_flat(
    values: np.ndarray,
    nlags: int,
    *,
    method: str = "ywadjusted",
    alpha: float = 0.0,
) -> list[float]:
    """Flat statsmodels ``pacf`` output under its explicit options.

    With ``alpha > 0`` the flat layout is ``[pacf, confint_lower,
    confint_upper]``; with ``alpha == 0.0`` it is the bare PACF.
    """
    result = sm_pacf(
        values,
        nlags=nlags,
        method=method,
        alpha=alpha if alpha > 0 else None,
        result_object=True,
    )
    flat = [float(v) for v in result.pacf]
    if alpha > 0:
        flat.extend(float(v) for v in result.confint[:, 0])
        flat.extend(float(v) for v in result.confint[:, 1])
    return flat


def reference_rolling_std(
    timestamps_ms: np.ndarray, values: np.ndarray, window_ms: int
) -> list[float]:
    """Population std over ``(t - window_ms, t]`` for every sample."""
    output = []
    for index, anchor in enumerate(timestamps_ms):
        lo = int(np.searchsorted(timestamps_ms, anchor - window_ms, side="right"))
        output.append(float(np.std(values[lo : index + 1])))
    return output


def reference_acf(values: np.ndarray, nlags: int) -> list[float]:
    """ACF with ``adjusted=False`` (statsmodels' default denominator)."""
    centred = values - np.mean(values)
    denominator = float(np.sum(centred * centred))
    return [
        float(np.sum(centred[: len(values) - lag] * centred[lag:]) / denominator)
        for lag in range(nlags + 1)
    ]


def reference_pacf(values: np.ndarray, nlags: int) -> list[float]:
    """PACF via Levinson-Durbin on adjusted autocovariances.

    This is the recursion behind statsmodels' default
    ``pacf(method="ywadjusted")`` (its Yule-Walker solver solves the
    same Toeplitz systems order by order); ``test_golden_fixtures.py``
    recomputes with statsmodels itself.
    """
    centred = values - np.mean(values)
    n = len(values)
    gamma = np.array(
        [
            float(np.sum(centred[: n - lag] * centred[lag:]) / (n - lag))
            for lag in range(nlags + 1)
        ]
    )
    output = [1.0]
    if nlags == 0:
        return output
    coefficients = np.array([gamma[1] / gamma[0]])
    output.append(float(coefficients[0]))
    sigma = gamma[0] - coefficients[0] * gamma[1]
    for order in range(2, nlags + 1):
        phi_kk = (
            gamma[order] - float(np.dot(coefficients, gamma[order - 1 : 0 : -1]))
        ) / sigma
        updated = np.empty(order)
        updated[: order - 1] = coefficients - phi_kk * coefficients[::-1]
        updated[order - 1] = phi_kk
        coefficients = updated
        sigma *= 1.0 - phi_kk * phi_kk
        output.append(float(phi_kk))
    return output


def reference_adf(
    values: np.ndarray,
    maxlag: int,
    regression: str,
    autolag: str | None = None,
) -> dict:
    """ADF statistic/p-value/critical values via statsmodels.

    ``result_object=True`` opts into the ``ADFullerResult`` return
    now: statsmodels 0.15 deprecates the plain-tuple default (a
    FutureWarning that becomes the default in 0.16), and the
    result-object fields carry exactly the former tuple values, so
    the fixture values are unaffected. ``autolag=None`` is the
    explicit-lag mode; ``"AIC"``/``"BIC"``/``"t-stat"`` run the
    statsmodels search (``maxlag=0`` there means statsmodels'
    inferred cap). ``used_lag`` is the lag actually fitted.
    """
    # The contract's flat boundary encodes statsmodels'
    # ``maxlag=None`` (inferred cap) as ``maxlag=0`` in autolag
    # modes; translate it back for the statsmodels call (its own
    # ``maxlag=0`` would search only lag 0).
    statsmodels_maxlag = None if (autolag is not None and maxlag == 0) else maxlag
    adf_result = adfuller(
        values,
        maxlag=statsmodels_maxlag,
        regression=regression,
        autolag=autolag,
        result_object=True,
    )
    return {
        "statistic": float(adf_result.statistic),
        "p_value": float(adf_result.pvalue),
        "critical_1pct": float(adf_result.critical_values["1%"]),
        "critical_5pct": float(adf_result.critical_values["5%"]),
        "critical_10pct": float(adf_result.critical_values["10%"]),
        "n_observations": int(adf_result.nobs),
        "used_lag": int(adf_result.lags),
    }


def reference_adf_exog(
    values: np.ndarray, maxlag: int, regression: str, exog: np.ndarray
) -> dict:
    """ADF with exogenous regressors under this contract's design.

    Statsmodels 0.15 ``adfuller`` has no ``exog`` parameter, so this
    reference implements the documented design directly with NumPy
    least squares (level, lagged differences, deterministic terms,
    then ``exog[t]`` per regression row ``t``) and applies
    statsmodels' regression-only MacKinnon surfaces at the final
    sample size — the same nominal handling the Rust contract
    documents. Independent of the Rust QR path.
    """
    n = len(values)
    rows: list[list[float]] = []
    target: list[float] = []
    for t in range(maxlag + 1, n):
        row = [float(values[t - 1])]
        row += [float(values[t - j] - values[t - j - 1]) for j in range(1, maxlag + 1)]
        trend = float(t - (maxlag + 1) + 1)
        if regression in ("c", "ct", "ctt"):
            row.append(1.0)
        if regression in ("ct", "ctt"):
            row.append(trend)
        if regression == "ctt":
            row.append(trend * trend)
        row += [float(v) for v in exog[t]]
        rows.append(row)
        target.append(float(values[t] - values[t - 1]))
    design = np.array(rows, dtype=float)
    outcome = np.array(target, dtype=float)
    beta, _, _, _ = np.linalg.lstsq(design, outcome, rcond=None)
    resid = outcome - design @ beta
    dof = len(outcome) - design.shape[1]
    sigma_sq = float(resid @ resid) / dof
    xtx_inv_00 = float(np.linalg.inv(design.T @ design)[0, 0])
    statistic = float(beta[0] / np.sqrt(sigma_sq * xtx_inv_00))
    crit = mackinnoncrit(1, regression=regression, nobs=len(outcome))
    return {
        "statistic": statistic,
        "p_value": float(mackinnonp(statistic, regression=regression, N=1)),
        "critical_1pct": float(crit[0]),
        "critical_5pct": float(crit[1]),
        "critical_10pct": float(crit[2]),
        "n_observations": int(len(outcome)),
        "used_lag": int(maxlag),
    }


def reference_kpss(
    values: np.ndarray, regression: str, nlags: str | int = "auto"
) -> dict:
    """KPSS statistic/p-value/lags/critical values via statsmodels."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=InterpolationWarning,
            message="The test statistic is outside of the range of p-values available in the look-up table.*",
        )
        result = sm_kpss(values, regression=regression, nlags=nlags, result_object=True)
    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "lags": int(result.lags),
        "critical_10pct": float(result.critical_values["10%"]),
        "critical_5pct": float(result.critical_values["5%"]),
        "critical_2p5pct": float(result.critical_values["2.5%"]),
        "critical_1pct": float(result.critical_values["1%"]),
    }


def _pp_regression_residuals(values: np.ndarray, regression: str) -> np.ndarray:
    """Residuals of the PP test regression (mean-centred, arch's stat fit)."""
    nobs = len(values) - 1
    centred = values - values.mean()
    columns = [centred[:-1], np.ones(nobs)]
    if regression == "ct":
        columns.append(np.arange(1, nobs + 1, dtype=float))
    design = np.column_stack(columns)
    beta, *_ = np.linalg.lstsq(design, centred[1:], rcond=None)
    return centred[1:] - design @ beta


def _pp_automatic_lags(values: np.ndarray, regression: str) -> int:
    """Andrews/Newey-West Bartlett bandwidth on the PP residuals, truncated.

    Mirrors the documented ``"auto"`` rule: arch's ``auto_bandwidth``
    applied to the test-regression residuals, truncated to an integer
    lag and capped at ``n - 1``.
    """
    bandwidth = float(
        auto_bandwidth(_pp_regression_residuals(values, regression), kernel="ba")
    )
    return int(min(bandwidth, len(values) - 1))


def _pp_p_value(statistic: float, regression: str) -> float:
    """arch's adf-t MacKinnon p-value surface at ``statistic``."""
    return float(
        arch_mackinnonp(
            statistic, regression=regression, num_unit_roots=1, dist_type="adf-t"
        )
    )


def _pp_critical_2p5(observations: int, regression: str) -> float:
    """The 2.5% PP critical value as the 0.025 crossing of arch's adf-t surface.

    arch publishes 1/5/10% critical-value surfaces only; this inverts
    the p-value surface starting from the finite-sample 1% and 5%
    critical values. The p-value surface does not depend on the sample
    size, so for short series both seeds can lie below 0.025 (e.g.
    n = 10 under "c"); the bracket is expanded until it straddles the
    target before bisecting.
    """
    critical = arch_mackinnoncrit(
        1, regression=regression, nobs=observations, dist_type="adf-t"
    )
    low, high = sorted((float(critical[0]), float(critical[1])))
    step = max(high - low, 1.0)
    while _pp_p_value(high, regression) <= 0.025:
        high += step
        step *= 2
    step = max(high - low, 1.0)
    while _pp_p_value(low, regression) >= 0.025:
        low -= step
        step *= 2
    for _ in range(200):
        middle = (low + high) / 2
        if middle == low or middle == high:
            break
        if _pp_p_value(middle, regression) > 0.025:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def reference_phillips_perron(
    values: np.ndarray, regression: str, lags_mode: str, lags: int = 0
) -> dict:
    """Phillips-Perron Z-tau/Z-alpha statistic, p-value, lags and critical values.

    The truncation lag is resolved by the documented rules (auto: the
    arch ``auto_bandwidth`` plug-in on the PP residuals; legacy:
    Schwert; explicit: the caller's value) and passed explicitly to
    ``arch.unitroot.PhillipsPerron``, the golden reference for the
    statistic, p-value and 1/5/10% critical values. The 2.5% critical
    value is the 0.025 crossing of arch's adf-t p-value surface.
    """
    n = len(values)
    if lags_mode in ("", "auto"):
        resolved = _pp_automatic_lags(values, regression)
    elif lags_mode == "legacy":
        resolved = min(int(np.ceil(12 * (n / 100) ** 0.25)), n - 1)
    else:
        resolved = int(lags)
    tau = PhillipsPerron(values, lags=resolved, trend=regression)
    rho = PhillipsPerron(values, lags=resolved, trend=regression, test_type="rho")
    observations = n - 1
    return {
        "statistic": float(tau.stat),
        "alpha_statistic": float(rho.stat),
        "p_value": float(tau.pvalue),
        "lags": int(tau.lags),
        "critical_10pct": float(tau.critical_values["10%"]),
        "critical_5pct": float(tau.critical_values["5%"]),
        "critical_2p5pct": _pp_critical_2p5(observations, regression),
        "critical_1pct": float(tau.critical_values["1%"]),
    }


def reference_zivot_andrews(
    values: np.ndarray,
    maxlag: int,
    regression: str,
    autolag: str,
    trim: float = 0.15,
) -> dict:
    """Zivot-Andrews statistic/p-value/critical values/lag/break via statsmodels.

    ``autolag=""`` is statsmodels' ``autolag=None`` (no search); the
    three search spellings reuse statsmodels' own up-front ADF
    selection on the constant+trend model. ``trim`` is the fraction
    excluded at each end of the break search.
    """
    statistic, p_value, critical, baselag, bpidx = sm_zivot_andrews(
        values,
        trim=trim,
        maxlag=maxlag,
        regression=regression,
        autolag=autolag or None,
    )
    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "critical_1pct": float(critical["1%"]),
        "critical_5pct": float(critical["5%"]),
        "critical_10pct": float(critical["10%"]),
        "used_lag": int(baselag),
        "break_index": int(bpidx),
    }


def reference_arch_lm(values: np.ndarray, lags: int) -> dict:
    """Engle ARCH-LM test exactly as statsmodels ``het_arch`` computes it.

    ``lags == 0`` is the documented default sentinel: statsmodels'
    ``nlags=None`` resolves to ``min(10, n // 5)``.
    """
    resolved = min(10, len(values) // 5) if lags == 0 else int(lags)
    lm, lm_p, f_value, f_p = het_arch(
        values,
        nlags=None if lags == 0 else resolved,
        result_object=True,
    )[:4]
    return {
        "lm": float(lm),
        "lmpval": float(lm_p),
        "fval": float(f_value),
        "fpval": float(f_p),
        "lags": int(resolved),
    }


def reference_garch(values: np.ndarray, horizon: int) -> dict:
    """Constant-mean GARCH(1,1) fit and variance forecasts from arch.

    ``rescale=False`` keeps every reported quantity on the input
    scale (arch's default rescaling would report the likelihood and
    criteria of the rescaled series); the model is
    ``arch_model(y, mean="Constant", vol="GARCH", p=1, q=1)``.
    """
    fit = arch_model(values, mean="Constant", vol="GARCH", p=1, q=1, rescale=False).fit(
        disp="off"
    )
    forecasts = fit.forecast(horizon=horizon, reindex=False).variance.values[0]
    parameters = [float(value) for value in np.asarray(fit.params)]
    variance = [float(value) ** 2 for value in np.asarray(fit.conditional_volatility)]
    return {
        "mu": parameters[0],
        "omega": parameters[1],
        "alpha": parameters[2],
        "beta": parameters[3],
        "persistence": parameters[2] + parameters[3],
        "loglikelihood": float(fit.loglikelihood),
        "aic": float(fit.aic),
        "bic": float(fit.bic),
        "conditional_variance": variance,
        "forecasts": [float(value) for value in forecasts],
    }


def reference_gjr_garch(values: np.ndarray, horizon: int) -> dict:
    """Constant-mean GJR-GARCH(1,1) fit and variance forecasts from arch.

    ``rescale=False`` keeps every reported quantity on the input
    scale; the model is
    ``arch_model(y, mean="Constant", vol="GARCH", p=1, o=1, q=1)``
    (arch's asymmetric GARCH is the GJR form). Persistence is
    ``alpha + beta + gamma / 2``, arch's stationarity expression.
    """
    fit = arch_model(
        values, mean="Constant", vol="GARCH", p=1, o=1, q=1, rescale=False
    ).fit(disp="off")
    forecasts = fit.forecast(horizon=horizon, reindex=False).variance.values[0]
    parameters = [float(value) for value in np.asarray(fit.params)]
    variance = [float(value) ** 2 for value in np.asarray(fit.conditional_volatility)]
    return {
        "mu": parameters[0],
        "omega": parameters[1],
        "alpha": parameters[2],
        "gamma": parameters[3],
        "beta": parameters[4],
        "persistence": parameters[2] + parameters[4] + parameters[3] / 2.0,
        "loglikelihood": float(fit.loglikelihood),
        "aic": float(fit.aic),
        "bic": float(fit.bic),
        "conditional_variance": variance,
        "forecasts": [float(value) for value in forecasts],
    }


# Deterministic seed and path count for arch's EGARCH simulation
# forecasts: arch exposes EGARCH multi-step forecasts only by simulation
# (its analytic forecast is one-step only), so the pinned seed makes the
# recorded reference reproducible while the Rust exact expectation stays
# well inside the contract's 5% forecast tolerance.
EGARCH_SIMULATION_SEED = 20261219
EGARCH_SIMULATIONS = 200_000


def reference_egarch(values: np.ndarray, horizon: int) -> dict:
    """Constant-mean EGARCH(1,1) fit and variance forecasts from arch.

    ``rescale=False`` keeps every reported quantity on the input
    scale; the model is
    ``arch_model(y, mean="Constant", vol="EGARCH", p=1, o=1, q=1)``.
    Persistence is ``beta``, arch's EGARCH stationarity expression
    (its constraint is ``sum beta <= 1``). The horizon forecasts are
    arch's seeded simulation mean because its analytic EGARCH forecast
    only supports horizon 1.
    """
    fit = arch_model(
        values, mean="Constant", vol="EGARCH", p=1, o=1, q=1, rescale=False
    ).fit(disp="off")
    rng = np.random.default_rng(EGARCH_SIMULATION_SEED)
    forecasts = fit.forecast(
        horizon=horizon,
        method="simulation",
        simulations=EGARCH_SIMULATIONS,
        rng=rng.standard_normal,
        reindex=False,
    ).variance.values[0]
    parameters = [float(value) for value in np.asarray(fit.params)]
    variance = [float(value) ** 2 for value in np.asarray(fit.conditional_volatility)]
    return {
        "mu": parameters[0],
        "omega": parameters[1],
        "alpha": parameters[2],
        "gamma": parameters[3],
        "beta": parameters[4],
        "persistence": parameters[4],
        "loglikelihood": float(fit.loglikelihood),
        "aic": float(fit.aic),
        "bic": float(fit.bic),
        "conditional_variance": variance,
        "forecasts": [float(value) for value in forecasts],
    }


def reference_seasonal_decompose(values: np.ndarray, period: int, model: str) -> dict:
    """Classical decomposition, centred filter, edge indices omitted.

    Mirrors statsmodels ``seasonal_decompose`` (two-sided default)
    but drops the NaN edge indices statsmodels reports: trend/resid
    start at ``filter_len // 2`` with ``n - filter_len + 1`` entries.
    """
    n = len(values)
    require(period >= 2 and n >= 2 * period, "invalid seasonal period")
    if period % 2 == 0:
        filt = np.array([0.5] + [1.0] * (period - 1) + [0.5]) / period
    else:
        filt = np.repeat(1.0 / period, period)
    filter_len = len(filt)
    start = filter_len // 2
    count = n - filter_len + 1
    trend = np.array(
        [
            float(np.dot(filt, values[i - start : i - start + filter_len]))
            for i in range(start, start + count)
        ]
    )
    indices = np.arange(start, start + count)
    if model == "multiplicative":
        require(bool(np.all(values > 0)), "multiplicative needs positive values")
        detrended = values[indices] / trend
    else:
        detrended = values[indices] - trend
    phases = np.array(
        [
            float(np.mean(detrended[indices % period == phase]))
            for phase in range(period)
        ]
    )
    if model == "multiplicative":
        phases = phases / np.mean(phases)
    else:
        phases = phases - np.mean(phases)
    seasonal = np.array([phases[i % period] for i in range(n)])
    if model == "multiplicative":
        resid = values[indices] / seasonal[indices] / trend
    else:
        resid = values[indices] - trend - seasonal[indices]
    return {
        "seasonal": [float(v) for v in seasonal],
        "trend": [float(v) for v in trend],
        "resid": [float(v) for v in resid],
        "trend_start_index": int(start),
    }


def reference_seasonal_decompose_options(
    values: np.ndarray,
    period: int,
    model: str,
    *,
    two_sided: bool = True,
    extrapolate_trend: int | str = 0,
) -> dict:
    """Seasonal decomposition under the filter/extrapolation options.

    Delegates the computation to statsmodels ``seasonal_decompose``
    (the ``"freq"`` alias is normalised to ``"period"`` first, as
    statsmodels 0.15 itself maps it) and slices the defined
    (non-NaN) trend segment, mirroring the contract's flat output:
    ``trend_start_index`` is the first defined index (0 when
    extrapolated, since the trend is then full-length).
    """
    if extrapolate_trend == "freq":
        extrapolate_trend = "period"
    result = sm_seasonal_decompose(
        values,
        model=model,
        period=period,
        two_sided=two_sided,
        extrapolate_trend=extrapolate_trend,
    )
    trend = np.asarray(result.trend, dtype=float)
    valid = ~np.isnan(trend)
    start = int(np.argmax(valid))
    return {
        "seasonal": [float(v) for v in np.asarray(result.seasonal, dtype=float)],
        "trend": [float(v) for v in trend[valid]],
        "resid": [float(v) for v in np.asarray(result.resid, dtype=float)[valid]],
        "trend_start_index": start,
    }


def reference_stl(
    values: np.ndarray,
    period: int,
    *,
    seasonal: int = 0,
    trend: int = 0,
    low_pass: int = 0,
    robust: bool = False,
    inner_iter: int = 0,
    outer_iter: int = 0,
) -> dict:
    """STL components via statsmodels ``STL``.

    Zero sentinels mean "statsmodels default": the windows are omitted
    from the constructor and the iteration counts fall back to
    ``fit(inner_iter=None, outer_iter=None)`` (2/15 for robust fits,
    5/0 otherwise), exactly the defaults the Rust export documents.
    """
    kwargs: dict[str, Any] = {"period": int(period), "robust": robust}
    if seasonal:
        kwargs["seasonal"] = int(seasonal)
    if trend:
        kwargs["trend"] = int(trend)
    if low_pass:
        kwargs["low_pass"] = int(low_pass)
    result = sm_stl(values, **kwargs).fit(
        inner_iter=inner_iter or None, outer_iter=outer_iter or None
    )
    return {
        "seasonal": [float(v) for v in result.seasonal],
        "trend": [float(v) for v in result.trend],
        "resid": [float(v) for v in result.resid],
    }


def reference_mstl(
    values: np.ndarray,
    periods: list[int],
    *,
    windows: list[int] | None = None,
    iterate: int = 2,
    trend: int = 0,
    low_pass: int = 0,
    inner_iter: int = 0,
    outer_iter: int = 0,
) -> list[float]:
    """MSTL components via statsmodels ``MSTL``.

    Zero sentinels mean "statsmodels default": the shared trend/low-pass
    windows and the iteration counts are omitted from the reference
    call, exactly the defaults the Rust export documents. Returns the
    flat layout ``[trend (n), seasonal_1 (n), ..., seasonal_k (n),
    resid (n)]``.
    """
    stl_kwargs: dict[str, int] = {}
    if trend:
        stl_kwargs["trend"] = int(trend)
    if low_pass:
        stl_kwargs["low_pass"] = int(low_pass)
    if inner_iter:
        stl_kwargs["inner_iter"] = int(inner_iter)
    if outer_iter:
        stl_kwargs["outer_iter"] = int(outer_iter)
    result = sm_mstl(
        values,
        periods=tuple(int(period) for period in periods),
        windows=None if windows is None else tuple(int(window) for window in windows),
        iterate=int(iterate),
        stl_kwargs=stl_kwargs or None,
    ).fit()
    seasonal = np.asarray(result.seasonal, dtype=float)
    if seasonal.ndim == 1:
        seasonal = seasonal[:, None]
    flat = [float(value) for value in np.asarray(result.trend, dtype=float)]
    for column in range(seasonal.shape[1]):
        flat.extend(float(value) for value in seasonal[:, column])
    flat.extend(float(value) for value in np.asarray(result.resid, dtype=float))
    return flat


def mstl_cases(values: np.ndarray, period: int) -> list[dict]:
    """MSTL parity cases: one period on the fixture, then a synthetic
    two-period series embedded in the case (``values`` override) under
    the statsmodels defaults and with explicit windows/iterations."""
    n = len(values)
    period = int(period)
    second = period + 5
    cases: list[dict] = []
    if n > 2 * period:
        cases.append(
            {
                "id": "mstl_single_period",
                "operation": "mstl",
                "periods": [period],
                "expected": reference_mstl(values, [period]),
            }
        )
    if n <= 2 * max(period, second):
        return cases
    t = np.arange(n, dtype=float)
    synthetic = (
        0.03 * t
        + 2.5 * np.sin(2 * np.pi * t / period)
        + 1.25 * np.sin(2 * np.pi * t / second)
        + 0.4 * np.cos(2 * np.pi * t / 7)
        + 0.1 * np.sin(2 * np.pi * t / 3)
    )
    synthetic_values = [float(value) for value in synthetic]
    periods = [period, second]
    cases.append(
        {
            "id": "mstl_two_periods",
            "operation": "mstl",
            "periods": periods,
            "values": synthetic_values,
            "expected": reference_mstl(synthetic, periods),
        }
    )
    explicit_windows = [7, 9]
    explicit_trend = 2 * second + 1
    cases.append(
        {
            "id": "mstl_two_periods_explicit_windows",
            "operation": "mstl",
            "periods": periods,
            "values": synthetic_values,
            "seasonal": explicit_windows,
            "trend": explicit_trend,
            "low_pass": explicit_trend,
            "iterate": 3,
            "expected": reference_mstl(
                synthetic,
                periods,
                windows=explicit_windows,
                iterate=3,
                trend=explicit_trend,
                low_pass=explicit_trend,
            ),
        }
    )
    return cases


GRANGER_TESTS = ("ssr_ftest", "ssr_chi2test", "lrtest", "params_ftest")


def reference_granger(y: np.ndarray, x: np.ndarray, max_lag: int) -> list[float]:
    """Flat per-lag Granger reference via statsmodels.

    Layout (9 values per lag, lag-major):
    ``[lag, ssr_f, ssr_f_p, ssr_chi2, ssr_chi2_p, lr, lr_p,
    params_f, params_f_p]`` -- ``grangercausalitytests`` with
    ``addconst=True`` on the column pair ``[y, x]`` (the null is that
    ``x`` does not Granger-cause ``y``).
    """
    data = np.column_stack([np.asarray(y, dtype=float), np.asarray(x, dtype=float)])
    results = grangercausalitytests(data, int(max_lag))
    flat: list[float] = []
    for lag in range(1, int(max_lag) + 1):
        tests = results[lag][0]
        flat.append(float(lag))
        for key in GRANGER_TESTS:
            statistic, p_value = tests[key][0], tests[key][1]
            flat.extend([float(statistic), float(p_value)])
    return flat


def granger_cases(values: np.ndarray, other: np.ndarray) -> list[dict]:
    """Bivariate Granger cases pairing two fixture datasets.

    Both columns are recorded explicitly in each case, so the expected
    values are self-contained: the fixture series is the target and
    the other dataset's leading window the candidate cause, then the
    roles swap (the overlap prefix keeps both columns equal-length).
    """
    values = np.asarray(values, dtype=float)
    other = np.asarray(other, dtype=float)
    overlap = min(len(values), len(other))
    y = values[:overlap]
    x = other[:overlap]
    return [
        {
            "id": "granger_y_fixture_x_other",
            "operation": "granger",
            "max_lag": 4,
            "y_values": [float(v) for v in y],
            "x_values": [float(v) for v in x],
            "expected": reference_granger(y, x, 4),
        },
        {
            "id": "granger_y_other_x_fixture",
            "operation": "granger",
            "max_lag": 3,
            "y_values": [float(v) for v in x],
            "x_values": [float(v) for v in y],
            "expected": reference_granger(x, y, 3),
        },
    ]


def garch_cases(
    values: np.ndarray, horizon: int = 5, limit: int | None = None
) -> list[dict]:
    """GARCH(1,1) case on the first differences of a fixture series.

    The differenced series is recorded in the case (like Granger's
    explicit columns), so the expected values are self-contained and
    the fixture axis is only used for its prefix timestamps. The
    per-case tolerances are the contract §10.17 documented ones:
    2% relative on parameters/log-likelihood/criteria and 5% on the
    conditional-variance path and forecasts (the Rust optimiser is
    Nelder-Mead, not arch's SLSQP).

    ``limit`` truncates the input before differencing. The sunspots case
    uses a 100-observation prefix: over the full differenced series the
    likelihood's supremum is on the IGARCH boundary (alpha + beta -> 1),
    where arch's SLSQP stops at an interior local optimum, so that full
    series is not a stable parity target. On the prefix the MLE is
    interior and both optimisers agree.

    The AirPassengers case has no limit and arch's own fit records
    persistence ``1.0000000000000002``: numerically on the IGARCH
    boundary, not an interior MLE. This contract enforces
    ``alpha + beta < 1`` by construction, so the Rust fit approaches the
    same boundary from below; the case is kept as a documented boundary
    comparison under the same per-case tolerances.
    """
    series = np.asarray(values, dtype=float)
    if limit is not None:
        series = series[: limit + 1]
    differenced = np.diff(series)
    return [
        {
            "id": "garch_constant_diff",
            "operation": "garch",
            "values": [float(v) for v in differenced],
            "horizon": int(horizon),
            "parameter_relative_tolerance": 0.02,
            "variance_relative_tolerance": 0.05,
            "expected": reference_garch(differenced, horizon),
        }
    ]


def gjr_garch_cases(
    values: np.ndarray, horizon: int = 5, limit: int | None = None
) -> list[dict]:
    """GJR-GARCH(1,1) case on the first differences of a fixture series.

    Same self-contained layout and per-case tolerances as
    :func:`garch_cases` (contract §10.17): the differenced series is
    recorded in the case, 2% relative on parameters/persistence/
    log-likelihood/criteria and 5% on the conditional-variance path and
    forecasts. arch is the independent reference; its ``p=1, o=1, q=1``
    GARCH is the GJR form with the asymmetric ``gamma`` term.

    ``limit`` truncates the input before differencing (the sunspots
    case uses the same 100-observation prefix as GARCH).
    """
    series = np.asarray(values, dtype=float)
    if limit is not None:
        series = series[: limit + 1]
    differenced = np.diff(series)
    return [
        {
            "id": "gjr_garch_constant_diff",
            "operation": "gjr_garch",
            "values": [float(v) for v in differenced],
            "horizon": int(horizon),
            "parameter_relative_tolerance": 0.02,
            "variance_relative_tolerance": 0.05,
            "expected": reference_gjr_garch(differenced, horizon),
        }
    ]


def egarch_cases(
    values: np.ndarray, horizon: int = 5, limit: int | None = None
) -> list[dict]:
    """EGARCH(1,1) case on the first differences of a fixture series.

    Same self-contained layout and per-case tolerances as
    :func:`garch_cases` (contract §10.17): the differenced series is
    recorded in the case, 2% relative on parameters/persistence/
    log-likelihood/criteria and 5% on the conditional-variance path and
    forecasts. arch is the independent reference; its
    ``p=1, o=1, q=1`` EGARCH is the log-variance model with the
    symmetric ``alpha`` and asymmetric ``gamma`` innovation terms and
    persistence ``beta``.

    ``limit`` truncates the input before differencing (the sunspots
    case uses the same 100-observation prefix as GARCH). Only series
    whose arch fit is interior are used: on the AirPassengers difference
    arch's EGARCH hits its ``beta = 1`` boundary (or a worse local
    optimum), where this contract's enforced ``beta < 1`` fit is not a
    stable parity target, so the EGARCH cases live on Mauna Loa CO2 and
    Sunspots.
    """
    series = np.asarray(values, dtype=float)
    if limit is not None:
        series = series[: limit + 1]
    differenced = np.diff(series)
    return [
        {
            "id": "egarch_constant_diff",
            "operation": "egarch",
            "values": [float(v) for v in differenced],
            "horizon": int(horizon),
            "parameter_relative_tolerance": 0.02,
            "variance_relative_tolerance": 0.05,
            # arch only simulates EGARCH multi-step forecasts; the seed
            # and path count make the recorded mean reproducible.
            "simulation_seed": EGARCH_SIMULATION_SEED,
            "simulations": EGARCH_SIMULATIONS,
            "expected": reference_egarch(differenced, horizon),
        }
    ]


VAR_SEED = 20261218


def var_model_data() -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 2-series VAR(2) sample plus a 2-column exog path.

    Seeded ``Generator(PCG64, seed=VAR_SEED)``: a stationary VAR(2) with
    ``A1 = [[0.5, 0.1], [-0.2, 0.4]]``, ``A2 = [[0.2, -0.1], [0.1, 0.25]]``
    and intercept ``[1.0, -0.5]``, 60 observations, standard-normal
    innovations. The exogenous path is a linear ramp plus a sinusoid, so
    it is neither collinear with the intercept nor with the lags.
    """
    rng = np.random.default_rng(VAR_SEED)
    n = 60
    a1 = np.array([[0.5, 0.1], [-0.2, 0.4]])
    a2 = np.array([[0.2, -0.1], [0.1, 0.25]])
    intercept = np.array([1.0, -0.5])
    y = np.zeros((n, 2))
    for t in range(2, n):
        y[t] = intercept + a1 @ y[t - 1] + a2 @ y[t - 2] + rng.normal(0.0, 1.0, 2)
    exog = np.column_stack([np.linspace(-1.0, 1.0, n), np.sin(np.arange(n) / 5.0)])
    return y, exog


def reference_var_components(
    y: np.ndarray, exog: np.ndarray | None, order: int, start: int
) -> dict:
    """Equation-wise OLS VAR fit on target rows ``start..n``.

    Mirrors statsmodels ``_estimate_var`` (``offset = start - order``)
    with explicit NumPy: design ``[1, exog_t, y_{t-1}, ..., y_{t-p}]``,
    ``lstsq`` coefficients, residuals, unbiased covariance and the
    Lütkepohl information criteria from the ML covariance.
    """
    y = np.asarray(y, dtype=float)
    n, k = y.shape
    exog_values = None if exog is None else np.asarray(exog, dtype=float)
    n_exog = 0 if exog_values is None else exog_values.shape[1]
    nobs = n - start
    parameters = 1 + n_exog + k * order
    design = np.empty((nobs, parameters))
    for row in range(nobs):
        t = start + row
        design[row, 0] = 1.0
        if exog_values is not None:
            design[row, 1 : 1 + n_exog] = exog_values[t]
        for lag in range(1, order + 1):
            design[row, 1 + n_exog + (lag - 1) * k : 1 + n_exog + lag * k] = y[t - lag]
    sample = y[start:]
    params, *_ = np.linalg.lstsq(design, sample, rcond=1e-15)
    resid = sample - design @ params
    df_resid = nobs - parameters
    sse = resid.T @ resid
    sigma_u = sse / df_resid
    sigma_u_mle = sse / nobs
    log_det = np.linalg.slogdet(sigma_u_mle)[1]
    free_params = order * k * k + k * (1 + n_exog)
    aic = log_det + 2.0 / nobs * free_params
    bic = log_det + np.log(nobs) / nobs * free_params
    hqic = log_det + 2.0 * np.log(np.log(nobs)) / nobs * free_params
    fpe = ((nobs + parameters) / df_resid) ** k * np.exp(log_det)
    return {
        "params": params,
        "resid": resid,
        "sigma_u": sigma_u,
        "nobs": nobs,
        "df_resid": df_resid,
        "criteria": [float(aic), float(bic), float(hqic), float(fpe)],
    }


def reference_var_fit(
    y: np.ndarray, exog: np.ndarray | None, order: int
) -> list[float]:
    """Flat ``var_fit_series`` layout: params, residuals, sigma_u, ICs."""
    fit = reference_var_components(y, exog, order, order)
    return (
        [float(v) for v in fit["params"].ravel()]
        + [float(v) for v in fit["resid"].ravel()]
        + [float(v) for v in fit["sigma_u"].ravel()]
        + fit["criteria"]
    )


def reference_var_select_order(
    y: np.ndarray, exog: np.ndarray | None, maxlags: int
) -> list[float]:
    """Flat ``var_select_order_series`` layout over ``p = 1..=maxlags``."""
    rows = []
    for order in range(1, maxlags + 1):
        fit = reference_var_components(y, exog, order, maxlags)
        rows.append(fit["criteria"])
    criteria = np.asarray(rows)
    selected = criteria.argmin(axis=0) + 1
    flat = [float(v) for v in criteria.ravel()] + [float(v) for v in selected]
    return flat


def reference_var_forecast(
    y: np.ndarray,
    exog: np.ndarray | None,
    order: int,
    steps: int,
    exog_future: np.ndarray | None,
) -> list[float]:
    """Flat ``var_forecast_series`` layout (statsmodels ``forecast``)."""
    fit = reference_var_components(y, exog, order, order)
    params = fit["params"]
    k = y.shape[1]
    n = y.shape[0]
    n_exog = 0 if exog is None else exog.shape[1]
    future_values = (
        None if exog_future is None else np.asarray(exog_future, dtype=float)
    )
    coefs = np.empty((order, k, k))
    for lag in range(1, order + 1):
        block = params[1 + n_exog + (lag - 1) * k : 1 + n_exog + lag * k]
        coefs[lag - 1] = block.T
    forecasts = np.zeros((steps, k))
    for step in range(steps):
        value = params[0].copy()
        if future_values is not None:
            value += future_values[step] @ params[1 : 1 + n_exog]
        for lag in range(1, order + 1):
            if step < lag:
                prior = y[n + step - lag]
            else:
                prior = forecasts[step - lag]
            value += coefs[lag - 1] @ prior
        forecasts[step] = value
    return [float(v) for v in forecasts.ravel()]


def reference_var_irf_fevd(
    y: np.ndarray, exog: np.ndarray | None, order: int, periods: int
) -> list[float]:
    """Flat ``var_irf_fevd_series`` layout: orth IRFs then FEVD.

    Explicit MA recursion ``Phi_h = sum_j Phi_{h-j} A_j``, orthogonalised
    by the lower Cholesky factor of ``sigma_u``; the FEVD normalises the
    cumulative squared orthogonal responses by the forecast-error MSE
    diagonal (statsmodels ``irf``/``fevd``).
    """
    fit = reference_var_components(y, exog, order, order)
    params = fit["params"]
    sigma_u = fit["sigma_u"]
    k = y.shape[1]
    n_exog = 0 if exog is None else exog.shape[1]
    coefs = np.empty((order, k, k))
    for lag in range(1, order + 1):
        block = params[1 + n_exog + (lag - 1) * k : 1 + n_exog + lag * k]
        coefs[lag - 1] = block.T
    factor = np.linalg.cholesky(sigma_u)
    phi = np.zeros((periods + 1, k, k))
    phi[0] = np.eye(k)
    for horizon in range(1, periods + 1):
        for lag in range(1, min(horizon, order) + 1):
            phi[horizon] += phi[horizon - lag] @ coefs[lag - 1]
    orth = np.array([matrix @ factor for matrix in phi])
    cumulative = (orth[:periods] ** 2).cumsum(axis=0)
    covariance = np.zeros((k, k))
    mse = np.empty((periods, k))
    for horizon in range(periods):
        covariance += phi[horizon] @ sigma_u @ phi[horizon].T
        mse[horizon] = np.diag(covariance)
    fevd = np.empty_like(cumulative)
    for horizon in range(periods):
        fevd[horizon] = (cumulative[horizon].T / mse[horizon]).T
    decomp = fevd.swapaxes(0, 1)
    return [float(v) for v in orth.ravel()] + [float(v) for v in decomp.ravel()]


def var_cases() -> list[dict]:
    """VAR(p) golden cases: a 2-series VAR(2) with/without exog.

    The multi-column data is embedded in each case (the fixture's own
    single-column axis is unrelated), so the expected values are
    self-contained exactly like the Granger column pairs.
    """
    y, exog = var_model_data()
    flat = [float(v) for v in y.ravel()]
    flat_exog = [float(v) for v in exog.ravel()]
    steps = 5
    periods = 4
    cases: list[dict] = []
    for suffix, extra, future in (
        ("no_exog", {}, None),
        (
            "exog",
            {"exog_values": flat_exog, "n_exog": 2},
            exog[-steps:],
        ),
    ):
        exog_arg = exog if extra else None
        cases.append(
            {
                "id": f"var_fit_{suffix}",
                "operation": "var_fit",
                "endog_values": flat,
                "n_series": 2,
                "order": 2,
                **extra,
                "expected": reference_var_fit(y, exog_arg, 2),
            }
        )
        if future is not None:
            cases.append(
                {
                    "id": f"var_forecast_{suffix}",
                    "operation": "var_forecast",
                    "endog_values": flat,
                    "n_series": 2,
                    "order": 2,
                    "steps": steps,
                    **extra,
                    "exog_future": [float(v) for v in future.ravel()],
                    "expected": reference_var_forecast(y, exog_arg, 2, steps, future),
                }
            )
        else:
            cases.append(
                {
                    "id": f"var_forecast_{suffix}",
                    "operation": "var_forecast",
                    "endog_values": flat,
                    "n_series": 2,
                    "order": 2,
                    "steps": steps,
                    "expected": reference_var_forecast(y, None, 2, steps, None),
                }
            )
        cases.append(
            {
                "id": f"var_irf_fevd_{suffix}",
                "operation": "var_irf_fevd",
                "endog_values": flat,
                "n_series": 2,
                "order": 2,
                "periods": periods,
                **extra,
                "expected": reference_var_irf_fevd(y, exog_arg, 2, periods),
            }
        )
    cases.append(
        {
            "id": "var_select_order_no_exog",
            "operation": "var_select_order",
            "endog_values": flat,
            "n_series": 2,
            "maxlags": 4,
            "expected": reference_var_select_order(y, None, 4),
        }
    )
    cases.append(
        {
            "id": "var_select_order_exog",
            "operation": "var_select_order",
            "endog_values": flat,
            "n_series": 2,
            "exog_values": flat_exog,
            "n_exog": 2,
            "maxlags": 3,
            "expected": reference_var_select_order(y, exog, 3),
        }
    )
    cases.append(
        {
            "id": "var_fit_order_zero_error",
            "operation": "var_fit",
            "endog_values": flat,
            "n_series": 2,
            "order": 0,
            "expect_error": "invalid VAR order",
        }
    )
    return cases


JOHANSEN_SEED = 20261219


def johansen_model_data() -> np.ndarray:
    """Deterministic 3-series cointegrated sample.

    Seeded ``Generator(PCG64, seed=JOHANSEN_SEED)``: two independent
    random walks drive three observed series; the third is (mostly) a
    linear combination of the first two, so the system has two common
    trends and one stationary cointegrating relation. 80 observations.
    """
    rng = np.random.default_rng(JOHANSEN_SEED)
    n = 80
    common_1 = np.cumsum(rng.normal(0.0, 1.0, n))
    common_2 = np.cumsum(rng.normal(0.0, 1.0, n))
    noise = rng.normal(0.0, 0.5, (n, 3))
    return np.column_stack(
        [
            common_1 + noise[:, 0],
            common_2 + noise[:, 1],
            0.8 * common_1 + 0.3 * common_2 + noise[:, 2],
        ]
    )


def _johansen_detrend(y: np.ndarray, order: int) -> np.ndarray:
    """statsmodels' ``detrend``: OLS on a Vandermonde polynomial of
    ``linspace(-1, 1, n)`` (degree ``order``), or no-op for ``-1``."""
    if order == -1:
        return np.asarray(y, dtype=float).copy()
    x = np.vander(np.linspace(-1, 1, len(y)), order + 1)
    return y - x @ (np.linalg.pinv(x) @ y)


def _johansen_lagmat(dx: np.ndarray, lags: int) -> np.ndarray:
    """Forward-trimmed lag matrix: row ``r`` is
    ``[dx[r-1], ..., dx[r-lags]]`` with zero padding before the start."""
    n, k = dx.shape
    z = np.zeros((n, k * lags))
    for row in range(n):
        for lag in range(1, lags + 1):
            if row - lag >= 0:
                z[row, (lag - 1) * k : lag * k] = dx[row - lag]
    return z


def _johansen_resid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Residual of ``y`` on ``x`` by the Moore-Penrose inverse."""
    if x.size == 0:
        return y.copy()
    return y - x @ (np.linalg.pinv(x) @ y)


def _johansen_canonical_evec(evec: np.ndarray) -> np.ndarray:
    """Sign-pin each eigenvector column: first non-zero entry positive.

    statsmodels only flips the whole matrix by its first non-zero
    entry, leaving LAPACK's per-column signs arbitrary; the export pins
    each column so parity is checkable across libraries.
    """
    d = np.array(evec, dtype=float, copy=True)
    for column in range(d.shape[1]):
        entries = d[:, column]
        non_zero = np.flatnonzero(entries != 0)
        if non_zero.size and entries[non_zero[0]] < 0:
            d[:, column] = -entries
    return d


def reference_johansen(
    endog: np.ndarray, det_order: int, k_ar_diff: int
) -> list[float]:
    """Flat ``johansen_cointegration_series`` layout.

    Explicit NumPy transcription of the statsmodels 0.15
    ``coint_johansen`` steps: detrend the levels, build the lagged
    differences, residualise the aligned differences and lagged level,
    form the moment matrices, solve the generalized eigenproblem,
    normalise ``d' S11 d = I`` and emit the statistics and critical
    values.
    """
    from statsmodels.tsa.coint_tables import c_sja, c_sjt

    endog = np.asarray(endog, dtype=float)
    n, k = endog.shape
    f = 0 if det_order > -1 else det_order
    levels = _johansen_detrend(endog, det_order)
    dx = np.diff(levels, axis=0)
    z = _johansen_lagmat(dx, k_ar_diff)[k_ar_diff:]
    z = _johansen_detrend(z, f)
    dx = _johansen_detrend(dx[k_ar_diff:], f)
    r0t = _johansen_resid(dx, z)
    lx = _johansen_detrend(levels[: (n - k_ar_diff)][1:], f)
    rkt = _johansen_resid(lx, z)
    rows = rkt.shape[0]
    skk = rkt.T @ rkt / rows
    sk0 = rkt.T @ r0t / rows
    s00 = r0t.T @ r0t / rows
    sig = sk0 @ np.linalg.solve(s00, sk0.T)
    eigenvalues, eigenvectors = np.linalg.eig(np.linalg.solve(skk, sig))
    eigenvalues = np.real(eigenvalues)
    eigenvectors = np.real(eigenvectors)
    # d' S11 d = I, exactly statsmodels' Cholesky normalisation.
    factor = np.linalg.inv(np.linalg.cholesky(eigenvectors.T @ skk @ eigenvectors))
    normalised = eigenvectors @ factor
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    normalised = _johansen_canonical_evec(normalised[:, order])
    log_terms = np.log1p(-eigenvalues)
    trace = np.array([-rows * np.sum(log_terms[i:]) for i in range(k)])
    max_eig = np.array([-rows * log_terms[i] for i in range(k)])
    trace_cv = np.array([c_sjt(k - i, det_order) for i in range(k)]).ravel()
    max_eig_cv = np.array([c_sja(k - i, det_order) for i in range(k)]).ravel()
    return [
        float(value)
        for value in np.concatenate(
            [eigenvalues, normalised.ravel(), trace, max_eig, trace_cv, max_eig_cv]
        )
    ]


def johansen_cases() -> list[dict]:
    """Johansen cointegration cases on the bundled 3-series sample.

    The multivariate data is embedded in each case (the fixture's own
    single-column axis is unrelated), like the VAR and Granger cases.
    """
    y = johansen_model_data()
    flat = [float(v) for v in y.ravel()]
    cases: list[dict] = []
    for det_order in (-1, 0, 1):
        cases.append(
            {
                "id": f"johansen_det_order_{det_order}",
                "operation": "johansen",
                "endog_values": flat,
                "n_series": 3,
                "k_ar_diff": 1,
                "det_order": det_order,
                "expected": reference_johansen(y, det_order, 1),
            }
        )
    cases.append(
        {
            "id": "johansen_k_ar_diff_2",
            "operation": "johansen",
            "endog_values": flat,
            "n_series": 3,
            "k_ar_diff": 2,
            "det_order": 0,
            "expected": reference_johansen(y, 0, 2),
        }
    )
    cases.append(
        {
            "id": "johansen_invalid_det_order_error",
            "operation": "johansen",
            "endog_values": flat,
            "n_series": 3,
            "k_ar_diff": 1,
            "det_order": 2,
            "expect_error": "invalid det_order",
        }
    )
    return cases


VECM_SEED = 20261220


def vecm_model_data() -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 3-series cointegrated sample plus two exog columns.

    The endogenous matrix is the bundled Johansen sample (two common
    trends and one stationary cointegrating relation, 80 observations);
    the exogenous matrix is a seeded standard-normal draw so the exog
    cases are reproducible too.
    """
    y = johansen_model_data()
    rng = np.random.default_rng(VECM_SEED)
    exog = rng.normal(0.0, 1.0, (len(y), 2))
    return y, exog


def _vecm_outside(deterministic: str) -> int:
    """Deterministic columns outside the cointegration relation."""
    return int("co" in deterministic) + int("lo" in deterministic)


def _vecm_endog_matrices(
    y: np.ndarray,
    exog: np.ndarray | None,
    diff_lags: int,
    deterministic: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """statsmodels ``_endog_matrices``: aligned targets and short-run design."""
    p = diff_lags + 1
    k = y.shape[1]
    delta_y = np.diff(y, axis=0).T
    delta_y_1_t = delta_y[:, p - 1 :]
    t_rows = delta_y_1_t.shape[1]
    y_lag1 = y[p - 1 : -1].T
    stacks = [y_lag1]
    if "ci" in deterministic:
        stacks.append(np.ones(t_rows))
    if "li" in deterministic:
        stacks.append((np.arange(t_rows) + p)[None, :])
    y_lag1 = np.vstack(stacks)
    delta_x = np.zeros((diff_lags * k, t_rows))
    for column in range(t_rows if diff_lags > 0 else 0):
        delta_x[:, column] = delta_y[
            :, column + p - 2 : None if column - 1 < 0 else column - 1 : -1
        ].T.reshape(k * (p - 1))
    stacks = [delta_x]
    if "co" in deterministic:
        stacks.append(np.ones(t_rows))
    if "lo" in deterministic:
        stacks.append((np.arange(t_rows) + p + 1)[None, :])
    if exog is not None:
        stacks.append(exog[-t_rows:].T)
    delta_x = np.vstack(stacks)
    return delta_y_1_t, y_lag1, delta_x


def _vecm_fit(
    y: np.ndarray,
    exog: np.ndarray | None,
    diff_lags: int,
    rank: int,
    deterministic: str,
) -> dict:
    """Two-step reduced-rank VECM estimator (statsmodels ``_estimate_vecm_ml``).

    Explicit NumPy transcription: residualise the differenced series and
    the lagged levels on the short-run regressors, form the moment
    matrices, solve the generalized eigenproblem through its symmetric
    Cholesky reduction, normalise ``beta`` so its first ``rank`` rows are
    the identity, then regress for ``alpha`` and the short-run matrices.
    """
    delta_y, y_lag1, delta_x = _vecm_endog_matrices(y, exog, diff_lags, deterministic)
    k = y.shape[1]
    t_rows = delta_y.shape[1]
    design_t = delta_x.T
    if design_t.shape[1]:
        xx_inv = np.linalg.inv(design_t.T @ design_t)
    else:
        xx_inv = np.zeros((0, 0))

    def residualise(matrix: np.ndarray) -> np.ndarray:
        if not design_t.shape[1]:
            return matrix
        return matrix - matrix @ design_t @ xx_inv @ design_t.T

    r0 = residualise(delta_y)
    r1 = residualise(y_lag1)
    s00 = r0 @ r0.T / t_rows
    s01 = r0 @ r1.T / t_rows
    s11 = r1 @ r1.T / t_rows
    l11 = np.linalg.cholesky(s11)
    l00 = np.linalg.cholesky(s00)
    x = np.linalg.solve(l11, s01.T)
    ct = np.linalg.solve(l00, x.T)
    eigenvalues, eigenvectors = np.linalg.eigh(ct.T @ ct)
    order = np.argsort(eigenvalues)[::-1]
    w = eigenvectors[:, order]
    v = np.linalg.solve(l11.T, w)
    if rank > 0:
        beta_tilde = v[:, :rank]
        beta_tilde = beta_tilde @ np.linalg.inv(beta_tilde[:rank])
        alpha = s01 @ beta_tilde @ np.linalg.inv(beta_tilde.T @ s11 @ beta_tilde)
    else:
        beta_tilde = np.zeros((y_lag1.shape[0], 0))
        alpha = np.zeros((k, 0))
    if design_t.shape[1]:
        gamma = (
            (delta_y - alpha @ beta_tilde.T @ y_lag1)
            @ delta_x.T
            @ np.linalg.inv(delta_x @ delta_x.T)
        )
    else:
        gamma = np.zeros((k, 0))
    residual = delta_y - alpha @ beta_tilde.T @ y_lag1 - gamma @ delta_x
    sigma_u = residual @ residual.T / t_rows
    return {
        "beta": beta_tilde[:k],
        "det_coint": beta_tilde[k:],
        "alpha": alpha,
        "gamma": gamma[:, : k * diff_lags],
        "det_coef": gamma[
            :, k * diff_lags : k * diff_lags + _vecm_outside(deterministic)
        ],
        "exog_coefs": gamma[:, k * diff_lags + _vecm_outside(deterministic) :],
        "sigma_u": sigma_u,
        "t_rows": t_rows,
    }


def _vecm_free_parameters(
    k: int,
    diff_lags: int,
    rank: int,
    n_outside: int,
    n_exog: int,
    n_inside: int,
) -> int:
    """Free VECM parameters: alpha, beta up to r^2 restrictions, Gamma, det."""
    return (
        diff_lags * k * k
        + k * (n_outside + n_exog)
        + 2 * k * rank
        - rank * rank
        + n_inside * rank
    )


def reference_vecm_fit(
    y: np.ndarray,
    exog: np.ndarray | None,
    diff_lags: int,
    rank: int,
    deterministic: str,
) -> list[float]:
    """Flat ``vecm_fit_series`` layout.

    ``[beta (k*r), det_coef_coint (d*r), alpha (k*r), gamma (k*k*p),
    det_coef (k*out), exog_coefs (k*e), sigma_u (k*k), aic, bic, hqic]``.
    The criteria are ``ln|sigma_u| + c * m / T`` with ``c = 2``,
    ``ln T`` and ``2 ln(ln T)`` over the free-parameter count ``m``.
    """
    fitted = _vecm_fit(y, exog, diff_lags, rank, deterministic)
    k = y.shape[1]
    t_rows = fitted["t_rows"]
    n_exog = 0 if exog is None else exog.shape[1]
    free = _vecm_free_parameters(
        k,
        diff_lags,
        rank,
        _vecm_outside(deterministic),
        n_exog,
        fitted["det_coint"].shape[0],
    )
    log_det = np.linalg.slogdet(fitted["sigma_u"])[1]
    criteria = np.asarray(
        [
            log_det + 2.0 * free / t_rows,
            log_det + np.log(t_rows) * free / t_rows,
            log_det + 2.0 * np.log(np.log(t_rows)) * free / t_rows,
        ]
    )
    parts = [
        fitted["beta"],
        fitted["det_coint"],
        fitted["alpha"],
        fitted["gamma"],
        fitted["det_coef"],
        fitted["exog_coefs"],
        fitted["sigma_u"],
        criteria,
    ]
    return [float(v) for v in np.concatenate([p.ravel() for p in parts])]


def reference_vecm_forecast(
    y: np.ndarray,
    exog: np.ndarray | None,
    diff_lags: int,
    rank: int,
    deterministic: str,
    steps: int,
    exog_future: np.ndarray | None,
) -> list[float]:
    """Flat ``vecm_forecast_series`` layout (step-major levels).

    The level VAR representation from the fitted VECM, iterated exactly
    like statsmodels ``VECMResults.predict`` with the deterministic terms
    continued (inside constants through ``alpha``, trends at
    ``n_obs + 1 + h`` outside / ``n_obs + h`` inside, future exog rows).
    """
    fitted = _vecm_fit(y, exog, diff_lags, rank, deterministic)
    k = y.shape[1]
    k_ar = diff_lags + 1
    beta = fitted["beta"]
    det_coint = fitted["det_coint"]
    alpha = fitted["alpha"]
    gamma = fitted["gamma"]
    det_coef = fitted["det_coef"]
    exog_coefs = fitted["exog_coefs"]
    var = np.zeros((k_ar, k, k))
    var[0] = alpha @ beta.T + np.identity(k)
    if diff_lags > 0:
        var[0] += gamma[:, :k]
        var[k_ar - 1] = -gamma[:, k * (k_ar - 2) :]
        for index in range(1, k_ar - 1):
            var[index] = (
                gamma[:, k * index : k * (index + 1)]
                - gamma[:, k * (index - 1) : k * index]
            )
    n = len(y)
    forecasts = np.zeros((steps, k))
    for step in range(steps):
        if "co" in deterministic:
            forecasts[step] += det_coef[:, 0]
        if "lo" in deterministic:
            column = 1 if "co" in deterministic else 0
            forecasts[step] += det_coef[:, column] * (n + 1 + step)
        if exog is not None and exog_future is not None:
            forecasts[step] += exog_future[step] @ exog_coefs.T
        if "ci" in deterministic:
            forecasts[step] += (alpha @ det_coint[:1].T).ravel()
        if "li" in deterministic:
            row = 1 if "ci" in deterministic else 0
            forecasts[step] += (alpha @ det_coint[row : row + 1].T).ravel() * (n + step)
    for step in range(steps):
        value = forecasts[step]
        for index in range(1, k_ar + 1):
            prior = y[n - (index - step)] if step < index else forecasts[step - index]
            value = value + var[index - 1] @ prior
        forecasts[step] = value
    return [float(v) for v in forecasts.ravel()]


def vecm_cases() -> list[dict]:
    """VECM fitting/forecasting cases on the bundled 3-series sample.

    The multivariate data is embedded in each case (the fixture's own
    single-column axis is unrelated), like the VAR, Granger and Johansen
    cases. Covers the statsmodels deterministic menu, rank edges
    (0 and k), a second lag order and exogenous columns.
    """
    y, exog = vecm_model_data()
    flat = [float(v) for v in y.ravel()]
    flat_exog = [float(v) for v in exog.ravel()]
    steps = 5
    cases: list[dict] = []
    for deterministic in ("n", "co", "ci", "lo", "li", "coli", "cili", "colo", "cilo"):
        cases.append(
            {
                "id": f"vecm_fit_det_{deterministic}",
                "operation": "vecm_fit",
                "endog_values": flat,
                "n_series": 3,
                "k_ar_diff": 1,
                "coint_rank": 1,
                "deterministic": deterministic,
                "expected": reference_vecm_fit(y, None, 1, 1, deterministic),
            }
        )
    for rank in (0, 3):
        cases.append(
            {
                "id": f"vecm_fit_rank_{rank}",
                "operation": "vecm_fit",
                "endog_values": flat,
                "n_series": 3,
                "k_ar_diff": 1,
                "coint_rank": rank,
                "deterministic": "co",
                "expected": reference_vecm_fit(y, None, 1, rank, "co"),
            }
        )
    cases.append(
        {
            "id": "vecm_fit_rank_0_ci",
            "operation": "vecm_fit",
            "endog_values": flat,
            "n_series": 3,
            "k_ar_diff": 1,
            "coint_rank": 0,
            "deterministic": "ci",
            "expected": reference_vecm_fit(y, None, 1, 0, "ci"),
        }
    )
    cases.append(
        {
            "id": "vecm_fit_k_ar_diff_2",
            "operation": "vecm_fit",
            "endog_values": flat,
            "n_series": 3,
            "k_ar_diff": 2,
            "coint_rank": 1,
            "deterministic": "ci",
            "expected": reference_vecm_fit(y, None, 2, 1, "ci"),
        }
    )
    cases.append(
        {
            "id": "vecm_fit_exog",
            "operation": "vecm_fit",
            "endog_values": flat,
            "n_series": 3,
            "exog_values": flat_exog,
            "n_exog": 2,
            "k_ar_diff": 1,
            "coint_rank": 1,
            "deterministic": "co",
            "expected": reference_vecm_fit(y, exog, 1, 1, "co"),
        }
    )
    for deterministic in ("co", "ci"):
        cases.append(
            {
                "id": f"vecm_forecast_det_{deterministic}",
                "operation": "vecm_forecast",
                "endog_values": flat,
                "n_series": 3,
                "k_ar_diff": 1,
                "coint_rank": 1,
                "deterministic": deterministic,
                "steps": steps,
                "expected": reference_vecm_forecast(
                    y, None, 1, 1, deterministic, steps, None
                ),
            }
        )
    cases.append(
        {
            "id": "vecm_forecast_k_ar_diff_2",
            "operation": "vecm_forecast",
            "endog_values": flat,
            "n_series": 3,
            "k_ar_diff": 2,
            "coint_rank": 1,
            "deterministic": "ci",
            "steps": steps,
            "expected": reference_vecm_forecast(y, None, 2, 1, "ci", steps, None),
        }
    )
    future_exog = exog[-steps:]
    cases.append(
        {
            "id": "vecm_forecast_exog",
            "operation": "vecm_forecast",
            "endog_values": flat,
            "n_series": 3,
            "exog_values": flat_exog,
            "n_exog": 2,
            "k_ar_diff": 1,
            "coint_rank": 1,
            "deterministic": "co",
            "steps": steps,
            "exog_future": [float(v) for v in future_exog.ravel()],
            "expected": reference_vecm_forecast(
                y, exog, 1, 1, "co", steps, future_exog
            ),
        }
    )
    cases.append(
        {
            "id": "vecm_invalid_rank_error",
            "operation": "vecm_fit",
            "endog_values": flat,
            "n_series": 3,
            "k_ar_diff": 1,
            "coint_rank": 4,
            "deterministic": "co",
            "expect_error": "invalid cointegration rank",
        }
    )
    cases.append(
        {
            "id": "vecm_invalid_deterministic_error",
            "operation": "vecm_fit",
            "endog_values": flat,
            "n_series": 3,
            "k_ar_diff": 1,
            "coint_rank": 1,
            "deterministic": "xx",
            "expect_error": "unknown deterministic terms",
        }
    )
    cases.append(
        {
            "id": "vecm_insufficient_observations_error",
            "operation": "vecm_fit",
            "endog_values": flat,
            "n_series": 3,
            "k_ar_diff": 79,
            "coint_rank": 1,
            "deterministic": "co",
            "expect_error": "insufficient observations",
        }
    )
    return cases


VARMAX_SEED = 20261220

#: Trend terms of each supported VARMAX trend string (powers of ``t + 1``).
VARMAX_TREND_TERMS = {"": [], "n": [], "c": [0], "t": [1], "ct": [0, 1], "tc": [0, 1]}


def varmax_model_data(n: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 2-series VARMA(1,1) sample plus a 2-column exog path.

    Seeded ``Generator(PCG64, seed=VARMAX_SEED)``: a stationary
    VARMA(1,1) with
    ``A1 = [[0.5, -0.2], [0.1, 0.4]]``,
    ``M1 = [[0.6, 0.2], [-0.3, 0.4]]``, intercept ``[0.5, -0.3]`` and
    correlated innovations ``Sigma = L L'`` with
    ``L = [[0.7, 0], [0.25, 0.55]]``. The exogenous path is a linear ramp
    plus a cosine, so it is neither collinear with the trend nor with the
    lags.
    """
    rng = np.random.default_rng(VARMAX_SEED)
    a1 = np.array([[0.5, -0.2], [0.1, 0.4]])
    m1 = np.array([[0.6, 0.2], [-0.3, 0.4]])
    intercept = np.array([0.5, -0.3])
    chol = np.array([[0.7, 0.0], [0.25, 0.55]])
    sigma = chol @ chol.T
    eps = rng.multivariate_normal(np.zeros(2), sigma, size=n)
    y = np.zeros((n, 2))
    for t in range(n):
        prev = y[t - 1] if t > 0 else np.zeros(2)
        prev_eps = eps[t - 1] if t > 0 else np.zeros(2)
        y[t] = intercept + a1 @ prev + m1 @ prev_eps + eps[t]
    exog = np.column_stack([np.sin(np.arange(n) / 7.0), np.cos(np.arange(n) / 9.0)])
    return y, exog


def _varmax_fit(y: np.ndarray, exog: np.ndarray | None, p: int, q: int, trend: str):
    """statsmodels ``VARMAX(...).fit()`` with warnings suppressed."""
    from statsmodels.tsa.statespace.varmax import VARMAX

    with warnings.catch_warnings():
        # VARMA identification is a documented statsmodels caveat.
        warnings.filterwarnings(
            "ignore",
            message="Estimation of VARMA",
            category=EstimationWarning,
        )
        model = VARMAX(y, exog=exog, order=(p, q), trend=trend)
        return model.fit(disp=False, maxiter=3000)


def _canonical_varmax_params(
    params: np.ndarray, k: int, p: int, q: int, n_trend: int, n_exog: int
) -> np.ndarray:
    """statsmodels parameters with each Cholesky *column* sign-flipped so
    its diagonal entry is positive.

    The sign symmetry of ``Sigma = L L'`` is ``L -> L D`` with ``D`` a
    diagonal sign matrix, i.e. flipping whole columns (including the
    diagonal), which leaves ``Sigma`` - and every reported likelihood -
    unchanged. Flipping rows would change ``Sigma`` instead."""
    params = np.asarray(params, dtype=float).copy()
    offset = k * n_trend + p * k * k + q * k * k + n_exog * k
    for column in range(k):
        diagonal = offset + column * (column + 1) // 2 + column
        if params[diagonal] < 0:
            for row in range(column, k):
                params[offset + row * (row + 1) // 2 + column] *= -1
    return params


def reference_varmax_fit(
    y: np.ndarray, exog: np.ndarray | None, p: int, q: int, trend: str
) -> dict:
    """``varmax_fit_series`` reference: statsmodels ``VARMAX.fit()``.

    Returns the documented flat parameter vector (statsmodels order
    ``[trend, ar, ma, exog, chol]`` with a positive Cholesky diagonal),
    its standard errors, the log-likelihood and AIC/BIC/HQIC.
    """
    result = _varmax_fit(y, exog, p, q, trend)
    k = y.shape[1]
    n_trend = len(VARMAX_TREND_TERMS[trend])
    n_exog = 0 if exog is None else exog.shape[1]
    params = _canonical_varmax_params(result.params, k, p, q, n_trend, n_exog)
    return {
        "params": [float(v) for v in params],
        "bse": [float(v) for v in result.bse],
        "log_likelihood": float(result.llf),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "hqic": float(result.hqic),
    }


def reference_varmax_forecast(
    y: np.ndarray,
    exog: np.ndarray | None,
    p: int,
    q: int,
    trend: str,
    steps: int,
    exog_future: np.ndarray | None,
    alpha: float,
) -> dict:
    """``varmax_forecast_series`` reference: statsmodels
    ``VARMAX.fit().get_forecast(steps, exog=...).conf_int(alpha)``.

    ``conf_int`` returns one row per step with the lower bounds of all
    series first, then the upper bounds; they are split into the
    documented flat step-major ``lower``/``upper`` blocks.
    """
    result = _varmax_fit(y, exog, p, q, trend)
    forecast = result.get_forecast(steps, exog=exog_future)
    k = y.shape[1]
    interval = np.asarray(forecast.conf_int(alpha), dtype=float)
    return {
        "forecasts": [float(v) for v in np.asarray(forecast.predicted_mean).ravel()],
        "lower": [float(v) for v in interval[:, :k].ravel()],
        "upper": [float(v) for v in interval[:, k:].ravel()],
    }


def varmax_varma12_data(n: int = 120) -> np.ndarray:
    """Deterministic 2-series VARMA(1,2) sample for the ``q = 2`` case.

    Seeded ``Generator(PCG64, seed=VARMAX_SEED + 2)``: a well-specified
    VARMA(1,2) (a ``(1, 1)`` sample fitted as ``(1, 2)`` has a nearly
    unidentified second MA lag and the two optimisers settle on
    different local optima). statsmodels' VARMAX start parameters need
    at least two series, so this stays multivariate.
    """
    rng = np.random.default_rng(VARMAX_SEED + 2)
    a1 = np.array([[0.45, 0.1], [-0.15, 0.35]])
    m1 = np.array([[0.35, 0.1], [-0.2, 0.25]])
    m2 = np.array([[0.15, -0.1], [0.1, 0.2]])
    intercept = np.array([0.3, -0.2])
    chol = np.array([[0.6, 0.0], [0.2, 0.45]])
    sigma = chol @ chol.T
    eps = rng.multivariate_normal(np.zeros(2), sigma, size=n + 2)
    y = np.zeros((n, 2))
    for t in range(n):
        prev = y[t - 1] if t > 0 else np.zeros(2)
        prev_eps = eps[t + 1] if t > 0 else np.zeros(2)
        prev_eps2 = eps[t] if t > 1 else np.zeros(2)
        y[t] = intercept + a1 @ prev + m1 @ prev_eps + m2 @ prev_eps2 + eps[t + 2]
    return y


def varmax_trend_data(n: int = 120) -> np.ndarray:
    """Deterministic 2-series trend-plus-noise sample.

    Seeded ``Generator(PCG64, seed=VARMAX_SEED + 3)``: intercept
    ``[5, -4]`` plus slope ``[0.5, -0.3]`` times ``t + 1`` and correlated
    Gaussian noise. A pure deterministic trend keeps the fit well
    identified, so the non-constant-trend forecast is a tight parity
    target, and the level stays far from zero so the relative tolerance
    stays meaningful.
    """
    rng = np.random.default_rng(VARMAX_SEED + 3)
    intercept = np.array([5.0, -4.0])
    slope = np.array([0.5, -0.3])
    chol = np.array([[0.4, 0.0], [0.1, 0.35]])
    sigma = chol @ chol.T
    eps = rng.multivariate_normal(np.zeros(2), sigma, size=n)
    return np.column_stack(
        [
            intercept[column] + slope[column] * np.arange(1, n + 1) + eps[:, column]
            for column in range(2)
        ]
    )


def varmax_three_series_data(n: int = 100) -> np.ndarray:
    """Deterministic 3-series stationary VAR(1) sample.

    Seeded ``Generator(PCG64, seed=VARMAX_SEED + 1)`` with
    ``A1`` a stable 3 x 3 matrix, intercept ``[0.2, -0.4, 0.1]`` and
    correlated innovations ``Sigma = L L'`` with a lower-triangular
    ``L``. Exercises the ``k = 3`` state layout and the 6-entry
    Cholesky block.
    """
    rng = np.random.default_rng(VARMAX_SEED + 1)
    a1 = np.array(
        [
            [0.4, 0.1, -0.1],
            [0.0, 0.3, 0.2],
            [0.1, -0.2, 0.5],
        ]
    )
    intercept = np.array([0.2, -0.4, 0.1])
    chol = np.array(
        [
            [0.6, 0.0, 0.0],
            [0.1, 0.5, 0.0],
            [-0.2, 0.15, 0.4],
        ]
    )
    sigma = chol @ chol.T
    eps = rng.multivariate_normal(np.zeros(3), sigma, size=n)
    y = np.zeros((n, 3))
    for t in range(n):
        prev = y[t - 1] if t > 0 else np.zeros(3)
        y[t] = intercept + a1 @ prev + eps[t]
    return y


def varmax_three_series_varma11_data(n: int = 150) -> np.ndarray:
    """Deterministic 3-series stationary VARMA(1, 1) sample.

    Seeded ``Generator(PCG64, seed=VARMAX_SEED + 4)`` with a stable
    ``A1``, an invertible ``M1``, intercept ``[0.2, -0.3, 0.1]`` and
    correlated innovations ``Sigma = L L'``. This is the ``k = 3``,
    ``q > 0`` parity case: the multivariate state layout, the 6-entry
    Cholesky block and the MA block are all exercised together.
    """
    rng = np.random.default_rng(VARMAX_SEED + 4)
    a1 = np.array(
        [
            [0.4, 0.1, -0.1],
            [0.0, 0.3, 0.2],
            [0.1, -0.2, 0.45],
        ]
    )
    m1 = np.array(
        [
            [0.3, 0.1, 0.0],
            [-0.1, 0.25, 0.1],
            [0.05, -0.15, 0.2],
        ]
    )
    intercept = np.array([0.2, -0.3, 0.1])
    chol = np.array(
        [
            [0.6, 0.0, 0.0],
            [0.1, 0.5, 0.0],
            [-0.2, 0.15, 0.4],
        ]
    )
    sigma = chol @ chol.T
    eps = rng.multivariate_normal(np.zeros(3), sigma, size=n + 1)
    y = np.zeros((n, 3))
    for t in range(n):
        prev = y[t - 1] if t > 0 else np.zeros(3)
        prev_eps = eps[t] if t > 0 else np.zeros(3)
        y[t] = intercept + a1 @ prev + m1 @ prev_eps + eps[t + 1]
    return y


def varmax_cases() -> list[dict]:
    """VARMAX(p, q) golden cases on the 2-series VARMA(1,1) sample and a
    3-series VAR(1) and VARMA(1,1) samples: fits cover ``q = 0``,
    ``q = 1``, ``q = 2``, ``k = 3`` with ``q = 0`` and ``q > 0``, a
    ``"ct"`` trend with exog and a no-trend (``d = 0``) case (the empty
    trend block); forecasts cover a constant trend with and without
    exog, a non-constant ``"ct"`` trend and a no-trend case (intervals
    included), plus order/trend error cases. The exog intercept path is
    covered by the ``"ct"``-with-exog fit and the ``q = 1`` exog
    forecast.

    The data are embedded in each case (the fixture's own single-column
    axis is unrelated), exactly like the VAR/VECM cases. ``q = 0`` cases
    are tight parity targets; ``q > 0`` VARMA likelihoods can have several
    local optima (statsmodels itself warns about VARMA identification), so
    those cases carry documented per-case relative tolerances.
    """
    y, exog = varmax_model_data()
    y3 = varmax_three_series_data()
    y3v = varmax_three_series_varma11_data()
    y12 = varmax_varma12_data()
    y_ct = varmax_trend_data()
    flat = [float(v) for v in y.ravel()]
    flat_exog = [float(v) for v in exog.ravel()]
    steps = 5
    alpha = 0.05
    future_exog = exog[-steps:]
    cases: list[dict] = []
    fit_specs = [
        # (suffix, data, p, q, trend, exog?, parameter tolerance, criterion tolerance)
        ("var1", y, 1, 0, "c", False, 1e-2, 1e-4),
        ("var1_no_trend", y, 1, 0, "n", False, 1e-2, 1e-4),
        ("var2_trend_exog", y, 2, 0, "ct", True, 0.2, 1e-4),
        ("varma11", y, 1, 1, "c", False, 1e-3, 1e-4),
        ("varma12", y12, 1, 2, "c", False, 0.3, 1e-4),
        ("k3_var1", y3, 1, 0, "c", False, 0.2, 1e-4),
        ("k3_varma11", y3v, 1, 1, "c", False, 0.1, 1e-4),
    ]
    for (
        suffix,
        data,
        p,
        q,
        trend,
        with_exog,
        parameter_tolerance,
        criterion_tolerance,
    ) in fit_specs:
        exog_arg = exog if with_exog else None
        case = {
            "id": f"varmax_fit_{suffix}",
            "operation": "varmax_fit",
            "endog_values": [float(v) for v in data.ravel()],
            "n_series": int(data.shape[1]),
            "ar_order": p,
            "ma_order": q,
            "trend": trend,
            "parameter_relative_tolerance": parameter_tolerance,
            "bse_relative_tolerance": 0.5,
            "criterion_relative_tolerance": criterion_tolerance,
            "expected": reference_varmax_fit(data, exog_arg, p, q, trend),
        }
        if with_exog:
            case["exog_values"] = flat_exog
            case["n_exog"] = 2
        cases.append(case)
    forecast_specs = [
        # (suffix, data, p, q, trend, exog?, forecast tolerance, interval tolerance)
        ("var1", y, 1, 0, "c", False, 1e-3, 1e-3),
        ("var1_no_trend", y, 1, 0, "n", False, 1e-3, 1e-3),
        ("varma11_exog", y, 1, 1, "c", True, 1e-3, 1e-3),
        ("var1_ct", y_ct, 1, 0, "ct", False, 1e-3, 1e-2),
    ]
    for (
        suffix,
        data,
        p,
        q,
        trend,
        with_exog,
        forecast_tolerance,
        interval_tolerance,
    ) in forecast_specs:
        exog_arg = exog if with_exog else None
        case = {
            "id": f"varmax_forecast_{suffix}",
            "operation": "varmax_forecast",
            "endog_values": [float(v) for v in data.ravel()],
            "n_series": int(data.shape[1]),
            "ar_order": p,
            "ma_order": q,
            "trend": trend,
            "steps": steps,
            "alpha": alpha,
            "forecast_relative_tolerance": forecast_tolerance,
            "interval_relative_tolerance": interval_tolerance,
            "expected": reference_varmax_forecast(
                data,
                exog_arg,
                p,
                q,
                trend,
                steps,
                future_exog if with_exog else None,
                alpha,
            ),
        }
        if with_exog:
            case["exog_values"] = flat_exog
            case["n_exog"] = 2
            case["exog_future"] = [float(v) for v in future_exog.ravel()]
        cases.append(case)
    cases.append(
        {
            "id": "varmax_fit_order_zero_error",
            "operation": "varmax_fit",
            "endog_values": flat,
            "n_series": 2,
            "ar_order": 0,
            "ma_order": 1,
            "trend": "c",
            "expect_error": "invalid VARMAX order",
        }
    )
    cases.append(
        {
            "id": "varmax_fit_unknown_trend_error",
            "operation": "varmax_fit",
            "endog_values": flat,
            "n_series": 2,
            "ar_order": 1,
            "ma_order": 0,
            "trend": "quadratic",
            "expect_error": "unknown trend",
        }
    )
    return cases


def reference_lag_features(values: np.ndarray, max_lag: int) -> list[float]:
    """Past-only lag matrix, flattened row-major.

    Row for target index ``t`` (``t = max_lag .. n-1``) is
    ``[x_{t-1}, ..., x_{t-max_lag}]``: no row ever reads ``x_t`` or a
    future sample (strictly past-only for prediction use).
    """
    require(1 <= max_lag < len(values), "invalid lag-features max_lag")
    return [
        float(values[t - lag])
        for t in range(max_lag, len(values))
        for lag in range(1, max_lag + 1)
    ]


def reference_rolling_features(
    timestamps_ms: np.ndarray, values: np.ndarray, window_ms: int
) -> list[float]:
    """Rolling feature rows over ``(t - window_ms, t]``, flattened.

    One row per sample, columns ``[mean, std, min, max, median, slope,
    autocorr_lag1]`` (population std ``ddof=0``). ``slope`` is the OLS
    slope of value on timestamp-ms within the window (0.0 for a
    one-sample window); ``autocorr_lag1`` is the ``adjusted=False``
    lag-1 autocorrelation of the window in observation order (0.0 for
    windows with fewer than two samples or zero variance).
    """
    require(window_ms > 0, "invalid rolling-features window")
    output: list[float] = []
    for index, anchor in enumerate(timestamps_ms):
        lo = int(np.searchsorted(timestamps_ms, anchor - window_ms, side="right"))
        window = values[lo : index + 1]
        times = (timestamps_ms[lo : index + 1] - anchor).astype(float)
        mean = float(np.mean(window))
        if len(window) < 2:
            slope = 0.0
            autocorr = 0.0
        else:
            centred_times = times - float(np.mean(times))
            slope = float(
                np.sum(centred_times * (window - mean))
                / np.sum(centred_times * centred_times)
            )
            centred = window - mean
            denominator = float(np.sum(centred * centred))
            autocorr = (
                0.0
                if denominator == 0.0
                else float(np.sum(centred[:-1] * centred[1:]) / denominator)
            )
        output.extend(
            [
                mean,
                float(np.std(window)),
                float(np.min(window)),
                float(np.max(window)),
                float(np.median(window)),
                slope,
                autocorr,
            ]
        )
    return output


def count_window_ranges(
    n: int, kind: str, window: int, min_periods: int
) -> list[tuple[int, int]]:
    """Emitted clipped ``[lo, hi)`` ranges for one anchor at a time.

    Nominal ranges mirror the contract (§10.7): trailing
    ``[i-window+1, i+1)``, centred ``[i-window//2, i-window//2+window)``
    (the pandas ``center=True`` alignment), forward
    ``[i, i+window)``; each is clipped to ``[0, n)`` and emitted
    only when it holds at least ``min_periods`` samples.
    """
    require(window >= 1 and 1 <= min_periods <= window, "invalid count window")
    ranges: list[tuple[int, int]] = []
    for anchor in range(n):
        if kind == "trailing_count":
            lo, hi = anchor - window + 1, anchor + 1
        elif kind in ("centred", "centered"):
            lo, hi = anchor - window // 2, anchor - window // 2 + window
        elif kind == "forward":
            lo, hi = anchor, anchor + window
        else:
            raise ValueError(f"unknown rolling kind {kind!r}")
        lo, hi = max(lo, 0), min(hi, n)
        if hi - lo >= min_periods:
            ranges.append((lo, hi))
    return ranges


def reference_rolling_mean_window(
    values: np.ndarray, kind: str, window: int, min_periods: int
) -> list[float]:
    """Count-based rolling mean over the emitted ranges (§10.7)."""
    return [
        float(np.mean(values[lo:hi]))
        for lo, hi in count_window_ranges(len(values), kind, window, min_periods)
    ]


def reference_rolling_std_window(
    values: np.ndarray, kind: str, window: int, min_periods: int
) -> list[float]:
    """Count-based population (``ddof=0``) rolling std (§10.7)."""
    return [
        float(np.std(values[lo:hi]))
        for lo, hi in count_window_ranges(len(values), kind, window, min_periods)
    ]


def reference_rolling_features_window(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    kind: str,
    window: int,
    min_periods: int,
) -> list[float]:
    """Rolling feature rows over count windows (§10.7; §10.2 columns)."""
    output: list[float] = []
    for lo, hi in count_window_ranges(len(values), kind, window, min_periods):
        window_values = values[lo:hi]
        anchor = int(timestamps_ms[hi - 1])
        times = (timestamps_ms[lo:hi] - anchor).astype(float)
        mean = float(np.mean(window_values))
        if len(window_values) < 2:
            slope = 0.0
            autocorr = 0.0
        else:
            centred_times = times - float(np.mean(times))
            slope = float(
                np.sum(centred_times * (window_values - mean))
                / np.sum(centred_times * centred_times)
            )
            centred = window_values - mean
            denominator = float(np.sum(centred * centred))
            autocorr = (
                0.0
                if denominator == 0.0
                else float(np.sum(centred[:-1] * centred[1:]) / denominator)
            )
        output.extend(
            [
                mean,
                float(np.std(window_values)),
                float(np.min(window_values)),
                float(np.max(window_values)),
                float(np.median(window_values)),
                slope,
                autocorr,
            ]
        )
    return output


def _ewm_series(
    values: np.ndarray, mode: str, parameter: float, adjust: bool
) -> pd.Series:
    kwargs: dict = {"adjust": adjust}
    if mode == "alpha":
        kwargs["alpha"] = float(parameter)
    elif mode == "span":
        kwargs["span"] = float(parameter)
    elif mode == "halflife":
        kwargs["halflife"] = float(parameter)
    else:
        raise ValueError(f"unknown EWMA mode {mode!r}")
    return pd.Series(values).ewm(**kwargs)


def reference_ewma(
    values: np.ndarray, mode: str, parameter: float, adjust: bool
) -> list[float]:
    """EWMA mean via pandas ``ewm`` (§10.7)."""
    return [float(v) for v in _ewm_series(values, mode, parameter, adjust).mean()]


def reference_ewma_std(
    values: np.ndarray, mode: str, parameter: float, adjust: bool
) -> list[float]:
    """EWMA std via pandas ``ewm`` (§10.7).

    pandas reports NaN at index 0 (one effective sample); the
    contract emits 0.0 there instead, so replace exactly that
    entry and require every other output to be finite.
    """
    result = (
        _ewm_series(values, mode, parameter, adjust).std().to_numpy(dtype=float).copy()
    )
    require(bool(np.isnan(result[0])), "pandas EWMA std head is not NaN")
    require(bool(np.all(np.isfinite(result[1:]))), "non-finite EWMA std tail")
    result[0] = 0.0
    return [float(v) for v in result]


def reference_differenced(values: np.ndarray, lag: int) -> list[float]:
    """``x_t - x_{t-lag}`` for ``t = lag .. n-1`` (observation lag)."""
    require(1 <= lag < len(values), "invalid differencing lag")
    return [float(v) for v in values[lag:] - values[:-lag]]


def reference_dominant_fft(values: np.ndarray) -> dict:
    """Dominant non-DC periodogram bin of the centred series.

    Raw (unnormalised) power ``|FFT(x - mean(x))_k|^2`` for
    ``k = 1 .. floor(n/2)``; the dominant bin is the argmax, ties to
    the smallest bin. Period is ``n / k`` in observations.
    """
    require(len(values) >= 2, "FFT needs at least two observations")
    require(bool(np.any(values != values[0])), "FFT of a constant series")
    n = len(values)
    powers = np.abs(np.fft.rfft(values - np.mean(values))) ** 2
    bin_index = 1 + int(np.argmax(powers[1:]))
    return {
        "period": float(n / bin_index),
        "power": float(powers[bin_index]),
        "bin": int(bin_index),
        "frequency": float(bin_index / n),
    }


def reference_lag_lead_features(
    values: np.ndarray, lags: list[int], leads: list[int]
) -> list[float]:
    """Lag/lead matrix (§10.11): lags (past) then leads (future).

    Row ``t`` (``max_lag <= t < n - max_lead``) is
    ``[x_{t-lag} for lag in lags] + [x_{t+lead} for lead in leads]``.
    """
    require(bool(lags or leads), "lag/lead selection must be non-empty")
    require(all(offset >= 1 for offset in list(lags) + list(leads)), "offsets >= 1")
    max_lag = max(lags, default=0)
    max_lead = max(leads, default=0)
    require(max_lag + max_lead < len(values), "lag/lead leaves no complete row")
    return [
        float(values[t - lag]) if lag else float(values[t + lead])
        for t in range(max_lag, len(values) - max_lead)
        for lag, lead in [(lag, 0) for lag in lags] + [(0, lead) for lead in leads]
    ]


def _is_leap_year(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def reference_calendar_features(
    timestamps_ms: np.ndarray, features: str, zone: str
) -> list[float]:
    """Zone-local calendar fields (§10.11) via pandas tz-aware fields."""
    index = pd.to_datetime(timestamps_ms, unit="ms", utc=True)
    if zone != "UTC":
        index = index.tz_convert(zone)
    hour = np.asarray(index.hour, dtype=float)
    minute = np.asarray(index.minute, dtype=float)
    second = np.asarray(index.second, dtype=float)
    millisecond = np.asarray(index.microsecond // 1000, dtype=float)
    day = np.asarray(index.day, dtype=float)
    month = np.asarray(index.month, dtype=float)
    year = np.asarray(index.year, dtype=float)
    dayofyear = np.asarray(index.day_of_year, dtype=float)
    dayofweek = np.asarray(index.day_of_week, dtype=float)
    days_in_year = np.asarray(
        [366.0 if _is_leap_year(int(y)) else 365.0 for y in index.year], dtype=float
    )
    fields: dict[str, np.ndarray] = {
        "hour": hour,
        "minute": minute,
        "second": second,
        "millisecond": millisecond,
        "day": day,
        "month": month,
        "year": year,
        "dayofyear": dayofyear,
        "dayofweek": dayofweek,
        "quarter": np.asarray(index.quarter, dtype=float),
        "weekend": (dayofweek >= 5).astype(float),
        "hour_sin": np.sin(2 * np.pi * hour / 24.0),
        "hour_cos": np.cos(2 * np.pi * hour / 24.0),
        "dayofweek_sin": np.sin(2 * np.pi * dayofweek / 7.0),
        "dayofweek_cos": np.cos(2 * np.pi * dayofweek / 7.0),
        "month_sin": np.sin(2 * np.pi * (month - 1.0) / 12.0),
        "month_cos": np.cos(2 * np.pi * (month - 1.0) / 12.0),
        "dayofyear_sin": np.sin(2 * np.pi * (dayofyear - 1.0) / days_in_year),
        "dayofyear_cos": np.cos(2 * np.pi * (dayofyear - 1.0) / days_in_year),
    }
    tokens = [token.strip() for token in features.split(",")]
    require(bool(tokens) and all(tokens), "empty calendar feature selection")
    matrix = np.column_stack([fields[token] for token in tokens])
    return [float(v) for v in matrix.ravel()]


def reference_lag_matrix(values: np.ndarray, max_lag: int) -> np.ndarray:
    """The 2-D past-only lag matrix `reference_lag_features` flattens."""
    flat = reference_lag_features(values, max_lag)
    rows = len(values) - max_lag
    return np.asarray(flat, dtype=float).reshape(rows, max_lag)


def reference_scale_matrix(
    fit_matrix: np.ndarray, matrix: np.ndarray, method: str
) -> list[float]:
    """scikit-learn scaler fitted on `fit_matrix`, applied to `matrix`."""
    scaler = StandardScaler() if method == "standard" else MinMaxScaler()
    return [float(v) for v in scaler.fit(fit_matrix).transform(matrix).ravel()]


def reference_one_hot(fit_matrix: np.ndarray, matrix: np.ndarray) -> list[float]:
    """scikit-learn OneHotEncoder (dense, error on unseen) fitted per column."""
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="error")
    return [float(v) for v in encoder.fit(fit_matrix).transform(matrix).ravel()]


ROLLING_FEATURE_COLUMN_INDEX = {
    "mean": 0,
    "std": 1,
    "min": 2,
    "max": 3,
    "median": 4,
    "slope": 5,
    "autocorr_lag1": 6,
}


def select_rolling_columns(flat_rows: list[float], columns: str) -> list[float]:
    """Pick/reorder columns of full §10.2 rows per the §10.11 list."""
    matrix = np.asarray(flat_rows, dtype=float).reshape(-1, 7)
    indices = [
        ROLLING_FEATURE_COLUMN_INDEX[token.strip()] for token in columns.split(",")
    ]
    return [float(v) for v in matrix[:, indices].ravel()]


def reference_welch_psd(
    values: np.ndarray,
    fs: float,
    window: str,
    nperseg: int,
    noverlap: int,
    scaling: str,
    normalised: bool,
) -> dict:
    """SciPy `signal.welch` reference (§10.11 pinned scaling/detrend)."""
    frequencies, psd = scipy_welch(
        values,
        fs=float(fs),
        window=window,
        nperseg=int(nperseg),
        noverlap=int(noverlap),
        nfft=int(nperseg),
        detrend="constant",
        scaling=scaling,
        average="mean",
    )
    if normalised:
        psd = psd / float(np.sum(psd))
    return {
        "frequencies": [float(v) for v in frequencies],
        "psd": [float(v) for v in psd],
    }


def reference_spectrogram(
    values: np.ndarray,
    fs: float,
    window: str,
    nperseg: int,
    noverlap: int,
    scaling: str,
    normalised: bool,
) -> dict:
    """SciPy `signal.spectrogram` reference (freq-major flat `sxx`)."""
    frequencies, times, sxx = scipy_spectrogram(
        values,
        fs=float(fs),
        window=window,
        nperseg=int(nperseg),
        noverlap=int(noverlap),
        nfft=int(nperseg),
        detrend="constant",
        scaling=scaling,
    )
    if normalised:
        sxx = sxx / np.sum(sxx, axis=0, keepdims=True)
    return {
        "frequencies": [float(v) for v in frequencies],
        "times": [float(v) for v in times],
        "sxx": [float(v) for v in sxx.ravel()],
    }


def reference_dominant_windowed_fft(
    values: np.ndarray, window: str, normalised: bool
) -> dict:
    """Windowed periodogram dominant bin (§10.11) via explicit rFFT."""
    require(len(values) >= 2, "windowed FFT needs at least two observations")
    require(bool(np.any(values != values[0])), "windowed FFT of a constant series")
    n = len(values)
    window_values = scipy_get_window(window, n)
    spectrum = scipy_rfft((values - float(np.mean(values))) * window_values)
    powers = np.abs(spectrum) ** 2
    searched = powers[1 : n // 2 + 1]
    bin_index = 1 + int(np.argmax(searched))
    total = float(np.sum(searched))
    normalised_power = float(powers[bin_index] / total)
    return {
        "period": float(n / bin_index),
        "power": float(normalised_power if normalised else powers[bin_index]),
        "bin": int(bin_index),
        "frequency": float(bin_index / n),
        "phase": float(np.angle(spectrum[bin_index])),
        "normalised_power": normalised_power,
    }


def lomb_scargle_axis(timestamps_ms: np.ndarray) -> np.ndarray:
    """Map the epoch-ms axis to SciPy's x units: seconds since sample 0."""
    return (np.asarray(timestamps_ms, dtype=np.int64) - int(timestamps_ms[0])).astype(
        np.float64
    ) / 1000.0


def lomb_scargle_range(start: float, end: float, step: float) -> list[float]:
    """Half-open ``[start, end)`` angular-frequency grid ``start + k*step``."""
    require(
        np.isfinite(start) and np.isfinite(end) and np.isfinite(step),
        "non-finite Lomb-Scargle range",
    )
    require(start > 0 and end > start and step > 0, "invalid Lomb-Scargle range")
    count = int(np.ceil((end - start) / step))
    return [float(start + k * step) for k in range(count)]


def reference_lomb_scargle(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    frequencies: list[float],
    normalised: bool,
) -> dict:
    """SciPy ``signal.lombscargle`` reference (§10.11).

    The epoch-ms axis maps to seconds since the first sample; the
    SciPy defaults are pinned (``precenter=False``,
    ``floating_mean=False``, uniform weights). The peak is the first
    maximum in caller order, like the Rust strict-``>`` scan.
    """
    require(len(values) >= 2, "Lomb-Scargle needs at least two observations")
    powers = scipy_lombscargle(
        lomb_scargle_axis(timestamps_ms),
        np.asarray(values, dtype=np.float64),
        np.asarray(frequencies, dtype=np.float64),
        normalize=normalised,
    )
    powers = [float(value) for value in powers]
    peak_index = int(np.argmax(powers))
    return {
        "frequencies": [float(value) for value in frequencies],
        "powers": powers,
        "peak_frequency": float(frequencies[peak_index]),
        "peak_power": powers[peak_index],
    }


def lomb_frequency_grid(timestamps_ms: np.ndarray, count: int = 8) -> list[float]:
    """Angular frequencies spanning one to ``count`` cycles over the axis."""
    span_seconds = float(timestamps_ms[-1] - timestamps_ms[0]) / 1000.0
    require(span_seconds > 0, "Lomb-Scargle needs a positive time span")
    return [float(2.0 * np.pi * (index + 1) / span_seconds) for index in range(count)]


def forecast_metric_dict(actual: np.ndarray, fitted: np.ndarray) -> dict:
    """MAE/RMSE/MAPE (percent) of ``actual - fitted`` over one window."""
    errors = np.asarray(actual, dtype=float) - np.asarray(fitted, dtype=float)
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors * errors))),
        "mape": float(
            100.0 * np.mean(np.abs(errors / np.asarray(actual, dtype=float)))
        ),
    }


def reference_seasonal_naive_forecast(
    train: np.ndarray, period: int, horizon: int
) -> dict:
    """Seasonal-naive forecasts/metrics (explicit last-cycle repeat)."""
    forecasts = [float(train[-period + (step % period)]) for step in range(horizon)]
    metrics = forecast_metric_dict(train[period:], train[:-period])
    return {"forecasts": forecasts, **metrics}


def reference_ar_ols_forecast(train: np.ndarray, order: int, horizon: int) -> dict:
    """AR(p) by conditional OLS (NumPy ``lstsq``), recursive forecasts.

    Regressing ``y_t`` on ``[1, y_{t-1}, .., y_{t-p}]`` for
    ``t = p..n-1`` is the Rust contract's estimator (statsmodels
    ``AutoReg`` computes the same OLS; ``ARIMA(p, 0, 0)`` maximum
    likelihood is a different, only approximately equal, fit — the
    pytest recomputation compares against it with loose bounds).
    """
    p = order
    design = np.column_stack(
        [np.ones(len(train) - p)]
        + [train[p - lag : len(train) - lag] for lag in range(1, p + 1)]
    )
    beta, *_ = np.linalg.lstsq(design, train[p:], rcond=None)
    fitted = design @ beta
    history = list(train)
    forecasts = []
    for _ in range(horizon):
        value = float(
            beta[0] + sum(beta[lag] * history[-lag] for lag in range(1, p + 1))
        )
        forecasts.append(value)
        history.append(value)
    metrics = forecast_metric_dict(train[p:], fitted)
    return {"forecasts": forecasts, **metrics}


def reference_theta_forecast(
    train: np.ndarray,
    horizon: int,
    *,
    period: int,
    deseasonalize: bool,
) -> dict:
    """Theta-method reference: statsmodels ``ThetaModel`` on the
    training slice (OLS trend + SES, classical decomposition).

    ``use_test=False`` matches the Rust contract: an explicit
    ``deseasonalize`` flag decides, without the period-ACF test.
    The Theta results expose no training fitted values, so the
    metrics are reconstructed from the fit's recorded ``alpha``: the
    SES one-step predictions (initial level = first deseasonalised
    value) re-seasonalised with the same in-sample classical
    seasonal component. Forecasts come straight from
    ``ThetaModel.forecast``.
    """
    model = ThetaModel(
        train, period=period, deseasonalize=deseasonalize, use_test=False
    )
    with warnings.catch_warnings():
        # Only the SES optimiser may legitimately stop short of strict
        # convergence; the recorded values are still checked by the
        # golden tests, so that specific warning is not a failure.
        warnings.filterwarnings(
            "ignore",
            category=ConvergenceWarning,
            message="Optimization failed to converge.*",
        )
        results = model.fit()
    forecasts = [float(v) for v in np.asarray(results.forecast(horizon), dtype=float)]
    require(len(forecasts) == horizon, "ThetaModel forecast length mismatch")
    alpha = float(results.params["alpha"])
    multiplicative = model.method.startswith("mul")
    if deseasonalize:
        decomposition = sm_seasonal_decompose(
            train, model=("mul" if multiplicative else "add"), period=period
        )
        seasonal = np.asarray(decomposition.seasonal, dtype=float)
        adjusted = train / seasonal if multiplicative else train - seasonal
    else:
        seasonal = None
        adjusted = np.asarray(train, dtype=float)
    level = float(adjusted[0])
    fitted = np.empty(len(adjusted), dtype=float)
    for index, value in enumerate(adjusted):
        fitted[index] = level
        level += alpha * (float(value) - level)
    if seasonal is not None:
        fitted = fitted * seasonal if multiplicative else fitted + seasonal
    metrics = forecast_metric_dict(train[1:], fitted[1:])
    return {"forecasts": forecasts, **metrics}


# Fixed multi-start grid for the ETS reference, in external
# ``(alpha, beta, gamma)`` coordinates (absent components ignore their
# entry). The Rust optimiser searches the same fixed starts, so the
# comparison is between equally global optima rather than against a
# single L-BFGS-B trajectory that can stop in a local optimum (the
# documented optimiser deviation in docs/data-contract.md §10.13).
ETS_REFERENCE_STARTS = (
    (0.1, 0.01, 0.01),
    (0.5, 0.1, 0.1),
    (0.9, 0.5, 0.5),
    (0.999, 0.9, 0.9),
    (0.2, 0.05, 0.05),
    (0.7, 0.3, 0.3),
)
# Simulated statsmodels prediction intervals (only the additive-error
# models it implements exactly use the closed form) are compared at a
# loose relative tolerance; a fixed seed makes the reference reproducible.
ETS_INTERVAL_REPETITIONS = 2000
ETS_INTERVAL_SEED = 20261217


def _ets_specs(
    train: np.ndarray, period: int
) -> list[tuple[str, str | None, str | None]]:
    """Structurally valid ETS grid in the documented candidate order."""
    seasonal_options: tuple[str | None, ...] = (
        (None, "add", "mul") if period >= 2 else (None,)
    )
    specs = []
    for error in ("add", "mul"):
        for trend in (None, "add"):
            for seasonal in seasonal_options:
                if (error == "mul" or seasonal == "mul") and np.any(train <= 0):
                    continue
                specs.append((error, trend, seasonal))
    return specs


def _ets_code(error: str, trend: str | None, seasonal: str | None) -> tuple[int, str]:
    """Stable ``error*6 + trend*3 + seasonal`` code and statsmodels label."""
    error_index = 0 if error == "add" else 1
    trend_index = 0 if trend is None else 1
    seasonal_index = {None: 0, "add": 1, "mul": 2}[seasonal]
    label = "A" if error == "add" else "M"
    label += "N" if trend is None else "A"
    label += {None: "N", "add": "A", "mul": "M"}[seasonal]
    return error_index * 6 + trend_index * 3 + seasonal_index, label


def reference_ets_forecast(
    train: np.ndarray,
    *,
    period: int,
    horizon: int,
    criterion: str,
    alpha: float = 0.05,
) -> tuple[dict, dict]:
    """ETS selection reference: statsmodels ``ETSModel`` on the training
    slice with ``initialization_method="heuristic"`` and a fixed
    multi-start L-BFGS-B fit per candidate (the best likelihood wins),
    selecting the smallest AIC/AICc/BIC over the documented grid.

    Returns ``(expected, tolerances)``: point forecasts, prediction
    interval bounds (statsmodels' exact closed form where available,
    otherwise its seeded simulation at ``ETS_INTERVAL_REPETITIONS``),
    the selected code/label and the winner's AIC/AICc/BIC, plus the
    per-case tolerance fields the Rust golden case reads.
    """
    train = np.asarray(train, dtype=float)
    series = pd.Series(train, index=pd.RangeIndex(len(train)))
    fits: list[dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=ConvergenceWarning,
            message="Optimization failed to converge.*",
        )
        with np.errstate(all="ignore"):
            for error, trend, seasonal in _ets_specs(train, period):
                model = ETSModel(
                    series,
                    error=error,
                    trend=trend,
                    seasonal=seasonal,
                    seasonal_periods=period if seasonal else None,
                    initialization_method="heuristic",
                )
                best = None
                for start in ETS_REFERENCE_STARTS:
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
                    start_params = [by_name[name] for name in model.param_names]
                    try:
                        results = model.fit(start_params=start_params, disp=False)
                    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                        continue
                    if not np.isfinite(results.llf):
                        continue
                    if best is None or results.llf > best.llf:
                        best = results
                require(best is not None, "no ETS start converged")
                best = cast(Any, best)
                code, label = _ets_code(error, trend, seasonal)
                fits.append(
                    {
                        "results": best,
                        "code": code,
                        "label": label,
                        "aic": float(best.aic),
                        "aicc": float(best.aicc),
                        "bic": float(best.bic),
                        "spec": f"{error}/{trend}/{seasonal}",
                    }
                )
    require(bool(fits), "empty ETS grid")
    key = {"AIC": "aic", "AICc": "aicc", "BIC": "bic"}[criterion]
    # ``min`` keeps the first item on exact ties, matching the Rust
    # strict-``<`` selection in the documented candidate order.
    winner = min(fits, key=lambda item: float(item[key]))
    results = winner["results"]
    prediction = results.get_prediction(
        start=len(train),
        end=len(train) + horizon - 1,
        simulate_repetitions=ETS_INTERVAL_REPETITIONS,
        rng=np.random.default_rng(ETS_INTERVAL_SEED),
    )
    interval = np.asarray(prediction.pred_int(alpha=alpha), dtype=float)
    forecasts = np.asarray(results.forecast(horizon), dtype=float)
    expected = {
        "forecasts": [float(value) for value in forecasts],
        "lower": [float(value) for value in interval[:, 0]],
        "upper": [float(value) for value in interval[:, 1]],
        "selected": int(winner["code"]),
        "selected_label": str(winner["label"]),
        "aic": float(winner["aic"]),
        "aicc": float(winner["aicc"]),
        "bic": float(winner["bic"]),
        "interval_method": str(prediction.method),
    }
    tolerances = {
        "forecast_relative_tolerance": 0.06,
        "metric_relative_tolerance": 0.01,
        # Exact closed-form intervals differ only through the
        # optimiser's parameter rounding (measured < 1e-6 relative at
        # the longest horizon, pinned at 1e-4 for headroom); simulated
        # references carry the documented 15% band.
        "interval_relative_tolerance": (1e-4 if prediction.method == "exact" else 0.15),
    }
    return expected, tolerances


def ets_cases(
    train: np.ndarray,
    *,
    period: int,
    horizon: int,
    fixture_id: str,
    criteria: tuple[str, ...] = ("AIC", "AICc", "BIC"),
    id_suffix: str = "",
) -> list[dict]:
    """Golden ETS selection cases (one per criterion) for one fixture."""
    cases = []
    for criterion in criteria:
        expected, tolerances = reference_ets_forecast(
            train, period=period, horizon=horizon, criterion=criterion
        )
        cases.append(
            {
                "id": f"forecast_ets_{criterion.lower()}{id_suffix}",
                "operation": "forecast_ets",
                "train_n": len(train),
                "horizon": int(horizon),
                "period": int(period),
                "criterion": criterion,
                "alpha": 0.05,
                "expected": expected,
                **tolerances,
            }
        )
    return cases


# Deterministic multi-start grid for the statsmodels UnobservedComponents
# reference: the fit starts from statsmodels' own start_params (with
# non-finite entries replaced), variance-rescaled variants and simple AR
# patterns. The Rust optimiser runs its own fixed grid; both are multi-start
# so the comparison is between global optima, not one L-BFGS-B trajectory.
UC_REFERENCE_VARIANCE_SCALES = (0.1, 10.0)
UC_REFERENCE_AR_PACF = (0.0, 0.5, -0.5)


def _uc_reference_starts(model: UnobservedComponents) -> list[np.ndarray]:
    """Deterministic finite starts for the statsmodels UC reference fit."""
    names = list(model.param_names)
    base = np.asarray(model.start_params, dtype=float).copy()
    base = np.where(np.isfinite(base), base, 0.0)
    for index, name in enumerate(names):
        if name.startswith("sigma2"):
            base[index] = max(base[index], 0.0)
        elif name.startswith("ar.L"):
            base[index] = float(np.clip(base[index], -0.9, 0.9))
        elif name.startswith("frequency"):
            base[index] = float(np.clip(base[index], 1e-3, np.pi - 1e-3))
        elif name.startswith("damping"):
            base[index] = float(np.clip(base[index], 1e-3, 1.0 - 1e-3))
    starts = [base]
    for scale in UC_REFERENCE_VARIANCE_SCALES:
        variant = base.copy()
        for index, name in enumerate(names):
            if name.startswith("sigma2"):
                variant[index] = max(base[index] * scale, 1e-8)
        starts.append(variant)
    if any(name.startswith("ar.L") for name in names):
        for value in UC_REFERENCE_AR_PACF:
            variant = base.copy()
            for index, name in enumerate(names):
                if name.startswith("ar.L"):
                    variant[index] = value
            starts.append(variant)
    return starts


def reference_uc_forecast(
    train: np.ndarray,
    *,
    model: str,
    seasonal_period: int,
    cycle: bool,
    ar_order: int,
    horizon: int,
    alpha: float = 0.05,
) -> tuple[dict, dict]:
    """UnobservedComponents reference (§10.16): exact diffuse Kalman MLE
    with deterministic multi-start L-BFGS-B, then mean forecasts and
    confidence bounds at the fitted parameters.

    Returns ``(expected, tolerances)`` with forecasts, interval bounds,
    log-likelihood, AIC/BIC and the fitted parameter vector, plus the
    documented per-case tolerances (forecasts 6%, interval half-widths
    15%, criteria 1e-3 relative, parameters 50% as they are reported but
    not part of the acceptance parity).
    """
    train = np.asarray(train, dtype=float)
    series = pd.Series(train, index=pd.RangeIndex(len(train)))
    model_fit = UnobservedComponents(
        series,
        level=model,
        seasonal=seasonal_period if seasonal_period else None,
        cycle=bool(cycle),
        stochastic_cycle=bool(cycle),
        damped_cycle=bool(cycle),
        autoregressive=ar_order if ar_order else None,
        use_exact_diffuse=True,
    )
    best = None
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=ConvergenceWarning,
            message="Optimization failed to converge.*",
        )
        with np.errstate(all="ignore"):
            for start in _uc_reference_starts(model_fit):
                try:
                    results = model_fit.fit(
                        start_params=start, disp=False, maxiter=5000
                    )
                except (ValueError, np.linalg.LinAlgError, FloatingPointError):
                    continue
                if not np.isfinite(results.llf):
                    continue
                if best is None or results.llf > best.llf:
                    best = results
    require(best is not None, "no unobserved-components start converged")
    best = cast(Any, best)
    prediction = best.get_forecast(horizon)
    interval = np.asarray(prediction.conf_int(alpha=alpha), dtype=float)
    expected = {
        "forecasts": [float(value) for value in best.forecast(horizon)],
        "lower": [float(value) for value in interval[:, 0]],
        "upper": [float(value) for value in interval[:, 1]],
        "log_likelihood": float(best.llf),
        "aic": float(best.aic),
        "bic": float(best.bic),
        "parameters": [float(value) for value in best.params],
        "parameter_names": [str(name) for name in best.param_names],
    }
    tolerances = {
        "forecast_relative_tolerance": 0.06,
        "interval_relative_tolerance": 0.15,
        "criterion_relative_tolerance": 1e-3,
    }
    return expected, tolerances


def uc_cases(
    train: np.ndarray,
    *,
    seasonal_period: int,
    horizon: int,
    fixture_id: str,
    train_n: int = 100,
) -> list[dict]:
    """Golden structural-model cases (§10.16) for one fixture."""
    specs = [
        ("local level", 0, False, 0),
        ("local linear trend", 0, False, 0),
        ("smooth trend", 0, False, 0),
    ]
    if seasonal_period >= 2:
        specs.append(("local linear trend", seasonal_period, False, 0))
    if fixture_id == "air_passengers":
        # AR fits on a strongly trending series sit on the stationarity
        # boundary (the reference and the Rust optimum differ in the flat
        # direction); AirPassengers is the committed AR golden case.
        specs.append(("irregular", 0, False, 2))
    if fixture_id == "mauna_loa_co2":
        specs.append(("smooth trend", seasonal_period, False, 0))
    if fixture_id == "sunspots":
        # The solar cycle is a genuine, well-identified cycle: both the
        # statsmodels reference and the Rust optimiser converge to the
        # same interior frequency/damping optimum.
        specs.append(("local level", 0, True, 0))
    cases = []
    slice_n = min(train_n, len(train))
    for model, seasonal, cycle, ar_order in specs:
        expected, tolerances = reference_uc_forecast(
            train[:slice_n],
            model=model,
            seasonal_period=seasonal,
            cycle=cycle,
            ar_order=ar_order,
            horizon=horizon,
        )
        slug = model.replace(" ", "_")
        if seasonal:
            slug += f"_s{seasonal}"
        if cycle:
            slug += "_cycle"
        if ar_order:
            slug += f"_ar{ar_order}"
        cases.append(
            {
                "id": f"forecast_uc_{slug}",
                "operation": "forecast_uc",
                "train_n": int(slice_n),
                "model": model,
                "seasonal_period": int(seasonal),
                "cycle": bool(cycle),
                "ar_order": int(ar_order),
                "horizon": int(horizon),
                "alpha": 0.05,
                "expected": expected,
                **tolerances,
            }
        )
    return cases


def _arima_exog_series(total_len: int, period: int, n_cols: int) -> np.ndarray:
    """Deterministic §10.13 golden exog: column 1 is ``sin(t/5)``,
    column 2 is the within-period phase ``(t % period) / period``,
    for observation indices ``t = 0..total_len-1`` (training +
    future rows alike; the split is recorded in each case)."""
    t = np.arange(total_len, dtype=float)
    columns = [np.sin(t / 5.0), (t % period) / float(period)]
    return np.column_stack(columns[:n_cols])


def _arima_result_from_fit(
    fit: Any,
    train: np.ndarray,
    horizon: int,
    *,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
    future_exog: np.ndarray | None,
    alpha: float,
) -> dict:
    """Expected §10.13 ARIMA dict from a statsmodels MLE fit:
    forecasts (+ intervals), raw-scale metrics over the Rust
    fitted window (differencing lag + max expanded degree), the
    MLE aic/bic, and the spec orders."""
    p, d, q = order
    big_p, big_d, big_q, s = seasonal_order
    deg_ar = p + big_p * s
    deg_ma = q + big_q * s
    fitted_start = d + big_d * s + max(deg_ar, deg_ma)
    fitted = np.asarray(fit.fittedvalues, dtype=float)[fitted_start:]
    forecasts = [
        float(v)
        for v in np.asarray(fit.forecast(steps=horizon, exog=future_exog), dtype=float)
    ]
    require(len(forecasts) == horizon, "SARIMAX forecast length mismatch")
    result: dict = {
        "forecasts": forecasts,
        **forecast_metric_dict(train[fitted_start:], fitted),
        "aic": float(fit.aic),
        "bic": float(fit.bic),
        "selected_p": int(p),
        "selected_q": int(q),
        "selected_P": int(big_p),
        "selected_Q": int(big_q),
    }
    if alpha > 0:
        ci = np.asarray(
            fit.get_forecast(steps=horizon, exog=future_exog).conf_int(alpha=alpha),
            dtype=float,
        )
        result["lower"] = [float(v) for v in ci[:, 0]]
        result["upper"] = [float(v) for v in ci[:, 1]]
    return result


def _sarimax_fit(train, order, seasonal_order, exog=None):
    """SARIMAX MLE fit with the ARIMA-default trend rule (a
    constant exactly when nothing is differenced). Only the
    optimiser convergence warning is filtered, as elsewhere."""
    trend = "c" if order[1] == 0 and seasonal_order[1] == 0 else "n"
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
        return SARIMAX(
            train, order=order, seasonal_order=seasonal_order, exog=exog, trend=trend
        ).fit(disp=False)


def _arima_reference(
    train: np.ndarray,
    horizon: int,
    *,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0),
    exog: np.ndarray | None = None,
    future_exog: np.ndarray | None = None,
    alpha: float = 0.0,
) -> dict:
    """§10.13 ARIMA/SARIMA reference: statsmodels statespace MLE
    (the Rust CSS estimator is a documented deviation, verified by
    the per-case tolerances in §10.13)."""
    fit = _sarimax_fit(train, order, seasonal_order, exog=exog)
    return _arima_result_from_fit(
        fit,
        train,
        horizon,
        order=order,
        seasonal_order=seasonal_order,
        future_exog=future_exog,
        alpha=alpha,
    )


def _arima_search_reference(
    train: np.ndarray,
    horizon: int,
    *,
    d: int,
    big_d: int,
    seasonal_period: int,
    criterion: str,
    max_order: int,
) -> dict:
    """§10.13 ARIMA search reference: statsmodels MLE AIC/BIC grid
    over ``p, q in 0..=min(max_order, 10)`` and seasonal
    ``P, Q in 0..=1`` when ``s >= 2`` (first minimum wins), the
    same candidate grid the Rust CSS search scores on its common
    window."""
    cap = min(int(max_order), 10)
    big_cap = 1 if seasonal_period >= 2 else 0
    best: tuple[float, tuple, tuple, Any] | None = None
    for pp in range(cap + 1):
        for qq in range(cap + 1):
            for bp in range(big_cap + 1):
                for bq in range(big_cap + 1):
                    order_t = (pp, d, qq)
                    seasonal_t = (bp, big_d, bq, seasonal_period)
                    fit = _sarimax_fit(train, order_t, seasonal_t)
                    score = float(fit.aic if criterion == "AIC" else fit.bic)
                    if best is None or score < best[0]:
                        best = (score, order_t, seasonal_t, fit)
    require(best is not None, "no ARIMA search candidate fitted")
    _score, order_t, seasonal_t, fit = cast("tuple[float, tuple, tuple, Any]", best)
    return _arima_result_from_fit(
        fit,
        train,
        horizon,
        order=order_t,
        seasonal_order=seasonal_t,
        future_exog=None,
        alpha=0.0,
    )


def _ar_exog_reference(
    train: np.ndarray,
    horizon: int,
    *,
    order: int,
    exog: np.ndarray,
    future_exog: np.ndarray,
) -> dict:
    """§10.13 AR-with-exog reference: statsmodels ``AutoReg``
    conditional OLS (the same estimator as the Rust QR fit)."""
    fit = AutoReg(train, lags=order, exog=exog, trend="c").fit()
    forecasts = [
        float(v)
        for v in np.asarray(fit.forecast(horizon, exog=future_exog), dtype=float)
    ]
    fitted = np.asarray(fit.fittedvalues, dtype=float)
    return {
        "forecasts": forecasts,
        **forecast_metric_dict(train[order:], fitted),
    }


def _ar_direct_reference(
    train: np.ndarray,
    horizon: int,
    *,
    order: int,
    exog: np.ndarray | None = None,
    future_exog: np.ndarray | None = None,
) -> dict:
    """§10.13 direct multi-step AR reference: one NumPy OLS model
    per step ``h`` (``y_t`` on ``[1, y_{t-h}, .., y_{t-h-p+1},
    X_t]`` over its maximal sample), applied at the last
    observation. Metrics are the ``h = 1`` model's."""
    p = order
    n = len(train)
    forecasts: list[float] = []
    fitted_one: np.ndarray | None = None
    for h in range(1, horizon + 1):
        start_t = h + p - 1
        rows = []
        targets = []
        for t in range(start_t, n):
            row = [1.0] + [float(train[t - h - j]) for j in range(p)]
            if exog is not None:
                row += [float(v) for v in exog[t]]
            rows.append(row)
            targets.append(float(train[t]))
        design = np.asarray(rows, dtype=float)
        beta, *_ = np.linalg.lstsq(design, np.asarray(targets, dtype=float), rcond=None)
        if h == 1:
            fitted_one = design @ beta
        row = [1.0] + [float(train[n - 1 - j]) for j in range(p)]
        if future_exog is not None:
            row += [float(v) for v in future_exog[h - 1]]
        forecasts.append(float(np.dot(beta, np.asarray(row, dtype=float))))
    require(fitted_one is not None, "direct h=1 model missing")
    return {
        "forecasts": forecasts,
        **forecast_metric_dict(train[p:], cast("np.ndarray", fitted_one)),
    }


def _residual_diagnostics_case(train: np.ndarray, *, train_n: int) -> dict:
    """§10.13 residual-diagnostics case: residuals of the airline
    SARIMA fit on the training slice (recorded explicitly), with
    the ACF / Ljung-Box expectations from statsmodels
    (``acf(adjusted=False)`` + ``acorr_ljungbox``)."""
    fit = _sarimax_fit(train, (0, 1, 1), (0, 1, 1, 12))
    residuals = np.asarray(fit.resid, dtype=float)
    max_lag = 10
    model_df = 2
    lb = acorr_ljungbox(residuals, lags=[max_lag], model_df=model_df, return_df=True)
    acf_values = sm_acf(residuals, nlags=max_lag, fft=False)
    return {
        "id": "residual_diagnostics_airline",
        "operation": "residual_diagnostics",
        "train_n": int(train_n),
        "max_lag": int(max_lag),
        "model_df": int(model_df),
        "residuals": [float(v) for v in residuals],
        "expected": {
            "acf": [float(v) for v in acf_values[1:]],
            "lb_stat": float(lb.iloc[0, 0]),
            "lb_pvalue": float(lb.iloc[0, 1]),
            "df": int(max_lag - model_df),
        },
    }


def reference_statsmodels_smoother_forecast(
    train: np.ndarray,
    horizon: int,
    *,
    trend: str | None,
    seasonal: str | None,
    seasonal_periods: int | None = None,
    fitted_start: int,
) -> dict:
    """SES/Holt/Holt-Winters via statsmodels ``ExponentialSmoothing``.

    The fit uses statsmodels' heuristic initialisation with
    smoothing parameters optimised by that library (L-BFGS-B over
    initial states and smoothers jointly where estimated). The Rust
    contract instead fixes heuristic-style initial states derived
    from the training series and optimises only the smoothing
    parameters (multi-start Nelder-Mead), so exact parity is not
    expected: the golden cases carry per-case relative tolerances
    and the comparisons are by forecasts/metrics (see
    ``docs/data-contract.md`` §10.3). Metrics are taken over the
    Rust contract's fitted window (``fitted_start`` onwards), using
    statsmodels' one-step ``fittedvalues`` on that window.
    """
    kwargs: dict = {
        "trend": trend,
        "seasonal": seasonal,
        "initialization_method": "heuristic",
    }
    if seasonal_periods is not None:
        kwargs["seasonal_periods"] = seasonal_periods
    with warnings.catch_warnings():
        # Only the optimiser may legitimately stop short of strict
        # convergence (statsmodels ConvergenceWarning from its
        # L-BFGS-B fit); the recorded forecasts/metrics below are
        # still checked by the golden tests, so that specific warning
        # is not a failure. Every other warning (deprecations,
        # specification/estimation) must surface on stderr instead of
        # being blanket-suppressed (there is no pytest filter here:
        # this is a standalone script).
        warnings.filterwarnings(
            "ignore",
            category=ConvergenceWarning,
            message="Optimization failed to converge.*",
        )
        fit = ExponentialSmoothing(train, **kwargs).fit(optimized=True)
    fitted = np.asarray(fit.fittedvalues, dtype=float)
    metrics = forecast_metric_dict(train[fitted_start:], fitted[fitted_start:])
    forecasts = [float(v) for v in np.asarray(fit.forecast(horizon), dtype=float)]
    require(len(forecasts) == horizon, "statsmodels forecast length mismatch")
    return {"forecasts": forecasts, **metrics}


def _options_transform(
    train: np.ndarray, transform: str, boxcox_lambda: float | None
) -> tuple[np.ndarray, float | None, float | None]:
    """§10.12 transform step: (transformed, resolved lambda, estimated
    lambda or None). ``boxcox_lambda=None`` with ``"boxcox"`` means
    estimate by SciPy's normal maximum likelihood (the estimator
    statsmodels ``use_boxcox=True`` uses)."""
    if transform in ("", "none"):
        return np.asarray(train, dtype=float), None, None
    require(bool(np.all(train > 0)), "transform requires positive values")
    if transform == "log":
        return np.log(train), 0.0, None
    require(transform == "boxcox", f"unknown transform {transform!r}")
    estimated = None
    lam = boxcox_lambda
    if lam is None:
        lam = float(scipy_stats.boxcox_normmax(train, method="mle"))
        estimated = lam
    return scipy_stats.boxcox(train, float(lam)), float(lam), estimated


def _options_inverse_transform(values: np.ndarray, lam: float | None) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if lam is None:
        return values
    if lam == 0.0:
        return np.exp(values)
    return np.power(lam * values + 1.0, 1.0 / lam)


def options_pipeline(
    train: np.ndarray,
    *,
    transform: str = "",
    boxcox_lambda: float | None = None,
    scale: str = "",
    detrend: bool = False,
    deseasonalise: bool = False,
    seasonal_period: int | None = None,
) -> tuple[np.ndarray, dict, float | None]:
    """§10.12 pipeline (transform -> detrend -> deseasonalise ->
    scale), fit on the training slice only. Returns (preprocessed,
    params, estimated lambda)."""
    y, lam, estimated = _options_transform(train, transform, boxcox_lambda)
    y = np.asarray(y, dtype=float).copy()
    n = len(y)
    params: dict = {"lambda": lam, "trend": None, "seasonal": None, "scale": None}
    if detrend:
        t = np.arange(n, dtype=float)
        slope, intercept = np.polyfit(t, y, 1)
        params["trend"] = (float(intercept), float(slope))
        y = y - (intercept + slope * t)
    if deseasonalise:
        require(seasonal_period is not None, "deseasonalise needs a period")
        m = seasonal_period if seasonal_period is not None else 0
        grand = float(np.mean(y))
        indices = np.array([float(np.mean(y[j::m])) - grand for j in range(m)])
        indices = indices - float(np.mean(indices))
        params["seasonal"] = (m, indices)
        y = y - indices[np.arange(n) % m]
    if scale == "standard":
        mean, std = float(np.mean(y)), float(np.std(y, ddof=0))
        params["scale"] = (mean, std)
        y = (y - mean) / std
    elif scale == "minmax":
        lo, hi = float(np.min(y)), float(np.max(y))
        params["scale"] = (lo, hi - lo)
        y = (y - lo) / (hi - lo)
    elif scale not in ("", "none"):
        raise AssertionError(f"unknown scale {scale!r}")  # pragma: no cover
    return y, params, estimated


def options_pipeline_invert(
    values: np.ndarray, params: dict, start_index: int
) -> np.ndarray:
    """Inverse-map core-scale values at observation indices
    ``start_index, start_index+1, ...`` back to the raw scale."""
    out = np.asarray(values, dtype=float).copy()
    indices = np.arange(start_index, start_index + len(out), dtype=float)
    if params["scale"] is not None:
        offset, divisor = params["scale"]
        out = out * divisor + offset
    if params["seasonal"] is not None:
        m, seasonal_indices = params["seasonal"]
        out = out + seasonal_indices[np.arange(start_index, start_index + len(out)) % m]
    if params["trend"] is not None:
        intercept, slope = params["trend"]
        out = out + intercept + slope * indices
    return _options_inverse_transform(out, params["lambda"])


def _statsmodels_fit_on(
    prepped: np.ndarray,
    horizon: int,
    *,
    trend: str | None,
    seasonal: str | None,
    seasonal_periods: int | None = None,
    damped_trend: bool = False,
):
    kwargs: dict = {
        "trend": trend,
        "seasonal": seasonal,
        "damped_trend": damped_trend,
        "initialization_method": "heuristic",
    }
    if seasonal_periods is not None:
        kwargs["seasonal_periods"] = seasonal_periods
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            category=ConvergenceWarning,
            message="Optimization failed to converge.*",
        )
        return ExponentialSmoothing(prepped, **kwargs).fit(optimized=True)


def _smoother_options_reference(
    train: np.ndarray,
    horizon: int,
    *,
    trend: str | None,
    seasonal: str | None,
    seasonal_periods: int | None = None,
    damped_trend: bool = False,
    fitted_start: int,
    **pipeline_kwargs,
) -> dict:
    """SES/Holt/Holt-Winters §10.12 reference: pipeline, statsmodels
    heuristic fit on the preprocessed series, inverse-map fitted
    values and forecasts, raw-scale metrics over the fitted window."""
    prepped, params, estimated = options_pipeline(train, **pipeline_kwargs)
    fit = _statsmodels_fit_on(
        prepped,
        horizon,
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=seasonal_periods,
        damped_trend=damped_trend,
    )
    fitted_raw = options_pipeline_invert(
        np.asarray(fit.fittedvalues, dtype=float)[fitted_start:], params, fitted_start
    )
    forecasts_raw = options_pipeline_invert(
        np.asarray(fit.forecast(horizon), dtype=float), params, len(train)
    )
    metrics = forecast_metric_dict(train[fitted_start:], fitted_raw)
    result = {
        "forecasts": [float(value) for value in forecasts_raw],
        **metrics,
    }
    if estimated is not None:
        result["estimated_lambda"] = float(estimated)
    return result


def _hw_period_search_reference(
    train: np.ndarray,
    horizon: int,
    *,
    model: str,
    criterion: str,
    candidates: list[int],
    damped_trend: bool = False,
    **pipeline_kwargs,
) -> dict:
    """Holt-Winters period search reference: per-candidate
    pipelines (deseasonalising uses the candidate period, and the
    scale fit on the deseasonalised series is candidate-dependent
    with it) and statsmodels heuristic fits per candidate, scored
    on the common pre-scale scale (``divisor^2 * SSE_scaled``) by
    ``n * ln(SSE/n) + penalty * k`` with the statsmodels count
    ``k = period + 4 + (damped ? 1 : 0)`` (first minimum wins)."""
    n = len(train)
    best: tuple[float, int, Any, dict] | None = None
    for candidate in candidates:
        cand_kwargs = dict(pipeline_kwargs)
        if cand_kwargs.get("deseasonalise", False):
            cand_kwargs["seasonal_period"] = candidate
        prepped, params, _estimated = options_pipeline(train, **cand_kwargs)
        fit = _statsmodels_fit_on(
            prepped,
            horizon,
            trend="add",
            seasonal="add" if model == "additive" else "mul",
            seasonal_periods=candidate,
            damped_trend=damped_trend,
        )
        fitted = np.asarray(fit.fittedvalues, dtype=float)
        divisor = params["scale"][1] if params["scale"] is not None else 1.0
        sse = float(np.sum((prepped - fitted) ** 2)) * divisor**2
        k = candidate + 4 + (1 if damped_trend else 0)
        score = n * float(np.log(sse / n)) + (
            2.0 * k if criterion == "AIC" else k * np.log(n)
        )
        if best is None or score < best[0]:
            best = (score, candidate, fit, params)
    require(best is not None, "no period candidate fitted")
    _score, selected, fit, params = cast("tuple[float, int, Any, dict]", best)
    fitted_raw = options_pipeline_invert(
        np.asarray(fit.fittedvalues, dtype=float), params, 0
    )
    forecasts_raw = options_pipeline_invert(
        np.asarray(fit.forecast(horizon), dtype=float), params, n
    )
    return {
        "forecasts": [float(value) for value in forecasts_raw],
        **forecast_metric_dict(train, fitted_raw),
        "selected_period": int(selected),
    }


def _ar_options_reference(
    train: np.ndarray,
    horizon: int,
    *,
    order: int,
    criterion: str = "",
    max_order: int = 0,
    **pipeline_kwargs,
) -> dict:
    """AR §10.12 reference: AutoReg AIC/BIC search on the
    preprocessed series (feasible orders only, first minimum wins)
    or the explicit order; conditional-OLS recursive forecasts,
    inverse-mapped, raw-scale metrics over the regression window.

    The search scores are the ``AutoReg`` own-window criteria
    (``K = p + 2``, ``llf = -(nobs/2)(ln(2*pi*SSR/nobs) + 1)``) but
    with each candidate's SSR expressed on the common **pre-scale**
    scale (``divisor^2 * SSR_scaled``) before the criterion is
    formed — the §10.12 common-scale rule. Because ``nobs = n - p``
    varies with the order, scoring the scaled SSR directly would
    shift each candidate by ``nobs * ln(divisor^2)`` and internal
    scaling alone could change the selected order (on
    AirPassengers train-120 AIC picks 8 unscaled but 5 standard /
    2 minmax on the scaled SSR); the pre-scale SSR makes the
    selection scaling-invariant. A perfect fit (SSR 0) scores
    ``-inf``, as in the Rust criterion."""
    prepped, params, _estimated = options_pipeline(train, **pipeline_kwargs)
    n = len(train)
    if criterion in ("", "none"):
        selected = order
    else:
        feasible_max = (n - 2) // 2
        cap = min(max_order, feasible_max)
        require(cap >= 1, "no feasible AR order")
        divisor = params["scale"][1] if params["scale"] is not None else 1.0
        best: tuple[float, int] | None = None
        for candidate in range(1, cap + 1):
            fit = AutoReg(prepped, lags=candidate, trend="c").fit()
            ssr = float(fit.ssr) * divisor**2
            if ssr == 0.0:
                score = float("-inf")
            else:
                nobs = n - candidate
                k = candidate + 2
                llf = -(nobs / 2) * (float(np.log(2 * np.pi * ssr / nobs)) + 1)
                score = -2 * llf + (
                    2.0 * k if criterion == "AIC" else k * float(np.log(nobs))
                )
            if best is None or score < best[0]:
                best = (score, candidate)
        require(best is not None, "no feasible AR order")
        selected = cast("tuple[float, int]", best)[1]
    p = selected
    design = np.column_stack(
        [np.ones(n - p)] + [prepped[p - lag : n - lag] for lag in range(1, p + 1)]
    )
    beta, *_ = np.linalg.lstsq(design, prepped[p:], rcond=None)
    fitted_prepped = design @ beta
    history = list(prepped)
    forecasts_prepped = []
    for _ in range(horizon):
        value = float(
            beta[0] + sum(beta[lag] * history[-lag] for lag in range(1, p + 1))
        )
        forecasts_prepped.append(value)
        history.append(value)
    fitted_raw = options_pipeline_invert(fitted_prepped, params, p)
    forecasts_raw = options_pipeline_invert(
        np.asarray(forecasts_prepped, dtype=float), params, n
    )
    return {
        "forecasts": [float(value) for value in forecasts_raw],
        **forecast_metric_dict(train[p:], fitted_raw),
        "selected_order": int(selected),
    }


def _naive_options_reference(
    train: np.ndarray,
    horizon: int,
    *,
    period: int,
    criterion: str = "",
    candidates: list[int] | None = None,
    **pipeline_kwargs,
) -> dict:
    """Seasonal-naive §10.12 reference: common-window BIC/AIC period
    search over per-candidate pipelines on the common pre-scale
    scale (``k = period``; the scale divisor squared corrects the
    scaled SSE when deseasonalising makes it candidate-dependent),
    or the explicit period; last-cycle repeat inverse-mapped."""
    n = len(train)
    if criterion in ("", "none"):
        selected = period
        prepped, params, _estimated = options_pipeline(train, **pipeline_kwargs)
    else:
        require(bool(candidates), "period search needs candidates")
        candidates = cast("list[int]", candidates)
        common_start = max(candidates)
        best: tuple[float, int, Any, dict] | None = None
        for candidate in candidates:
            cand_kwargs = dict(pipeline_kwargs)
            if cand_kwargs.get("deseasonalise", False):
                cand_kwargs["seasonal_period"] = candidate
            cand_prepped, cand_params, _estimated = options_pipeline(
                train, **cand_kwargs
            )
            fitted = cand_prepped[: n - candidate]
            actual = cand_prepped[candidate:]
            offset = common_start - candidate
            divisor = (
                cand_params["scale"][1] if cand_params["scale"] is not None else 1.0
            )
            sse = float(np.sum((actual[offset:] - fitted[offset:]) ** 2)) * divisor**2
            n_common = n - common_start
            score = n_common * float(np.log(sse / n_common)) + (
                2.0 * candidate if criterion == "AIC" else candidate * np.log(n_common)
            )
            if best is None or score < best[0]:
                best = (score, candidate, cand_prepped, cand_params)
        require(best is not None, "no period candidate scored")
        _score, selected, prepped, params = cast("tuple[float, int, Any, dict]", best)
    forecasts_prepped = [
        float(prepped[n - selected + (step % selected)]) for step in range(horizon)
    ]
    fitted_prepped = prepped[: n - selected]
    fitted_raw = options_pipeline_invert(fitted_prepped, params, selected)
    forecasts_raw = options_pipeline_invert(
        np.asarray(forecasts_prepped, dtype=float), params, n
    )
    return {
        "forecasts": [float(value) for value in forecasts_raw],
        **forecast_metric_dict(train[selected:], fitted_raw),
        "selected_period": int(selected),
    }


def forecast_cases(
    values: np.ndarray,
    *,
    train_n: int,
    horizon: int,
    period: int,
    ar_order: int,
    fixture_id: str = "",
) -> list[dict]:
    """Prediction cases on a strict temporal train/test split.

    Every model is fit on ``values[:train_n]`` only (no scaling is
    involved anywhere in these models; the Rust exports likewise
    receive only the training slice in the golden dispatch). The
    held-out slice ``values[train_n:train_n+horizon]`` is used only
    to record ``test_metrics`` for the reference forecasts.
    Optimised-smoother cases carry the documented per-case relative
    tolerances (forecast 6%, metrics 15%) because the Rust optimiser
    (fixed heuristic inits + Nelder-Mead over smoothers only) is not
    statsmodels' optimiser (L-BFGS-B, estimated/heuristic inits);
    seasonal-naive is exact and AR carries a tight 1e-6 tolerance for
    the QR-vs-SVD rounding gap between Rust and NumPy OLS.
    """
    train = values[:train_n]
    test = values[train_n : train_n + horizon]
    require(len(test) == horizon, "forecast horizon exceeds the held-out slice")
    smoother_tolerances = {
        "forecast_relative_tolerance": 0.06,
        "metric_relative_tolerance": 0.15,
    }

    def make(case_id, operation, expected, tolerances=None, **extra):
        case = {
            "id": case_id,
            "operation": operation,
            "train_n": int(train_n),
            "horizon": int(horizon),
            **extra,
            "expected": expected,
            "test_metrics": forecast_metric_dict(test, expected["forecasts"]),
        }
        if tolerances:
            case.update(tolerances)
        return case

    cases = [
        make(
            "forecast_seasonal_naive",
            "forecast_seasonal_naive",
            reference_seasonal_naive_forecast(train, period, horizon),
            period=int(period),
        ),
        make(
            "forecast_ses",
            "forecast_ses",
            reference_statsmodels_smoother_forecast(
                train, horizon, trend=None, seasonal=None, fitted_start=1
            ),
            smoother_tolerances,
        ),
        make(
            "forecast_holt",
            "forecast_holt",
            reference_statsmodels_smoother_forecast(
                train, horizon, trend="add", seasonal=None, fitted_start=1
            ),
            smoother_tolerances,
        ),
        make(
            "forecast_holt_winters_additive",
            "forecast_holt_winters",
            reference_statsmodels_smoother_forecast(
                train,
                horizon,
                trend="add",
                seasonal="add",
                seasonal_periods=period,
                fitted_start=0,
            ),
            smoother_tolerances,
            period=int(period),
            model="additive",
        ),
        make(
            "forecast_holt_winters_multiplicative",
            "forecast_holt_winters",
            reference_statsmodels_smoother_forecast(
                train,
                horizon,
                trend="add",
                seasonal="mul",
                seasonal_periods=period,
                fitted_start=0,
            ),
            smoother_tolerances,
            period=int(period),
            model="multiplicative",
        ),
        make(
            "forecast_ar",
            "forecast_ar",
            reference_ar_ols_forecast(train, ar_order, horizon),
            {"forecast_relative_tolerance": 1e-6, "metric_relative_tolerance": 1e-6},
            order=int(ar_order),
        ),
        make(
            "forecast_theta",
            "forecast_theta",
            reference_theta_forecast(train, horizon, period=period, deseasonalize=True),
            {"forecast_relative_tolerance": 1e-4, "metric_relative_tolerance": 1e-4},
            period=int(period),
            deseasonalize=True,
        ),
        make(
            "forecast_theta_no_deseasonalize",
            "forecast_theta",
            reference_theta_forecast(
                train, horizon, period=period, deseasonalize=False
            ),
            # The SES optimum sits on the alpha = 1 boundary here;
            # statsmodels stops at 0.99987 while the Rust simplex
            # saturates, so the forecasts differ in the fifth
            # significant digit (measured < 3e-5 relative).
            {"forecast_relative_tolerance": 1e-3, "metric_relative_tolerance": 1e-3},
            period=int(period),
            deseasonalize=False,
        ),
    ]
    # §10.12 options cases (same strict splits; the held-out slice
    # only records test metrics). AirPassengers carries the widest
    # set; CO2 mirrors the core options on its longer split.
    tight = {"forecast_relative_tolerance": 1e-6, "metric_relative_tolerance": 1e-6}
    cases.append(
        make(
            "forecast_ar_options_aic",
            "forecast_ar_options",
            _ar_options_reference(
                train, horizon, order=1, criterion="AIC", max_order=8
            ),
            tight,
            order=1,
            criterion="AIC",
            max_order=8,
        )
    )
    cases.append(
        make(
            "forecast_holt_options_damped",
            "forecast_holt_options",
            _smoother_options_reference(
                train,
                horizon,
                trend="add",
                seasonal=None,
                fitted_start=1,
                damped_trend=True,
            ),
            smoother_tolerances,
            damped_trend=True,
        )
    )
    cases.append(
        make(
            "forecast_holt_winters_options_damped_additive",
            "forecast_holt_winters_options",
            _smoother_options_reference(
                train,
                horizon,
                trend="add",
                seasonal="add",
                seasonal_periods=period,
                fitted_start=0,
                damped_trend=True,
            ),
            smoother_tolerances,
            period=int(period),
            model="additive",
            damped_trend=True,
        )
    )
    cases.append(
        make(
            "forecast_holt_winters_options_log_additive",
            "forecast_holt_winters_options",
            _smoother_options_reference(
                train,
                horizon,
                trend="add",
                seasonal="add",
                seasonal_periods=period,
                fitted_start=0,
                transform="log",
            ),
            smoother_tolerances,
            period=int(period),
            model="additive",
            transform="log",
        )
    )
    cases.append(
        make(
            "forecast_ses_options_boxcox_estimated",
            "forecast_ses_options",
            _smoother_options_reference(
                train,
                horizon,
                trend=None,
                seasonal=None,
                fitted_start=1,
                transform="boxcox",
            ),
            smoother_tolerances,
            transform="boxcox",
        )
    )
    cases.append(
        make(
            "forecast_seasonal_naive_options_period_search",
            "forecast_seasonal_naive_options",
            _naive_options_reference(
                train,
                horizon,
                period=period,
                criterion="BIC",
                candidates=[4, 6, 12],
                detrend=True,
            ),
            tight,
            period=int(period),
            criterion="BIC",
            period_candidates=[4, 6, 12],
            detrend=True,
        )
    )
    cases.append(
        make(
            "forecast_ar_options_explicit",
            "forecast_ar_options",
            _ar_options_reference(train, horizon, order=ar_order),
            tight,
            order=int(ar_order),
        )
    )
    cases.append(
        make(
            "forecast_seasonal_naive_options_explicit",
            "forecast_seasonal_naive_options",
            _naive_options_reference(train, horizon, period=period),
            tight,
            period=int(period),
        )
    )
    if fixture_id != "mauna_loa_co2":
        cases.extend(
            [
                make(
                    "forecast_ar_options_bic_preprocessed",
                    "forecast_ar_options",
                    _ar_options_reference(
                        train,
                        horizon,
                        order=1,
                        criterion="BIC",
                        max_order=8,
                        detrend=True,
                        deseasonalise=True,
                        seasonal_period=period,
                    ),
                    tight,
                    order=1,
                    criterion="BIC",
                    max_order=8,
                    detrend=True,
                    deseasonalise=True,
                    seasonal_period=int(period),
                ),
                make(
                    # §10.12 review regression: AIC search under
                    # standard scaling must select the same order 8
                    # as the unscaled search (the scaled-SSR
                    # criterion would pick 5; minmax would pick 2).
                    "forecast_ar_options_aic_scaled_standard",
                    "forecast_ar_options",
                    _ar_options_reference(
                        train,
                        horizon,
                        order=1,
                        criterion="AIC",
                        max_order=8,
                        scale="standard",
                    ),
                    tight,
                    order=1,
                    criterion="AIC",
                    max_order=8,
                    scale="standard",
                ),
                make(
                    "forecast_holt_options_log",
                    "forecast_holt_options",
                    _smoother_options_reference(
                        train,
                        horizon,
                        trend="add",
                        seasonal=None,
                        fitted_start=1,
                        transform="log",
                        scale="standard",
                    ),
                    smoother_tolerances,
                    transform="log",
                    scale="standard",
                ),
                make(
                    "forecast_holt_winters_options_boxcox_multiplicative",
                    "forecast_holt_winters_options",
                    _smoother_options_reference(
                        train,
                        horizon,
                        trend="add",
                        seasonal="mul",
                        seasonal_periods=period,
                        fitted_start=0,
                        transform="boxcox",
                        boxcox_lambda=0.5,
                    ),
                    smoother_tolerances,
                    period=int(period),
                    model="multiplicative",
                    transform="boxcox",
                    boxcox_lambda=0.5,
                ),
                make(
                    "forecast_holt_winters_options_period_search_aic",
                    "forecast_holt_winters_options",
                    _hw_period_search_reference(
                        train,
                        horizon,
                        model="additive",
                        criterion="AIC",
                        candidates=[4, 6, 12],
                    ),
                    smoother_tolerances,
                    period=int(period),
                    model="additive",
                    criterion="AIC",
                    period_candidates=[4, 6, 12],
                ),
                make(
                    "forecast_ses_options_preprocessed",
                    "forecast_ses_options",
                    _smoother_options_reference(
                        train,
                        horizon,
                        trend=None,
                        seasonal=None,
                        fitted_start=1,
                        detrend=True,
                        scale="minmax",
                        deseasonalise=True,
                        seasonal_period=period,
                    ),
                    smoother_tolerances,
                    detrend=True,
                    scale="minmax",
                    deseasonalise=True,
                    seasonal_period=int(period),
                ),
            ]
        )
    else:
        cases.append(
            make(
                "forecast_holt_winters_options_period_search_bic",
                "forecast_holt_winters_options",
                _hw_period_search_reference(
                    train,
                    horizon,
                    model="additive",
                    criterion="BIC",
                    candidates=[4, 6, 12],
                ),
                smoother_tolerances,
                period=int(period),
                model="additive",
                criterion="BIC",
                period_candidates=[4, 6, 12],
            )
        )
    # §10.13 ARIMA-family cases (same strict splits). CSS-vs-MLE
    # deviations carry the §10.13 per-case tolerances (forecasts
    # 6%, metrics/intervals/criteria 15%/6%/15%); AR-exog and
    # direct-AR are exact conditional OLS (1e-6). Exog columns are
    # the deterministic `_arima_exog_series` recorded flat in each
    # case (training rows then future rows).
    arima_tolerances = {
        "forecast_relative_tolerance": 0.06,
        "metric_relative_tolerance": 0.15,
        "interval_relative_tolerance": 0.15,
    }
    arma11_tolerances = {**arima_tolerances, "forecast_relative_tolerance": 0.10}
    exog_all = _arima_exog_series(train_n + horizon, period, 2)
    exog_train = exog_all[:train_n]
    exog_future = exog_all[train_n:]
    cases.append(
        make(
            "forecast_arima_airline",
            "forecast_arima",
            _arima_reference(
                train,
                horizon,
                order=(0, 1, 1),
                seasonal_order=(0, 1, 1, period),
                alpha=0.05,
            ),
            arima_tolerances,
            p=0,
            d=1,
            q=1,
            big_p=0,
            big_d=1,
            big_q=1,
            seasonal_period=int(period),
            alpha=0.05,
        )
    )
    cases.append(
        make(
            "forecast_arima_arma11",
            "forecast_arima",
            _arima_reference(train, horizon, order=(1, 0, 1)),
            arma11_tolerances,
            p=1,
            d=0,
            q=1,
            big_p=0,
            big_d=0,
            big_q=0,
            seasonal_period=0,
        )
    )
    cases.append(
        make(
            "forecast_arima_exog",
            "forecast_arima",
            _arima_reference(
                train,
                horizon,
                order=(1, 1, 1),
                exog=exog_train,
                future_exog=exog_future,
                alpha=0.05,
            ),
            arima_tolerances,
            p=1,
            d=1,
            q=1,
            big_p=0,
            big_d=0,
            big_q=0,
            seasonal_period=0,
            alpha=0.05,
            exog=[float(v) for v in exog_train.ravel()],
            future_exog=[float(v) for v in exog_future.ravel()],
            n_exog=2,
        )
    )
    if fixture_id == "mauna_loa_co2":
        cases.append(
            make(
                "forecast_arima_search_aic",
                "forecast_arima",
                _arima_search_reference(
                    train,
                    horizon,
                    d=1,
                    big_d=1,
                    seasonal_period=period,
                    criterion="AIC",
                    max_order=1,
                ),
                arima_tolerances,
                p=0,
                d=1,
                q=0,
                big_p=0,
                big_d=1,
                big_q=0,
                seasonal_period=int(period),
                criterion="AIC",
                max_order=1,
            )
        )
    cases.append(
        make(
            "forecast_ar_exog",
            "forecast_ar_exog",
            _ar_exog_reference(
                train,
                horizon,
                order=int(ar_order),
                exog=exog_train[:, :1],
                future_exog=exog_future[:, :1],
            ),
            tight,
            order=int(ar_order),
            exog=[float(v) for v in exog_train[:, :1].ravel()],
            future_exog=[float(v) for v in exog_future[:, :1].ravel()],
            n_exog=1,
        )
    )
    cases.append(
        make(
            "forecast_ar_direct",
            "forecast_ar_direct",
            _ar_direct_reference(
                train,
                horizon,
                order=int(ar_order),
                exog=exog_train[:, :1],
                future_exog=exog_future[:, :1],
            ),
            tight,
            order=int(ar_order),
            exog=[float(v) for v in exog_train[:, :1].ravel()],
            future_exog=[float(v) for v in exog_future[:, :1].ravel()],
            n_exog=1,
        )
    )
    cases.append(_residual_diagnostics_case(train, train_n=train_n))
    cases += ets_cases(train, period=period, horizon=horizon, fixture_id=fixture_id)
    cases += uc_cases(
        train, seasonal_period=period, horizon=horizon, fixture_id=fixture_id
    )
    if fixture_id == "mauna_loa_co2":
        # On the strict split every criterion selects the same ETS model,
        # so a wrong criterion dispatch would stay invisible. This shorter
        # real-data slice has AIC selecting AAM while AICc and BIC select
        # ANM: each criterion case now pins its own winner.
        cases += ets_cases(
            train[:36],
            period=period,
            horizon=6,
            fixture_id=fixture_id,
            id_suffix="_criterion_dispatch",
        )
    return cases


def forecast_backtest_cases(
    values: np.ndarray,
    *,
    initial_train: int,
    horizon: int,
    step: int,
    period: int,
    ar_order: int,
    models: tuple[str, ...] = (
        "ar",
        "seasonal_naive",
        "theta",
        "ses",
        "holt",
        "holt_winters_additive",
        "holt_winters_multiplicative",
    ),
) -> list[dict]:
    """Rolling-origin backtest cases (§10.14).

    Fold origins come from scikit-learn ``TimeSeriesSplit`` in the
    documented equivalent configuration (``step == horizon``; the grid
    is end-anchored, so a non-dividing tail matches too), and each
    reference is the same statsmodels or OLS fit the standalone
    forecast cases use, refit on that fold's training slice only.
    Recorded per fold: origin, one-step and h-step forecasts/errors;
    recorded aggregates: pooled MAE/RMSE/MAPE.
    """
    n = len(values)
    require(
        step == horizon, "backtest fixture needs step == horizon for TimeSeriesSplit"
    )
    n_splits = (n - initial_train) // horizon
    require(n_splits >= 1, "backtest fixture needs at least one fold")

    def reference_forecasts(model: str, train: np.ndarray) -> list[float]:
        if model == "seasonal_naive":
            return reference_seasonal_naive_forecast(train, period, horizon)[
                "forecasts"
            ]
        if model == "ses":
            return reference_statsmodels_smoother_forecast(
                train, horizon, trend=None, seasonal=None, fitted_start=1
            )["forecasts"]
        if model == "holt":
            return reference_statsmodels_smoother_forecast(
                train, horizon, trend="add", seasonal=None, fitted_start=1
            )["forecasts"]
        if model in ("holt_winters_additive", "holt_winters_multiplicative"):
            return reference_statsmodels_smoother_forecast(
                train,
                horizon,
                trend="add",
                seasonal=("add" if model == "holt_winters_additive" else "mul"),
                seasonal_periods=period,
                fitted_start=0,
            )["forecasts"]
        if model == "ar":
            return reference_ar_ols_forecast(train, ar_order, horizon)["forecasts"]
        if model == "theta":
            return reference_theta_forecast(
                train, horizon, period=period, deseasonalize=True
            )["forecasts"]
        raise AssertionError(f"unsupported backtest model {model}")

    tolerances_by_model = {
        "ar": {"forecast_relative_tolerance": 1e-6, "metric_relative_tolerance": 1e-6},
        "seasonal_naive": {},
        "theta": {
            "forecast_relative_tolerance": 1e-4,
            "metric_relative_tolerance": 1e-4,
        },
        "ses": {
            "forecast_relative_tolerance": 0.06,
            "metric_relative_tolerance": 0.15,
        },
        "holt": {
            "forecast_relative_tolerance": 0.06,
            "metric_relative_tolerance": 0.15,
        },
        "holt_winters_additive": {
            "forecast_relative_tolerance": 0.06,
            "metric_relative_tolerance": 0.15,
        },
        "holt_winters_multiplicative": {
            "forecast_relative_tolerance": 0.06,
            "metric_relative_tolerance": 0.15,
        },
    }
    cases = []
    for model in models:
        for mode in ("expanding", "sliding"):
            splitter = TimeSeriesSplit(
                n_splits=n_splits,
                test_size=horizon,
                max_train_size=initial_train if mode == "sliding" else None,
            )
            origins: list[int] = []
            one_step_forecasts: list[float] = []
            one_step_errors: list[float] = []
            h_step_forecasts: list[float] = []
            h_step_errors: list[float] = []
            for train_index, test_index in splitter.split(values):
                origin = int(test_index[0])
                require(
                    int(train_index[-1]) + 1 == origin,
                    "backtest fold train end must be the origin",
                )
                if mode == "sliding":
                    require(
                        len(train_index) == initial_train,
                        "sliding backtest fold must have initial_train samples",
                    )
                train = values[train_index]
                forecasts = reference_forecasts(model, train)
                origins.append(origin)
                one_step_forecasts.append(float(forecasts[0]))
                h_step_forecasts.append(float(forecasts[-1]))
                one_step_errors.append(float(values[origin]) - float(forecasts[0]))
                h_step_errors.append(
                    float(values[origin + horizon - 1]) - float(forecasts[-1])
                )
            actuals: list[float] = []
            for origin in origins:
                actuals.extend(
                    [float(values[origin]), float(values[origin + horizon - 1])]
                )
            pooled_errors: list[float] = []
            for one_error, h_error in zip(one_step_errors, h_step_errors, strict=True):
                pooled_errors.extend([one_error, h_error])
            errors = np.asarray(pooled_errors, dtype=float)
            actual = np.asarray(actuals, dtype=float)
            case: dict[str, object] = {
                "id": f"forecast_backtest_{model}_{mode}",
                "operation": "forecast_backtest",
                "model": model,
                "mode": mode,
                "initial_train": int(initial_train),
                "step": int(step),
                "horizon": int(horizon),
                "period": int(period),
                "order": int(ar_order),
                "expected": {
                    "origins": origins,
                    "one_step_forecasts": one_step_forecasts,
                    "one_step_errors": one_step_errors,
                    "h_step_forecasts": h_step_forecasts,
                    "h_step_errors": h_step_errors,
                    "mae": float(np.mean(np.abs(errors))),
                    "rmse": float(np.sqrt(np.mean(errors * errors))),
                    "mape": float(100.0 * np.mean(np.abs(errors / actual))),
                    # MAE/RMSE are in value units and their relative
                    # error is judged against the series scale (an
                    # error can be tiny while the forecast is large).
                    "actual_scale": float(np.mean(np.abs(actual))),
                },
            }
            case.update(tolerances_by_model[model])
            cases.append(case)
    return cases


def forecast_error_cases(train_n: int, period: int) -> list[dict]:
    """Forecast domain errors, on the same strict training slice."""
    return [
        {
            "id": "forecast_seasonal_naive_horizon_zero_error",
            "operation": "forecast_seasonal_naive",
            "train_n": int(train_n),
            "period": int(period),
            "horizon": 0,
            "expect_error": "invalid horizon",
        },
        {
            "id": "forecast_ar_order_too_large_error",
            "operation": "forecast_ar",
            "train_n": int(train_n),
            "order": int(train_n),
            "horizon": 1,
            "expect_error": "insufficient observations",
        },
        {
            "id": "forecast_theta_period_too_small_error",
            "operation": "forecast_theta",
            "train_n": int(train_n),
            "period": 1,
            "horizon": 1,
            "deseasonalize": True,
            "expect_error": "invalid period",
        },
        {
            "id": "forecast_theta_horizon_zero_error",
            "operation": "forecast_theta",
            "train_n": int(train_n),
            "period": int(period),
            "horizon": 0,
            "deseasonalize": True,
            "expect_error": "invalid horizon",
        },
        {
            "id": "forecast_ar_options_max_order_zero_error",
            "operation": "forecast_ar_options",
            "train_n": int(train_n),
            "order": 1,
            "horizon": 1,
            "criterion": "BIC",
            "max_order": 0,
            "expect_error": "invalid AR max_order",
        },
        {
            "id": "forecast_holt_winters_options_duplicate_candidate_error",
            "operation": "forecast_holt_winters_options",
            "train_n": int(train_n),
            "period": int(period),
            "horizon": 1,
            "model": "additive",
            "criterion": "AIC",
            "period_candidates": [12, 12],
            "expect_error": "duplicate period candidate",
        },
        {
            "id": "forecast_holt_options_unknown_transform_error",
            "operation": "forecast_holt_options",
            "train_n": int(train_n),
            "horizon": 1,
            "transform": "sqrt",
            "expect_error": "unknown forecast transform",
        },
        {
            "id": "forecast_arima_future_exog_missing_error",
            "operation": "forecast_arima",
            "train_n": int(train_n),
            "p": 0,
            "d": 1,
            "q": 1,
            "big_p": 0,
            "big_d": 0,
            "big_q": 0,
            "seasonal_period": 0,
            "horizon": 2,
            "exog": [0.0] * int(train_n),
            "future_exog": [0.0],
            "n_exog": 1,
            "expect_error": "invalid future exog shape",
        },
        {
            "id": "residual_diagnostics_model_df_error",
            "operation": "residual_diagnostics",
            "train_n": int(train_n),
            "max_lag": 4,
            "model_df": 4,
            "expect_error": "invalid model_df",
        },
        {
            "id": "forecast_backtest_too_short_error",
            "operation": "forecast_backtest",
            "model": "ar",
            "mode": "expanding",
            "initial_train": 1_000_000,
            "step": 12,
            "horizon": 12,
            "period": int(period),
            "order": 3,
            "expect_error": "insufficient samples",
        },
    ]


def lag_matrix(values: np.ndarray, max_lag: int) -> np.ndarray:
    """Lag matrix ``X`` (rows ``t = max_lag..n-1``, cols lag 1..L)."""
    n = len(values)
    return np.column_stack(
        [values[max_lag - lag : n - lag] for lag in range(1, max_lag + 1)]
    )


def reference_selection_matrix(
    matrix: np.ndarray, target: np.ndarray, method: str
) -> dict:
    """Univariate selection scores/ranking of matrix columns vs target.

    Scores are SciPy Pearson/Spearman correlations, scikit-learn
    ``f_regression`` F-statistics, or scikit-learn
    ``mutual_info_regression`` estimates (``n_neighbors=3``,
    ``random_state=42`` — the Rust contract fixes the same seed).
    Ranking is by descending criterion (absolute correlation for
    Pearson/Spearman, the score itself otherwise) with ties broken by
    the lower feature index.
    """
    max_lag = matrix.shape[1]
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
    elif method == "mutual_info":
        scores = [
            float(v)
            for v in mutual_info_regression(
                matrix, target, n_neighbors=3, random_state=42
            )
        ]
        criterion = list(scores)
    else:
        raise ValueError(f"unknown selection method {method!r}")
    require(all(np.isfinite(scores)), f"non-finite {method} scores")
    ranking = sorted(range(max_lag), key=lambda j: (-criterion[j], j))
    return {
        "scores": scores,
        "ranking": [int(j) for j in ranking],
    }


def reference_selection(values: np.ndarray, max_lag: int, method: str) -> dict:
    """Lag-feature selection: the lag matrix vs ``x_t`` (see above)."""
    require(1 <= max_lag < len(values), "invalid selection max_lag")
    return reference_selection_matrix(
        lag_matrix(values, max_lag), values[max_lag:], method
    )


def reference_rfe(values: np.ndarray, max_lag: int, k: int) -> dict:
    """Recursive feature elimination on the lag matrix vs ``x_t``.

    The Rust contract's reference: scikit-learn
    ``RFE(LinearRegression(), step=1, n_features_to_select=k)`` over
    the past-only lag matrix. ``ranking_`` and ``support_`` are recorded
    verbatim (integers), so elimination order, ties (stable argsort:
    lower feature index first) and the optional support mask are pinned
    to the library result.
    """
    require(1 <= max_lag < len(values), "invalid RFE max_lag")
    require(1 <= k <= max_lag, "invalid RFE feature count")
    matrix = lag_matrix(values, max_lag)
    target = values[max_lag:]
    selector = RFE(LinearRegression(), n_features_to_select=int(k), step=1).fit(
        matrix, target
    )
    return {
        "ranking": [int(rank) for rank in selector.ranking_],
        "support": [int(flag) for flag in selector.support_],
    }


def reference_multi_selection(
    series: list[np.ndarray], target_index: int, method: str
) -> dict:
    """Multi-entry selection: every other column vs the target column.

    ``series`` are the aligned data entries (columns); scores are in
    candidate order (ascending column index, target skipped) and
    the ranking carries original column indices — exactly
    ``multi_series_feature_selection_series``.
    """
    n_series = len(series)
    candidates = [j for j in range(n_series) if j != target_index]
    matrix = np.column_stack([series[j] for j in candidates])
    selected = reference_selection_matrix(matrix, series[target_index], method)
    return {
        "scores": selected["scores"],
        "ranking": [int(candidates[j]) for j in selected["ranking"]],
    }


def reference_calendar_sine(
    timestamps_ms: np.ndarray, period: str, zone: str = "UTC"
) -> list[float]:
    """``sin(pi * f)`` with ``f`` the epoch fraction of the local period.

    Period boundaries are zone-local midnights via pandas tz-aware
    arithmetic (DST days are their true 23h/25h), matching the
    contract's epoch-based fraction: 0 at each local period start,
    1 mid-period, back toward 0 at the end.
    """
    index = pd.DatetimeIndex(
        pd.to_datetime(timestamps_ms, unit="ms", utc=True)
    ).tz_convert(zone)
    expected: list[float] = []
    for stamp in index:
        # Boundaries are local midnights built from local dates, so
        # a DST period end is the next local midnight (23h/167h-epoch
        # spans), not start + a Timedelta (absolute arithmetic).
        local_date = stamp.date()
        if period == "day":
            start_date = local_date
            end_date = local_date + pd.Timedelta(days=1)
        elif period == "week":
            monday = local_date - pd.Timedelta(days=int(stamp.weekday()))
            start_date = monday
            end_date = monday + pd.Timedelta(days=7)
        elif period == "month":
            start_date = local_date.replace(day=1)
            if start_date.month == 12:
                end_date = start_date.replace(year=start_date.year + 1, month=1)
            else:
                end_date = start_date.replace(month=start_date.month + 1)
        elif period == "year":
            start_date = local_date.replace(month=1, day=1)
            end_date = start_date.replace(year=start_date.year + 1)
        else:
            raise ValueError(f"unknown calendar period {period!r}")
        start = pd.Timestamp(start_date).tz_localize(zone)
        end = pd.Timestamp(
            end_date.date() if hasattr(end_date, "date") else end_date
        ).tz_localize(zone)
        fraction = (stamp - start) / (end - start)
        expected.append(float(np.sin(np.pi * float(fraction))))
    return expected


def reference_upsample(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    grid_start_ms: int,
    grid_end_ms: int,
    grid_step_ms: int,
) -> tuple[list[int], list[float]]:
    """Linear interpolation onto a half-open grid (no extrapolation)."""
    require(grid_start_ms < grid_end_ms and grid_step_ms > 0, "invalid grid")
    grid = np.arange(grid_start_ms, grid_end_ms, grid_step_ms, dtype=np.int64)
    require(
        grid[0] >= timestamps_ms[0] and grid[-1] <= timestamps_ms[-1],
        "upsample success grid extrapolates beyond the data",
    )
    interpolated = np.interp(grid, timestamps_ms, values)
    return [int(point) for point in grid], [float(v) for v in interpolated]


def _masked_array(values: np.ndarray, indices) -> np.ndarray:
    """Copy of `values` with `indices` replaced by NaN (missing)."""
    masked = np.asarray(values, dtype=float).copy()
    masked[list(indices)] = np.nan
    return masked


def _observed_arrays(timestamps_ms: np.ndarray, values: np.ndarray, indices):
    """(timestamps, values) with `indices` dropped (the observed set)."""
    keep = np.ones(len(values), dtype=bool)
    keep[list(indices)] = False
    return timestamps_ms[keep], values[keep]


def _missing_interior_indices(n: int) -> list[int]:
    """Seeded interior missing indices (never the endpoints).

    Deterministic from ``MISSING_SEED`` and ``n``: between 2 and 8
    indices chosen without replacement from ``1..n-2``. The chosen
    indices are recorded verbatim in every case, so the seed is a
    reproducibility anchor, not a runtime dependency.
    """
    rng = np.random.default_rng(MISSING_SEED)
    count = max(2, min(8, n // 20))
    pool = np.arange(1, n - 1)
    chosen = rng.choice(pool, size=count, replace=False)
    return sorted(int(index) for index in chosen)


def _bracketing_gap_ms(
    timestamps_ms: np.ndarray, values: np.ndarray, indices, at_index: int
) -> int:
    """Observed-neighbour timestamp gap bracketing one missing index."""
    observed_ts, _ = _observed_arrays(timestamps_ms, values, indices)
    pos = int(np.searchsorted(observed_ts, timestamps_ms[at_index], side="left"))
    return int(observed_ts[pos] - observed_ts[pos - 1])


def _kind_values_on_observed(
    kind: str,
    observed_ts: np.ndarray,
    observed_values: np.ndarray,
    eval_ts: np.ndarray,
) -> list[float]:
    """Interpolation of any kind over the observed samples.

    Explicit reference for the contract semantics (§10.6):
    time-weighted linear, nearest by time distance with ties to
    the earlier sample, previous/next steps, and the not-a-knot
    cubic spline (dense solve of the reduced second-derivative
    system, normalised coordinate — a different code path from
    Rust's Thomas algorithm and from pytest's `CubicSpline` call).
    """
    observed_ts = np.asarray(observed_ts, dtype=np.int64)
    observed_values = np.asarray(observed_values, dtype=float)
    eval_ts = np.asarray(eval_ts, dtype=np.int64)
    if kind == "linear":
        return [float(v) for v in np.interp(eval_ts, observed_ts, observed_values)]
    if kind == "cubic_spline":
        return _reference_cubic_spline_values(observed_ts, observed_values, eval_ts)
    output: list[float] = []
    for point in eval_ts:
        if kind == "previous":
            pos = int(np.searchsorted(observed_ts, point, side="right")) - 1
            pos = min(max(pos, 0), len(observed_values) - 1)
            output.append(float(observed_values[pos]))
        elif kind == "next":
            pos = int(np.searchsorted(observed_ts, point, side="left"))
            pos = min(max(pos, 0), len(observed_values) - 1)
            output.append(float(observed_values[pos]))
        elif kind == "nearest":
            pos = int(np.searchsorted(observed_ts, point, side="left"))
            if pos <= 0:
                output.append(float(observed_values[0]))
            elif pos >= len(observed_values):
                output.append(float(observed_values[-1]))
            else:
                distance_previous = int(point - observed_ts[pos - 1])
                distance_next = int(observed_ts[pos] - point)
                # Ties take the earlier sample (SciPy semantics).
                chosen = pos - 1 if distance_previous <= distance_next else pos
                output.append(float(observed_values[chosen]))
        else:
            raise ValueError(f"unknown interpolation kind {kind!r}")
    return output


def _reference_cubic_spline_values(
    observed_ts: np.ndarray, observed_values: np.ndarray, eval_ts: np.ndarray
) -> list[float]:
    """Not-a-knot cubic spline values (SciPy `CubicSpline` default)."""
    require(len(observed_ts) == len(observed_values) >= 2, "spline needs >= 2 points")
    span = float(int(observed_ts[-1]) - int(observed_ts[0]))
    u = (observed_ts.astype(float) - float(observed_ts[0])) / span
    h = np.diff(u)
    n = len(u)
    values = np.asarray(observed_values, dtype=float)
    if n == 2:
        second = np.array([0.0, 0.0])
    elif n == 3:
        constant = 2.0 * (
            (values[2] - values[1]) / h[1] - (values[1] - values[0]) / h[0]
        )
        second = np.array([constant, constant, constant])
    else:
        m = n - 2
        matrix = np.zeros((m, m))
        rhs = np.zeros(m)
        for row in range(m):
            i = row + 1
            rhs[row] = 6.0 * (
                (values[i + 1] - values[i]) / h[i]
                - (values[i] - values[i - 1]) / h[i - 1]
            )
            if i == 1:
                matrix[row, row] = (h[0] + h[1]) * (h[0] + 2.0 * h[1]) / h[1]
                matrix[row, row + 1] = (h[1] ** 2 - h[0] ** 2) / h[1]
            elif i == n - 2:
                matrix[row, row - 1] = h[i - 1] - h[i] ** 2 / h[i - 1]
                matrix[row, row] = (
                    2.0 * (h[i - 1] + h[i]) + h[i] * (h[i - 1] + h[i]) / h[i - 1]
                )
            else:
                matrix[row, row - 1] = h[i - 1]
                matrix[row, row] = 2.0 * (h[i - 1] + h[i])
                matrix[row, row + 1] = h[i]
        interior = np.linalg.solve(matrix, rhs)
        second = np.empty(n)
        second[1:-1] = interior
        second[0] = ((h[0] + h[1]) * second[1] - h[0] * second[2]) / h[1]
        second[-1] = ((h[-2] + h[-1]) * second[-2] - h[-1] * second[-3]) / h[-2]
    output = []
    for point in eval_ts:
        point_u = (float(int(point)) - float(observed_ts[0])) / span
        interval = int(np.searchsorted(u, point_u, side="right")) - 1
        interval = min(max(interval, 0), n - 2)
        width = h[interval]
        a = (u[interval + 1] - point_u) / width
        b = (point_u - u[interval]) / width
        value = (
            a * values[interval]
            + b * values[interval + 1]
            + ((a**3 - a) * second[interval] + (b**3 - b) * second[interval + 1])
            * width**2
            / 6.0
        )
        output.append(float(value))
    return output


def missing_cases(
    timestamps_ms: np.ndarray, values: np.ndarray, *, grid_step_ms: int
) -> list[dict]:
    """§10.6 missing-data golden cases (seeded NaN injection).

    Interior missingness is drawn from ``MISSING_SEED`` (recorded
    per case with the explicit indices); edge and all-missing sets
    are deterministic index lists. References: pandas `fillna`
    fills for imputation, and explicit observed-sample
    interpolation for the dense/grid kinds (pytest recomputes the
    latter through SciPy `interp1d`/`CubicSpline`).
    """
    n = len(values)
    interior = _missing_interior_indices(n)
    edge = sorted(
        {index for index in (0, 1, n - 2, n - 1, interior[0]) if 0 <= index < n}
    )
    all_missing = list(range(n))
    span_ms = int(timestamps_ms[-1]) - int(timestamps_ms[0])
    interior_gap = max(
        _bracketing_gap_ms(timestamps_ms, values, interior, index) for index in interior
    )
    first_gap = _bracketing_gap_ms(timestamps_ms, values, interior, interior[0])
    cases: list[dict] = []

    def masked_series(indices) -> pd.Series:
        return pd.Series(_masked_array(values, indices))

    def add(case: dict) -> None:
        case["missing_seed"] = MISSING_SEED
        cases.append(case)

    for method, filled in [
        ("forward_fill", masked_series(interior).ffill()),
        ("back_fill", masked_series(interior).bfill()),
        ("zero_fill", masked_series(interior).fillna(0.0)),
    ]:
        add(
            {
                "id": f"impute_{method}_interior",
                "operation": "impute_series",
                "method": method,
                "missing_indices": interior,
                "expected": [float(v) for v in filled.to_numpy()],
            }
        )
    add(
        {
            "id": "impute_zero_fill_edges",
            "operation": "impute_series",
            "method": "zero_fill",
            "missing_indices": edge,
            "expected": [float(v) for v in masked_series(edge).fillna(0.0).to_numpy()],
        }
    )
    add(
        {
            "id": "impute_zero_fill_all_missing",
            "operation": "impute_series",
            "method": "zero_fill",
            "missing_indices": all_missing,
            "expected": [0.0] * n,
        }
    )
    add(
        {
            "id": "impute_forward_fill_leading_error",
            "operation": "impute_series",
            "method": "forward_fill",
            "missing_indices": edge,
            "expect_error": "unresolved missing",
        }
    )
    add(
        {
            "id": "impute_back_fill_trailing_error",
            "operation": "impute_series",
            "method": "back_fill",
            "missing_indices": edge,
            "expect_error": "unresolved missing",
        }
    )
    add(
        {
            "id": "impute_forward_fill_all_missing_error",
            "operation": "impute_series",
            "method": "forward_fill",
            "missing_indices": all_missing,
            "expect_error": "all values are missing",
        }
    )

    observed_ts, observed_values = _observed_arrays(timestamps_ms, values, interior)
    for kind in ["linear", "nearest", "previous", "next", "cubic_spline"]:
        add(
            {
                "id": f"interpolate_{kind}_interior",
                "operation": "interpolate_series",
                "kind": kind,
                "max_gap_ms": int(interior_gap),
                "missing_indices": interior,
                "expected": _kind_values_on_observed(
                    kind, observed_ts, observed_values, timestamps_ms
                ),
            }
        )
    add(
        {
            "id": "interpolate_linear_gap_error",
            "operation": "interpolate_series",
            "kind": "linear",
            "max_gap_ms": int(first_gap - 1),
            "missing_indices": interior,
            "expect_error": "exceeds max_gap_ms",
        }
    )
    add(
        {
            "id": "interpolate_linear_leading_error",
            "operation": "interpolate_series",
            "kind": "linear",
            "max_gap_ms": int(span_ms),
            "missing_indices": edge,
            "expect_error": "unresolved missing",
        }
    )
    add(
        {
            "id": "interpolate_linear_all_missing_error",
            "operation": "interpolate_series",
            "kind": "linear",
            "max_gap_ms": int(span_ms),
            "missing_indices": all_missing,
            "expect_error": "all values are missing",
        }
    )

    segment_end = min(n - 1, 31)
    grid_start = int(timestamps_ms[0])
    grid_end = int(timestamps_ms[segment_end]) + 1
    grid = np.arange(grid_start, grid_end, int(grid_step_ms), dtype=np.int64)
    up_mask = sorted({index for index in interior if index <= segment_end} | {5})
    up_ts, up_values = _observed_arrays(timestamps_ms, values, up_mask)
    up_gaps = [
        int(up_ts[i + 1] - up_ts[i])
        for i in range(len(up_ts) - 1)
        if int(up_ts[i]) < int(grid[-1]) and int(up_ts[i + 1]) > grid_start
    ]
    grid_max_gap = max(up_gaps)
    for kind in ["linear", "nearest", "previous", "next", "cubic_spline"]:
        add(
            {
                "id": f"upsample_{kind}_masked",
                "operation": "upsample_series",
                "kind": kind,
                "grid_start_ms": grid_start,
                "grid_end_ms": grid_end,
                "grid_step_ms": int(grid_step_ms),
                "max_gap_ms": int(grid_max_gap),
                "missing_indices": up_mask,
                "expected_grid_ms": [int(point) for point in grid],
                "expected": _kind_values_on_observed(kind, up_ts, up_values, grid),
            }
        )
    masked_gap_at_5 = _bracketing_gap_ms(timestamps_ms, values, up_mask, 5)
    add(
        {
            "id": "upsample_linear_gap_error",
            "operation": "upsample_series",
            "kind": "linear",
            "grid_start_ms": grid_start,
            "grid_end_ms": grid_end,
            "grid_step_ms": int(grid_step_ms),
            "max_gap_ms": int(masked_gap_at_5 - 1),
            "missing_indices": up_mask,
            "expect_error": "exceeds max_gap_ms",
        }
    )
    add(
        {
            "id": "upsample_linear_extrapolation_error",
            "operation": "upsample_series",
            "kind": "linear",
            "grid_start_ms": int(up_ts[0]) - int(grid_step_ms),
            "grid_end_ms": int(up_ts[0]) + int(grid_step_ms),
            "grid_step_ms": int(grid_step_ms),
            "max_gap_ms": int(grid_max_gap),
            "missing_indices": up_mask,
            "expect_error": "outside the observed range",
        }
    )
    return cases


def reference_sorted_values(
    timestamps_ms: np.ndarray, values: np.ndarray, direction: str
) -> tuple[list[int], list[float]]:
    """pandas stable sort_index: equal keys keep original order."""
    series = pd.Series(values, index=[int(ts) for ts in timestamps_ms])
    ordered = series.sort_index(kind="stable", ascending=(direction == "ascending"))
    return [int(ts) for ts in ordered.index], [float(v) for v in ordered.to_numpy()]


def reference_deduplicated_values(
    timestamps_ms: np.ndarray, values: np.ndarray, policy: str
) -> tuple[list[int], list[float]]:
    """pandas stable sort + ``groupby(level=0)`` aggregation."""
    series = pd.Series(values, index=[int(ts) for ts in timestamps_ms])
    ordered = series.sort_index(kind="stable")
    grouped = ordered.groupby(level=0)
    aggregated = getattr(grouped, policy)()
    return [int(ts) for ts in aggregated.index], [
        float(v) for v in aggregated.to_numpy()
    ]


def _slice_series(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    slices: list[list[int]],
    offsets: list[float],
) -> list[pd.Series]:
    """Sub-series of a fixture (integer-timestamp index) with offsets."""
    series_list = []
    for (start, end), offset in zip(slices, offsets, strict=True):
        series_list.append(
            pd.Series(
                values[start:end] + offset,
                index=[int(ts) for ts in timestamps_ms[start:end]],
            )
        )
    return series_list


def reference_aligned_rows(
    series_list: list[pd.Series], row_timestamps: list[int], missing_policy: str
) -> tuple[list[int], list[float]]:
    """Exact-match rows over ``row_timestamps`` (never fills a gap)."""
    if missing_policy == "error":
        for row_timestamp in row_timestamps:
            for series_index, series in enumerate(series_list):
                if row_timestamp not in series.index:
                    raise AssertionError(
                        f"reference: missing sample series {series_index} "
                        f"at {row_timestamp} under the error policy"
                    )
    lookups = [series.to_dict() for series in series_list]
    kept_timestamps: list[int] = []
    kept_values: list[float] = []
    for row_timestamp in row_timestamps:
        if all(row_timestamp in lookup for lookup in lookups):
            kept_timestamps.append(int(row_timestamp))
            kept_values.extend(float(lookup[row_timestamp]) for lookup in lookups)
    return kept_timestamps, kept_values


def reference_merged_values(
    series_list: list[pd.Series], how: str, missing_policy: str
) -> tuple[list[int], list[float]]:
    """pandas ``merge(how=...)`` on indexes, rows ascending."""
    merged = series_list[0].to_frame(name=0)
    for column, series in enumerate(series_list[1:], start=1):
        merged = merged.merge(
            series.to_frame(name=column), left_index=True, right_index=True, how=how
        )
    merged = merged.sort_index(kind="stable")
    if missing_policy == "drop_row":
        merged = merged.dropna()
    return [int(ts) for ts in merged.index], [
        float(v) for v in merged.to_numpy().ravel()
    ]


def multiseries_cases(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    *,
    expected_frequency: str | None,
) -> list[dict]:
    """Sort/dedupe/concat/merge/align cases on (overlapping) sub-series.

    Inputs are derived deterministically from the fixture series:
    seeded shuffles for sort/dedupe (stored explicitly in the case)
    and overlapping index slices for the multi-series operations
    (with a +1000 offset on the second series so merge/align columns
    are distinguishable). References are pandas
    ``sort_index(kind="stable")`` / ``groupby(level=0)`` /
    ``concat`` / ``merge`` / ``reindex``-style exact matching.
    """
    n = len(values)
    cases: list[dict] = []

    shuffle_rng = np.random.default_rng(7)
    permutation = shuffle_rng.permutation(n)
    shuffled_ts = timestamps_ms[permutation]
    shuffled_values = values[permutation]
    for direction in ["ascending", "descending"]:
        sorted_ts, sorted_values = reference_sorted_values(
            shuffled_ts, shuffled_values, direction
        )
        cases.append(
            {
                "id": f"sort_series_{direction}",
                "operation": "sort_series",
                "direction": direction,
                "input_timestamps_ms": [int(ts) for ts in shuffled_ts],
                "input_values": [float(v) for v in shuffled_values],
                "expected_timestamps_ms": sorted_ts,
                "expected": sorted_values,
            }
        )

    head = min(n, 48)
    dup_ts_list: list[int] = []
    dup_values_list: list[float] = []
    for index in range(head):
        dup_ts_list.append(int(timestamps_ms[index]))
        dup_values_list.append(float(values[index]))
        if index % 3 == 0:
            dup_ts_list.append(int(timestamps_ms[index]))
            dup_values_list.append(float(values[index]) + 10.0)
    dup_rng = np.random.default_rng(11)
    dup_permutation = dup_rng.permutation(len(dup_ts_list))
    dup_ts = np.asarray(dup_ts_list, dtype=np.int64)[dup_permutation]
    dup_values = np.asarray(dup_values_list, dtype=float)[dup_permutation]
    for policy in ["first", "last", "mean", "sum", "min", "max", "count"]:
        deduped_ts, deduped_values = reference_deduplicated_values(
            dup_ts, dup_values, policy
        )
        cases.append(
            {
                "id": f"deduplicate_series_{policy}",
                "operation": "deduplicate_series",
                "policy": policy,
                "input_timestamps_ms": [int(ts) for ts in dup_ts],
                "input_values": [float(v) for v in dup_values],
                "expected_timestamps_ms": deduped_ts,
                "expected": deduped_values,
            }
        )
    cases.append(
        {
            "id": "deduplicate_series_error",
            "operation": "deduplicate_series",
            "policy": "error",
            "input_timestamps_ms": [int(ts) for ts in dup_ts],
            "input_values": [float(v) for v in dup_values],
            "expect_error": "duplicate timestamp",
        }
    )

    concat_slices = [[0, n // 2], [n // 4, (3 * n) // 4], [n // 2, n]]
    concat_series_list = _slice_series(
        timestamps_ms, values, concat_slices, [0.0, 0.0, 0.0]
    )
    cases.append(
        {
            "id": "concat_series",
            "operation": "concat_series",
            "slices": concat_slices,
            "expected_timestamps_ms": [
                int(ts) for series in concat_series_list for ts in series.index
            ],
            "expected": [
                float(v) for series in concat_series_list for v in series.to_numpy()
            ],
        }
    )

    merge_slices = [[0, (3 * n) // 5], [n // 3, (9 * n) // 10]]
    merge_offsets = [0.0, 1000.0]
    merge_series_list = _slice_series(
        timestamps_ms, values, merge_slices, merge_offsets
    )
    for case_id, how, missing in [
        ("merge_inner_error", "inner", "error"),
        ("merge_outer_drop_row", "outer", "drop_row"),
        ("merge_left_drop_row", "left", "drop_row"),
    ]:
        merged_ts, merged_values = reference_merged_values(
            merge_series_list, how, missing
        )
        cases.append(
            {
                "id": case_id,
                "operation": "merge_series",
                "slices": merge_slices,
                "series_value_offsets": merge_offsets,
                "join_mode": how,
                "missing_policy": missing,
                "expected_timestamps_ms": merged_ts,
                "expected": merged_values,
            }
        )
    cases.append(
        {
            "id": "merge_outer_error",
            "operation": "merge_series",
            "slices": merge_slices,
            "series_value_offsets": merge_offsets,
            "join_mode": "outer",
            "missing_policy": "error",
            "expect_error": "missing sample",
        }
    )

    grid_start, grid_end = n // 4, (3 * n) // 4
    grid_ms = [int(ts) for ts in timestamps_ms[grid_start:grid_end]]
    align_full_slices = [[n // 5, (4 * n) // 5], [n // 5, (4 * n) // 5]]
    align_full = _slice_series(timestamps_ms, values, align_full_slices, merge_offsets)
    aligned_ts, aligned_values = reference_aligned_rows(align_full, grid_ms, "error")
    cases.append(
        {
            "id": "align_series_error",
            "operation": "align_series",
            "slices": align_full_slices,
            "series_value_offsets": merge_offsets,
            "grid_timestamps_ms": grid_ms,
            "missing_policy": "error",
            "expected_timestamps_ms": aligned_ts,
            "expected": aligned_values,
        }
    )
    align_partial_slices = [[n // 5, (4 * n) // 5], [n // 3, (3 * n) // 4]]
    align_partial = _slice_series(
        timestamps_ms, values, align_partial_slices, merge_offsets
    )
    dropped_ts, dropped_values = reference_aligned_rows(
        align_partial, grid_ms, "drop_row"
    )
    cases.append(
        {
            "id": "align_series_drop_row",
            "operation": "align_series",
            "slices": align_partial_slices,
            "series_value_offsets": merge_offsets,
            "grid_timestamps_ms": grid_ms,
            "missing_policy": "drop_row",
            "expected_timestamps_ms": dropped_ts,
            "expected": dropped_values,
        }
    )
    cases.append(
        {
            "id": "align_series_missing_error",
            "operation": "align_series",
            "slices": align_partial_slices,
            "series_value_offsets": merge_offsets,
            "grid_timestamps_ms": grid_ms,
            "missing_policy": "error",
            "expect_error": "missing sample",
        }
    )

    if expected_frequency is not None:
        inferred_slices = [[n // 5, (3 * n) // 5], [(2 * n) // 5, (4 * n) // 5]]
        inferred_series = _slice_series(
            timestamps_ms, values, inferred_slices, merge_offsets
        )
        pooled_ms = sorted(
            {int(ts) for series in inferred_series for ts in series.index}
        )
        with pd.option_context("future.infer_freq_returns_offset", False):
            pooled_index = pd.DatetimeIndex(
                pd.to_datetime(
                    np.asarray(pooled_ms, dtype=np.int64), unit="ms", utc=True
                )
            )
            inferred = pooled_index.inferred_freq
        require(inferred is not None, "align-inferred success slices are not regular")
        grid_index = pd.date_range(
            pooled_index[0], pooled_index[-1], freq=str(inferred)
        )
        inferred_grid_ms = [int(stamp.timestamp() * 1000) for stamp in grid_index]
        inferred_ts, inferred_values = reference_aligned_rows(
            inferred_series, inferred_grid_ms, "drop_row"
        )
        cases.append(
            {
                "id": "align_inferred_drop_row",
                "operation": "align_inferred_series",
                "slices": inferred_slices,
                "series_value_offsets": merge_offsets,
                "zone": "UTC",
                "missing_policy": "drop_row",
                "expected_timestamps_ms": inferred_ts,
                "expected": inferred_values,
            }
        )
        cases.append(
            {
                "id": "align_inferred_missing_error",
                "operation": "align_inferred_series",
                "slices": inferred_slices,
                "series_value_offsets": merge_offsets,
                "zone": "UTC",
                "missing_policy": "error",
                "expect_error": "missing sample",
            }
        )
    else:
        cases.append(
            {
                "id": "align_inferred_irregular_error",
                "operation": "align_inferred_series",
                "slices": [[0, 10], [10, 20]],
                "series_value_offsets": merge_offsets,
                "zone": "UTC",
                "missing_policy": "drop_row",
                "expect_error": "irregular frequency",
            }
        )
    return cases


# ---------------------------------------------------------------------------
# Dataset loaders. Network access happens only in the first two.
# ---------------------------------------------------------------------------


def load_air_passengers() -> tuple[np.ndarray, np.ndarray]:
    """R ``datasets::AirPassengers`` (144 monthly totals, 1949-1960)."""
    dataset = sm.datasets.get_rdataset("AirPassengers", "datasets")
    times = dataset.data["time"].to_numpy(dtype=float)
    values = dataset.data["value"].to_numpy(dtype=float)
    require(len(values) == 144, f"AirPassengers: expected 144 rows, got {len(values)}")
    timestamps = []
    for offset, moment in enumerate(times):
        months = int(round((moment - 1949.0) * 12))
        require(months == offset, "AirPassengers fractional times are not monthly")
        timestamps.append(epoch_ms(1949 + months // 12, months % 12 + 1))
    result_ts = np.asarray(timestamps, dtype=np.int64)
    check_series(result_ts, values)
    require(
        int(result_ts[0]) == epoch_ms(1949, 1)
        and int(result_ts[-1]) == epoch_ms(1960, 12),
        "AirPassengers period is not 1949-01..1960-12",
    )
    return result_ts, values


def load_mauna_loa() -> tuple[np.ndarray, np.ndarray]:
    """NOAA GML monthly mean CO2 at Mauna Loa, pinned to 1959-1997.

    The pinned range is the classic monthly span (468 months). NOAA
    interpolates a small number of missing source months (flagged in
    the source file, e.g. 1975-12 and 1984-04); those published monthly
    averages are included exactly as NOAA publishes them.
    """
    request = urllib.request.Request(MAUNA_LOA_URL, headers={"User-Agent": "python"})
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 - URL is the pinned https NOAA constant MAUNA_LOA_URL, never user input or a file/custom scheme
        lines = response.read().decode("utf-8").splitlines()
    rows = []
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        year, month = int(fields[0]), int(fields[1])
        if MAUNA_LOA_FIRST <= (year, month) <= MAUNA_LOA_LAST:
            rows.append((year, month, float(fields[3])))
    require(len(rows) == 468, f"Mauna Loa: expected 468 months, got {len(rows)}")
    expected = []
    year, month = MAUNA_LOA_FIRST
    for _ in rows:
        expected.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    require(
        [(y, m) for y, m, _ in rows] == expected,
        "Mauna Loa months are not the continuous 1959-01..1997-12 range",
    )
    timestamps = np.asarray(
        [epoch_ms(year, month) for year, month, _ in rows], dtype=np.int64
    )
    values = np.asarray([value for _, _, value in rows], dtype=float)
    check_series(timestamps, values)
    return timestamps, values


def load_sunspots() -> tuple[np.ndarray, np.ndarray]:
    """Yearly sunspot numbers 1700-2008, bundled with statsmodels."""
    frame = sm.datasets.sunspots.load_pandas().data
    years = frame["YEAR"].to_numpy(dtype=float)
    values = frame["SUNACTIVITY"].to_numpy(dtype=float)
    require(len(values) == 309, f"sunspots: expected 309 rows, got {len(values)}")
    require(
        bool(np.all(years == np.arange(1700, 2009))),
        "sunspot years are not the continuous 1700..2008 range",
    )
    timestamps = np.asarray([epoch_ms(int(year), 1) for year in years], dtype=np.int64)
    check_series(timestamps, values)
    return timestamps, values


def synthetic_series() -> tuple[np.ndarray, np.ndarray]:
    """Seeded irregular series with one deliberate large gap.

    The draw order below (increments first, then values) and the
    dropped indices are part of the pinned fixture definition;
    ``verification/test_golden_fixtures.py`` re-derives the same series
    from ``SEED`` and compares it against the CSV. Changing either
    side without the other fails that test loudly.
    """
    rng = np.random.default_rng(SEED)
    steps = rng.integers(400, 1601, size=25)
    start = 1_700_000_000_000
    timestamps = np.concatenate(([start], start + np.cumsum(steps))).astype(np.int64)
    values = np.round(rng.normal(50.0, 10.0, size=26), 4)
    keep = [index for index in range(26) if index not in (11, 12, 13)]
    return timestamps[keep], values[keep]


def calendar_dst_business_day_series() -> tuple[np.ndarray, np.ndarray]:
    """Generated NY business-day midnights across spring-forward.

    Not observed data: eight Monday-Friday local midnights in
    ``America/New_York`` from 2024-03-07, spanning the 2024-03-10
    spring-forward (Friday->Monday is 71 epoch hours), with the
    literal small values below. The pandas ``bdate_range`` here is
    the reference the Rust golden cases are checked against.
    """
    index = pd.bdate_range("2024-03-07", periods=8, tz="America/New_York")
    timestamps = np.asarray(
        [int(stamp.timestamp() * 1000) for stamp in index], dtype=np.int64
    )
    values = np.asarray([3.0, 5.0, 4.0, 7.0, 6.0, 8.0, 9.0, 11.0], dtype=float)
    check_series(timestamps, values)
    return timestamps, values


def reference_inferred_frequency(
    timestamps_ms: np.ndarray, zone: str = "UTC"
) -> str | None:
    """pandas ``DatetimeIndex.inferred_freq`` in `zone` (or None)."""
    with pd.option_context("future.infer_freq_returns_offset", False):
        index = pd.DatetimeIndex(pd.to_datetime(timestamps_ms, unit="ms", utc=True))
        if zone != "UTC":
            index = index.tz_convert(zone)
        inferred = index.inferred_freq
    return None if inferred is None else str(inferred)


def reference_iso_epoch_ms(text: str) -> int:
    """pandas reference for ISO text -> epoch ms (naive means UTC)."""
    stamp = pd.Timestamp(text)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return int(stamp.timestamp() * 1000)


def reference_zoned_epoch_ms(text: str, zone: str) -> int:
    """pandas reference for a naive local wall time in `zone`."""
    stamp = pd.Timestamp(text).tz_localize(zone)
    return int(stamp.timestamp() * 1000)


def reference_epoch_iso(epoch_ms: int, zone: str) -> str:
    """pandas reference for epoch-ms -> ISO text in `zone`."""
    stamp = pd.to_datetime(epoch_ms, unit="ms", utc=True).tz_convert(zone)
    return stamp.isoformat()


def reference_business_day_grid(start_ms: int, end_ms: int, zone: str) -> list[int]:
    """pandas ``bdate_range`` midnights inside ``[start, end)``."""
    start = pd.to_datetime(start_ms, unit="ms", utc=True).tz_convert(zone)
    end = pd.to_datetime(end_ms, unit="ms", utc=True).tz_convert(zone)
    return [
        int(stamp.timestamp() * 1000)
        for stamp in pd.bdate_range(start, end)
        if start_ms <= int(stamp.timestamp() * 1000) < end_ms
    ]


def calendar_cases(timestamps_ms: np.ndarray, values: np.ndarray) -> list[dict]:
    """DST/business-day golden cases (pandas tz-aware references)."""
    zone = "America/New_York"
    first_ms = int(timestamps_ms[0])
    grid_end_ms = reference_zoned_epoch_ms("2024-03-13T00:00:00", zone)
    cases: list[dict] = [
        {
            "id": "infer_frequency_ny_business",
            "operation": "infer_frequency",
            "zone": zone,
            "expected": reference_inferred_frequency(timestamps_ms, zone),
        },
        {
            "id": "has_regular_grid_ny_business",
            "operation": "has_regular_grid",
            "zone": zone,
            "expected": 1,
        },
        {
            "id": "iso_to_epoch_ms_dst_instant",
            "operation": "iso_to_epoch_ms",
            "text": "2024-03-10T07:30:00Z",
            "expected_ms": reference_iso_epoch_ms("2024-03-10T07:30:00Z"),
        },
        {
            "id": "zoned_to_epoch_ms_after_spring_forward",
            "operation": "zoned_to_epoch_ms",
            "text": "2024-03-11T00:00:00",
            "zone": zone,
            "expected_ms": reference_zoned_epoch_ms("2024-03-11T00:00:00", zone),
        },
        {
            "id": "epoch_to_iso_dst_monday",
            "operation": "epoch_to_iso",
            "timestamp_ms": int(timestamps_ms[2]),
            "zone": zone,
            "expected": reference_epoch_iso(int(timestamps_ms[2]), zone),
        },
        {
            "id": "business_day_grid_dst_week",
            "operation": "business_day_grid",
            "start_ms": first_ms,
            "end_ms": grid_end_ms,
            "zone": zone,
            "expected_ms": reference_business_day_grid(first_ms, grid_end_ms, zone),
        },
        {
            "id": "resample_inferred_aggregate_dst",
            "operation": "resample_inferred",
            "zone": zone,
            "mode": "aggregate",
            "aggregation": "mean",
            "max_gap_ms": 0,
            "expected_grid_ms": [int(ts) for ts in timestamps_ms],
            "expected": [float(value) for value in values],
        },
        {
            "id": "resample_inferred_interpolate_dst",
            "operation": "resample_inferred",
            "zone": zone,
            "mode": "interpolate",
            "aggregation": "mean",
            "max_gap_ms": 0,
            "expected_grid_ms": [int(ts) for ts in timestamps_ms],
            "expected": [float(value) for value in values],
        },
        {
            "id": "iso_leap_second_error",
            "operation": "iso_to_epoch_ms",
            "text": "2016-12-31T23:59:60Z",
            "expect_error": "leap second",
        },
        {
            "id": "zoned_nonexistent_error",
            "operation": "zoned_to_epoch_ms",
            "text": "2024-03-10T02:30:00",
            "zone": zone,
            "expect_error": "nonexistent local time",
        },
        {
            # Eight observations are below the ETS minimum of ten: the
            # export must error, never return NaN.
            "id": "forecast_ets_too_short_error",
            "operation": "forecast_ets",
            "train_n": len(values),
            "period": 1,
            "horizon": 1,
            "criterion": "AIC",
            "alpha": 0.05,
            "expect_error": "insufficient samples",
        },
        {
            # The same eight observations are below the structural-model
            # minimum of ten.
            "id": "forecast_uc_too_short_error",
            "operation": "forecast_uc",
            "train_n": len(values),
            "model": "local level",
            "seasonal_period": 0,
            "cycle": False,
            "ar_order": 0,
            "horizon": 1,
            "alpha": 0.05,
            "expect_error": "insufficient samples",
        },
        {
            "id": "forecast_uc_unknown_model_error",
            "operation": "forecast_uc",
            "train_n": len(values),
            "model": "local quadratic trend",
            "seasonal_period": 0,
            "cycle": False,
            "ar_order": 0,
            "horizon": 1,
            "alpha": 0.05,
            "expect_error": "unknown unobserved-components model",
        },
        {
            "id": "forecast_uc_invalid_ar_order_error",
            "operation": "forecast_uc",
            "train_n": len(values),
            "model": "local level",
            "seasonal_period": 0,
            "cycle": False,
            "ar_order": 4,
            "horizon": 1,
            "alpha": 0.05,
            "expect_error": "invalid unobserved-components AR order",
        },
    ]
    for sine_period in ["day", "week", "month", "year"]:
        cases.append(
            {
                "id": f"calendar_sine_dst_{sine_period}",
                "operation": "calendar_sine",
                "period": sine_period,
                "zone": zone,
                "expected": reference_calendar_sine(timestamps_ms, sine_period, zone),
            }
        )
    cases.append(
        {
            "id": "calendar_features_dst",
            "operation": "calendar_features",
            "features": "hour,day,month,dayofweek,weekend,dayofyear",
            "zone": zone,
            "expected": reference_calendar_features(
                timestamps_ms, "hour,day,month,dayofweek,weekend,dayofyear", zone
            ),
        }
    )
    return cases


# ---------------------------------------------------------------------------
# Golden-case construction (shared shape; per-dataset parameters).
# ---------------------------------------------------------------------------


def seasonal_inferred_period_case(values: np.ndarray, resolved_period: int) -> dict:
    """Seasonal case with ``period=0`` (infer from the UTC axis).

    The expected values are the centred additive decomposition at
    the resolved period; the case records ``resolved_period`` for
    the independent recomputation, which instead lets statsmodels
    infer the period from a pandas DatetimeIndex itself.
    """
    return {
        "id": "seasonal_decompose_inferred_period",
        "operation": "seasonal_decompose",
        "period": 0,
        "zone": "UTC",
        "resolved_period": int(resolved_period),
        "model": "additive",
        "expected": reference_seasonal_decompose_options(
            values, resolved_period, "additive"
        ),
    }


def analytic_cases(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    *,
    rolling_window_ms: int,
    acf_nlags: int,
    pacf_nlags: int,
    adf_maxlag: int,
    adf_regression: str,
    seasonal_period: int,
    seasonal_models: list[str],
) -> list[dict]:
    """SciPy/statsmodels-verified analytics cases (observation lags)."""
    cases: list[dict] = [
        {
            "id": "descriptive_stats",
            "operation": "descriptive_stats",
            "expected": reference_descriptive(values),
        },
        {
            "id": "descriptive_stats_sample",
            "operation": "descriptive_stats",
            "ddof": 1,
            "bias_corrected": False,
            "expected": reference_descriptive(values, ddof=1, bias_corrected=False),
        },
        {
            "id": "descriptive_stats_bias_corrected",
            "operation": "descriptive_stats",
            "ddof": 1,
            "bias_corrected": True,
            "expected": reference_descriptive(values, ddof=1, bias_corrected=True),
        },
        {
            "id": "rolling_std",
            "operation": "rolling_std",
            "window_ms": int(rolling_window_ms),
            "expected": reference_rolling_std(timestamps_ms, values, rolling_window_ms),
        },
        {
            "id": "acf",
            "operation": "acf",
            "nlags": int(acf_nlags),
            "expected": reference_acf(values, acf_nlags),
        },
        {
            "id": "acf_adjusted",
            "operation": "acf",
            "nlags": int(acf_nlags),
            "adjusted": True,
            "expected": reference_acf_flat(values, acf_nlags, adjusted=True),
        },
        {
            "id": "acf_fft",
            "operation": "acf",
            "nlags": int(min(3, acf_nlags)),
            "fft": True,
            "expected": reference_acf_flat(values, int(min(3, acf_nlags)), fft=True),
        },
        {
            "id": "acf_confint_bartlett",
            "operation": "acf",
            "nlags": int(acf_nlags),
            "alpha": 0.05,
            "bartlett_confint": True,
            "expected": reference_acf_flat(
                values, acf_nlags, alpha=0.05, bartlett_confint=True
            ),
        },
        {
            "id": "acf_confint_white",
            "operation": "acf",
            "nlags": int(min(5, acf_nlags)),
            "alpha": 0.05,
            "bartlett_confint": False,
            "expected": reference_acf_flat(
                values,
                int(min(5, acf_nlags)),
                alpha=0.05,
                bartlett_confint=False,
            ),
        },
        {
            "id": "pacf",
            "operation": "pacf",
            "nlags": int(pacf_nlags),
            "expected": reference_pacf(values, pacf_nlags),
        },
        {
            "id": "pacf_ld",
            "operation": "pacf",
            "nlags": int(pacf_nlags),
            "method": "ld",
            "expected": reference_pacf_flat(values, pacf_nlags, method="ld"),
        },
        {
            "id": "pacf_ols",
            "operation": "pacf",
            "nlags": int(pacf_nlags),
            "method": "ols",
            "expected": reference_pacf_flat(values, pacf_nlags, method="ols"),
        },
        {
            "id": "pacf_ols_confint",
            "operation": "pacf",
            "nlags": int(min(5, pacf_nlags)),
            "method": "ols",
            "alpha": 0.05,
            "expected": reference_pacf_flat(
                values,
                int(min(5, pacf_nlags)),
                method="ols",
                alpha=0.05,
            ),
        },
        {
            "id": "adf",
            "operation": "adf",
            "maxlag": int(adf_maxlag),
            "regression": adf_regression,
            "expected": reference_adf(values, adf_maxlag, adf_regression),
        },
        {
            "id": "adf_autolag_aic_inferred",
            "operation": "adf",
            "maxlag": 0,
            "regression": adf_regression,
            "autolag": "AIC",
            "expected": reference_adf(values, 0, adf_regression, autolag="AIC"),
        },
        {
            "id": "adf_autolag_bic_inferred",
            "operation": "adf",
            "maxlag": 0,
            "regression": adf_regression,
            "autolag": "BIC",
            "expected": reference_adf(values, 0, adf_regression, autolag="BIC"),
        },
        {
            "id": "adf_autolag_tstat_inferred",
            "operation": "adf",
            "maxlag": 0,
            "regression": adf_regression,
            "autolag": "t-stat",
            "expected": reference_adf(values, 0, adf_regression, autolag="t-stat"),
        },
        {
            "id": "adf_autolag_bic_explicit_cap",
            "operation": "adf",
            "maxlag": int(adf_maxlag),
            "regression": adf_regression,
            "autolag": "BIC",
            "expected": reference_adf(
                values, adf_maxlag, adf_regression, autolag="BIC"
            ),
        },
        {
            "id": "adf_exog",
            "operation": "adf",
            "maxlag": 1,
            "regression": "c",
            "autolag": "",
            "exog": [float((t % 5) * 0.3 - 0.5) for t in range(len(values))],
            "n_exog": 1,
            "expected": reference_adf_exog(
                values,
                1,
                "c",
                np.array(
                    [[(t % 5) * 0.3 - 0.5] for t in range(len(values))], dtype=float
                ),
            ),
        },
        {
            "id": "kpss_level_auto",
            "operation": "kpss",
            "regression": "c",
            "expected": reference_kpss(values, "c", "auto"),
        },
        {
            "id": "kpss_trend_auto",
            "operation": "kpss",
            "regression": "ct",
            "expected": reference_kpss(values, "ct", "auto"),
        },
        {
            "id": "kpss_level_legacy",
            "operation": "kpss",
            "regression": "c",
            "nlags_mode": "legacy",
            "expected": reference_kpss(values, "c", "legacy"),
        },
        {
            "id": "kpss_trend_explicit",
            "operation": "kpss",
            "regression": "ct",
            "nlags_mode": "explicit",
            "nlags": 3,
            "expected": reference_kpss(values, "ct", 3),
        },
        {
            "id": "pp_constant_auto",
            "operation": "pp",
            "regression": "c",
            "lags_mode": "auto",
            "expected": reference_phillips_perron(values, "c", "auto"),
        },
        {
            "id": "pp_constant_legacy",
            "operation": "pp",
            "regression": "c",
            "lags_mode": "legacy",
            "expected": reference_phillips_perron(values, "c", "legacy"),
        },
        {
            "id": "pp_constant_explicit",
            "operation": "pp",
            "regression": "c",
            "lags_mode": "explicit",
            "lags": 3,
            "expected": reference_phillips_perron(values, "c", "explicit", 3),
        },
        {
            "id": "pp_trend_auto",
            "operation": "pp",
            "regression": "ct",
            "lags_mode": "auto",
            "expected": reference_phillips_perron(values, "ct", "auto"),
        },
        {
            "id": "pp_trend_legacy",
            "operation": "pp",
            "regression": "ct",
            "lags_mode": "legacy",
            "expected": reference_phillips_perron(values, "ct", "legacy"),
        },
        {
            "id": "pp_trend_explicit",
            "operation": "pp",
            "regression": "ct",
            "lags_mode": "explicit",
            "lags": 3,
            "expected": reference_phillips_perron(values, "ct", "explicit", 3),
        },
    ]
    # Zivot-Andrews structural-break unit-root test: a single up-front
    # lag selection (always the constant+trend ADF model, as in
    # statsmodels) then one break regression per trimmed candidate.
    # ``za_maxlag`` keeps every candidate's break interior on short
    # fixtures (statsmodels rank-checks only its first candidate);
    # trim 0.15 is the reference default, 0.2 pins an explicit trim.
    za_maxlag = min(adf_maxlag, max(0, int(len(values) * 0.15) - 2))
    za_specs = [
        ("c", "AIC", za_maxlag, 0.15),
        ("t", "AIC", za_maxlag, 0.15),
        ("ct", "AIC", za_maxlag, 0.15),
        ("ct", "BIC", za_maxlag, 0.15),
        ("ct", "t-stat", za_maxlag, 0.15),
        ("ct", "", za_maxlag, 0.15),
        ("ct", "", za_maxlag, 0.2),
    ]
    # The no-autolag inferred-lag case uses statsmodels' floor rule
    # int(12 * (n/100)^(1/4)); keep it only where that lag leaves the
    # first candidate interior (short fixtures would hit statsmodels'
    # negative-slice quirk).
    if int(len(values) * 0.15) - int(12 * (len(values) / 100) ** 0.25) >= 2:
        za_specs.append(("c", "", 0, 0.15))
    for regression, autolag, maxlag, trim in za_specs:
        mode = (
            autolag.replace("-", "").lower()
            if autolag
            else ("inferred" if maxlag == 0 else "explicit")
        )
        case_id = f"za_{regression}_{mode}"
        if trim != 0.15:
            case_id += f"_trim{trim:g}"
        cases.append(
            {
                "id": case_id,
                "operation": "za",
                "maxlag": int(maxlag),
                "regression": regression,
                "autolag": autolag,
                "trim": float(trim),
                "expected": reference_zivot_andrews(
                    values, maxlag, regression, autolag, trim
                ),
            }
        )
    cases.extend(
        [
            {
                "id": "arch_lm_default",
                "operation": "arch_lm",
                "lags": 0,
                "expected": reference_arch_lm(values, 0),
            },
            {
                "id": "arch_lm_explicit",
                "operation": "arch_lm",
                "lags": 3,
                "expected": reference_arch_lm(values, 3),
            },
        ]
    )
    if len(values) >= 20:
        # ARCH effects on the residuals of a bundled series: AR(1) OLS
        # residuals recorded explicitly in the case (like Granger's
        # columns), so the expected values are self-contained.
        lagged = values[:-1]
        current = values[1:]
        slope, intercept = np.polyfit(lagged, current, 1)
        residuals = current - (intercept + slope * lagged)
        cases.append(
            {
                "id": "arch_lm_ar1_residuals",
                "operation": "arch_lm",
                "lags": 2,
                "values": [float(v) for v in residuals],
                "expected": reference_arch_lm(residuals, 2),
            }
        )
    for model in seasonal_models:
        cases.append(
            {
                "id": f"seasonal_decompose_{model}",
                "operation": "seasonal_decompose",
                "period": int(seasonal_period),
                "model": model,
                "expected": reference_seasonal_decompose(
                    values, seasonal_period, model
                ),
            }
        )
    cases.extend(
        [
            {
                "id": "seasonal_decompose_one_sided",
                "operation": "seasonal_decompose",
                "period": int(seasonal_period),
                "model": "additive",
                "two_sided": False,
                "expected": reference_seasonal_decompose_options(
                    values, seasonal_period, "additive", two_sided=False
                ),
            },
            {
                "id": "seasonal_decompose_extrapolate_period",
                "operation": "seasonal_decompose",
                "period": int(seasonal_period),
                "model": "additive",
                "extrapolate_trend": "period",
                "expected": reference_seasonal_decompose_options(
                    values, seasonal_period, "additive", extrapolate_trend="period"
                ),
            },
            {
                "id": "seasonal_decompose_extrapolate_one",
                "operation": "seasonal_decompose",
                "period": int(seasonal_period),
                "model": "additive",
                "extrapolate_trend": "1",
                "expected": reference_seasonal_decompose_options(
                    values, seasonal_period, "additive", extrapolate_trend=1
                ),
            },
            {
                "id": "seasonal_decompose_one_sided_extrapolate_freq",
                "operation": "seasonal_decompose",
                "period": int(seasonal_period),
                "model": "additive",
                "two_sided": False,
                "extrapolate_trend": "freq",
                "expected": reference_seasonal_decompose_options(
                    values,
                    seasonal_period,
                    "additive",
                    two_sided=False,
                    extrapolate_trend="freq",
                ),
            },
        ]
    )
    # STL (§10.9): default and robust fits plus explicit windows and
    # iteration counts. Zero sentinels select the statsmodels defaults,
    # so each case records only the values it overrides.
    explicit_trend = seasonal_period + 1 + (seasonal_period % 2)
    cases.extend(
        [
            {
                "id": "stl_default",
                "operation": "stl",
                "period": int(seasonal_period),
                "expected": reference_stl(values, seasonal_period),
            },
            {
                "id": "stl_robust",
                "operation": "stl",
                "period": int(seasonal_period),
                "robust": True,
                "expected": reference_stl(values, seasonal_period, robust=True),
            },
            {
                "id": "stl_explicit_windows",
                "operation": "stl",
                "period": int(seasonal_period),
                "seasonal": 13,
                "trend": explicit_trend,
                "low_pass": explicit_trend,
                "robust": True,
                "inner_iter": 3,
                "outer_iter": 2,
                "expected": reference_stl(
                    values,
                    seasonal_period,
                    seasonal=13,
                    trend=explicit_trend,
                    low_pass=explicit_trend,
                    robust=True,
                    inner_iter=3,
                    outer_iter=2,
                ),
            },
        ]
    )
    # MSTL (§10.9): one-period default, then a synthetic two-period
    # series under the defaults and with explicit windows/iterations.
    cases.extend(mstl_cases(values, seasonal_period))
    return cases


def lomb_scargle_cases(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    *,
    prefix: str = "lomb_scargle",
    sample_indices: list[int] | None = None,
) -> list[dict]:
    """Lomb-Scargle parity cases: raw, normalised, and a range grid.

    ``sample_indices`` records a gapped subset of the fixture axis so the
    Rust runner can rebuild exactly the series the expected values were
    computed on (the AirPassengers gap case).
    """
    frequencies = lomb_frequency_grid(timestamps_ms)
    step = frequencies[1] - frequencies[0]
    range_start = frequencies[0]
    # A non-integral step multiple keeps `ceil((end-start)/step)` away from a
    # boundary where a one-ulp JSON decimal difference could flip the count.
    range_end = frequencies[0] + 4.5 * step
    range_frequencies = lomb_scargle_range(range_start, range_end, step)
    subset = {} if sample_indices is None else {"sample_indices": sample_indices}
    return [
        {
            "id": f"{prefix}_power",
            "operation": "lomb_scargle",
            "frequencies": frequencies,
            "normalised": False,
            "include_peak": True,
            **subset,
            "expected": reference_lomb_scargle(
                timestamps_ms, values, frequencies, False
            ),
        },
        {
            "id": f"{prefix}_normalised",
            "operation": "lomb_scargle",
            "frequencies": frequencies,
            "normalised": True,
            "include_peak": True,
            **subset,
            "expected": reference_lomb_scargle(
                timestamps_ms, values, frequencies, True
            ),
        },
        {
            "id": f"{prefix}_range",
            "operation": "lomb_scargle",
            "frequencies": [],
            "frequency_start": float(range_start),
            "frequency_end": float(range_end),
            "frequency_step": float(step),
            "normalised": False,
            "include_peak": True,
            **subset,
            "expected": reference_lomb_scargle(
                timestamps_ms, values, range_frequencies, False
            ),
        },
    ]


def feature_cases(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    *,
    rolling_window_ms: int,
    feature_lag: int,
    diff_lags: list[int],
) -> list[dict]:
    """Feature extraction/selection cases (SciPy/scikit-learn refs)."""
    lag_matrix = reference_lag_matrix(values, 2)
    scale_fit_rows = int(len(lag_matrix) * 0.7)
    calendar_matrix = np.asarray(
        reference_calendar_features(timestamps_ms, "dayofweek,weekend", "UTC"),
        dtype=float,
    ).reshape(-1, 2)
    one_hot_fit_rows = len(calendar_matrix) // 2
    cases: list[dict] = [
        {
            "id": "lag_features",
            "operation": "lag_features",
            "max_lag": int(feature_lag),
            "expected": reference_lag_features(values, feature_lag),
        },
        {
            "id": "lag_lead_features",
            "operation": "lag_lead_features",
            "lags": [1, 3],
            "leads": [2],
            "expected": reference_lag_lead_features(values, [1, 3], [2]),
        },
        {
            "id": "rolling_features_selected",
            "operation": "rolling_features_selected",
            "window_ms": int(rolling_window_ms),
            "columns": "median,mean,autocorr_lag1",
            "expected": select_rolling_columns(
                reference_rolling_features(timestamps_ms, values, rolling_window_ms),
                "median,mean,autocorr_lag1",
            ),
        },
        {
            "id": "dominant_windowed_fft",
            "operation": "dominant_windowed_fft",
            "window": "hann",
            "normalised": False,
            "expected": reference_dominant_windowed_fft(values, "hann", False),
        },
        {
            "id": "dominant_windowed_fft_normalised",
            "operation": "dominant_windowed_fft",
            "window": "hamming",
            "normalised": True,
            "expected": reference_dominant_windowed_fft(values, "hamming", True),
        },
        {
            "id": "scale_matrix_standard",
            "operation": "scale_matrix",
            "method": "standard",
            "n_features": 2,
            "source_max_lag": 2,
            "fit_rows": scale_fit_rows,
            "expected": reference_scale_matrix(
                lag_matrix[:scale_fit_rows], lag_matrix, "standard"
            ),
        },
        {
            "id": "scale_matrix_minmax",
            "operation": "scale_matrix",
            "method": "minmax",
            "n_features": 2,
            "source_max_lag": 2,
            "fit_rows": scale_fit_rows,
            "expected": reference_scale_matrix(
                lag_matrix[:scale_fit_rows], lag_matrix, "minmax"
            ),
        },
        {
            "id": "one_hot_encode",
            "operation": "one_hot_encode",
            "calendar_features": "dayofweek,weekend",
            "n_features": 2,
            "fit_rows": one_hot_fit_rows,
            "expected": reference_one_hot(
                calendar_matrix[:one_hot_fit_rows], calendar_matrix
            ),
        },
        {
            "id": "welch_psd_density",
            "operation": "welch_psd",
            "fs": 1.0,
            "window": "hann",
            "nperseg": 16,
            "noverlap": 8,
            "scaling": "density",
            "normalised": False,
            "expected": reference_welch_psd(
                values, 1.0, "hann", 16, 8, "density", False
            ),
        },
        {
            "id": "welch_psd_spectrum_normalised",
            "operation": "welch_psd",
            "fs": 2.0,
            "window": "hamming",
            "nperseg": 12,
            "noverlap": 0,
            "scaling": "spectrum",
            "normalised": True,
            "expected": reference_welch_psd(
                values, 2.0, "hamming", 12, 0, "spectrum", True
            ),
        },
        {
            "id": "spectrogram_density",
            "operation": "spectrogram",
            "fs": 1.0,
            "window": "blackman",
            "nperseg": 16,
            "noverlap": 8,
            "scaling": "density",
            "normalised": False,
            "expected": reference_spectrogram(
                values, 1.0, "blackman", 16, 8, "density", False
            ),
        },
        {
            "id": "rolling_features",
            "operation": "rolling_features",
            "window_ms": int(rolling_window_ms),
            "expected": reference_rolling_features(
                timestamps_ms, values, rolling_window_ms
            ),
        },
        {
            "id": "dominant_fft",
            "operation": "dominant_fft",
            "expected": reference_dominant_fft(values),
        },
    ]
    for lag in diff_lags:
        cases.append(
            {
                "id": f"differenced_lag{lag}",
                "operation": "differenced",
                "lag": int(lag),
                "expected": reference_differenced(values, lag),
            }
        )
    for method in ["pearson", "spearman", "f_regression", "mutual_info"]:
        cases.append(
            {
                "id": f"feature_selection_{method}",
                "operation": "feature_selection",
                "method": method,
                "max_lag": int(feature_lag),
                "expected": reference_selection(values, feature_lag, method),
            }
        )
    for k in sorted({1, max(1, feature_lag // 2), feature_lag}):
        cases.append(
            {
                "id": f"rfe_k{k}",
                "operation": "rfe",
                "max_lag": int(feature_lag),
                "k": int(k),
                "expected": reference_rfe(values, feature_lag, k),
            }
        )
    cases.extend(lomb_scargle_cases(timestamps_ms, values))
    return cases


def multi_feature_cases(values: np.ndarray) -> list[dict]:
    """Multi-entry selection cases on three derived aligned entries.

    The entries are the series itself, its lag-1 aligned copy
    (first sample repeated), and its reversal — stored explicitly
    in each case (the sort/deduplicate input precedent), so the
    Rust runner and the independent recomputation score exactly
    the stored columns with SciPy/scikit-learn.
    """
    series = [
        [float(v) for v in values],
        [float(values[0])] + [float(v) for v in values[:-1]],
        [float(v) for v in values[::-1]],
    ]
    arrays = [np.asarray(column, dtype=float) for column in series]
    cases: list[dict] = []
    for method in ["pearson", "spearman", "f_regression", "mutual_info"]:
        cases.append(
            {
                "id": f"multi_feature_selection_{method}",
                "operation": "multi_feature_selection",
                "method": method,
                "target_index": 0,
                "series": series,
                "expected": reference_multi_selection(arrays, 0, method),
            }
        )
    cases.append(
        {
            "id": "multi_feature_selection_pearson_target1",
            "operation": "multi_feature_selection",
            "method": "pearson",
            "target_index": 1,
            "series": series,
            "expected": reference_multi_selection(arrays, 1, "pearson"),
        }
    )
    return cases


def rolling_window_cases(timestamps_ms: np.ndarray, values: np.ndarray) -> list[dict]:
    """Count-window and EWMA cases (§10.7) on every real dataset."""
    cases: list[dict] = []
    mean_specs = [
        ("trailing_count", 5, 5),
        ("trailing_count", 5, 2),
        ("centred", 5, 5),
        ("centred", 4, 4),
        ("forward", 4, 4),
        ("forward", 4, 2),
    ]
    for kind, window, min_periods in mean_specs:
        suffix = "" if min_periods == window else f"_min{min_periods}"
        if kind == "centred" and window == 4:
            suffix += "_even"
        cases.append(
            {
                "id": f"rolling_mean_window_{kind}{suffix}",
                "operation": "rolling_mean_window",
                "kind": kind,
                "window": int(window),
                "min_periods": int(min_periods),
                "expected": reference_rolling_mean_window(
                    values, kind, window, min_periods
                ),
            }
        )
    std_specs = [
        ("trailing_count", 5, 5),
        ("centred", 4, 4),
        ("forward", 4, 4),
    ]
    for kind, window, min_periods in std_specs:
        cases.append(
            {
                "id": f"rolling_std_window_{kind}",
                "operation": "rolling_std_window",
                "kind": kind,
                "window": int(window),
                "min_periods": int(min_periods),
                "expected": reference_rolling_std_window(
                    values, kind, window, min_periods
                ),
            }
        )
    for kind, window, min_periods in [("centred", 5, 5), ("trailing_count", 5, 2)]:
        suffix = "" if min_periods == window else f"_min{min_periods}"
        cases.append(
            {
                "id": f"rolling_features_window_{kind}{suffix}",
                "operation": "rolling_features_window",
                "kind": kind,
                "window": int(window),
                "min_periods": int(min_periods),
                "expected": reference_rolling_features_window(
                    timestamps_ms, values, kind, window, min_periods
                ),
            }
        )
    cases.append(
        {
            "id": "rolling_features_window_selected",
            "operation": "rolling_features_window_selected",
            "kind": "trailing_count",
            "window": 5,
            "min_periods": 2,
            "columns": "slope,min,mean",
            "expected": select_rolling_columns(
                reference_rolling_features_window(
                    timestamps_ms, values, "trailing_count", 5, 2
                ),
                "slope,min,mean",
            ),
        }
    )
    ewma_specs: list[tuple[str, float, bool, str]] = [
        ("alpha", 0.3, True, "alpha_adjust"),
        ("alpha", 0.3, False, "alpha_no_adjust"),
        ("span", 10.0, True, "span_adjust"),
        ("halflife", 3.0, False, "halflife_no_adjust"),
    ]
    for mode, parameter, adjust, label in ewma_specs:
        cases.append(
            {
                "id": f"ewma_{label}",
                "operation": "ewma",
                "mode": mode,
                "parameter": parameter,
                "adjust": adjust,
                "expected": reference_ewma(values, mode, parameter, adjust),
            }
        )
    ewma_std_specs: list[tuple[str, float, bool, str]] = [
        ("alpha", 0.3, True, "alpha_adjust"),
        ("span", 10.0, False, "span_no_adjust"),
    ]
    for mode, parameter, adjust, label in ewma_std_specs:
        cases.append(
            {
                "id": f"ewma_std_{label}",
                "operation": "ewma_std",
                "mode": mode,
                "parameter": parameter,
                "adjust": adjust,
                "expected": reference_ewma_std(values, mode, parameter, adjust),
            }
        )
    return cases


def success_cases(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    *,
    rolling_window_ms: int,
    count_window: tuple[int, int],
    gap_threshold_ms: int,
    downsamples: list[tuple[int, int, int, list[str]]],
    upsample: tuple[int, int, int, int],
    acf_nlags: int,
    pacf_nlags: int,
    adf_maxlag: int,
    adf_regression: str,
    seasonal_period: int,
    seasonal_models: list[str],
    feature_lag: int,
    diff_lags: list[int],
    expected_frequency: str | None,
) -> list[dict]:
    cases: list[dict] = [
        {"id": "mean", "operation": "mean", "expected": float(np.mean(values))},
        {
            "id": "summary",
            "operation": "summary",
            "expected": reference_summary(timestamps_ms, values),
        },
        {
            "id": "count_in_window",
            "operation": "count_in_window",
            "start_ms": int(count_window[0]),
            "end_ms": int(count_window[1]),
            "expected": reference_count_in_window(
                timestamps_ms, count_window[0], count_window[1]
            ),
        },
        {
            "id": "largest_gap_ms",
            "operation": "largest_gap_ms",
            "expected_ms": reference_largest_gap_ms(timestamps_ms),
        },
        {
            "id": "count_gaps_over_ms",
            "operation": "count_gaps_over_ms",
            "threshold_ms": int(gap_threshold_ms),
            "expected": reference_gap_count_over(timestamps_ms, gap_threshold_ms),
        },
        {
            "id": "rolling_mean",
            "operation": "rolling_mean",
            "window_ms": int(rolling_window_ms),
            "expected": reference_rolling_mean(
                timestamps_ms, values, rolling_window_ms
            ),
        },
    ]

    # Frequency inference (pandas DatetimeIndex.inferred_freq in UTC):
    # a complete regular axis labels deterministically; an irregular
    # axis (synthetic_seeded) is an explicit error, never a guess.
    if expected_frequency is not None:
        cases.append(
            {
                "id": "infer_frequency",
                "operation": "infer_frequency",
                "zone": "UTC",
                "expected": expected_frequency,
            }
        )
        cases.append(
            {
                "id": "has_regular_grid",
                "operation": "has_regular_grid",
                "zone": "UTC",
                "expected": 1,
            }
        )
    else:
        cases.append(
            {
                "id": "has_regular_grid_irregular",
                "operation": "has_regular_grid",
                "zone": "UTC",
                "expected": 0,
            }
        )
        cases.append(
            {
                "id": "infer_frequency_irregular_error",
                "operation": "infer_frequency",
                "zone": "UTC",
                "expect_error": "irregular frequency",
            }
        )
    for start_ms, end_ms, bucket_ms, aggregations in downsamples:
        for aggregation in aggregations:
            starts, aggregated = reference_downsample(
                timestamps_ms, values, start_ms, end_ms, bucket_ms, aggregation
            )
            cases.append(
                {
                    "id": f"downsample_{aggregation}",
                    "operation": "downsample",
                    "start_ms": int(start_ms),
                    "end_ms": int(end_ms),
                    "bucket_ms": int(bucket_ms),
                    "aggregation": aggregation,
                    "expected_bucket_starts_ms": starts,
                    "expected": aggregated,
                }
            )
    grid_start, grid_end, grid_step, max_gap = upsample
    grid_ms, interpolated = reference_upsample(
        timestamps_ms, values, grid_start, grid_end, grid_step
    )
    cases.append(
        {
            "id": "upsample_linear",
            "operation": "upsample_linear",
            "grid_start_ms": int(grid_start),
            "grid_end_ms": int(grid_end),
            "grid_step_ms": int(grid_step),
            "max_gap_ms": int(max_gap),
            "expected_grid_ms": grid_ms,
            "expected": interpolated,
        }
    )
    cases.extend(
        analytic_cases(
            timestamps_ms,
            values,
            rolling_window_ms=rolling_window_ms,
            acf_nlags=acf_nlags,
            pacf_nlags=pacf_nlags,
            adf_maxlag=adf_maxlag,
            adf_regression=adf_regression,
            seasonal_period=seasonal_period,
            seasonal_models=seasonal_models,
        )
    )
    cases.extend(
        feature_cases(
            timestamps_ms,
            values,
            rolling_window_ms=rolling_window_ms,
            feature_lag=feature_lag,
            diff_lags=diff_lags,
        )
    )
    cases.extend(
        multiseries_cases(timestamps_ms, values, expected_frequency=expected_frequency)
    )
    cases.extend(rolling_window_cases(timestamps_ms, values))
    cases.extend(missing_cases(timestamps_ms, values, grid_step_ms=int(upsample[2])))
    cases.extend(error_cases(timestamps_ms, upsample))
    for sine_period in ["day", "week", "month", "year"]:
        cases.append(
            {
                "id": f"calendar_sine_{sine_period}",
                "operation": "calendar_sine",
                "period": sine_period,
                "zone": "UTC",
                "expected": reference_calendar_sine(timestamps_ms, sine_period, "UTC"),
            }
        )
    cases.append(
        {
            "id": "calendar_features",
            "operation": "calendar_features",
            "features": "hour,day,month,dayofweek,quarter,weekend,hour_sin,dayofyear_cos",
            "zone": "UTC",
            "expected": reference_calendar_features(
                timestamps_ms,
                "hour,day,month,dayofweek,quarter,weekend,hour_sin,dayofyear_cos",
                "UTC",
            ),
        }
    )
    return cases


def error_cases(
    timestamps_ms: np.ndarray, upsample: tuple[int, int, int, int]
) -> list[dict]:
    """Contract error paths, each derived from the real series bounds."""
    first_ms = int(timestamps_ms[0])
    last_ms = int(timestamps_ms[-1])
    first_gap = int(timestamps_ms[1] - timestamps_ms[0])
    _, _, step_ms, max_gap_ms = upsample
    empty_start = last_ms + 1
    return [
        {
            "id": "downsample_empty_bucket_error",
            "operation": "downsample",
            "start_ms": empty_start,
            "end_ms": empty_start + step_ms,
            "bucket_ms": int(step_ms),
            "aggregation": "mean",
            "expect_error": "empty bucket",
        },
        {
            "id": "upsample_extrapolation_error",
            "operation": "upsample_linear",
            "grid_start_ms": first_ms - step_ms,
            "grid_end_ms": first_ms + step_ms,
            "grid_step_ms": int(step_ms),
            "max_gap_ms": int(max_gap_ms),
            "expect_error": "outside the observed range",
        },
        {
            "id": "upsample_gap_too_large_error",
            "operation": "upsample_linear",
            "grid_start_ms": first_ms,
            "grid_end_ms": int(timestamps_ms[1]) + 1,
            "grid_step_ms": int(min(step_ms, max(1, first_gap // 2))),
            "max_gap_ms": int(first_gap - 1),
            "expect_error": "exceeds max_gap_ms",
        },
        {
            "id": "acf_lag_too_large_error",
            "operation": "acf",
            "nlags": int(len(timestamps_ms)),
            "expect_error": "exceeds the maximum allowed lag",
        },
        {
            "id": "seasonal_period_too_large_error",
            "operation": "seasonal_decompose",
            "period": int(len(timestamps_ms) // 2 + 1),
            "model": "additive",
            "expect_error": "invalid period",
        },
        {
            "id": "lag_features_too_large_error",
            "operation": "lag_features",
            "max_lag": int(len(timestamps_ms)),
            "expect_error": "exceeds the maximum allowed lag",
        },
        {
            "id": "differenced_lag_too_large_error",
            "operation": "differenced",
            "lag": int(len(timestamps_ms)),
            "expect_error": "exceeds the maximum allowed lag",
        },
        {
            "id": "rolling_mean_window_invalid_count_error",
            "operation": "rolling_mean_window",
            "kind": "trailing_count",
            "window": 0,
            "min_periods": 1,
            "expect_error": "invalid rolling count window",
        },
        {
            "id": "ewma_invalid_parameter_error",
            "operation": "ewma",
            "mode": "alpha",
            "parameter": 0.0,
            "adjust": True,
            "expect_error": "invalid exponentially-weighted parameter",
        },
        {
            "id": "calendar_sine_invalid_period_error",
            "operation": "calendar_sine",
            "period": "hour",
            "zone": "UTC",
            "expect_error": "unknown calendar period",
        },
        {
            "id": "lag_lead_duplicate_error",
            "operation": "lag_lead_features",
            "lags": [1, 1],
            "leads": [],
            "expect_error": "duplicate lag",
        },
        {
            "id": "calendar_features_unknown_error",
            "operation": "calendar_features",
            "features": "bogus",
            "zone": "UTC",
            "expect_error": "unknown calendar feature",
        },
        {
            "id": "rolling_features_selected_unknown_error",
            "operation": "rolling_features_selected",
            "window_ms": 1000,
            "columns": "variance",
            "expect_error": "unknown rolling feature",
        },
        {
            "id": "welch_invalid_segment_error",
            "operation": "welch_psd",
            "fs": 1.0,
            "window": "hann",
            "nperseg": 1,
            "noverlap": 0,
            "scaling": "density",
            "normalised": False,
            "expect_error": "invalid spectral segment",
        },
        {
            "id": "scale_matrix_unknown_method_error",
            "operation": "scale_matrix",
            "method": "robust",
            "n_features": 2,
            "source_max_lag": 2,
            "fit_rows": 2,
            "expect_error": "unknown scaler",
        },
        {
            "id": "spectrogram_unknown_window_error",
            "operation": "spectrogram",
            "fs": 1.0,
            "window": "kaiser",
            "nperseg": 4,
            "noverlap": 2,
            "scaling": "density",
            "normalised": False,
            "expect_error": "unknown spectral window",
        },
        {
            "id": "arch_lm_lag_too_large_error",
            "operation": "arch_lm",
            "lags": int(len(timestamps_ms)),
            "expect_error": "exceeds the maximum allowed lag",
        },
        {
            "id": "garch_invalid_horizon_error",
            "operation": "garch",
            "horizon": 0,
            "expect_error": "invalid horizon",
        },
        {
            "id": "garch_constant_series_error",
            "operation": "garch",
            "horizon": 1,
            "values": [7.0] * int(len(timestamps_ms)),
            "expect_error": "zero variance",
        },
        {
            "id": "gjr_garch_invalid_horizon_error",
            "operation": "gjr_garch",
            "horizon": 0,
            "expect_error": "invalid horizon",
        },
        {
            "id": "gjr_garch_constant_series_error",
            "operation": "gjr_garch",
            "horizon": 1,
            "values": [7.0] * int(len(timestamps_ms)),
            "expect_error": "zero variance",
        },
        {
            "id": "egarch_invalid_horizon_error",
            "operation": "egarch",
            "horizon": 0,
            "expect_error": "invalid horizon",
        },
        {
            "id": "egarch_constant_series_error",
            "operation": "egarch",
            "horizon": 1,
            "values": [7.0] * int(len(timestamps_ms)),
            "expect_error": "zero variance",
        },
    ]


def format_value(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return repr(float(value))


def csv_bytes_for(timestamps_ms: np.ndarray, values: np.ndarray) -> bytes:
    """Exact CSV bytes for a series (the bytes the hash pins cover)."""
    csv_lines = ["timestamp_ms,value"]
    csv_lines.extend(
        f"{int(ts)},{format_value(float(value))}"
        for ts, value in zip(timestamps_ms, values, strict=True)
    )
    return ("\n".join(csv_lines) + "\n").encode("utf-8")


class DatasetSource(TypedDict):
    """Provenance block recorded in every fixture manifest."""

    name: str
    url: str
    citation: str


class FixtureDataset(TypedDict):
    """One dataset definition passed to :func:`write_fixture`.

    The heterogeneous manifest dicts built in :func:`build_fixtures`
    are this shape exactly: descriptive strings, a ``source`` block,
    the golden ``cases``, and ``seed`` as ``int`` for the synthetic
    fixture but ``None`` for the real-data ones -- the int/None
    split a bare inferred ``dict`` could not express (indexing it
    by ``"id"`` yielded the union of every value type).
    """

    id: str
    title: str
    description: str
    units: str
    frequency: str
    period: str
    timestamp_rule: str
    seed: int | None
    source: DatasetSource
    licence: str
    retrieved_via: str
    cases: list[dict[str, object]]


def write_fixture(
    output_dir: Path,
    dataset: FixtureDataset,
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    csv_bytes: bytes | None = None,
) -> None:
    # ``csv_bytes`` may be passed by ``build_fixtures`` with the exact
    # bytes already checked against EXPECTED_CSV_SHA256, so what was
    # verified is byte-for-byte what is written.
    if csv_bytes is None:
        csv_bytes = csv_bytes_for(timestamps_ms, values)
    dataset_id = dataset["id"]
    cases = dataset["cases"]
    (output_dir / f"{dataset_id}.csv").write_bytes(csv_bytes)
    manifest: dict[str, object] = {
        **{key: value for key, value in dataset.items() if key != "cases"},
        "n_observations": int(len(values)),
        "generated_on": date.today().isoformat(),
        "generated_by": "verification/generate_fixtures.py",
        "sha256_csv": hashlib.sha256(csv_bytes).hexdigest(),
    }
    payload = {
        "schema_version": 1,
        "dataset": manifest,
        "tolerances": TOLERANCES,
        "cases": cases,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    (output_dir / f"{dataset_id}.json").write_text(text, encoding="utf-8")
    print(f"{dataset_id}: {len(values)} observations, {len(cases)} cases")


def build_fixtures(output_dir: Path, *, accept_new_upstream_data: bool = False) -> None:
    # Phase 1 -- load every dataset, render every CSV, and check
    # every generated CSV against its EXPECTED_CSV_SHA256 pin BEFORE
    # any fixture file (or even the output directory) is touched. A
    # silent upstream revision therefore fails loudly with nothing
    # overwritten -- not even the datasets verified earlier.
    loaders = {
        "air_passengers": load_air_passengers,
        "mauna_loa_co2": load_mauna_loa,
        "sunspots": load_sunspots,
        "synthetic_seeded": synthetic_series,
        "calendar_dst_business_day": calendar_dst_business_day_series,
    }
    loaded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    csv_bytes_by_dataset: dict[str, bytes] = {}
    for dataset_id, loader in loaders.items():
        timestamps_ms, values = loader()
        loaded[dataset_id] = (timestamps_ms, values)
        csv_bytes_by_dataset[dataset_id] = csv_bytes_for(timestamps_ms, values)
    verify_pinned_csv_hashes(
        csv_bytes_by_dataset, accept_new_upstream_data=accept_new_upstream_data
    )

    # Phase 2 -- every pin matched (or new data was explicitly
    # accepted): compute the golden cases and write the fixtures,
    # reusing the exact CSV bytes verified above.
    output_dir.mkdir(parents=True, exist_ok=True)

    ts, values = loaded["air_passengers"]
    air_start = int(ts[0])
    air_bucket = 365 * DAY_MS
    dataset: FixtureDataset = {
        "id": "air_passengers",
        "title": "Monthly airline passenger totals, 1949-1960 (AirPassengers)",
        "description": (
            "Monthly totals of international airline passengers (thousands), "
            "the classic Box & Jenkins airline series G."
        ),
        "units": "thousand passengers per month",
        "frequency": "monthly",
        "period": "1949-01-01/1960-12-01",
        "timestamp_rule": "UTC epoch ms at the start of each month",
        "seed": None,
        "source": {
            "name": "R datasets::AirPassengers via Rdatasets",
            "url": AIR_PASSENGERS_URL,
            "citation": (
                "Box, G. E. P., Jenkins, G. M. and Reinsel, G. C. (1976) "
                "Time Series Analysis, Forecasting and Control, 3rd ed., "
                "Holden-Day, series G"
            ),
        },
        "licence": (
            "Rdatasets redistribution of R datasets::AirPassengers "
            "(Rdatasets repository licence GPL-3; Rdatasets records the "
            "underlying R data as believed free to redistribute)"
        ),
        "retrieved_via": (
            f"statsmodels=={statsmodels.__version__} "
            "datasets.get_rdataset('AirPassengers', 'datasets')"
        ),
        "cases": success_cases(
            ts,
            values,
            rolling_window_ms=90 * DAY_MS,
            count_window=(epoch_ms(1952, 1), epoch_ms(1957, 1)),
            gap_threshold_ms=30 * DAY_MS,
            downsamples=[
                (
                    air_start,
                    air_start + 3 * air_bucket,
                    air_bucket,
                    ["mean", "sum", "min", "max", "count"],
                )
            ],
            upsample=(
                air_start,
                int(ts[-1]) + 1,
                15 * DAY_MS,
                32 * DAY_MS,
            ),
            acf_nlags=12,
            pacf_nlags=12,
            adf_maxlag=4,
            adf_regression="c",
            seasonal_period=12,
            seasonal_models=["additive", "multiplicative"],
            feature_lag=12,
            diff_lags=[1, 12],
            expected_frequency=reference_inferred_frequency(ts),
        )
        + [seasonal_inferred_period_case(values, 12)]
        + forecast_cases(
            values,
            train_n=120,
            horizon=24,
            period=12,
            ar_order=3,
            fixture_id="air_passengers",
        )
        + forecast_backtest_cases(
            values,
            initial_train=120,
            horizon=12,
            step=12,
            period=12,
            ar_order=3,
        )
        + forecast_error_cases(train_n=120, period=12)
        + granger_cases(values, loaded["mauna_loa_co2"][1])
        + garch_cases(values)
        + gjr_garch_cases(values)
        + lomb_scargle_cases(
            ts[[index for index in range(len(values)) if index % 5 != 2]],
            values[[index for index in range(len(values)) if index % 5 != 2]],
            prefix="lomb_scargle_gapped",
            sample_indices=[index for index in range(len(values)) if index % 5 != 2],
        ),
    }
    write_fixture(
        output_dir, dataset, ts, values, csv_bytes=csv_bytes_by_dataset[dataset["id"]]
    )

    ts, values = loaded["mauna_loa_co2"]
    co2_start = int(ts[0])
    co2_bucket = 1461 * DAY_MS
    dataset = {
        "id": "mauna_loa_co2",
        "title": "Mauna Loa monthly mean atmospheric CO2, 1959-1997",
        "description": (
            "Monthly mean CO2 concentration (ppm) at Mauna Loa Observatory; "
            "NOAA interpolates a few missing source months (flagged in the "
            "source file) and those published averages are kept as-is."
        ),
        "units": "parts per million (ppm), monthly mean",
        "frequency": "monthly",
        "period": "1959-01-01/1997-12-01",
        "timestamp_rule": "UTC epoch ms at the start of each month",
        "seed": None,
        "source": {
            "name": "NOAA Global Monitoring Laboratory, Mauna Loa monthly means",
            "url": MAUNA_LOA_URL,
            "citation": (
                "NOAA GML (data file header): measurements from Mauna Loa "
                "Observatory; early data (1958-1974) via C. D. Keeling, "
                "Scripps Institution of Oceanography. Please include "
                "relevant citation text in publications."
            ),
        },
        "licence": (
            "Free public use with attribution/citation, per the NOAA GML "
            "data-use notice in the source file header"
        ),
        "retrieved_via": "direct download of the NOAA GML monthly file (programmatic)",
        "cases": success_cases(
            ts,
            values,
            rolling_window_ms=365 * DAY_MS,
            count_window=(epoch_ms(1970, 1), epoch_ms(1980, 1)),
            gap_threshold_ms=30 * DAY_MS,
            downsamples=[
                (
                    co2_start,
                    co2_start + 3 * co2_bucket,
                    co2_bucket,
                    ["mean", "count"],
                )
            ],
            upsample=(
                co2_start,
                epoch_ms(1962, 1) + 1,
                15 * DAY_MS,
                32 * DAY_MS,
            ),
            acf_nlags=12,
            pacf_nlags=12,
            adf_maxlag=4,
            adf_regression="ct",
            seasonal_period=12,
            seasonal_models=["additive", "multiplicative"],
            feature_lag=12,
            diff_lags=[1, 12],
            expected_frequency=reference_inferred_frequency(ts),
        )
        + [seasonal_inferred_period_case(values, 12)]
        + forecast_cases(
            values,
            train_n=444,
            horizon=24,
            period=12,
            ar_order=3,
            fixture_id="mauna_loa_co2",
        )
        + forecast_backtest_cases(
            values,
            initial_train=444,
            horizon=12,
            step=12,
            period=12,
            ar_order=3,
            models=("ar",),
        )
        + forecast_error_cases(train_n=444, period=12)
        + granger_cases(values, loaded["air_passengers"][1])
        + egarch_cases(values),
    }
    write_fixture(
        output_dir, dataset, ts, values, csv_bytes=csv_bytes_by_dataset[dataset["id"]]
    )

    ts, values = loaded["sunspots"]
    sun_start = int(ts[0])
    sun_bucket = 3653 * DAY_MS
    dataset = {
        "id": "sunspots",
        "title": "Yearly sunspot numbers, 1700-2008",
        "description": (
            "Yearly numbers of sunspots (rounded to one digit in the source)."
        ),
        "units": "sunspots per year",
        "frequency": "yearly",
        "period": "1700-01-01/2008-01-01",
        "timestamp_rule": "UTC epoch ms at 1 January of each year (pre-1970 = negative)",
        "seed": None,
        "source": {
            "name": "National Geophysical Data Center via statsmodels",
            "url": sunspots_data.SOURCE.strip().splitlines()[0].strip(),
            "citation": " ".join(sunspots_data.DESCRSHORT.split()),
        },
        "licence": sunspots_data.COPYRIGHT.strip(),
        "retrieved_via": (
            f"statsmodels=={statsmodels.__version__} datasets.sunspots."
            "load_pandas() (bundled with the package; offline)"
        ),
        "cases": success_cases(
            ts,
            values,
            rolling_window_ms=3653 * DAY_MS,
            count_window=(epoch_ms(1800, 1), epoch_ms(1900, 1)),
            gap_threshold_ms=365 * DAY_MS,
            downsamples=[
                (
                    sun_start,
                    sun_start + 5 * sun_bucket,
                    sun_bucket,
                    ["mean", "max"],
                )
            ],
            upsample=(
                sun_start,
                epoch_ms(1710, 1) + 1,
                182 * DAY_MS,
                366 * DAY_MS,
            ),
            acf_nlags=10,
            pacf_nlags=10,
            adf_maxlag=2,
            adf_regression="n",
            seasonal_period=11,
            seasonal_models=["additive"],
            feature_lag=11,
            diff_lags=[1, 11],
            expected_frequency=reference_inferred_frequency(ts),
        )
        + [
            {
                # The yearly axis infers period 1 (YS-JAN), which the
                # contract's period >= 2 domain rejects exactly like
                # an explicit period 1 (documented deviation from
                # statsmodels' trivial period-1 decomposition).
                "id": "seasonal_decompose_inferred_yearly_error",
                "operation": "seasonal_decompose",
                "period": 0,
                "zone": "UTC",
                "model": "additive",
                "expect_error": "invalid period",
            }
        ]
        + ets_cases(values[:200], period=1, horizon=24, fixture_id="sunspots")
        + uc_cases(values[:200], seasonal_period=1, horizon=6, fixture_id="sunspots")
        + garch_cases(values, limit=100)
        + gjr_garch_cases(values, limit=100)
        + egarch_cases(values, limit=100),
    }
    write_fixture(
        output_dir, dataset, ts, values, csv_bytes=csv_bytes_by_dataset[dataset["id"]]
    )

    ts, values = loaded["synthetic_seeded"]
    check_series(ts, values)
    synth_start = int(ts[0])
    dataset = {
        "id": "synthetic_seeded",
        "title": "Seeded synthetic irregular series with a deliberate gap",
        "description": (
            "Not observed data: 23 irregularly spaced points (see the "
            "seed/algorithm note) used to exercise irregular spacing and "
            "the large-gap paths that the regular real series cannot."
        ),
        "units": "arbitrary units",
        "frequency": "irregular (seeded)",
        "period": f"{int(ts[0])}..{int(ts[-1])} (epoch ms)",
        "timestamp_rule": "UTC epoch ms; increments drawn as integers in [400, 1600]",
        "seed": SEED,
        "source": {
            "name": "Generated by verification/generate_fixtures.py (this project)",
            "url": "verification/generate_fixtures.py (synthetic_series)",
            "citation": (
                "numpy random Generator(PCG64, seed=42): integers(400, 1601, "
                "size=25) increments, then normal(50, 10, size=26) values "
                "rounded to 4 decimals; indices 11-13 dropped to create "
                "the deliberate gap"
            ),
        },
        "licence": "Generated for this project; no external data",
        "retrieved_via": "synthetic_seeded fixture definition in the generator",
        "cases": success_cases(
            ts,
            values,
            rolling_window_ms=2500,
            count_window=(int(ts[4]), int(ts[16])),
            gap_threshold_ms=2000,
            downsamples=[(synth_start, int(ts[9]) + 1, 2000, ["mean", "count"])],
            upsample=(synth_start, int(ts[5]) + 1, 500, 2000),
            acf_nlags=5,
            pacf_nlags=5,
            adf_maxlag=2,
            adf_regression="ctt",
            seasonal_period=4,
            seasonal_models=["additive", "multiplicative"],
            feature_lag=4,
            diff_lags=[1, 4],
            expected_frequency=reference_inferred_frequency(ts),
        )
        + multi_feature_cases(values)
        + var_cases()
        + johansen_cases()
        + vecm_cases()
        + varmax_cases(),
    }
    write_fixture(
        output_dir, dataset, ts, values, csv_bytes=csv_bytes_by_dataset[dataset["id"]]
    )

    ts, values = loaded["calendar_dst_business_day"]
    dataset = {
        "id": "calendar_dst_business_day",
        "title": "Generated America/New_York business-day midnights across spring-forward, 2024-03-07/2024-03-18",
        "description": (
            "Not observed data: eight generated business-day local "
            "midnights in America/New_York across the 2024-03-10 "
            "spring-forward DST transition, with small deterministic "
            "index-point values. Exercises tz-aware frequency "
            "inference (B), business-day grid generation, and "
            "resampling onto the inferred grid."
        ),
        "units": "index points (generated)",
        "frequency": "business day (America/New_York)",
        "period": "2024-03-07/2024-03-18 (America/New_York local dates)",
        "timestamp_rule": "UTC epoch ms of America/New_York local midnights on Monday-Friday dates (04:00/05:00 UTC by DST)",
        "seed": None,
        "source": {
            "name": "Generated by verification/generate_fixtures.py (this project)",
            "url": "verification/generate_fixtures.py (calendar_dst_business_day_series)",
            "citation": (
                "pandas bdate_range(2024-03-07, periods=8, "
                "tz='America/New_York') converted to UTC epoch ms; "
                "values are the literal list [3, 5, 4, 7, 6, 8, 9, 11] "
                "in the generator"
            ),
        },
        "licence": "Generated for this project; no external data",
        "retrieved_via": "calendar_dst_business_day fixture definition in the generator (pandas CustomBusinessDay/BDay, offline)",
        "cases": calendar_cases(ts, values),
    }
    write_fixture(
        output_dir, dataset, ts, values, csv_bytes=csv_bytes_by_dataset[dataset["id"]]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "fixtures",
        help="directory to write <id>.csv/<id>.json fixtures (default: alongside)",
    )
    parser.add_argument(
        "--accept-new-upstream-data",
        action="store_true",
        help=(
            "explicit opt-in: accept generated CSVs whose SHA-256 differs "
            "from the EXPECTED_CSV_SHA256 pins (e.g. a genuine upstream "
            "revision) instead of failing before anything is written. "
            "The run prints the new hash(es) loudly; update the pin(s), "
            "and commit them in the same change as the regenerated "
            "fixtures, parity report, and NOTICE. Without this flag a "
            "pin mismatch aborts regeneration with no file overwritten."
        ),
    )
    args = parser.parse_args(argv)
    try:
        build_fixtures(
            args.output_dir,
            accept_new_upstream_data=args.accept_new_upstream_data,
        )
    except PinnedHashMismatchError as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
