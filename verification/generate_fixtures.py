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

Each dataset produces a pair of files under ``verification/fixtures/``:

* ``<id>.csv`` -- ``timestamp_ms,value`` rows on the contract's UTC
  epoch-millisecond axis (monthly/yearly period starts; see the
  per-dataset ``timestamp_rule`` in the JSON).
* ``<id>.json`` -- recorded provenance and licence, the SHA-256 of the
  CSV, the comparison tolerances, and the golden cases. Every
  ``expected`` value is computed here with NumPy from the CSV data,
  implementing the contract semantics of ``docs/data-contract.md``
  (half-open windows, trailing ``(t - window, t]`` rolling means,
  aggregate-only downsampling, explicit linear upsampling). The Rust
  suites and ``verification/test_golden_fixtures.py`` are independent
  implementations that compare against these numbers.
"""

import argparse
import hashlib
import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
from statsmodels.datasets.sunspots import data as sunspots_data

SEED = 42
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


def require(condition: bool, message: str) -> None:
    """Fail regeneration loudly (never silently write a bad fixture)."""
    if not condition:
        raise ValueError(message)


def epoch_ms(year: int, month: int, day: int = 1) -> int:
    """UTC epoch milliseconds for a calendar date (period start)."""
    return pd.Timestamp(year, month, day, tz="UTC").value // 10**6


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
    with urllib.request.urlopen(request, timeout=60) as response:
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


# ---------------------------------------------------------------------------
# Golden-case construction (shared shape; per-dataset parameters).
# ---------------------------------------------------------------------------


def success_cases(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    *,
    rolling_window_ms: int,
    count_window: tuple[int, int],
    gap_threshold_ms: int,
    downsamples: list[tuple[int, int, int, list[str]]],
    upsample: tuple[int, int, int, int],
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
    cases.extend(error_cases(timestamps_ms, upsample))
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
    ]


def format_value(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return repr(float(value))


def write_fixture(
    output_dir: Path, dataset: dict, timestamps_ms: np.ndarray, values: np.ndarray
) -> None:
    csv_lines = ["timestamp_ms,value"]
    csv_lines.extend(
        f"{int(ts)},{format_value(float(value))}"
        for ts, value in zip(timestamps_ms, values, strict=True)
    )
    csv_bytes = ("\n".join(csv_lines) + "\n").encode("utf-8")
    (output_dir / f"{dataset['id']}.csv").write_bytes(csv_bytes)
    cases = dataset["cases"]
    dataset = {
        **{key: value for key, value in dataset.items() if key != "cases"},
        "n_observations": int(len(values)),
        "generated_on": date.today().isoformat(),
        "generated_by": "verification/generate_fixtures.py",
        "sha256_csv": hashlib.sha256(csv_bytes).hexdigest(),
    }
    payload = {
        "schema_version": 1,
        "dataset": dataset,
        "tolerances": TOLERANCES,
        "cases": cases,
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    (output_dir / f"{dataset['id']}.json").write_text(text, encoding="utf-8")
    print(f"{dataset['id']}: {len(values)} observations, {len(payload['cases'])} cases")


def build_fixtures(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    ts, values = load_air_passengers()
    air_start = int(ts[0])
    air_bucket = 365 * DAY_MS
    dataset = {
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
        ),
    }
    write_fixture(output_dir, dataset, ts, values)

    ts, values = load_mauna_loa()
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
        ),
    }
    write_fixture(output_dir, dataset, ts, values)

    ts, values = load_sunspots()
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
        ),
    }
    write_fixture(output_dir, dataset, ts, values)

    ts, values = synthetic_series()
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
        ),
    }
    write_fixture(output_dir, dataset, ts, values)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "fixtures",
        help="directory to write <id>.csv/<id>.json fixtures (default: alongside)",
    )
    args = parser.parse_args(argv)
    build_fixtures(args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
