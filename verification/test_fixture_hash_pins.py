"""Offline checks for the pinned fixture CSV hashes.

``verification/generate_fixtures.py`` downloads AirPassengers
(Rdatasets) and Mauna Loa CO2 (NOAA GML) at regeneration time, but
the ``sha256_csv`` recorded in each fixture JSON is computed from
whatever was downloaded -- so a silent same-shape upstream revision
would produce self-consistent fixtures that pass every other test.
The generator therefore carries independent expected SHA-256 pins
(``EXPECTED_CSV_SHA256``) for the generated CSV bytes and checks
them before any fixture file is overwritten.

These tests pin that behaviour down *offline*: no loader ever
touches the network here -- the committed CSVs (and in-memory
same-shape tamperings of them) stand in for downloads. They assert:

* every committed fixture is pinned, the pins are well-formed, and
  pin == committed CSV hash == manifest ``sha256_csv``;
* a same-shape value revision fails loudly, naming the expected
  and actual hashes and the explicit opt-in flag, and the
  ``build_fixtures``/CLI mismatch paths overwrite nothing;
* the explicit opt-in (``--accept-new-upstream-data``) warns loudly,
  returns/writes the new data, and never edits a pin by itself --
  updating ``EXPECTED_CSV_SHA256`` stays a deliberate code change to
  be committed alongside the fixtures, parity report, and NOTICE;
* the generator's ADF reference uses statsmodels' result object
  (``result_object=True``) and emits no deprecation warning, while
  reproducing the committed ADF fixture values exactly;
* the harness documentation describes that same-change workflow.

Run with:  python3 -m pytest verification/test_fixture_hash_pins.py
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "verification" / "fixtures"
GENERATOR_PATH = ROOT / "verification" / "generate_fixtures.py"
HARNESS_DOC = ROOT / "docs" / "verification-harness.md"

ALL_DATASET_IDS = [
    "air_passengers",
    "calendar_dst_business_day",
    "mauna_loa_co2",
    "sunspots",
    "synthetic_seeded",
]
NETWORK_DATASET_IDS = ["air_passengers", "mauna_loa_co2"]
LOADER_NAMES = {
    "air_passengers": "load_air_passengers",
    "mauna_loa_co2": "load_mauna_loa",
    "sunspots": "load_sunspots",
    "synthetic_seeded": "synthetic_series",
    "calendar_dst_business_day": "calendar_dst_business_day_series",
}


def load_generator():
    spec = importlib.util.spec_from_file_location(
        "verification_generate_fixtures", GENERATOR_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generator = load_generator()


def committed_csv_bytes(dataset_id: str) -> bytes:
    return (FIXTURES_DIR / f"{dataset_id}.csv").read_bytes()


def committed_series(dataset_id: str) -> tuple[np.ndarray, np.ndarray]:
    lines = committed_csv_bytes(dataset_id).decode("utf-8").splitlines()[1:]
    rows = [line.split(",") for line in lines if line.strip()]
    timestamps = np.asarray([int(row[0]) for row in rows], dtype=np.int64)
    values = np.asarray([float(row[1]) for row in rows], dtype=float)
    return timestamps, values


def tampered_csv_bytes(dataset_id: str) -> bytes:
    """Same shape/range/continuity as committed, one value revised."""
    timestamps, values = committed_series(dataset_id)
    revised = values.copy()
    revised[0] += 1.0
    return generator.csv_bytes_for(timestamps, revised)


def tampered_hash(dataset_id: str) -> str:
    return hashlib.sha256(tampered_csv_bytes(dataset_id)).hexdigest()


def stub_loaders(monkeypatch: pytest.MonkeyPatch, tampered_id: str | None) -> None:
    """Replace the four loaders with offline committed-series loaders."""

    def make_loader(dataset_id: str):
        def load():
            timestamps, values = committed_series(dataset_id)
            if dataset_id == tampered_id:
                values = values.copy()
                values[0] += 1.0
            return timestamps, values

        return load

    for dataset_id, loader_name in LOADER_NAMES.items():
        monkeypatch.setattr(generator, loader_name, make_loader(dataset_id))


def write_sentinels(directory: Path) -> dict[Path, str]:
    directory.mkdir(parents=True, exist_ok=True)
    sentinels: dict[Path, str] = {}
    for dataset_id in ALL_DATASET_IDS:
        for suffix in ("csv", "json"):
            path = directory / f"{dataset_id}.{suffix}"
            content = f"sentinel {dataset_id}.{suffix}\n"
            path.write_text(content, encoding="utf-8")
            sentinels[path] = content
    return sentinels


def assert_sentinels_unchanged(directory: Path, sentinels: dict[Path, str]) -> None:
    assert {path.name for path in directory.iterdir()} == {
        path.name for path in sentinels
    }
    for path, content in sentinels.items():
        assert path.read_text(encoding="utf-8") == content, path.name


def test_pins_are_well_formed_and_cover_every_dataset():
    pins = generator.EXPECTED_CSV_SHA256
    assert set(pins) == set(ALL_DATASET_IDS)
    for dataset_id, pin in pins.items():
        assert len(pin) == 64 and all(char in "0123456789abcdef" for char in pin), (
            f"{dataset_id}: pin is not a SHA-256 hex digest: {pin!r}"
        )


def test_network_fetched_datasets_are_explicitly_pinned():
    assert set(generator.NETWORK_FETCHED_DATASET_IDS) == set(NETWORK_DATASET_IDS)
    assert set(generator.NETWORK_FETCHED_DATASET_IDS) <= set(
        generator.EXPECTED_CSV_SHA256
    )


@pytest.mark.parametrize("dataset_id", ALL_DATASET_IDS)
def test_pin_matches_committed_csv_and_manifest(dataset_id: str):
    pin = generator.EXPECTED_CSV_SHA256[dataset_id]
    csv_hash = hashlib.sha256(committed_csv_bytes(dataset_id)).hexdigest()
    # The pin is independent of the manifest: both must agree with
    # the committed CSV bytes, not merely with each other.
    assert csv_hash == pin, dataset_id
    manifest = json.loads((FIXTURES_DIR / f"{dataset_id}.json").read_text())
    assert manifest["dataset"]["sha256_csv"] == pin, dataset_id


@pytest.mark.parametrize("dataset_id", ALL_DATASET_IDS)
def test_csv_rendering_reproduces_committed_bytes(dataset_id: str):
    timestamps, values = committed_series(dataset_id)
    assert generator.csv_bytes_for(timestamps, values) == committed_csv_bytes(
        dataset_id
    )


def test_generator_reference_adf_uses_result_object_without_warnings():
    # Regression guard for the statsmodels 0.15 adfuller deprecation
    # at the generator site: without result_object=True the call emits
    # a FutureWarning (the plain-tuple return is removed as the
    # default in 0.16). The result-object values must reproduce the
    # committed fixture expectations exactly.
    for dataset_id in ALL_DATASET_IDS:
        fixture = json.loads((FIXTURES_DIR / f"{dataset_id}.json").read_text())
        # The calendar fixture carries no ADF case (it is not a
        # values-analytics series); skip fixtures without one.
        adf_cases = [c for c in fixture["cases"] if c["operation"] == "adf"]
        if not adf_cases:
            continue
        case = adf_cases[0]
        _, values = committed_series(dataset_id)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = generator.reference_adf(values, case["maxlag"], case["regression"])
        assert not caught, (
            dataset_id,
            [f"{w.category.__name__}: {w.message}" for w in caught],
        )
        assert result == case["expected"], dataset_id


def test_matching_pin_passes_silently(capsys: pytest.CaptureFixture):
    dataset_id = "mauna_loa_co2"
    actual = generator.verify_pinned_csv_hash(
        dataset_id, committed_csv_bytes(dataset_id)
    )
    assert actual == generator.EXPECTED_CSV_SHA256[dataset_id]
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("dataset_id", ALL_DATASET_IDS)
def test_same_shape_revision_fails_loudly(dataset_id: str):
    pin = generator.EXPECTED_CSV_SHA256[dataset_id]
    actual = tampered_hash(dataset_id)
    assert actual != pin  # the tampered series keeps shape/timestamps
    with pytest.raises(generator.PinnedHashMismatchError) as excinfo:
        generator.verify_pinned_csv_hash(dataset_id, tampered_csv_bytes(dataset_id))
    message = str(excinfo.value)
    assert isinstance(excinfo.value, ValueError)
    assert dataset_id in message
    assert pin in message
    assert actual in message
    assert "--accept-new-upstream-data" in message
    assert "NOTICE" in message and "parity report" in message


def test_accept_new_opt_in_warns_and_never_edits_the_pin(capsys: pytest.CaptureFixture):
    dataset_id = "air_passengers"
    pin_before = generator.EXPECTED_CSV_SHA256[dataset_id]
    actual = generator.verify_pinned_csv_hash(
        dataset_id,
        tampered_csv_bytes(dataset_id),
        accept_new_upstream_data=True,
    )
    assert actual == tampered_hash(dataset_id)
    assert actual != pin_before
    # Accepting new data does not rewrite the pin: that stays a
    # deliberate edit committed alongside fixtures/parity/NOTICE.
    assert generator.EXPECTED_CSV_SHA256[dataset_id] == pin_before
    err = capsys.readouterr().err
    assert "WARNING" in err and dataset_id in err and actual in err


def test_verify_all_reports_every_mismatch_at_once():
    csv_bytes = {
        dataset_id: committed_csv_bytes(dataset_id) for dataset_id in ALL_DATASET_IDS
    }
    csv_bytes["air_passengers"] = tampered_csv_bytes("air_passengers")
    csv_bytes["mauna_loa_co2"] = tampered_csv_bytes("mauna_loa_co2")
    with pytest.raises(generator.PinnedHashMismatchError) as excinfo:
        generator.verify_pinned_csv_hashes(csv_bytes)
    message = str(excinfo.value)
    for dataset_id in NETWORK_DATASET_IDS:
        assert dataset_id in message
        assert generator.EXPECTED_CSV_SHA256[dataset_id] in message
        assert tampered_hash(dataset_id) in message


def test_verify_all_accept_new_warns_per_mismatch(capsys: pytest.CaptureFixture):
    csv_bytes = {
        dataset_id: committed_csv_bytes(dataset_id) for dataset_id in ALL_DATASET_IDS
    }
    csv_bytes["sunspots"] = tampered_csv_bytes("sunspots")
    actuals = generator.verify_pinned_csv_hashes(
        csv_bytes, accept_new_upstream_data=True
    )
    assert actuals["sunspots"] == tampered_hash("sunspots")
    for dataset_id in ALL_DATASET_IDS:
        if dataset_id != "sunspots":
            assert actuals[dataset_id] == generator.EXPECTED_CSV_SHA256[dataset_id]
    assert capsys.readouterr().err.count("WARNING") == 1


def test_missing_pin_fails_unless_explicitly_accepted(capsys: pytest.CaptureFixture):
    payload = b"timestamp_ms,value\n0,1\n"
    with pytest.raises(generator.PinnedHashMismatchError) as excinfo:
        generator.verify_pinned_csv_hash("brand_new_dataset", payload)
    assert "no entry in EXPECTED_CSV_SHA256" in str(excinfo.value)
    actual = generator.verify_pinned_csv_hash(
        "brand_new_dataset", payload, accept_new_upstream_data=True
    )
    assert actual == hashlib.sha256(payload).hexdigest()
    assert "WARNING" in capsys.readouterr().err


def test_build_fixtures_overwrites_nothing_on_pin_mismatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # A revised Mauna Loa value (same shape) must abort regeneration
    # before *any* fixture file is overwritten -- including the
    # datasets whose pins still match.
    stub_loaders(monkeypatch, tampered_id="mauna_loa_co2")
    sentinels = write_sentinels(tmp_path)
    with pytest.raises(generator.PinnedHashMismatchError):
        generator.build_fixtures(tmp_path)
    assert_sentinels_unchanged(tmp_path, sentinels)


def test_cli_pin_mismatch_returns_nonzero_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
):
    stub_loaders(monkeypatch, tampered_id="air_passengers")
    sentinels = write_sentinels(tmp_path)
    exit_code = generator.main(["--output-dir", str(tmp_path)])
    assert exit_code == 1
    err = capsys.readouterr().err
    assert "air_passengers" in err
    assert "--accept-new-upstream-data" in err
    assert_sentinels_unchanged(tmp_path, sentinels)


def test_explicit_opt_in_build_writes_the_new_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture
):
    stub_loaders(monkeypatch, tampered_id="air_passengers")
    # Golden-case computation is covered by test_golden_fixtures.py;
    # stub it here to keep this wiring test fast and focused on the
    # hash gate (load -> verify pins -> write verified bytes).
    monkeypatch.setattr(generator, "success_cases", lambda *args, **kwargs: [])
    monkeypatch.setattr(generator, "forecast_cases", lambda *args, **kwargs: [])
    monkeypatch.setattr(generator, "forecast_error_cases", lambda *args, **kwargs: [])
    sentinels = write_sentinels(tmp_path)
    generator.build_fixtures(tmp_path, accept_new_upstream_data=True)
    assert "WARNING" in capsys.readouterr().err
    for dataset_id in ALL_DATASET_IDS:
        csv_bytes = (tmp_path / f"{dataset_id}.csv").read_bytes()
        csv_hash = hashlib.sha256(csv_bytes).hexdigest()
        manifest = json.loads((tmp_path / f"{dataset_id}.json").read_text())
        assert manifest["dataset"]["sha256_csv"] == csv_hash, dataset_id
        if dataset_id == "air_passengers":
            assert csv_hash == tampered_hash(dataset_id)
            assert csv_hash != generator.EXPECTED_CSV_SHA256[dataset_id]
        else:
            assert csv_hash == generator.EXPECTED_CSV_SHA256[dataset_id], dataset_id
    # Every sentinel was legitimately overwritten under the opt-in.
    for path, content in sentinels.items():
        assert path.read_text(encoding="utf-8") != content, path.name


def test_cli_help_advertises_the_explicit_opt_in(capsys: pytest.CaptureFixture):
    with pytest.raises(SystemExit) as excinfo:
        generator.main(["--help"])
    assert excinfo.value.code == 0
    help_text = capsys.readouterr().out
    assert "--accept-new-upstream-data" in help_text
    assert "EXPECTED_CSV_SHA256" in help_text


def test_full_offline_rebuild_reproduces_the_committed_fixtures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    # The whole Phase-2 pipeline (every reference computation, the
    # forecast cases and write_fixture) run offline against the
    # committed series (loaders stubbed, as above) must reproduce the
    # committed CSV bytes and JSON manifests exactly -- the one
    # difference allowed is generated_on (today's date). This is the
    # test that makes a generator regression fail in the fast suite
    # instead of surfacing only at live-network regeneration time.
    stub_loaders(monkeypatch, tampered_id=None)
    generator.build_fixtures(tmp_path)
    for dataset_id in ALL_DATASET_IDS:
        assert (tmp_path / f"{dataset_id}.csv").read_bytes() == committed_csv_bytes(
            dataset_id
        ), dataset_id
        rebuilt = json.loads((tmp_path / f"{dataset_id}.json").read_text())
        committed = json.loads((FIXTURES_DIR / f"{dataset_id}.json").read_text())
        rebuilt["dataset"].pop("generated_on")
        committed["dataset"].pop("generated_on")
        assert rebuilt == committed, dataset_id


def test_offline_loaders_match_the_committed_series():
    # The three loaders that need no network run for real here
    # (bundled statsmodels sunspots; the seeded synthetic draw; the
    # generated calendar business-day series).
    for dataset_id, loader_name in [
        ("sunspots", "load_sunspots"),
        ("synthetic_seeded", "synthetic_series"),
        ("calendar_dst_business_day", "calendar_dst_business_day_series"),
    ]:
        timestamps, values = getattr(generator, loader_name)()
        expected_ts, expected_values = committed_series(dataset_id)
        assert np.array_equal(timestamps, expected_ts), dataset_id
        assert np.array_equal(values, expected_values), dataset_id


class _StubResponse:
    """Minimal urlopen() response: a context manager yielding bytes."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_StubResponse":
        return self

    def __exit__(self, *args: object) -> Literal[False]:
        return False


def _noaa_text(values: np.ndarray) -> bytes:
    # A synthetic NOAA GML monthly file (comments, a blank line and
    # out-of-range months included) whose in-range rows are exactly
    # the committed Mauna Loa series.
    lines = [
        "# NOAA GML monthly file (offline stub)",
        "",
        "1958 12 0 300.0 0 0",
    ]
    year, month = 1959, 1
    for value in values:
        lines.append(f"{year} {month} 0 {float(value)!r} 0 0")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    lines.append("1998 1 0 999.0 0 0")
    return ("\n".join(lines) + "\n").encode()


def test_load_mauna_loa_parses_stubbed_noaa_text(
    monkeypatch: pytest.MonkeyPatch,
):
    expected_ts, expected_values = committed_series("mauna_loa_co2")
    monkeypatch.setattr(
        generator.urllib.request,
        "urlopen",
        lambda request, timeout=None: _StubResponse(_noaa_text(expected_values)),
    )
    timestamps, values = generator.load_mauna_loa()
    assert np.array_equal(timestamps, expected_ts)
    assert np.array_equal(values, expected_values)
    # A truncated upstream file fails the row-count guard loudly
    # instead of generating a short fixture.
    monkeypatch.setattr(
        generator.urllib.request,
        "urlopen",
        lambda request, timeout=None: _StubResponse(b"1959 1 0 315.0\n"),
    )
    with pytest.raises(ValueError, match="expected 468 months"):
        generator.load_mauna_loa()


def test_load_air_passengers_parses_stubbed_rdataset(
    monkeypatch: pytest.MonkeyPatch,
):
    expected_ts, expected_values = committed_series("air_passengers")

    def stub_dataset(times):
        return SimpleNamespace(
            data=pd.DataFrame({"time": times, "value": expected_values})
        )

    monthly_times = [1949.0 + index / 12 for index in range(len(expected_values))]
    monkeypatch.setattr(
        generator.sm.datasets,
        "get_rdataset",
        lambda *args, **kwargs: stub_dataset(monthly_times),
    )
    timestamps, values = generator.load_air_passengers()
    assert np.array_equal(timestamps, expected_ts)
    assert np.array_equal(values, expected_values)
    # Fractional (non-monthly) upstream times fail the loader guard.
    fractional_times = list(monthly_times)
    fractional_times[1] = 1949.0 + 1.5 / 12
    monkeypatch.setattr(
        generator.sm.datasets,
        "get_rdataset",
        lambda *args, **kwargs: stub_dataset(fractional_times),
    )
    with pytest.raises(ValueError, match="fractional times are not monthly"):
        generator.load_air_passengers()


def test_reference_edge_branches_fail_loudly():
    # require() is the generator's loud-failure primitive.
    with pytest.raises(ValueError, match="boom"):
        generator.require(False, "boom")
    timestamps, values = committed_series("synthetic_seeded")
    with pytest.raises(ValueError, match="strictly increasing"):
        generator.check_series(
            np.array([timestamps[0], timestamps[0]]), np.array([1.0, 2.0])
        )
    # Single-point / zero-lag edges the committed cases (all longer
    # series, positive lags) never take.
    assert generator.reference_largest_gap_ms(np.array([123])) == 0
    assert generator.reference_pacf(values, 0) == [1.0]
    # Unknown aggregation / selection method are explicit errors, not
    # silent defaults.
    with pytest.raises(ValueError, match="unknown aggregation"):
        generator.reference_downsample(
            timestamps,
            values,
            int(timestamps[0]),
            int(timestamps[9]) + 1,
            2000,
            "bogus",
        )
    with pytest.raises(ValueError, match="unknown selection method"):
        generator.reference_selection(values, 2, "bogus")
    # A constant rolling window has defined 0.0 slope/autocorrelation.
    rows = generator.reference_rolling_features(
        np.array([0, 1000, 2000]), np.array([7.0, 7.0, 7.0]), 10_000
    )
    assert len(rows) == 21
    assert rows[5] == 0.0 and rows[6] == 0.0
    # Count-window/EWMA reference edges (§10.7): unknown kind/mode are
    # explicit errors, and a one-sample emitted window takes the
    # defined 0.0 slope/autocorrelation fallback.
    with pytest.raises(ValueError, match="unknown rolling kind"):
        generator.reference_rolling_mean_window(values, "bogus", 3, 1)
    with pytest.raises(ValueError, match="unknown EWMA mode"):
        generator.reference_ewma(values, "bogus", 0.5, True)
    count_rows = generator.reference_rolling_features_window(
        np.array([0, 1000, 2000]),
        np.array([7.0, 8.0, 9.0]),
        "trailing_count",
        5,
        1,
    )
    assert len(count_rows) == 21
    assert count_rows[5] == 0.0 and count_rows[6] == 0.0
    # The plural verifier reports a missing pin by name too.
    with pytest.raises(
        generator.PinnedHashMismatchError, match="no entry in EXPECTED_CSV_SHA256"
    ):
        generator.verify_pinned_csv_hashes({"brand_new_dataset": b"x\n"})
    # Missing-data reference edges (§10.6): the committed cases
    # evaluate kinds only inside the observed range and always
    # over more than three observed points.
    assert generator._kind_values_on_observed(
        "nearest",
        np.array([0, 1_000]),
        np.array([0.0, 10.0]),
        np.array([2_000]),
    ) == [10.0]
    with pytest.raises(ValueError, match="unknown interpolation kind"):
        generator._kind_values_on_observed(
            "bogus", np.array([0, 1_000]), np.array([0.0, 1.0]), np.array([500])
        )
    assert generator._reference_cubic_spline_values(
        np.array([0, 1_000]), np.array([0.0, 2.0]), np.array([500])
    ) == [1.0]
    assert generator._reference_cubic_spline_values(
        np.array([0, 1_000, 2_000]),
        np.array([0.0, 1.0, 4.0]),
        np.array([500]),
    ) == [0.25]
    # The alignment reference's error policy fails loudly on a
    # missing row instead of returning a partial frame.
    with pytest.raises(AssertionError, match="missing sample"):
        generator.reference_aligned_rows(
            [pd.Series([1.0], index=[0])], [0, 1_000], "error"
        )
    # Naive ISO text is read as UTC by the reference parser.
    assert generator.reference_iso_epoch_ms("2024-01-01") == generator.epoch_ms(
        2024, 1, 1
    )


def test_write_fixture_without_preverified_bytes(tmp_path: Path):
    # Direct callers (build_fixtures passes pre-verified bytes) render
    # the CSV themselves; the bytes written are still the pinned ones.
    timestamps, values = committed_series("synthetic_seeded")
    generator.write_fixture(
        tmp_path,
        {
            "id": "synthetic_seeded",
            "title": "write_fixture stub dataset",
            "description": "Minimal dataset for the render-it-yourself path.",
            "units": "arbitrary units",
            "frequency": "irregular (seeded)",
            "period": "stub",
            "timestamp_rule": "stub",
            "seed": generator.SEED,
            "source": {"name": "stub", "url": "stub", "citation": "stub"},
            "licence": "stub",
            "retrieved_via": "stub",
            "cases": [],
        },
        timestamps,
        values,
    )
    assert (tmp_path / "synthetic_seeded.csv").read_bytes() == committed_csv_bytes(
        "synthetic_seeded"
    )


def test_cli_success_returns_zero(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    stub_loaders(monkeypatch, tampered_id=None)
    monkeypatch.setattr(generator, "success_cases", lambda *a, **k: [])
    monkeypatch.setattr(generator, "forecast_cases", lambda *a, **k: [])
    monkeypatch.setattr(generator, "forecast_error_cases", lambda *a, **k: [])
    assert generator.main(["--output-dir", str(tmp_path)]) == 0
    for dataset_id in ALL_DATASET_IDS:
        assert (tmp_path / f"{dataset_id}.csv").is_file(), dataset_id


def test_generator_runs_as_a_script_for_help():
    # The __main__ entry point (manual regeneration) at least starts
    # and advertises the opt-in; the live run itself stays manual.
    result = subprocess.run(  # noqa: S603 - test runs sys.executable on the generator script with a fixed argv list; no shell
        [sys.executable, str(GENERATOR_PATH), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--accept-new-upstream-data" in result.stdout


def test_harness_docs_describe_the_pin_opt_in_workflow():
    text = " ".join(HARNESS_DOC.read_text().split())
    for phrase in [
        "EXPECTED_CSV_SHA256",
        "--accept-new-upstream-data",
        "before any fixture file is overwritten",
        "docs/parity-report.json",
        "NOTICE",
        "demo/air_passengers.csv",
    ]:
        assert phrase in text, f"verification-harness.md missing: {phrase!r}"
    readme = " ".join((ROOT / "README.md").read_text().split())
    assert "--accept-new-upstream-data" in readme
    assert "EXPECTED_CSV_SHA256" in readme
