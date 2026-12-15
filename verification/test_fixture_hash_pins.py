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
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "verification" / "fixtures"
GENERATOR_PATH = ROOT / "verification" / "generate_fixtures.py"
HARNESS_DOC = ROOT / "docs" / "verification-harness.md"

ALL_DATASET_IDS = ["air_passengers", "mauna_loa_co2", "sunspots", "synthetic_seeded"]
NETWORK_DATASET_IDS = ["air_passengers", "mauna_loa_co2"]
LOADER_NAMES = {
    "air_passengers": "load_air_passengers",
    "mauna_loa_co2": "load_mauna_loa",
    "sunspots": "load_sunspots",
    "synthetic_seeded": "synthetic_series",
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
        case = next(c for c in fixture["cases"] if c["operation"] == "adf")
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
