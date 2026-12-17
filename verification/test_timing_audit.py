"""Static checks for the manual timing-baseline audit.

The audit itself (``verification/timing_audit.py`` +
``examples/node_timing.cjs``) is a manual, local-only command: it
measures the work-budgeted exports natively (release build of the
ignored ``scale_timing_report`` test) and in Node WASM, and is
deliberately not a hook or gate. These tests stay fast and
offline, like ``test_coverage_audit.py`` (the Rust counterpart):
they exercise the median/validation/compare logic and the
runner subprocess handling with subprocesses stubbed, run the
Node script against a stub package, and pin the recorded
baseline (``docs/timing-baseline.json``), the generated report
(``docs/timing-report.md``) and the documented commands to each
other. They never measure wall-clock time and never sleep. Run
with: python3 -m pytest verification/test_timing_audit.py
"""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "verification" / "timing_audit.py"
BASELINE_PATH = ROOT / "docs" / "timing-baseline.json"
REPORT_PATH = ROOT / "docs" / "timing-report.md"
NODE_SCRIPT = ROOT / "examples" / "node_timing.cjs"
README = ROOT / "README.md"
HARNESS_DOC = ROOT / "docs" / "verification-harness.md"
API_REFERENCE = ROOT / "docs" / "api-reference.md"
LIB_RS = ROOT / "src" / "lib.rs"
WASM_TESTS = ROOT / "src" / "wasm_tests.rs"
CONFIG = (ROOT / ".pre-commit-config.yaml").read_text()

# The deterministic native shapes of scale_timing_report, sorted
# as validate_document sorts them. Pinning the exact list means a
# shape added/renamed in the Rust test fails here until the
# baseline is re-recorded in the same change.
EXPECTED_NATIVE_LABELS = [
    "ar_forecast_series n=1200 order=100 horizon=100 (QR in budget)",
    "ar_forecast_series n=300 order=100 horizon=1000000 (over budget)",
    "augmented_dickey_fuller_series n=1201 lag=200 (QR over budget)",
    "augmented_dickey_fuller_series n=2000 lag=100 (QR in budget)",
    "autocorrelation_series n=100000 lag=1000 (FFT path)",
    "dominant_fft_series n=1000",
    "dominant_fft_series n=100007",
    "dominant_fft_series n=262144",
    "dominant_fft_series n=8000",
    "feature_selection_series mutual_info rows=1600 cols=2",
    "feature_selection_series mutual_info rows=4000 cols=2",
    "holt_forecast n=2000",
    "holt_forecast n=444",
    "holt_forecast n=5000",
    "holt_winters_forecast n=2000 period=12",
    "holt_winters_forecast n=444 period=12",
    "holt_winters_forecast n=5000 period=12",
    "partial_autocorrelation_series n=100000 lag=1000 (FFT path)",
    "rolling_features_series n=100000 window=100 samples (16M budget)",
    "rolling_features_series n=4000 full-length window",
    "rolling_mean_series n=100000 window=100 samples (16M budget)",
    "rolling_mean_series n=4000 full-length window",
    "rolling_std_series n=100000 window=100 samples (16M budget)",
    "rolling_std_series n=4000 full-length window",
    "seasonal_decompose_series n=20000 period=1000",
    "ses_forecast n=2000",
    "ses_forecast n=444",
    "ses_forecast n=5000",
    "stl_decompose_series n=20000 period=1000",
]

# The Node WASM subset tabulated in docs/api-reference.md section
# 2.6 (the FFT @100,000 row is the native n=100007 shape).
EXPECTED_NODE_LABELS = [
    "dominant_fft_series n=100007",
    "dominant_fft_series n=8000",
    "feature_selection_series mutual_info rows=1600 cols=2",
    "feature_selection_series mutual_info rows=4000 cols=2",
    "holt_winters_forecast n=2000 period=12",
    "holt_winters_forecast n=444 period=12",
    "rolling_features_series n=100000 window=100 samples (16M budget)",
    "rolling_features_series n=4000 full-length window",
]

OVER_BUDGET_LABELS = [
    "ar_forecast_series n=300 order=100 horizon=1000000 (over budget)",
    "augmented_dickey_fuller_series n=1201 lag=200 (QR over budget)",
]


def load_audit():
    spec = importlib.util.spec_from_file_location("timing_audit", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = load_audit()
BASELINE = json.loads(BASELINE_PATH.read_text())
REPORT = REPORT_PATH.read_text()


def _result(
    target="native",
    label="shape_a",
    median=10.0,
    outcome="ok",
    error=None,
    repetitions=3,
    runs=None,
):
    if runs is None:
        runs = [median] * repetitions
    runs = list(runs)
    try:
        median_value = audit.median_ms(runs)
    except (audit.TimingFailure, OverflowError):
        # Malformed-run cases: the entry only has to reach
        # validate_result, which rejects the runs themselves.
        median_value = 1.0
    return {
        "target": target,
        "label": label,
        "outcome": outcome,
        "error": error,
        "repetitions": repetitions,
        "runs_ms": runs,
        "median_ms": median_value,
    }


def _doc(results, **overrides):
    document = {
        "schema_version": 1,
        "command": audit.AUDIT_COMMAND,
        "repetitions": results[0]["repetitions"] if results else 3,
        "thresholds": {"factor": 2.0, "absolute_floor_ms": 25.0},
        "rustc_version": "rustc 1.100.1 (fake)",
        "node_version": "20.19.2",
        "targets": sorted({item["target"] for item in results}),
        "results": results,
    }
    document.update(overrides)
    return document


def test_median_ms_odd_even_and_empty():
    assert audit.median_ms([3.0]) == 3.0
    assert audit.median_ms([5.0, 1.0, 3.0]) == 3.0
    assert audit.median_ms([4.0, 1.0, 3.0, 2.0]) == 2.5
    assert audit.median_ms([0.0000004, 0.0000006]) == 0.0
    with pytest.raises(audit.TimingFailure, match="empty"):
        audit.median_ms([])


def test_parse_native_timing_lines_extracts_only_prefixed_json():
    good = _result(repetitions=1, runs=[1.5])
    text = "\n".join(
        [
            "cargo chatter",
            "scale_timing shape_a: OK in 1.5 ms (median of 1 runs)",
            "timing_audit_json: " + json.dumps(good),
            "test result: ok",
        ]
    )
    assert audit.parse_native_timing_lines(text) == [good]
    assert audit.parse_native_timing_lines("no lines here\n") == []


def test_parse_native_timing_lines_rejects_malformed_payloads():
    with pytest.raises(audit.TimingFailure, match="malformed.*invalid JSON"):
        audit.parse_native_timing_lines("timing_audit_json: {not json}\n")
    wrong_target = _result(target="node_wasm", repetitions=1, runs=[1.0])
    with pytest.raises(audit.TimingFailure, match="must be 'native'"):
        audit.parse_native_timing_lines(
            "timing_audit_json: " + json.dumps(wrong_target) + "\n"
        )
    with pytest.raises(audit.TimingFailure, match="malformed"):
        audit.parse_native_timing_lines("timing_audit_json: [1, 2]\n")


@pytest.mark.parametrize(
    "entry,phrase",
    [
        ([], "expected an object"),
        (_result(target="wasm"), "'target' must be one of"),
        (_result(label=""), "'label' must be a non-empty string"),
        (_result(outcome="timeout"), "'outcome' must be one of"),
        (_result(error="boom"), "outcome 'ok' must record error null"),
        (_result(outcome="err", error=None), "outcome 'err' must record"),
        (_result(outcome="err", error=""), "outcome 'err' must record"),
        (_result(repetitions=0, runs=[1.0]), "'repetitions' must be a positive int"),
        (_result(repetitions=True, runs=[1.0]), "'repetitions' must be a positive int"),
        (_result(runs=[]), "'runs_ms' must be a non-empty list"),
        (_result(runs=[1.0, -1.0, 1.0]), "finite numbers >= 0"),
        (_result(runs=[1.0, True, 1.0]), "finite numbers >= 0"),
        (_result(runs=[1.0, float("inf"), 1.0]), "finite numbers >= 0"),
        (_result(runs=[1.0, 1.0]), "2 runs recorded for 3 repetitions"),
    ],
)
def test_validate_result_rejects_malformed_entries(entry, phrase):
    with pytest.raises(audit.TimingFailure, match="malformed") as exc:
        audit.validate_result(entry, "test context")
    assert phrase in str(exc.value), entry


def test_validate_result_rejects_a_median_that_is_not_the_median():
    entry = _result(runs=[1.0, 2.0, 100.0])
    entry["median_ms"] = 100.0
    with pytest.raises(audit.TimingFailure, match="not the median of its runs"):
        audit.validate_result(entry, "test context")


def test_validate_document_sorts_and_fills_threshold_defaults():
    doc = _doc([_result(label="b_shape"), _result(label="a_shape")])
    del doc["thresholds"]
    validated = audit.validate_document(doc, "test")
    assert [item["label"] for item in validated["results"]] == ["a_shape", "b_shape"]
    assert validated["thresholds"] == {"factor": 2.0, "absolute_floor_ms": 25.0}
    assert validated["targets"] == ["native"]


@pytest.mark.parametrize(
    "document,phrase",
    [
        ([], "expected a JSON object"),
        ({"results": []}, "'results' must be a non-empty list"),
        (_doc([_result()], schema_version=2), "unsupported schema_version"),
        (_doc([_result(), _result()]), "duplicate (target, label)"),
        (_doc([_result()], repetitions=5), "does not match the results"),
        (
            _doc([_result()], targets=["node_wasm"]),
            "does not match the measured targets",
        ),
        (_doc([_result()], thresholds={"factor": 0.5}), "'factor' must be >= 1"),
        (_doc([_result()], thresholds={"absolute_floor_ms": -1}), "must be >= 0"),
        (_doc([_result()], thresholds={"factor": "2"}), "must be a finite number"),
        (_doc([_result()], thresholds={"factor": True}), "must be a finite number"),
    ],
)
def test_validate_document_rejects_malformed_documents(document, phrase):
    with pytest.raises(audit.TimingFailure, match="malformed") as exc:
        audit.validate_document(document, "test")
    assert phrase in str(exc.value), document


def test_find_regressions_factor_plus_floor_both_required():
    baseline = {
        "results": [
            _result(label="big_shape", median=100.0),
            _result(label="small_shape", median=1.0),
            _result(label="steady_shape", median=100.0),
        ]
    }
    # 1.9x on the big shape: below the factor, no regression.
    # 100x on the small shape but +99 ms over a 1 ms baseline is
    # *above* the 25 ms floor... use +20 ms instead: 21x and only
    # +20 ms fails the floor half, so no regression either.
    current = {
        "results": [
            _result(label="big_shape", median=190.0),
            _result(label="small_shape", median=21.0),
            _result(label="steady_shape", median=100.0),
        ]
    }
    assert audit.find_regressions(current, baseline) == []
    # Past both halves on the big shape (3x, +200 ms): regression.
    current["results"][0] = _result(label="big_shape", median=300.0)
    regressions = audit.find_regressions(current, baseline)
    assert len(regressions) == 1
    assert "native big_shape" in regressions[0]
    assert "300.000000 ms" in regressions[0]
    assert "100.000000 ms" in regressions[0]
    assert "3.00x" in regressions[0]


def test_find_regressions_outcome_flip_and_missing_shapes():
    baseline = {
        "results": [
            _result(label="flips_to_err"),
            _result(label="flips_to_ok", outcome="err", error="too much work"),
            _result(label="only_in_baseline"),
        ]
    }
    current = {
        "results": [
            _result(label="flips_to_err", outcome="err", error="too much work"),
            _result(label="flips_to_ok", median=0.001),
            _result(label="only_in_current"),
        ]
    }
    regressions = audit.find_regressions(current, baseline)
    joined = "\n".join(regressions)
    assert "flips_to_err: outcome changed ok -> err" in joined
    assert "flips_to_ok: outcome changed err -> ok" in joined
    assert "only_in_baseline: shape missing from the current run" in joined
    assert "only_in_current: shape missing from the baseline" in joined
    # Identical documents never regress.
    assert audit.find_regressions(current, current) == []


def test_find_regressions_threshold_overrides_and_baseline_thresholds():
    baseline = _doc(
        [_result(label="shape_a", median=100.0)],
        thresholds={"factor": 10.0, "absolute_floor_ms": 500.0},
    )
    current = _doc([_result(label="shape_a", median=300.0)])
    # The baseline's generous recorded thresholds govern by default.
    assert audit.find_regressions(current, baseline) == []
    # Explicit overrides win on both halves.
    flagged = audit.find_regressions(current, baseline, factor=2.0, floor_ms=25.0)
    assert len(flagged) == 1 and "shape_a" in flagged[0]
    # A factor below 1 is malformed, never a silent pass.
    with pytest.raises(audit.TimingFailure, match="factor"):
        audit.find_regressions(current, baseline, factor=0.5)
    with pytest.raises(audit.TimingFailure, match="malformed"):
        audit.find_regressions([], baseline)
    with pytest.raises(audit.TimingFailure, match="malformed"):
        audit.find_regressions(current, {"results": [{"target": "native"}]})


def test_render_markdown_is_deterministic_and_complete():
    doc = _doc([_result(label="shape_a", median=12.5)])
    rendered = audit.render_markdown(doc)
    assert rendered == audit.render_markdown(
        _doc([_result(label="shape_a", median=12.5)])
    )
    for phrase in [
        "# Timing-baseline audit",
        "python3 verification/timing_audit.py --compare docs/timing-baseline.json",
        "wasm-pack build --release --locked --target nodejs --out-dir pkg",
        "examples/node_timing.cjs",
        "Not recorded in this baseline.",
        "`shape_a` | ok | 12.500000 |",
        "factor: 2x",
        "more than 25 ms",
        "**not** a gate",
    ]:
        assert phrase in rendered, phrase


def test_baseline_is_internally_consistent_and_matches_the_shapes():
    assert BASELINE["schema_version"] == audit.BASELINE_SCHEMA_VERSION == 1
    assert BASELINE["command"] == "python3 verification/timing_audit.py"
    assert BASELINE["repetitions"] == audit.DEFAULT_REPETITIONS == 5
    assert BASELINE["thresholds"] == {
        "factor": audit.DEFAULT_FACTOR,
        "absolute_floor_ms": audit.DEFAULT_ABSOLUTE_FLOOR_MS,
    }
    assert BASELINE["thresholds"] == {"factor": 2.0, "absolute_floor_ms": 25.0}
    assert BASELINE["rustc_version"].startswith("rustc 1.100.1")
    assert int(BASELINE["node_version"].split(".")[0]) >= 20
    assert BASELINE["targets"] == ["native", "node_wasm"]

    validated = audit.validate_document(BASELINE, "baseline")
    assert validated["results"] == BASELINE["results"]
    by_target = {
        target: [
            item["label"] for item in validated["results"] if item["target"] == target
        ]
        for target in ("native", "node_wasm")
    }
    assert by_target["native"] == EXPECTED_NATIVE_LABELS
    assert by_target["node_wasm"] == EXPECTED_NODE_LABELS
    for item in validated["results"]:
        assert item["repetitions"] == BASELINE["repetitions"]
        assert len(item["runs_ms"]) == item["repetitions"]
        assert item["median_ms"] == audit.median_ms(item["runs_ms"])
        if item["label"] in OVER_BUDGET_LABELS:
            assert item["target"] == "native"
            assert item["outcome"] == "err"
            assert "too much work" in item["error"]
        else:
            assert item["outcome"] == "ok", item
            assert item["error"] is None


def test_shapes_mirror_the_rust_test_and_the_node_script():
    rust = WASM_TESTS.read_text()
    for phrase in [
        "TIMING_AUDIT_REPETITIONS",
        "timing_audit_json:",
        "scale_timing_report",
        "0.017",
        "n=1201 lag=200 (QR over budget)",
        "order=100 horizon=1000000 (over budget)",
    ]:
        assert phrase in rust, f"src/wasm_tests.rs missing: {phrase!r}"
    node = NODE_SCRIPT.read_text()
    for phrase in [
        "performance.now()",
        "median",
        "--repetitions",
        "0.017",
        "0.031",
        "dominant_fft_series",
        "rolling_features_series",
        "feature_selection_series",
        "holt_winters_forecast_series",
        "wasm-pack build --release --locked --target nodejs --out-dir pkg",
    ]:
        assert phrase in node, f"examples/node_timing.cjs missing: {phrase!r}"
    # The Node labels are built from the same templates/shapes in
    # the script (loop variables for the n/rows axes).
    for fragment in [
        "`dominant_fft_series n=${n}`",
        "rolling_features_series n=4000 full-length window",
        "rolling_features_series n=100000 window=100 samples (16M budget)",
        "`feature_selection_series mutual_info rows=${rows} cols=2`",
        "`holt_winters_forecast n=${n} period=12`",
        "[8000, 100007]",
        "[1600, 4000]",
        "[444, 2000]",
    ]:
        assert fragment in node, f"node_timing.cjs missing: {fragment!r}"


def test_report_is_the_rendered_baseline():
    assert REPORT == audit.render_markdown(BASELINE)
    for item in BASELINE["results"]:
        assert item["label"] in REPORT
        assert f"{item['median_ms']:.6f}" in REPORT
    for phrase in [
        "python3 verification/timing_audit.py --compare docs/timing-baseline.json",
        "python3 verification/timing_audit.py --json-out docs/timing-baseline.json --md-out docs/timing-report.md",
        "wasm-pack build --release --locked --target nodejs --out-dir pkg",
        "examples/node_timing.cjs",
        "scale_timing_report",
        "median of 5",
        "2x",
        "25 ms",
        "not** a gate",
    ]:
        assert phrase in REPORT, f"timing report missing: {phrase!r}"


def test_timing_audit_is_manual_only_not_a_hook():
    assert "timing_audit" not in CONFIG
    assert "node_timing" not in CONFIG
    # The sole workflow (pages.yml) builds site/ (site-test-gated) and deploys it.
    pages = (ROOT / ".github" / "workflows" / "pages.yml").read_text()
    assert "timing_audit" not in pages and "node_timing" not in pages
    for path, phrases in [
        (
            README,
            [
                "verification/timing_audit.py",
                "docs/timing-report.md",
                "docs/timing-baseline.json",
                "examples/node_timing.cjs",
            ],
        ),
        (
            HARNESS_DOC,
            [
                "verification/timing_audit.py",
                "docs/timing-report.md",
                "docs/timing-baseline.json",
                "test_timing_audit.py",
            ],
        ),
        (
            API_REFERENCE,
            [
                "verification/timing_audit.py",
                "docs/timing-baseline.json",
                "examples/node_timing.cjs",
            ],
        ),
    ]:
        text = path.read_text()
        for phrase in phrases:
            assert phrase in text, f"{path} missing: {phrase!r}"
    crate_docs = LIB_RS.read_text().split("\nmod error;", 1)[0]
    assert "docs/timing-report.md" in crate_docs


def _fake_result(returncode=0, stdout="", stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def test_parse_and_require_node_version(monkeypatch):
    assert audit.parse_node_version("v20.19.2\n") == "20.19.2"
    with pytest.raises(audit.TimingFailure, match="could not parse"):
        audit.parse_node_version("no version here")

    def fake_run_factory(returncode=0, stdout="", stderr="", raises=None):
        def fake_run(command, **kwargs):
            assert command[1] == "--version"
            if raises is not None:
                raise raises
            return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

        return fake_run

    monkeypatch.setattr(audit.shutil, "which", lambda _name: "/fake/node")
    monkeypatch.setattr(audit.subprocess, "run", fake_run_factory(stdout="v22.5.1\n"))
    path, version = audit.require_node()
    assert (str(path), version) == ("/fake/node", "22.5.1")

    monkeypatch.setattr(audit.shutil, "which", lambda _name: None)
    with pytest.raises(audit.TimingFailure, match="not found on PATH"):
        audit.require_node()

    monkeypatch.setattr(audit.shutil, "which", lambda _name: "/fake/node")
    monkeypatch.setattr(audit.subprocess, "run", fake_run_factory(stdout="v18.19.0\n"))
    with pytest.raises(audit.TimingFailure, match="Node >= 20"):
        audit.require_node()

    monkeypatch.setattr(
        audit.subprocess,
        "run",
        fake_run_factory(returncode=2, stdout="", stderr="boom"),
    )
    with pytest.raises(audit.TimingFailure, match="exit code 2"):
        audit.require_node()


def _native_line(repetitions=3):
    entry = _result(repetitions=repetitions, runs=[1.0] * repetitions)
    return "timing_audit_json: " + json.dumps(entry) + "\n"


def test_run_native_timings_success_and_command(monkeypatch, tmp_path):
    seen_commands: list[list[str]] = []
    seen_env: dict[str, str] = {}

    def fake_run_checked(command, root, label, env=None):
        seen_commands.append(list(command))
        seen_env.update(env or {})
        return _fake_result(stdout="", stderr=_native_line())

    monkeypatch.setattr(audit, "_run_checked", fake_run_checked)
    monkeypatch.setattr(audit.shutil, "which", lambda _name: "/fake/cargo")
    results = audit.run_native_timings(tmp_path, tmp_path / "work", 3)
    assert results == [_result(repetitions=3, runs=[1.0, 1.0, 1.0])]
    assert seen_commands == [
        [
            "cargo",
            "test",
            "--release",
            "--locked",
            "scale_timing_report",
            "--",
            "--ignored",
            "--nocapture",
        ]
    ]
    assert seen_env["TIMING_AUDIT_REPETITIONS"] == "3"
    assert (tmp_path / "work" / "native-timing-output.txt").is_file()


def test_run_native_timings_failure_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(audit.shutil, "which", lambda _name: None)
    with pytest.raises(audit.TimingFailure, match="cargo not found"):
        audit.run_native_timings(tmp_path, tmp_path / "work", 3)

    monkeypatch.setattr(audit.shutil, "which", lambda _name: "/fake/cargo")
    monkeypatch.setattr(
        audit,
        "_run_checked",
        lambda *a, **k: _fake_result(returncode=101, stdout="", stderr="cargo boom\n"),
    )
    with pytest.raises(audit.TimingFailure, match="failed with exit code 101"):
        audit.run_native_timings(tmp_path, tmp_path / "work", 3)

    monkeypatch.setattr(
        audit,
        "_run_checked",
        lambda *a, **k: _fake_result(stdout="scale_timing only\n", stderr=""),
    )
    with pytest.raises(audit.TimingFailure, match="no timing_audit_json lines"):
        audit.run_native_timings(tmp_path, tmp_path / "work", 3)

    monkeypatch.setattr(
        audit,
        "_run_checked",
        lambda *a, **k: _fake_result(stderr=_native_line(repetitions=1)),
    )
    with pytest.raises(audit.TimingFailure, match="TIMING_AUDIT_REPETITIONS"):
        audit.run_native_timings(tmp_path, tmp_path / "work", 3)


def test_run_node_timings_success_and_missing_package(monkeypatch, tmp_path):
    root = tmp_path / "repo"
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "time_series_wasm_v3.js").write_text("stub\n")
    (pkg / "time_series_wasm_v3_bg.wasm").write_bytes(b"\x00\x01")
    monkeypatch.setattr(audit, "require_node", lambda: (Path("/fake/node"), "20.19.2"))
    entry = _result(target="node_wasm", repetitions=3, runs=[2.0, 2.0, 2.0])
    seen = {}

    def fake_run_checked(command, _root, _label, env=None):
        seen["command"] = list(command)
        out = Path(command[3].split("=", 1)[1])
        out.write_text(json.dumps({"results": [entry]}))
        return _fake_result(stdout="node_timing shape_a: OK\n")

    monkeypatch.setattr(audit, "_run_checked", fake_run_checked)
    results, version = audit.run_node_timings(root, tmp_path / "work", 3)
    assert version == "20.19.2"
    assert results == [entry]
    assert seen["command"][1] == "examples/node_timing.cjs"
    assert "--repetitions=3" in seen["command"]

    (pkg / "time_series_wasm_v3_bg.wasm").unlink()
    with pytest.raises(audit.TimingFailure, match="build it first"):
        audit.run_node_timings(root, tmp_path / "work", 3)


def test_run_timings_merges_targets_and_clears_workdir(monkeypatch, tmp_path):
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "stale.txt").write_text("stale")
    monkeypatch.setattr(audit, "rustc_version", lambda: "rustc 1.100.1 (fake)")
    monkeypatch.setattr(
        audit,
        "run_native_timings",
        lambda root, work, reps: [_result(repetitions=reps, runs=[1.0] * reps)],
    )
    monkeypatch.setattr(
        audit,
        "run_node_timings",
        lambda root, work, reps: (
            [_result(target="node_wasm", repetitions=reps, runs=[2.0] * reps)],
            "20.19.2",
        ),
    )
    current = audit.run_timings(tmp_path, workdir, repetitions=3)
    assert current["targets"] == ["native", "node_wasm"]
    assert len(current["results"]) == 2
    assert not (workdir / "stale.txt").exists()
    with pytest.raises(audit.TimingFailure, match="no timing target"):
        audit.run_timings(tmp_path, workdir, include_native=False, include_node=False)
    with pytest.raises(audit.TimingFailure, match="positive int"):
        audit.run_timings(tmp_path, workdir, repetitions=0)


def _stub_pkg(tmp_path: Path, failing: bool = False) -> Path:
    pkg = tmp_path / "stubpkg"
    pkg.mkdir(parents=True)
    failing_line = (
        "if (Array.isArray(ts) && ts.length === 8000) "
        "throw '[TOO_MUCH_WORK] stub reject';\n      "
        if failing
        else ""
    )
    (pkg / "time_series_wasm_v3.js").write_text(
        '"use strict";\n'
        "module.exports = {\n"
        "  dominant_fft_series: (ts, vs) => {\n"
        f"      {failing_line}return [ts.length, vs.length];\n"
        "  },\n"
        "  rolling_features_series: (ts, vs) => [ts.length, vs.length],\n"
        "  feature_selection_series: (f, t) => [f.length, t.length],\n"
        "  holt_winters_forecast_series: (ts, vs) => [ts.length, vs.length],\n"
        "};\n"
    )
    return pkg / "time_series_wasm_v3.js"


def _run_node_script(*args: str):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not on PATH")
    assert node is not None
    return subprocess.run(  # noqa: S603 - test runs the harness Node script with a fixed argv list; no shell
        [node, str(NODE_SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_node_script_syntax_help_and_bad_repetitions():
    result = _run_node_script("--help")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--repetitions" in result.stdout
    bad = _run_node_script("--repetitions=0")
    assert bad.returncode == 2
    assert "positive integer" in bad.stderr


def test_node_script_median_of_k_against_a_stub_package(tmp_path):
    pkg_js = _stub_pkg(tmp_path)
    out = tmp_path / "nested" / "node.json"
    result = _run_node_script(f"--pkg={pkg_js}", "--repetitions=3", f"--json-out={out}")
    assert result.returncode == 0, result.stdout + result.stderr
    document = json.loads(out.read_text())
    assert document["target"] == "node_wasm"
    assert document["repetitions"] == 3
    labels = [item["label"] for item in document["results"]]
    assert labels == [
        "dominant_fft_series n=8000",
        "dominant_fft_series n=100007",
        "rolling_features_series n=4000 full-length window",
        "rolling_features_series n=100000 window=100 samples (16M budget)",
        "feature_selection_series mutual_info rows=1600 cols=2",
        "feature_selection_series mutual_info rows=4000 cols=2",
        "holt_winters_forecast n=444 period=12",
        "holt_winters_forecast n=2000 period=12",
    ]
    for item in document["results"]:
        assert item["outcome"] == "ok"
        assert item["error"] is None
        assert len(item["runs_ms"]) == 3
        assert item["median_ms"] == audit.median_ms(item["runs_ms"])
        assert audit.validate_result(item, "node stub") == item


def test_node_script_records_a_throwing_shape_as_err(tmp_path):
    pkg_js = _stub_pkg(tmp_path, failing=True)
    out = tmp_path / "node.json"
    result = _run_node_script(f"--pkg={pkg_js}", "--repetitions=2", f"--json-out={out}")
    assert result.returncode == 0, result.stdout + result.stderr
    by_label = {item["label"]: item for item in json.loads(out.read_text())["results"]}
    rejected = by_label["dominant_fft_series n=8000"]
    assert rejected["outcome"] == "err"
    assert "TOO_MUCH_WORK" in rejected["error"]
    assert by_label["dominant_fft_series n=100007"]["outcome"] == "ok"


def _set_main_argv(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["timing_audit.py", *args])


def _sample_current(median=100.0):
    return _doc([_result(label="shape_a", median=median)])


def test_main_failure_and_success_paths(monkeypatch, tmp_path, capsys):
    def raising_run(root, workdir, **kwargs):
        raise audit.TimingFailure("boom")

    monkeypatch.setattr(audit, "run_timings", raising_run)
    _set_main_argv(monkeypatch, "--root", str(tmp_path))
    assert audit.main() == 1
    assert "timing audit: FAILED: boom" in capsys.readouterr().err

    monkeypatch.setattr(
        audit, "run_timings", lambda root, workdir, **kwargs: _sample_current()
    )
    _set_main_argv(monkeypatch, "--root", str(tmp_path), "--workdir", "rel-work")
    assert audit.main() == 0
    out = capsys.readouterr().out
    assert "native shape_a: ok median 100.000000 ms" in out
    assert "timing audit: OK (manual audit only" in out


def test_main_json_md_out_and_compare_paths(monkeypatch, tmp_path, capsys):
    current = _sample_current()
    monkeypatch.setattr(audit, "run_timings", lambda root, workdir, **kwargs: current)
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(_doc([_result(label="shape_a", median=10.0)])))

    _set_main_argv(
        monkeypatch,
        "--root",
        str(tmp_path),
        "--json-out",
        "out.json",
        "--md-out",
        "out.md",
        "--compare",
        str(baseline_path),
    )
    # 100 ms vs a 10 ms baseline is 10x and +90 ms: past both halves.
    assert audit.main() == 1
    err = capsys.readouterr().err
    assert "regressions vs baseline.json" in err
    assert "native shape_a" in err
    assert json.loads((tmp_path / "out.json").read_text()) == current
    assert (tmp_path / "out.md").read_text() == audit.render_markdown(current)

    baseline_path.write_text(json.dumps(current))
    _set_main_argv(
        monkeypatch, "--root", str(tmp_path), "--compare", str(baseline_path)
    )
    assert audit.main() == 0
    assert "no regressions vs baseline.json" in capsys.readouterr().out

    _set_main_argv(
        monkeypatch,
        "--root",
        str(tmp_path),
        "--compare",
        str(tmp_path / "absent.json"),
    )
    assert audit.main() == 1
    assert "cannot read baseline" in capsys.readouterr().err


def test_main_compare_rejects_malformed_baseline_shapes(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        audit, "run_timings", lambda root, workdir, **kwargs: _sample_current()
    )
    baseline_path = tmp_path / "baseline.json"
    for text, phrase in [
        ("[]", "cannot compare against baseline"),
        ('{"results": [{"target": "native"}]}', "malformed"),
        ('{"results": {"shape_a": {}}}', "malformed"),
        ("{not json", "cannot read baseline"),
    ]:
        baseline_path.write_text(text)
        _set_main_argv(
            monkeypatch, "--root", str(tmp_path), "--compare", str(baseline_path)
        )
        assert audit.main() == 1, text
        err = capsys.readouterr().err
        assert phrase in err, text
        assert "Traceback" not in err, text

    baseline_path.write_text(json.dumps(_sample_current()))
    _set_main_argv(
        monkeypatch,
        "--root",
        str(tmp_path),
        "--compare",
        str(baseline_path),
        "--factor",
        "0.5",
    )
    assert audit.main() == 1
    assert "cannot compare against baseline" in capsys.readouterr().err


def test_main_rejects_skipping_both_targets(monkeypatch, tmp_path):
    _set_main_argv(
        monkeypatch,
        "--root",
        str(tmp_path),
        "--skip-native",
        "--skip-node",
    )
    with pytest.raises(SystemExit) as exc:
        audit.main()
    assert exc.value.code == 2


def test_timing_audit_runs_as_a_script_for_help():
    result = subprocess.run(  # noqa: S603 - test runs sys.executable on the audit script with a fixed argv list; no shell
        [sys.executable, str(SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--compare" in result.stdout
    assert "--json-out" in result.stdout
    assert "--md-out" in result.stdout


def test_script_documents_the_manual_median_method():
    script = SCRIPT_PATH.read_text()
    for phrase in [
        "manual, local-only",
        "never",
        "scale_timing_report",
        "timing_audit_json",
        "TIMING_AUDIT_REPETITIONS",
        "node_timing.cjs",
        "performance.now()",
        "median",
        "factor-plus-absolute-floor",
        "docs/timing-baseline.json",
        "docs/timing-report.md",
        "wasm-pack build --release --locked --target nodejs --out-dir pkg",
    ]:
        assert phrase in script, f"timing_audit.py missing: {phrase!r}"
    assert (ROOT / audit.NODE_SCRIPT).is_file()
