"""Static checks for the Python line-coverage audit of the gate scripts.

The audit itself (``verification/python_coverage_audit.py``) is a
manual, local-only command: it runs the offline pytest suite that
exercises the four non-test gate scripts under a pinned, dev-only
coverage.py (never in ``requirements-verification.txt`` or the Docker
``verify`` image), and is deliberately not a hook or gate. These tests
stay fast like ``test_coverage_audit.py`` (the Rust counterpart): they
exercise the wrapper's JSON summarising, range compression, version
pinning and baseline comparison directly (with ``subprocess``
stubbed), and pin the recorded baseline
(``docs/python-coverage-baseline.json``), the triage report
(``docs/python-coverage-report.md``) and the documented command
(README + verification harness) to each other. Run with:
python3 -m pytest verification/test_python_coverage_audit.py
"""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "verification" / "python_coverage_audit.py"
BASELINE_PATH = ROOT / "docs" / "python-coverage-baseline.json"
REPORT_PATH = ROOT / "docs" / "python-coverage-report.md"
README = ROOT / "README.md"
HARNESS_DOC = ROOT / "docs" / "verification-harness.md"
REQUIREMENTS = ROOT / "requirements-verification.txt"
DOCKERFILE = ROOT / "Dockerfile"
CONFIG = (ROOT / ".pre-commit-config.yaml").read_text()

EXPECTED_SOURCES = [
    "verification/generate_fixtures.py",
    "verification/check_release_artefact.py",
    "verification/audit_dependencies.py",
    "verification/coverage_audit.py",
]

# Floors recorded from the triaged baseline: a re-recorded baseline
# that drops a measured file below its floor has silently lost the
# failure-branch tests the triage added (the Rust baseline pins its
# analogous 98% floor in test_coverage_audit.py). These are pins on
# the *recorded baseline*, not a hook percentage gate: the audit
# itself never fails on a percentage.
BASELINE_PERCENT_FLOORS = {
    "verification/generate_fixtures.py": 98.0,
    "verification/check_release_artefact.py": 98.0,
    "verification/audit_dependencies.py": 98.0,
    "verification/coverage_audit.py": 98.0,
}


def load_audit():
    spec = importlib.util.spec_from_file_location("python_coverage_audit", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = load_audit()
BASELINE = json.loads(BASELINE_PATH.read_text())
REPORT = REPORT_PATH.read_text()


def test_compress_expand_and_render_ranges_roundtrip():
    lines = [1, 2, 3, 5, 9, 10]
    ranges = audit.compress_ranges(lines)
    assert ranges == [[1, 3], [5, 5], [9, 10]]
    assert audit.expand_ranges(ranges) == set(lines)
    assert audit.render_ranges(lines) == "1-3, 5, 9-10"
    assert audit.render_ranges([]) == "none"


def _coverage_entry(total: int, covered: int, missing: list[int]) -> dict:
    return {
        "summary": {
            "num_statements": total,
            "covered_lines": covered,
            "missing_lines": len(missing),
        },
        "missing_lines": missing,
    }


def test_summarize_coverage_reads_only_the_measured_sources():
    files = {source: _coverage_entry(10, 8, [3, 4]) for source in EXPECTED_SOURCES}
    # An absolute-path key (a subprocess launched from a stub root)
    # and an unmeasured test file must both resolve correctly.
    files["/stub/root/" + EXPECTED_SOURCES[0]] = files.pop(EXPECTED_SOURCES[0])
    files["verification/test_fixture_hash_pins.py"] = _coverage_entry(5, 5, [])
    summary = audit.summarize_coverage({"files": files})
    assert set(summary["files"]) == set(EXPECTED_SOURCES)
    for source in EXPECTED_SOURCES:
        assert summary["files"][source]["statements"] == {
            "total": 10,
            "covered": 8,
            "uncovered": 2,
            "percent": 80.0,
        }
        assert summary["files"][source]["uncovered_ranges"] == [[3, 4]]
    assert summary["overall"]["statements"] == {
        "total": 40,
        "covered": 32,
        "uncovered": 8,
        "percent": 80.0,
    }
    with pytest.raises(audit.PythonCoverageFailure, match="no lines"):
        audit.summarize_coverage(
            {"files": {EXPECTED_SOURCES[0]: _coverage_entry(1, 1, [])}}
        )
    with pytest.raises(audit.PythonCoverageFailure, match="no 'files'"):
        audit.summarize_coverage({})
    inconsistent = {
        source: _coverage_entry(10, 8, [3, 4]) for source in EXPECTED_SOURCES
    }
    inconsistent[EXPECTED_SOURCES[0]] = _coverage_entry(10, 8, [3])
    with pytest.raises(audit.PythonCoverageFailure, match="malformed"):
        audit.summarize_coverage({"files": inconsistent})


def test_new_uncovered_lines_detects_only_unrecorded_lines():
    current = {
        "files": {
            EXPECTED_SOURCES[0]: {"uncovered_ranges": [[2, 4], [9, 9]]},
            EXPECTED_SOURCES[1]: {"uncovered_ranges": []},
        }
    }
    baseline = {"files": {EXPECTED_SOURCES[0]: {"uncovered_ranges": [[2, 3]]}}}
    assert audit.new_uncovered_lines(current, baseline) == {EXPECTED_SOURCES[0]: [4, 9]}
    assert audit.new_uncovered_lines(baseline, baseline) == {}


def test_parse_and_require_pinned_coverage_version(monkeypatch):
    output = "Coverage.py, version 7.18.0 with C extension\n"
    assert audit.parse_coverage_version(output) == "7.18.0"
    with pytest.raises(audit.PythonCoverageFailure, match="could not parse"):
        audit.parse_coverage_version("no version here")

    def fake_run_factory(returncode=0, stdout="", stderr="", raises=None):
        def fake_run(command, **kwargs):
            if raises is not None:
                raise raises
            return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

        return fake_run

    monkeypatch.setattr(audit.subprocess, "run", fake_run_factory(stdout=output))
    assert audit.coverage_version() == "7.18.0"

    monkeypatch.setattr(
        audit.subprocess,
        "run",
        fake_run_factory(returncode=2, stdout="", stderr="boom"),
    )
    with pytest.raises(audit.PythonCoverageFailure, match="failed with exit code"):
        audit.coverage_version()

    monkeypatch.setattr(
        audit.subprocess,
        "run",
        fake_run_factory(raises=OSError("no coverage module")),
    )
    with pytest.raises(audit.PythonCoverageFailure, match="not available") as exc:
        audit.coverage_version()
    assert audit.COVERAGE_INSTALL in str(exc.value)

    monkeypatch.setattr(audit, "coverage_version", lambda: "0.0.0")
    with pytest.raises(
        audit.PythonCoverageFailure, match="does not match the pinned version"
    ) as exc:
        audit.require_pinned_coverage()
    assert audit.COVERAGE_INSTALL in str(exc.value)
    monkeypatch.setattr(audit, "coverage_version", lambda: audit.COVERAGE_VERSION)
    assert audit.require_pinned_coverage() == audit.COVERAGE_VERSION


def test_run_coverage_rejects_a_missing_measured_source(tmp_path):
    with pytest.raises(audit.PythonCoverageFailure, match="not found under"):
        audit.run_coverage(tmp_path, tmp_path / "work")


def test_baseline_is_internally_consistent_and_matches_the_sources():
    assert BASELINE["schema_version"] == 1
    assert BASELINE["tool"] == "coverage.py"
    assert BASELINE["coverage_version"] == audit.COVERAGE_VERSION
    assert BASELINE["command"] == "python3 verification/python_coverage_audit.py"
    assert BASELINE["sources"] == EXPECTED_SOURCES
    assert BASELINE["suite"] == [
        "verification/test_fixture_hash_pins.py",
        "verification/test_release_artefact_check.py",
        "verification/test_dependency_audit.py",
        "verification/test_coverage_audit.py",
        "verification/test_python_coverage_audit.py",
    ]
    assert BASELINE["python_version"].startswith("3.13.")
    assert set(BASELINE["files"]) == set(EXPECTED_SOURCES)

    overall_total = 0
    overall_covered = 0
    for source in EXPECTED_SOURCES:
        item = BASELINE["files"][source]
        statements = item["statements"]
        assert statements["covered"] + statements["uncovered"] == statements["total"]
        assert statements["percent"] == round(
            100.0 * statements["covered"] / statements["total"], 2
        )
        assert statements["percent"] >= BASELINE_PERCENT_FLOORS[source], source
        uncovered = audit.expand_ranges(item["uncovered_ranges"])
        assert len(uncovered) == statements["uncovered"], source
        # Ranges are the canonical compression of their line set.
        assert audit.compress_ranges(sorted(uncovered)) == item["uncovered_ranges"]
        # Every recorded uncovered line is a real line of the current
        # measured source.
        source_lines = len((ROOT / source).read_text().splitlines())
        assert not uncovered or max(uncovered) <= source_lines, source
        overall_total += statements["total"]
        overall_covered += statements["covered"]
    overall = BASELINE["overall"]["statements"]
    assert overall["total"] == overall_total
    assert overall["covered"] == overall_covered
    assert overall["percent"] == round(100.0 * overall_covered / overall_total, 2)


def _report_section(source: str) -> str:
    heading = f"### `{source}`"
    assert heading in REPORT, f"python coverage report missing section: {heading}"
    start = REPORT.index(heading)
    rest = REPORT[start + len(heading) :]
    stops = [
        index for index in (rest.find("\n### `"), rest.find("\n## ")) if index != -1
    ]
    return rest[: min(stops)] if stops else rest


def test_report_triages_every_baseline_range_per_file():
    for source in EXPECTED_SOURCES:
        section = _report_section(source)
        for start, end in BASELINE["files"][source]["uncovered_ranges"]:
            rendered = f"{start}" if start == end else f"{start}-{end}"
            assert rendered in section, (
                f"docs/python-coverage-report.md missing triage for "
                f"{source} range {rendered}"
            )
    for phrase in [
        "python3 verification/python_coverage_audit.py --compare docs/python-coverage-baseline.json",
        "python3 verification/python_coverage_audit.py --json-out docs/python-coverage-baseline.json",
        audit.COVERAGE_INSTALL,
        "not** a gate",
        "requirements-verification.txt",
        "Docker",
        "sitecustomize",
    ]:
        assert phrase in REPORT, f"python coverage report missing: {phrase!r}"


def test_python_coverage_audit_is_manual_only_and_tool_is_dev_only():
    # Deliberately outside the commit/push hooks: a percentage gate
    # would be flaky, and the project has no CI/CD by owner decision.
    assert "python_coverage_audit" not in CONFIG
    assert not (ROOT / ".github" / "workflows").exists()
    # The ruff precedent: coverage.py is a pinned dev-only host tool,
    # never part of the runtime verification stack or the verify image.
    requirements = REQUIREMENTS.read_text()
    assert "coverage==" not in requirements
    assert "python_coverage_audit" not in requirements
    dockerfile = DOCKERFILE.read_text()
    assert "coverage==" not in dockerfile
    assert "python_coverage_audit" not in dockerfile
    readme = README.read_text()
    assert "python3 verification/python_coverage_audit.py" in readme
    assert "docs/python-coverage-report.md" in readme
    assert audit.COVERAGE_INSTALL in readme
    harness = HARNESS_DOC.read_text()
    assert "python_coverage_audit.py" in harness
    assert "docs/python-coverage-baseline.json" in harness
    assert "docs/python-coverage-report.md" in harness


def test_script_documents_the_pinned_dev_only_method():
    script = SCRIPT_PATH.read_text()
    for phrase in [
        audit.COVERAGE_VERSION,
        "dev-only",
        "requirements-verification.txt",
        "verify",
        "manual, local-only",
        "No percentage gate",
        "COVERAGE_PROCESS_START",
        "process_startup",
        "non-test",
    ]:
        assert phrase in script, f"python_coverage_audit.py missing: {phrase!r}"
    # Every measured source and suite file exists, so a rename fails
    # here instead of silently measuring nothing.
    for relative in list(audit.PYTHON_SOURCES) + list(audit.PYTEST_SUITE):
        assert (ROOT / relative).is_file(), relative
