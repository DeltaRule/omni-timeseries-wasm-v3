"""Static checks for the Python line- and branch-coverage audit.

The audit itself (``verification/python_coverage_audit.py``) is a
manual, local-only command: it runs the offline pytest suite that
exercises the seven non-test gate scripts -- the original four, the
Docker ``verify`` smoke check (``smoke_check.py``), the JavaScript
coverage audit script (``javascript_coverage_audit.py``) and the
audit script itself -- under a pinned, dev-only coverage.py (never in
``requirements-verification.txt`` or the Docker ``verify`` image),
with branch measurement enabled, and is deliberately not a hook
or gate. These tests stay fast like ``test_coverage_audit.py``
(the Rust counterpart): they exercise the wrapper's JSON
summarising (statements and branches), range/branch rendering,
version pinning, subprocess-runner and ``run_coverage`` failure
paths, and baseline comparison directly (with ``subprocess``
stubbed), run the script as a ``--help`` subprocess for its
``__main__`` entry, and pin the recorded baseline
(``docs/python-coverage-baseline.json``), the triage report
(``docs/python-coverage-report.md``) and the documented command
(README + verification harness) to each other. Run with:
python3 -m pytest verification/test_python_coverage_audit.py
"""

import importlib.util
import json
import os
import subprocess
import sys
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
    "verification/smoke_check.py",
    "verification/javascript_coverage_audit.py",
    "verification/python_coverage_audit.py",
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
    "verification/smoke_check.py": 98.0,
    "verification/javascript_coverage_audit.py": 98.0,
    "verification/python_coverage_audit.py": 98.0,
}

# Branch-percent floors on the recorded baseline, pinned the same
# way: the triaged branch baseline is 100% for every measured file
# (see docs/python-coverage-report.md), so a re-record that drops a
# file below 98% branches has lost a branch-triage test and must
# fail here instead of quietly recording the loss.
BASELINE_BRANCH_PERCENT_FLOORS = {
    "verification/generate_fixtures.py": 98.0,
    "verification/check_release_artefact.py": 98.0,
    "verification/audit_dependencies.py": 98.0,
    "verification/coverage_audit.py": 98.0,
    "verification/smoke_check.py": 98.0,
    "verification/javascript_coverage_audit.py": 98.0,
    "verification/python_coverage_audit.py": 98.0,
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


def _coverage_entry(
    total: int,
    covered: int,
    missing: list[int],
    branch_total: int = 10,
    branch_covered: int = 8,
    missing_branches: list[list[int]] | None = None,
) -> dict:
    if missing_branches is None:
        missing_branches = [[3, 5], [4, 5]][: branch_total - branch_covered]
    return {
        "summary": {
            "num_statements": total,
            "covered_lines": covered,
            "missing_lines": len(missing),
            "num_branches": branch_total,
            "covered_branches": branch_covered,
            "missing_branches": branch_total - branch_covered,
        },
        "missing_lines": missing,
        "missing_branches": missing_branches,
        "executed_branches": [],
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
        assert summary["files"][source]["branches"] == {
            "total": 10,
            "covered": 8,
            "uncovered": 2,
            "percent": 80.0,
        }
        assert summary["files"][source]["uncovered_branches"] == [[3, 5], [4, 5]]
    assert summary["overall"]["statements"] == {
        "total": 70,
        "covered": 56,
        "uncovered": 14,
        "percent": 80.0,
    }
    assert summary["overall"]["branches"] == {
        "total": 70,
        "covered": 56,
        "uncovered": 14,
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
    # Branch-inconsistent entries (the arc list disagrees with the
    # counts, or branch data is absent altogether as in a
    # statement-only report) are malformed, never recorded as zero.
    branch_inconsistent = {
        source: _coverage_entry(10, 8, [3, 4]) for source in EXPECTED_SOURCES
    }
    branch_inconsistent[EXPECTED_SOURCES[0]] = _coverage_entry(
        10, 8, [3, 4], missing_branches=[[3, 5]]
    )
    with pytest.raises(audit.PythonCoverageFailure, match="missing branches"):
        audit.summarize_coverage({"files": branch_inconsistent})
    statement_only = {
        source: _coverage_entry(10, 8, [3, 4]) for source in EXPECTED_SOURCES
    }
    entry = statement_only[EXPECTED_SOURCES[0]]
    del entry["missing_branches"]
    del entry["summary"]["num_branches"]
    del entry["summary"]["covered_branches"]
    with pytest.raises(audit.PythonCoverageFailure, match="malformed"):
        audit.summarize_coverage({"files": statement_only})
    # A report explicitly produced without --branch is rejected with
    # the remedy, before any per-file entry is trusted.
    with pytest.raises(audit.PythonCoverageFailure, match="no branch data"):
        audit.summarize_coverage(
            {
                "meta": {"branch_coverage": False},
                "files": {
                    source: _coverage_entry(10, 8, [3, 4])
                    for source in EXPECTED_SOURCES
                },
            }
        )


def test_summarize_coverage_zero_totals_use_the_documented_percents():
    # A branchless/empty fabricated entry: statements report 0.0%
    # (no statements are covered) while branches report 100.0%
    # (there is no partial branch to triage), exactly as
    # coverage.py itself reports a branchless file.
    files = {
        source: _coverage_entry(
            0,
            0,
            [],
            branch_total=0,
            branch_covered=0,
            missing_branches=[],
        )
        for source in EXPECTED_SOURCES
    }
    summary = audit.summarize_coverage({"files": files})
    for source in EXPECTED_SOURCES:
        assert summary["files"][source]["statements"] == {
            "total": 0,
            "covered": 0,
            "uncovered": 0,
            "percent": 0.0,
        }
        assert summary["files"][source]["branches"] == {
            "total": 0,
            "covered": 0,
            "uncovered": 0,
            "percent": 100.0,
        }
    assert summary["overall"]["statements"]["percent"] == 0.0
    assert summary["overall"]["branches"]["percent"] == 100.0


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


@pytest.mark.parametrize(
    "ranges",
    [
        None,
        {"1": [1, 2]},
        "1-3",
        [1],
        [None],
        [[1]],
        [[1, 2, 3]],
        [["1", 2]],
        [[1.5, 2]],
        [[True, 2]],
        [[5, 2]],
    ],
)
def test_expand_ranges_rejects_malformed_ranges(ranges):
    # Valid JSON of the wrong shape must fail as
    # PythonCoverageFailure, not a raw ValueError/TypeError.
    with pytest.raises(audit.PythonCoverageFailure, match="malformed"):
        audit.expand_ranges(ranges)


@pytest.mark.parametrize("report", [[], None, "x", 42])
def test_summarize_coverage_rejects_non_object_report(report):
    with pytest.raises(audit.PythonCoverageFailure, match="malformed"):
        audit.summarize_coverage(report)


@pytest.mark.parametrize(
    "current,baseline",
    [
        ([], {"files": {}}),
        ({"files": {}}, []),
        ({"files": {}}, None),
        ({"files": []}, {"files": {}}),
        ({"files": {}}, {"files": []}),
        ({"files": {EXPECTED_SOURCES[0]: []}}, {"files": {}}),
        ({"files": {EXPECTED_SOURCES[0]: {}}}, {"files": {EXPECTED_SOURCES[0]: []}}),
    ],
)
def test_new_uncovered_lines_rejects_malformed_documents(current, baseline):
    with pytest.raises(audit.PythonCoverageFailure, match="malformed"):
        audit.new_uncovered_lines(current, baseline)


def test_new_uncovered_branches_rejects_malformed_arcs():
    source = EXPECTED_SOURCES[0]
    current = {"files": {source: {"uncovered_branches": [[2, 4]]}}}
    for baseline in [
        [],
        {"files": []},
        {"files": {source: []}},
        {"files": {source: {"uncovered_branches": "2->4"}}},
        {"files": {source: {"uncovered_branches": [23]}}},
        {"files": {source: {"uncovered_branches": [[2]]}}},
        {"files": {source: {"uncovered_branches": [["2", 4]]}}},
        {"files": {source: {"uncovered_branches": [[True, 4]]}}},
    ]:
        with pytest.raises(audit.PythonCoverageFailure, match="malformed"):
            audit.new_uncovered_branches(current, baseline)
    # The same shapes on the current side are malformed too.
    with pytest.raises(audit.PythonCoverageFailure, match="malformed"):
        audit.new_uncovered_branches(
            {"files": {source: {"uncovered_branches": [[2.5, 4]]}}},
            {"files": {}},
        )
    with pytest.raises(audit.PythonCoverageFailure, match="malformed"):
        audit.new_uncovered_branches(
            {"files": {source: []}},
            {"files": {}},
        )


def test_render_branches_renders_arcs_and_exit():
    # Sorted/deduplicated canonical rendering; -1 is coverage.py's
    # function-exit arc and renders as ``exit`` (as coverage report).
    assert audit.render_branches([[257, 259], [2, -1], [10, 12], [2, -1]]) == (
        "2->exit, 10->12, 257->259"
    )
    assert audit.render_branches([]) == "none"


def test_new_uncovered_branches_detects_only_unrecorded_arcs():
    current = {
        "files": {
            EXPECTED_SOURCES[0]: {"uncovered_branches": [[2, 4], [9, 10], [5, -1]]},
            EXPECTED_SOURCES[1]: {"uncovered_branches": []},
        }
    }
    baseline = {"files": {EXPECTED_SOURCES[0]: {"uncovered_branches": [[2, 4]]}}}
    assert audit.new_uncovered_branches(current, baseline) == {
        EXPECTED_SOURCES[0]: [[5, -1], [9, 10]]
    }
    assert audit.new_uncovered_branches(baseline, baseline) == {}
    # A schema-1 baseline (no branch keys at all) records no arcs, so
    # every current partial branch is new against it.
    schema1 = {"files": {EXPECTED_SOURCES[0]: {"uncovered_ranges": [[2, 3]]}}}
    assert audit.new_uncovered_branches(current, schema1) == {
        EXPECTED_SOURCES[0]: [[2, 4], [5, -1], [9, 10]]
    }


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


def test_run_coverage_enables_branch_measurement_everywhere(monkeypatch, tmp_path):
    # The measured run must enable branch coverage for the pytest
    # process (--branch) and for subprocesses alike (branch = True in
    # the rcfile COVERAGE_PROCESS_START points at); the JSON export
    # step is fed a fabricated branch report here, with every
    # coverage subprocess stubbed.
    root = tmp_path / "repo"
    for source in EXPECTED_SOURCES:
        path = root / source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# stub source\n")
    workdir = tmp_path / "work"
    seen: dict = {"commands": [], "envs": [], "rcfile": None}

    def fake_run_checked(command, _root, env=None):
        seen["commands"].append(list(command))
        seen["envs"].append(dict(env) if env is not None else None)
        if "run" in command and seen["rcfile"] is None:
            seen["rcfile"] = (workdir / "coveragepyrc").read_text()
        if "json" in command:
            out_path = Path(command[command.index("-o") + 1])
            out_path.write_text(
                json.dumps(
                    {
                        "meta": {"branch_coverage": True},
                        "files": {
                            source: _coverage_entry(
                                2,
                                2,
                                [],
                                branch_total=2,
                                branch_covered=1,
                                missing_branches=[[1, 2]],
                            )
                            for source in EXPECTED_SOURCES
                        },
                    }
                )
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(
        audit, "require_pinned_coverage", lambda: audit.COVERAGE_VERSION
    )
    monkeypatch.setattr(audit, "_run_checked", fake_run_checked)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    current = audit.run_coverage(root, workdir)

    run_command = seen["commands"][0]
    assert "--branch" in run_command
    assert "branch = True" in seen["rcfile"]
    process_start = seen["envs"][0]["COVERAGE_PROCESS_START"]
    assert process_start.endswith("coveragepyrc")
    assert seen["rcfile"] == (workdir / "coveragepyrc").read_text()
    assert current["schema_version"] == audit.BASELINE_SCHEMA_VERSION == 2
    assert current["overall"]["branches"] == {
        "total": 14,
        "covered": 7,
        "uncovered": 7,
        "percent": 50.0,
    }
    for source in EXPECTED_SOURCES:
        assert current["files"][source]["uncovered_branches"] == [[1, 2]]


def test_run_checked_prints_the_command_and_returns_the_result(
    monkeypatch, tmp_path, capsys
):
    def fake_run(command, **kwargs):
        assert kwargs["cwd"] == tmp_path
        assert kwargs["check"] is False
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(audit.subprocess, "run", fake_run)
    result = audit._run_checked(
        [sys.executable, "-m", "coverage", "--version"], tmp_path
    )
    assert result.returncode == 0
    assert result.stdout == "ok\n"
    assert f"+ {sys.executable} -m coverage --version" in capsys.readouterr().out


def test_run_checked_oserror_fails_loudly(monkeypatch, tmp_path):
    def fake_run(command, **kwargs):
        raise OSError("no such executable")

    monkeypatch.setattr(audit.subprocess, "run", fake_run)
    with pytest.raises(audit.PythonCoverageFailure, match="could not run") as exc:
        audit._run_checked([sys.executable, "-m", "coverage", "run"], tmp_path)
    assert "no such executable" in str(exc.value)


def _stub_root(tmp_path) -> Path:
    root = tmp_path / "repo"
    for source in EXPECTED_SOURCES:
        path = root / source
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# stub source\n")
    return root


def _full_coverage_report() -> dict:
    return {
        "meta": {"branch_coverage": True},
        "files": {
            source: _coverage_entry(
                2, 2, [], branch_total=2, branch_covered=2, missing_branches=[]
            )
            for source in EXPECTED_SOURCES
        },
    }


def _install_fake_run_checked(
    monkeypatch,
    *,
    run_result=None,
    combine_returncode=0,
    export_returncode=0,
    json_text=None,
    write_json=True,
    seen=None,
):
    def fake_run_checked(command, _root, env=None):
        if seen is not None:
            seen["commands"].append(list(command))
            seen["envs"].append(dict(env) if env is not None else None)
        if "combine" in command:
            return SimpleNamespace(
                returncode=combine_returncode,
                stdout="",
                stderr="combine boom" if combine_returncode else "",
            )
        if "json" in command:
            if write_json and not export_returncode:
                out_path = Path(command[command.index("-o") + 1])
                out_path.write_text(
                    json_text
                    if json_text is not None
                    else json.dumps(_full_coverage_report())
                )
            return SimpleNamespace(
                returncode=export_returncode,
                stdout="",
                stderr="export boom" if export_returncode else "",
            )
        return run_result or SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(
        audit, "require_pinned_coverage", lambda: audit.COVERAGE_VERSION
    )
    monkeypatch.setattr(audit, "_run_checked", fake_run_checked)


def test_run_coverage_fails_loudly_when_the_measured_suite_fails(
    monkeypatch, tmp_path, capsys
):
    root = _stub_root(tmp_path)
    _install_fake_run_checked(
        monkeypatch,
        run_result=SimpleNamespace(
            returncode=1,
            stdout="suite stdout without a trailing newline",
            stderr="suite stderr\n",
        ),
    )
    with pytest.raises(
        audit.PythonCoverageFailure, match="measured pytest suite failed"
    ) as exc:
        audit.run_coverage(root, tmp_path / "work")
    captured = capsys.readouterr()
    # The suite's own output is echoed before the raise, and its
    # tail is carried in the failure message.
    assert "suite stdout without a trailing newline" in captured.out
    assert "suite stderr" in captured.err
    assert "suite stdout without a trailing newline" in str(exc.value)
    assert "exit code 1" in str(exc.value)


@pytest.mark.parametrize(
    "kwargs,phrase",
    [
        ({"combine_returncode": 3}, "coverage combine failed"),
        ({"export_returncode": 4}, "coverage json failed"),
    ],
)
def test_run_coverage_fails_loudly_when_combine_or_export_fails(
    monkeypatch, tmp_path, kwargs, phrase
):
    root = _stub_root(tmp_path)
    _install_fake_run_checked(monkeypatch, **kwargs)
    with pytest.raises(audit.PythonCoverageFailure, match=phrase) as exc:
        audit.run_coverage(root, tmp_path / "work")
    assert "boom" in str(exc.value)


@pytest.mark.parametrize(
    "json_text,write_json",
    [
        ("{not json", True),
        (None, False),
    ],
)
def test_run_coverage_fails_loudly_when_the_json_report_is_unreadable(
    monkeypatch, tmp_path, json_text, write_json
):
    root = _stub_root(tmp_path)
    _install_fake_run_checked(monkeypatch, json_text=json_text, write_json=write_json)
    with pytest.raises(
        audit.PythonCoverageFailure, match="could not read coverage.py JSON report"
    ):
        audit.run_coverage(root, tmp_path / "work")


def test_run_coverage_clears_existing_workdir_and_preserves_pythonpath(
    monkeypatch, tmp_path
):
    root = _stub_root(tmp_path)
    workdir = tmp_path / "work"
    workdir.mkdir(parents=True)
    (workdir / "stale.txt").write_text("stale\n")
    monkeypatch.setenv("PYTHONPATH", "/prior/path")
    seen: dict = {"commands": [], "envs": []}
    _install_fake_run_checked(monkeypatch, seen=seen)
    current = audit.run_coverage(root, workdir)
    assert not (workdir / "stale.txt").exists()
    assert (workdir / "subprocess" / "sitecustomize.py").is_file()
    run_env = seen["envs"][0]
    assert run_env["PYTHONPATH"] == (
        str((workdir / "subprocess").resolve()) + os.pathsep + "/prior/path"
    )
    assert current["sources"] == EXPECTED_SOURCES
    assert current["suite"][-3:] == [
        "verification/test_smoke_check.py",
        "verification/test_javascript_coverage_audit.py",
        "verification/test_python_coverage_audit.py",
    ]


def test_baseline_is_internally_consistent_and_matches_the_sources():
    assert BASELINE["schema_version"] == 2
    assert BASELINE["schema_version"] == audit.BASELINE_SCHEMA_VERSION
    assert BASELINE["tool"] == "coverage.py"
    assert BASELINE["coverage_version"] == audit.COVERAGE_VERSION
    assert BASELINE["command"] == "python3 verification/python_coverage_audit.py"
    assert BASELINE["sources"] == EXPECTED_SOURCES
    assert BASELINE["suite"] == [
        "verification/test_fixture_hash_pins.py",
        "verification/test_release_artefact_check.py",
        "verification/test_dependency_audit.py",
        "verification/test_coverage_audit.py",
        "verification/test_smoke_check.py",
        "verification/test_javascript_coverage_audit.py",
        "verification/test_python_coverage_audit.py",
    ]
    assert BASELINE["python_version"].startswith("3.13.")
    assert set(BASELINE["files"]) == set(EXPECTED_SOURCES)

    overall_total = 0
    overall_covered = 0
    overall_branch_total = 0
    overall_branch_covered = 0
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

        branches = item["branches"]
        assert branches["covered"] + branches["uncovered"] == branches["total"]
        assert branches["percent"] == (
            round(100.0 * branches["covered"] / branches["total"], 2)
            if branches["total"]
            else 100.0
        )
        assert branches["percent"] >= BASELINE_BRANCH_PERCENT_FLOORS[source], source
        arcs = [tuple(pair) for pair in item["uncovered_branches"]]
        assert len(arcs) == branches["uncovered"], source
        # Arcs are the canonical sorted, de-duplicated form.
        assert arcs == sorted(set(arcs)), source
        # Every recorded arc starts (and, unless it is the -1 exit
        # arc, ends) on a real line of the current measured source.
        for start, end in arcs:
            assert 1 <= start <= source_lines, (source, start, end)
            assert end == -1 or 1 <= end <= source_lines, (source, start, end)
        overall_branch_total += branches["total"]
        overall_branch_covered += branches["covered"]
    overall = BASELINE["overall"]["statements"]
    assert overall["total"] == overall_total
    assert overall["covered"] == overall_covered
    assert overall["percent"] == round(100.0 * overall_covered / overall_total, 2)
    overall_branches = BASELINE["overall"]["branches"]
    assert overall_branches["total"] == overall_branch_total
    assert overall_branches["covered"] == overall_branch_covered
    assert overall_branches["uncovered"] == (
        overall_branch_total - overall_branch_covered
    )
    assert overall_branches["percent"] == round(
        100.0 * overall_branch_covered / overall_branch_total, 2
    )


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
        for pair in BASELINE["files"][source]["uncovered_branches"]:
            rendered = audit.render_branches([pair])
            assert rendered in section, (
                f"docs/python-coverage-report.md missing triage for "
                f"{source} branch {rendered}"
            )
    for phrase in [
        "python3 verification/python_coverage_audit.py --compare docs/python-coverage-baseline.json",
        "python3 verification/python_coverage_audit.py --json-out docs/python-coverage-baseline.json",
        audit.COVERAGE_INSTALL,
        "not** a gate",
        "requirements-verification.txt",
        "Docker",
        "sitecustomize",
        # Branch-coverage increment (schema 2): the measurement
        # flags, the baseline keys and the first-run partial arcs
        # that the triage tests now cover.
        "--branch",
        "branch = True",
        "uncovered_branches",
        "257->259",
        "330->333",
        "337->339",
        "382->384",
        "114->112",
        "partial branch",
    ]:
        assert phrase in REPORT, f"python coverage report missing: {phrase!r}"


def test_python_coverage_audit_is_manual_only_and_tool_is_dev_only():
    # Deliberately outside the commit/push hooks: a percentage gate
    # would be flaky, and the project has no CI/CD by owner decision.
    assert "python_coverage_audit" not in CONFIG
    # The sole workflow (pages.yml) builds site/ (site-test-gated) and deploys it.
    pages = (ROOT / ".github" / "workflows" / "pages.yml").read_text()
    assert "python_coverage_audit" not in pages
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


def _sample_current() -> dict:
    files = {}
    for source in EXPECTED_SOURCES:
        files[source] = {
            "statements": {
                "total": 10,
                "covered": 9,
                "uncovered": 1,
                "percent": 90.0,
            },
            "uncovered_ranges": [[4, 4]],
            "branches": {
                "total": 6,
                "covered": 5,
                "uncovered": 1,
                "percent": 83.33,
            },
            "uncovered_branches": [[4, 6]],
        }
    return {
        "files": files,
        "overall": {
            "statements": {
                "total": 70,
                "covered": 63,
                "uncovered": 7,
                "percent": 90.0,
            },
            "branches": {
                "total": 42,
                "covered": 35,
                "uncovered": 7,
                "percent": 83.33,
            },
        },
    }


def test_main_compare_fails_on_newly_uncovered_branch(monkeypatch, tmp_path, capsys):
    current = _sample_current()
    monkeypatch.setattr(audit, "run_coverage", lambda root, workdir: current)
    baseline_path = tmp_path / "baseline.json"

    def argv(*extra):
        monkeypatch.setattr(
            sys, "argv", ["python_coverage_audit.py", "--root", str(tmp_path), *extra]
        )

    # Identical baseline: clean, branches included in the message.
    baseline_path.write_text(json.dumps(current))
    argv("--compare", str(baseline_path))
    assert audit.main() == 0
    assert "no newly uncovered lines or branches" in capsys.readouterr().out

    # A schema-1-style baseline (same lines, no branch keys) records
    # no arcs, so the partial branch reads as newly uncovered.
    schema1 = json.loads(json.dumps(current))
    for item in schema1["files"].values():
        del item["branches"]
        del item["uncovered_branches"]
    baseline_path.write_text(json.dumps(schema1))
    argv("--compare", str(baseline_path))
    assert audit.main() == 1
    err = capsys.readouterr().err
    assert "newly uncovered branches" in err
    assert "4->6" in err

    # An unreadable baseline still fails loudly, with no traceback.
    argv("--compare", str(tmp_path / "absent.json"))
    assert audit.main() == 1
    assert "cannot read baseline" in capsys.readouterr().err


def test_main_compare_rejects_malformed_baseline_shapes(monkeypatch, tmp_path, capsys):
    # Valid JSON of the wrong shape (and invalid JSON) fails loudly
    # with exit 1 and no traceback, like a missing baseline does.
    monkeypatch.setattr(audit, "run_coverage", lambda root, workdir: _sample_current())
    baseline_path = tmp_path / "baseline.json"

    def argv(*extra):
        monkeypatch.setattr(
            sys, "argv", ["python_coverage_audit.py", "--root", str(tmp_path), *extra]
        )

    for text, phrase in [
        ("[]", "cannot compare against baseline"),
        ('{"files": []}', "malformed"),
        (
            '{"files": {"verification/coverage_audit.py": '
            '{"uncovered_ranges": [["a", "b"]]}}}',
            "malformed",
        ),
        ("{not json", "cannot read baseline"),
    ]:
        baseline_path.write_text(text)
        argv("--compare", str(baseline_path))
        assert audit.main() == 1, text
        err = capsys.readouterr().err
        assert phrase in err, text
        assert "Traceback" not in err, text


def test_main_fails_loudly_when_run_coverage_fails(monkeypatch, tmp_path, capsys):
    def boom(root, workdir):
        raise audit.PythonCoverageFailure("coverage.py is not available")

    monkeypatch.setattr(audit, "run_coverage", boom)
    monkeypatch.setattr(
        sys, "argv", ["python_coverage_audit.py", "--root", str(tmp_path)]
    )
    assert audit.main() == 1
    err = capsys.readouterr().err
    assert "FAILED: coverage.py is not available" in err
    assert "Traceback" not in err


def test_main_writes_json_out_and_resolves_relative_paths(
    monkeypatch, tmp_path, capsys
):
    current = _sample_current()
    seen: dict = {}

    def fake_run_coverage(root, workdir):
        seen["root"] = root
        seen["workdir"] = Path(workdir)
        return current

    monkeypatch.setattr(audit, "run_coverage", fake_run_coverage)

    # Relative --workdir and --json-out resolve under --root.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "python_coverage_audit.py",
            "--root",
            str(tmp_path),
            "--workdir",
            "relative-work",
            "--json-out",
            "relative/out.json",
        ],
    )
    assert audit.main() == 0
    assert seen["workdir"] == (tmp_path / "relative-work").resolve()
    written = tmp_path / "relative" / "out.json"
    assert json.loads(written.read_text()) == current
    out = capsys.readouterr().out
    assert f"wrote {written}" in out
    assert "verification/smoke_check.py: 9/10 statements covered" in out
    assert "verification/python_coverage_audit.py: 9/10" in out

    # An absolute --json-out is used as given (and no --compare is
    # a clean run, not an error).
    absolute = tmp_path / "absolute.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "python_coverage_audit.py",
            "--root",
            str(tmp_path),
            "--json-out",
            str(absolute),
        ],
    )
    assert audit.main() == 0
    assert json.loads(absolute.read_text()) == current
    assert "python coverage audit: OK" in capsys.readouterr().out


def test_main_compare_relative_path_fails_on_newly_uncovered_lines_only(
    monkeypatch, tmp_path, capsys
):
    current = _sample_current()
    monkeypatch.setattr(audit, "run_coverage", lambda root, workdir: current)
    # Same branches as current, but the baseline records no
    # uncovered lines, so only the lines section is newly uncovered.
    baseline = json.loads(json.dumps(current))
    for item in baseline["files"].values():
        item["uncovered_ranges"] = []
    (tmp_path / "baseline.json").write_text(json.dumps(baseline))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "python_coverage_audit.py",
            "--root",
            str(tmp_path),
            "--compare",
            "baseline.json",
        ],
    )
    assert audit.main() == 1
    err = capsys.readouterr().err
    assert "newly uncovered lines vs baseline.json" in err
    assert "verification/smoke_check.py: 4" in err
    assert "newly uncovered branches" not in err


def test_python_coverage_audit_runs_as_a_script_for_help():
    # The __main__ entry point at least starts; the measured run
    # itself stays the manual command documented in the report.
    result = subprocess.run(  # noqa: S603 - test runs sys.executable on the harness script with a fixed argv list; no shell
        [sys.executable, str(SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--compare" in result.stdout
    assert "--json-out" in result.stdout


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
        # Branch measurement (schema 2): both entry points, the
        # baseline keys and the partial-branch rationale.
        "--branch",
        "branch = True",
        "uncovered_branches",
        "new_uncovered_branches",
        "partial branch",
        "schema-1",
        # Seven measured sources: the Docker verify smoke check, the
        # JavaScript coverage audit script and this measuring script
        # itself are named as measured.
        "verification/smoke_check.py",
        "verification/javascript_coverage_audit.py",
        "verification/python_coverage_audit.py (this script)",
        "seven",
    ]:
        assert phrase in script, f"python_coverage_audit.py missing: {phrase!r}"
    # Every measured source and suite file exists, so a rename fails
    # here instead of silently measuring nothing.
    for relative in list(audit.PYTHON_SOURCES) + list(audit.PYTEST_SUITE):
        assert (ROOT / relative).is_file(), relative
