"""Static checks for the Rust line-coverage audit.

The audit itself (``verification/coverage_audit.py``) is a manual,
local-only command: it runs the instrumented native suite under the
pinned toolchain and is deliberately not a hook or gate. These tests
stay fast and toolchain-free, like ``test_dependency_audit.py``:
they exercise the wrapper's LCOV parsing, range compression,
non-test scope delimitation and baseline comparison directly, and
pin the recorded baseline (``docs/coverage-baseline.json``), the
triage report (``docs/coverage-report.md``) and the documented
command (README + crate rustdoc) to each other. Run with:
python3 -m pytest verification/test_coverage_audit.py
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "verification" / "coverage_audit.py"
BASELINE_PATH = ROOT / "docs" / "coverage-baseline.json"
REPORT_PATH = ROOT / "docs" / "coverage-report.md"
LIB_RS = ROOT / "src" / "lib.rs"
README = ROOT / "README.md"
CONFIG = (ROOT / ".pre-commit-config.yaml").read_text()


def load_audit():
    spec = importlib.util.spec_from_file_location("coverage_audit", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = load_audit()
BASELINE = json.loads(BASELINE_PATH.read_text())
REPORT = REPORT_PATH.read_text()


def test_parse_lcov_reads_only_the_requested_source_block():
    text = "\n".join(
        [
            "SF:/somewhere/else.rs",
            "DA:1,5",
            "DA:2,0",
            "end_of_record",
            "SF:/workspace/src/lib.rs",
            "DA:10,3",
            "DA:11,0",
            "DA:12,0,checksum",
            "LF:3",
            "LH:1",
            "end_of_record",
        ]
    )
    assert audit.parse_lcov(text) == {10: 3, 11: 0, 12: 0}
    assert audit.parse_lcov("SF:/other.rs\nDA:1,1\nend_of_record\n") == {}


def test_compress_and_expand_ranges_roundtrip():
    lines = [1, 2, 3, 5, 9, 10]
    ranges = audit.compress_ranges(lines)
    assert ranges == [[1, 3], [5, 5], [9, 10]]
    assert audit.expand_ranges(ranges) == set(lines)
    assert audit.compress_ranges([]) == []


def test_non_test_cutoff_finds_first_cfg_test_module():
    source = [
        "fn production() {}",
        "#[cfg(test)]",
        "fn helper_attribute_only() {}",
        "#[cfg(test)]",
        "mod tests {",
        "}",
    ]
    assert audit.non_test_cutoff(source) == 4


def test_summarize_counts_only_non_test_lines():
    counts = {1: 4, 2: 0, 3: 4, 100: 0}
    summary = audit.summarize(counts, cutoff=50)
    assert summary["non_test_lines"] == {
        "total": 3,
        "covered": 2,
        "uncovered": 1,
        "percent": 66.67,
    }
    assert summary["uncovered_ranges_non_test"] == [[2, 2]]
    assert summary["whole_file_lines"]["total"] == 4


def test_new_uncovered_lines_detects_only_unrecorded_lines():
    current = {"uncovered_ranges_non_test": [[2, 4], [9, 9]]}
    baseline = {"uncovered_ranges_non_test": [[2, 3]]}
    assert audit.new_uncovered_lines(current, baseline) == [4, 9]
    assert audit.new_uncovered_lines(baseline, baseline) == []


def test_baseline_is_internally_consistent_and_matches_lib_rs():
    assert BASELINE["schema_version"] == 1
    assert BASELINE["source"] == "src/lib.rs"
    assert BASELINE["toolchain"].startswith("rustc 1.100.1")
    assert BASELINE["command"] == "python3 verification/coverage_audit.py"
    non_test = BASELINE["non_test_lines"]
    assert non_test["covered"] + non_test["uncovered"] == non_test["total"]
    assert non_test["percent"] == round(
        100.0 * non_test["covered"] / non_test["total"], 2
    )
    uncovered_lines = audit.expand_ranges(BASELINE["uncovered_ranges_non_test"])
    assert len(uncovered_lines) == non_test["uncovered"]
    # Every recorded uncovered line is non-test code in the current
    # source, and the recorded cutoff is the real first test module.
    source_lines = LIB_RS.read_text().splitlines()
    assert BASELINE["non_test_cutoff_line"] == audit.non_test_cutoff(source_lines)
    assert max(uncovered_lines) < BASELINE["non_test_cutoff_line"]
    # The audit found the wrappers worth covering: the recorded
    # baseline must not silently regress to wrapper-scale gaps.
    assert non_test["percent"] >= 98.0


def test_report_triages_every_baseline_range():
    for start, end in BASELINE["uncovered_ranges_non_test"]:
        rendered = f"{start}" if start == end else f"{start}-{end}"
        assert rendered in REPORT, f"docs/coverage-report.md missing triage: {rendered}"
    for phrase in [
        "python3 verification/coverage_audit.py --compare docs/coverage-baseline.json",
        "python3 verification/coverage_audit.py --json-out docs/coverage-baseline.json",
        "rustup component add llvm-tools-preview",
        "rustc 1.100.1" if "rustc 1.100.1" in REPORT else "1.100.1",
        "not** a gate",
        "wasm-pack test --node",
    ]:
        assert phrase in REPORT, f"coverage report missing: {phrase!r}"


def test_coverage_audit_is_manual_only_not_a_hook():
    # Deliberately outside the commit/push hooks: a percentage gate
    # would be flaky, and the project has no CI/CD by owner decision.
    assert "coverage_audit" not in CONFIG
    assert not (ROOT / ".github" / "workflows").exists()
    readme = README.read_text()
    assert "python3 verification/coverage_audit.py" in readme
    assert "docs/coverage-report.md" in readme
    lib_text = LIB_RS.read_text()
    crate_docs = lib_text.split("\nuse std::fmt;", 1)[0]
    assert "python3 verification/coverage_audit.py" in crate_docs
    assert "docs/coverage-report.md" in crate_docs


def _fake_result(returncode=0, stdout="", stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def test_parse_lcov_skips_malformed_da_lines():
    text = "SF:/repo/src/lib.rs\nDA:bad,1\nDA:5,zero\nDA:6,2\nend_of_record\n"
    assert audit.parse_lcov(text) == {6: 2}


def test_non_test_cutoff_raises_without_a_test_module():
    with pytest.raises(audit.CoverageFailure, match="cannot delimit"):
        audit.non_test_cutoff(["fn production() {}", "#[cfg(test)]", "fn x() {}"])


def test_rustc_version_paths(monkeypatch):
    monkeypatch.setattr(
        audit.subprocess,
        "run",
        lambda *a, **k: _fake_result(stdout="rustc 1.100.1 (abc)\nextra\n"),
    )
    assert audit.rustc_version() == "rustc 1.100.1 (abc)"
    monkeypatch.setattr(
        audit.subprocess,
        "run",
        lambda *a, **k: _fake_result(returncode=2, stdout="", stderr="boom"),
    )
    with pytest.raises(audit.CoverageFailure, match="rustc --version failed"):
        audit.rustc_version()

    def raise_oserror(*args, **kwargs):
        raise OSError("missing")

    monkeypatch.setattr(audit.subprocess, "run", raise_oserror)
    with pytest.raises(audit.CoverageFailure, match="rustc not found on PATH"):
        audit.rustc_version()


def test_find_llvm_tools_paths(monkeypatch, tmp_path):
    sysroot = tmp_path / "sysroot"
    tool_dir = sysroot / "lib" / "rustlib" / "bin"
    tool_dir.mkdir(parents=True)
    profdata = tool_dir / "llvm-profdata"
    cov = tool_dir / "llvm-cov"
    profdata.write_text("")
    cov.write_text("")
    monkeypatch.setattr(
        audit.subprocess,
        "run",
        lambda *a, **k: _fake_result(stdout=str(sysroot) + "\n"),
    )
    assert audit.find_llvm_tools() == (profdata, cov)
    # An empty sysroot (llvm-tools-preview not installed) fails with
    # the exact install command.
    empty = tmp_path / "empty-sysroot"
    empty.mkdir()
    monkeypatch.setattr(
        audit.subprocess,
        "run",
        lambda *a, **k: _fake_result(stdout=str(empty) + "\n"),
    )
    with pytest.raises(audit.CoverageFailure, match="llvm-tools-preview") as exc:
        audit.find_llvm_tools()
    assert audit.LLVM_TOOLS_INSTALL in str(exc.value)
    monkeypatch.setattr(
        audit.subprocess,
        "run",
        lambda *a, **k: _fake_result(returncode=1, stderr="boom"),
    )
    with pytest.raises(audit.CoverageFailure, match="sysroot failed"):
        audit.find_llvm_tools()

    def raise_oserror(*args, **kwargs):
        raise OSError("missing")

    monkeypatch.setattr(audit.subprocess, "run", raise_oserror)
    with pytest.raises(audit.CoverageFailure, match="rustc not found on PATH"):
        audit.find_llvm_tools()


def test_find_llvm_tools_skips_profdata_without_cov_sibling(monkeypatch, tmp_path):
    # Branch triage 114->112: the first llvm-profdata candidate (in
    # sorted order) has no llvm-cov sibling, so the search must loop
    # to the next candidate instead of returning the orphan pair.
    sysroot = tmp_path / "sysroot"
    orphan_dir = sysroot / "a-bin"
    good_dir = sysroot / "b-bin"
    orphan_dir.mkdir(parents=True)
    good_dir.mkdir(parents=True)
    (orphan_dir / "llvm-profdata").write_text("")
    profdata = good_dir / "llvm-profdata"
    cov = good_dir / "llvm-cov"
    profdata.write_text("")
    cov.write_text("")
    monkeypatch.setattr(
        audit.subprocess,
        "run",
        lambda *a, **k: _fake_result(stdout=str(sysroot) + "\n"),
    )
    assert audit.find_llvm_tools() == (profdata, cov)


def test_run_checked_wrapper(tmp_path):
    result = audit._run_checked([sys.executable, "-c", "pass"], tmp_path, "stub")
    assert result.returncode == 0
    with pytest.raises(audit.CoverageFailure, match="could not run"):
        audit._run_checked([str(tmp_path / "absent-tool")], tmp_path, "stub")


def test_test_binary_parsing():
    artifact = json.dumps(
        {
            "reason": "compiler-artifact",
            "executable": "/bin/testbin",
            "profile": {"test": True},
        }
    )
    stdout = "\n".join(
        [
            "not json",
            json.dumps({"reason": "build-script-executed"}),
            json.dumps(
                {
                    "reason": "compiler-artifact",
                    "executable": "/bin/lib",
                    "profile": {"test": False},
                }
            ),
            artifact,
        ]
    )
    assert audit._test_binary(stdout) == "/bin/testbin"
    with pytest.raises(audit.CoverageFailure, match="no test executable"):
        audit._test_binary("nothing here\n")


def _fake_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "lib.rs").write_text(
        "fn production() {}\n#[cfg(test)]\nmod tests {}\n"
    )
    return root


def _stub_run_coverage_steps(monkeypatch, tmp_path, workdir, **outcomes):
    """Stub find_llvm_tools/rustc_version/_run_checked for run_coverage."""
    profdata = tmp_path / "llvm-profdata"
    cov = tmp_path / "llvm-cov"
    profdata.write_text("")
    cov.write_text("")
    monkeypatch.setattr(audit, "find_llvm_tools", lambda: (profdata, cov))
    monkeypatch.setattr(audit, "rustc_version", lambda: "rustc 1.100.1 (fake)")
    artifact = json.dumps(
        {
            "reason": "compiler-artifact",
            "executable": "/bin/testbin",
            "profile": {"test": True},
        }
    )
    lcov = "SF:/repo/src/lib.rs\nDA:1,3\nDA:2,0\nend_of_record\n"

    def fake_run_checked(command, root, label, **kwargs):
        if command[0] == "cargo":
            if outcomes.get("create_profraw"):
                (workdir / "cov.profraw").write_bytes(b"stub")
            return _fake_result(
                returncode=outcomes.get("cargo_rc", 0),
                stdout=artifact,
                stderr=outcomes.get("cargo_stderr", ""),
            )
        if str(command[0]) == str(profdata):
            return _fake_result(
                returncode=outcomes.get("merge_rc", 0),
                stdout="",
                stderr="merge boom",
            )
        return _fake_result(
            returncode=outcomes.get("export_rc", 0),
            stdout=outcomes.get("export_stdout", lcov),
            stderr="export boom",
        )

    monkeypatch.setattr(audit, "_run_checked", fake_run_checked)
    return profdata, cov


def test_run_coverage_missing_lib_and_missing_cargo(monkeypatch, tmp_path):
    with pytest.raises(audit.CoverageFailure, match="src/lib.rs not found"):
        audit.run_coverage(tmp_path / "empty", tmp_path / "work")
    root = _fake_repo(tmp_path)
    monkeypatch.setattr(audit.shutil, "which", lambda _name: None)
    with pytest.raises(audit.CoverageFailure, match="cargo not found on PATH"):
        audit.run_coverage(root, tmp_path / "work")


@pytest.mark.parametrize(
    "outcomes,match",
    [
        (
            {"cargo_rc": 1, "cargo_stderr": "cargo boom"},
            "instrumented cargo test failed",
        ),
        ({"create_profraw": False}, "no .profraw files"),
        ({"create_profraw": True, "merge_rc": 1}, "llvm-profdata merge failed"),
        ({"create_profraw": True, "export_rc": 1}, "llvm-cov export failed"),
        ({"create_profraw": True, "export_stdout": ""}, "reported no lines"),
    ],
)
def test_run_coverage_failure_paths(monkeypatch, tmp_path, outcomes, match):
    root = _fake_repo(tmp_path)
    workdir = tmp_path / "work"
    _stub_run_coverage_steps(monkeypatch, tmp_path, workdir, **outcomes)
    with pytest.raises(audit.CoverageFailure, match=match):
        audit.run_coverage(root, workdir)


def test_run_coverage_success_with_stubbed_tools(monkeypatch, tmp_path):
    root = _fake_repo(tmp_path)
    workdir = tmp_path / "work"
    # A pre-existing workdir is cleared before the fresh run.
    workdir.mkdir(parents=True)
    (workdir / "stale.txt").write_text("stale")
    _stub_run_coverage_steps(monkeypatch, tmp_path, workdir, create_profraw=True)
    current = audit.run_coverage(root, workdir)
    assert current["schema_version"] == 1
    assert current["toolchain"] == "rustc 1.100.1 (fake)"
    assert current["command"] == "python3 verification/coverage_audit.py"
    # Line 1 (production) is covered; line 2 is the #[cfg(test)]
    # cutoff itself, counted only in the whole-file totals.
    assert current["non_test_lines"] == {
        "total": 1,
        "covered": 1,
        "uncovered": 0,
        "percent": 100.0,
    }
    assert current["whole_file_lines"]["total"] == 2
    assert (workdir / "coverage.lcov").is_file()


_SAMPLE_CURRENT = {
    "schema_version": 1,
    "non_test_lines": {"total": 3, "covered": 2, "uncovered": 1, "percent": 66.67},
    "whole_file_lines": {"total": 4, "covered": 3, "uncovered": 1, "percent": 75.0},
    "uncovered_ranges_non_test": [[2, 3], [5, 5]],
}


def _set_main_argv(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["coverage_audit.py", *args])


def test_main_failure_and_success_paths(monkeypatch, tmp_path, capsys):
    def raising_run(root, workdir):
        raise audit.CoverageFailure("boom")

    monkeypatch.setattr(audit, "run_coverage", raising_run)
    _set_main_argv(monkeypatch, "--root", str(tmp_path))
    assert audit.main() == 1
    assert "coverage audit: FAILED: boom" in capsys.readouterr().err

    monkeypatch.setattr(audit, "run_coverage", lambda root, workdir: _SAMPLE_CURRENT)
    _set_main_argv(monkeypatch, "--root", str(tmp_path))
    assert audit.main() == 0
    out = capsys.readouterr().out
    assert "2-3, 5" in out
    assert "coverage audit: OK" in out

    no_ranges = {**_SAMPLE_CURRENT, "uncovered_ranges_non_test": []}
    monkeypatch.setattr(audit, "run_coverage", lambda root, workdir: no_ranges)
    _set_main_argv(monkeypatch, "--root", str(tmp_path))
    assert audit.main() == 0
    assert "uncovered non-test ranges: none" in capsys.readouterr().out

    # A relative --workdir resolves under the root.
    seen = {}

    def recording_run(root, workdir):
        seen["workdir"] = workdir
        return no_ranges

    monkeypatch.setattr(audit, "run_coverage", recording_run)
    _set_main_argv(monkeypatch, "--root", str(tmp_path), "--workdir", "rel-work")
    assert audit.main() == 0
    assert seen["workdir"] == (tmp_path / "rel-work").resolve()


def test_main_json_out_and_compare_paths(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(audit, "run_coverage", lambda root, workdir: _SAMPLE_CURRENT)
    _set_main_argv(
        monkeypatch,
        "--root",
        str(tmp_path),
        "--json-out",
        "baseline-out.json",
        "--compare",
        "absent.json",
    )
    assert audit.main() == 1
    assert "cannot read baseline" in capsys.readouterr().err
    written = json.loads((tmp_path / "baseline-out.json").read_text())
    assert written == _SAMPLE_CURRENT

    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"uncovered_ranges_non_test": [[2, 2]]}))
    _set_main_argv(monkeypatch, "--root", str(tmp_path), "--compare", str(baseline))
    assert audit.main() == 1
    assert "newly uncovered" in capsys.readouterr().err

    baseline.write_text(json.dumps({"uncovered_ranges_non_test": [[2, 3], [5, 5]]}))
    _set_main_argv(monkeypatch, "--root", str(tmp_path), "--compare", str(baseline))
    assert audit.main() == 0
    assert "no newly uncovered" in capsys.readouterr().out


def test_coverage_audit_runs_as_a_script_for_help():
    result = subprocess.run(  # noqa: S603 - test runs sys.executable on the harness script with a fixed argv list; no shell
        [sys.executable, str(SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--compare" in result.stdout


def test_script_documents_pinned_toolchain_method():
    script = SCRIPT_PATH.read_text()
    for phrase in [
        "instrument-coverage",
        "llvm-tools-preview",
        "cargo test --locked",
        "non-test",
        "no percentage gate",
    ]:
        assert phrase in script, f"coverage_audit.py missing: {phrase!r}"
