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
from pathlib import Path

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
