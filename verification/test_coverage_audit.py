"""Static checks for the Rust line- and region-coverage audit.

The audit itself (``verification/coverage_audit.py``) is a manual,
local-only command: it runs the instrumented native suite under the
pinned toolchain and is deliberately not a hook or gate. These tests
stay fast and toolchain-free, like ``test_dependency_audit.py``:
they exercise the wrapper's LCOV and ``llvm-cov`` JSON parsing,
range/region compression, non-test scope delimitation and baseline
comparison directly, and pin the recorded baseline
(``docs/coverage-baseline.json``), the triage report
(``docs/coverage-report.md``) and the documented command (README +
crate rustdoc) to each other. Run with:
python3 -m pytest verification/test_coverage_audit.py
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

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


def test_parse_lcov_multi_reads_each_source_block():
    text = "\n".join(
        [
            "SF:/workspace/src/lib.rs",
            "DA:1,3",
            "end_of_record",
            "SF:/workspace/src/stats.rs",
            "DA:7,0",
            "DA:8,1",
            "end_of_record",
        ]
    )
    assert audit.parse_lcov_multi(text, ["src/lib.rs", "src/stats.rs"]) == {
        "src/lib.rs": {1: 3},
        "src/stats.rs": {7: 0, 8: 1},
    }


def _llvm_cov_json(files, functions):
    return json.dumps(
        {
            "data": [{"files": files, "functions": functions, "totals": {}}],
            "type": "llvm.coverage.json.export",
            "version": "3.1.0",
        }
    )


def test_parse_llvm_cov_regions_deduplicates_and_filters_to_emitted_files():
    # Only files listed under data[].files are measured: a dependency
    # function whose file merely ends in src/lib.rs is ignored, the
    # same span from two instantiations is one region (covered when
    # any count is positive), and file_id selects multi-file functions.
    text = _llvm_cov_json(
        [
            {"filename": "/repo/src/lib.rs"},
            {"filename": "/repo/src/stats.rs"},
        ],
        [
            {
                "filenames": ["/repo/src/lib.rs"],
                "regions": [[1, 5, 1, 20, 3, 0, 0, 0], [2, 5, 2, 9, 0, 0, 0, 0]],
            },
            {
                "filenames": ["/repo/src/lib.rs"],
                "regions": [[1, 5, 1, 20, 0, 0, 0, 0], [3, 1, 3, 2, 7, 0, 0, 0]],
            },
            {
                "filenames": ["/cargo/serde/src/lib.rs"],
                "regions": [[1, 1, 1, 9, 5, 0, 0, 0]],
            },
            {
                "filenames": ["/repo/src/lib.rs", "/repo/src/stats.rs"],
                "regions": [[9, 1, 9, 8, 2, 1, 1, 0], [7, 9, 7, 30, 0, 0, 0, 0]],
            },
        ],
    )
    assert audit.parse_llvm_cov_regions(text, ["src/lib.rs", "src/stats.rs"]) == {
        "src/lib.rs": {
            (1, 5, 1, 20, 0): 3,
            (2, 5, 2, 9, 0): 0,
            (3, 1, 3, 2, 0): 7,
            (7, 9, 7, 30, 0): 0,
        },
        "src/stats.rs": {(9, 1, 9, 8, 0): 2},
    }
    # A requested source with no emitted file simply has no regions.
    assert audit.parse_llvm_cov_regions(text, ["src/lib.rs", "src/limits.rs"]) == {
        "src/lib.rs": {
            (1, 5, 1, 20, 0): 3,
            (2, 5, 2, 9, 0): 0,
            (3, 1, 3, 2, 0): 7,
            (7, 9, 7, 30, 0): 0,
        },
        "src/limits.rs": {},
    }


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        "{}",
        '{"data": {}}',
        '{"data": []}',
        '{"data": [[]]}',
        '{"data": [{"files": {}, "functions": []}]}',
        '{"data": [{"files": [[]], "functions": []}]}',
        '{"data": [{"files": [{}], "functions": []}]}',
        '{"data": [{"files": [{"filename": 3}], "functions": []}]}',
        '{"data": [{"files": [], "functions": [[]]}]}',
        '{"data": [{"files": [], "functions": [{"filenames": [], "regions": []}]}]}',
        '{"data": [{"files": [], "functions": [{"filenames": ["/r/src/lib.rs"]}]}]}',
        '{"data": [{"files": [], "functions": [{"filenames": [3], "regions": []}]}]}',
        '{"data": [{"files": [], "functions": [{"filenames": ["/r/src/lib.rs"], "regions": [[1, 2, 3]]}]}]}',
        '{"data": [{"files": [], "functions": [{"filenames": ["/r/src/lib.rs"], "regions": [[1, 2, 3, 4, 0, 0, 0, true]]}]}]}',
        '{"data": [{"files": [], "functions": [{"filenames": ["/r/src/lib.rs"], "regions": [[1, 2, 3, 4, 0, 9, 0, 0]]}]}]}',
    ],
)
def test_parse_llvm_cov_regions_rejects_malformed_documents(text):
    with pytest.raises(audit.CoverageFailure, match="malformed"):
        audit.parse_llvm_cov_regions(text, ["src/lib.rs"])


def test_render_region_and_regions():
    assert audit.render_region([2, 9, 2, 30, 0]) == "2:9-2:30"
    assert audit.render_region([2, 9, 3, 30, 1]) == "2:9-3:30#1"
    assert audit.render_regions(
        [[5, 1, 5, 2, 0], [2, 9, 2, 30, 0], [2, 9, 2, 30, 0]]
    ) == ("2:9-2:30, 5:1-5:2")
    assert audit.render_regions([]) == "none"


def test_summarize_counts_regions_by_non_test_cutoff():
    counts = {1: 4, 2: 0, 100: 0}
    regions = {(1, 5, 1, 9, 0): 3, (2, 5, 2, 9, 0): 0, (100, 1, 100, 2, 0): 5}
    summary = audit.summarize(counts, cutoff=50, regions=regions)
    assert summary["non_test_regions"] == {
        "total": 2,
        "covered": 1,
        "uncovered": 1,
        "percent": 50.0,
    }
    assert summary["whole_file_regions"] == {
        "total": 3,
        "covered": 2,
        "uncovered": 1,
        "percent": 66.67,
    }
    assert summary["uncovered_regions_non_test"] == [[2, 5, 2, 9, 0]]
    # No regions at all: zero totals with a 0.0 percent, never a
    # division by zero (the lib.rs/limits.rs shape in the baseline).
    empty = audit.summarize({}, cutoff=50)
    assert empty["non_test_regions"] == {
        "total": 0,
        "covered": 0,
        "uncovered": 0,
        "percent": 0.0,
    }
    assert empty["uncovered_regions_non_test"] == []


def test_summarize_sources_aggregates_regions():
    summary = audit.summarize_sources(
        {"src/lib.rs": {1: 1}, "src/stats.rs": {1: 0}},
        {"src/lib.rs": 10, "src/stats.rs": 10},
        {
            "src/lib.rs": {(1, 1, 1, 5, 0): 2},
            "src/stats.rs": {(1, 1, 1, 5, 0): 0, (2, 1, 2, 5, 0): 1},
        },
    )
    assert summary["non_test_regions"] == {
        "total": 3,
        "covered": 2,
        "uncovered": 1,
        "percent": 66.67,
    }
    assert summary["whole_file_regions"]["total"] == 3
    assert summary["files"]["src/stats.rs"]["uncovered_regions_non_test"] == [
        [1, 1, 1, 5, 0]
    ]
    # Region-free sources aggregate to a 0.0 region percent, not a crash.
    assert audit.summarize_sources({"src/lib.rs": {1: 1}}, {"src/lib.rs": 10})[
        "non_test_regions"
    ] == {
        "total": 0,
        "covered": 0,
        "uncovered": 0,
        "percent": 0.0,
    }


def test_new_uncovered_regions_detects_only_unrecorded_regions():
    current = {
        "files": {
            "src/lib.rs": {
                "uncovered_regions_non_test": [[2, 9, 2, 30, 0], [5, 1, 5, 2, 0]]
            },
            "src/stats.rs": {"uncovered_regions_non_test": [[9, 1, 9, 8, 0]]},
        }
    }
    baseline = {
        "files": {"src/lib.rs": {"uncovered_regions_non_test": [[2, 9, 2, 30, 0]]}}
    }
    # src/stats.rs is absent from the baseline: its region is new.
    assert audit.new_uncovered_regions(current, baseline) == [
        "src/lib.rs:5:1-5:2",
        "src/stats.rs:9:1-9:8",
    ]
    assert audit.new_uncovered_regions(current, current) == []


def test_new_uncovered_regions_schema2_baseline_records_none():
    current = {
        "files": {"src/lib.rs": {"uncovered_regions_non_test": [[2, 9, 2, 30, 0]]}}
    }
    schema2 = {"files": {"src/lib.rs": {"uncovered_ranges_non_test": [[2, 2]]}}}
    assert audit.new_uncovered_regions(current, schema2) == ["src/lib.rs:2:9-2:30"]
    assert audit.new_uncovered_regions({"files": {}}, schema2) == []


@pytest.mark.parametrize(
    "current,baseline",
    [
        ([], {"files": {}}),
        ({"files": {}}, []),
        ({"files": []}, {"files": {}}),
        ({"files": {}}, {"files": []}),
        ({"files": {"src/lib.rs": []}}, {"files": {}}),
        ({"files": {"src/lib.rs": {}}}, {"files": {"src/lib.rs": []}}),
        (
            {"files": {"src/lib.rs": {"uncovered_regions_non_test": "2:9-2:30"}}},
            {"files": {}},
        ),
        (
            {"files": {"src/lib.rs": {"uncovered_regions_non_test": [[2, 9, 2, 30]]}}},
            {"files": {}},
        ),
        (
            {
                "files": {
                    "src/lib.rs": {"uncovered_regions_non_test": [[2, 9, 2, "30", 0]]}
                }
            },
            {"files": {}},
        ),
        (
            {
                "files": {
                    "src/lib.rs": {"uncovered_regions_non_test": [[2, 9, 2, 30, True]]}
                }
            },
            {"files": {}},
        ),
        (
            {"files": {"src/lib.rs": {}}},
            {"files": {"src/lib.rs": {"uncovered_regions_non_test": [[2, 9]]}}},
        ),
    ],
)
def test_new_uncovered_regions_rejects_malformed_documents(current, baseline):
    with pytest.raises(audit.CoverageFailure, match="malformed"):
        audit.new_uncovered_regions(current, baseline)


def test_new_uncovered_lines_detects_only_unrecorded_lines():
    current = {
        "files": {
            "src/lib.rs": {"uncovered_ranges_non_test": [[2, 4]]},
            "src/stats.rs": {"uncovered_ranges_non_test": [[9, 10]]},
        }
    }
    baseline = {"files": {"src/lib.rs": {"uncovered_ranges_non_test": [[2, 3]]}}}
    # src/stats.rs is absent from the baseline: all its ranges are new.
    assert audit.new_uncovered_lines(current, baseline) == [
        "src/lib.rs:4",
        "src/stats.rs:9-10",
    ]
    assert audit.new_uncovered_lines(baseline, baseline) == []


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
    # Valid JSON of the wrong shape must fail as CoverageFailure,
    # not as a raw ValueError/TypeError traceback.
    with pytest.raises(audit.CoverageFailure, match="malformed"):
        audit.expand_ranges(ranges)


@pytest.mark.parametrize(
    "current,baseline",
    [
        ([], {"files": {}}),
        ({"files": {}}, []),
        ({"files": {}}, None),
        ({"files": []}, {"files": {}}),
        ({"files": {}}, {"files": []}),
        ({"files": {"src/lib.rs": []}}, {"files": {}}),
        ({"files": {"src/lib.rs": {}}}, {"files": {"src/lib.rs": []}}),
        (
            {"files": {"src/lib.rs": {"uncovered_ranges_non_test": [["a", "b"]]}}},
            {"files": {}},
        ),
        (
            {"files": {"src/lib.rs": {"uncovered_ranges_non_test": [[1, 2]]}}},
            {"files": {"src/lib.rs": {"uncovered_ranges_non_test": [[2, 1]]}}},
        ),
    ],
)
def test_new_uncovered_lines_rejects_malformed_documents(current, baseline):
    with pytest.raises(audit.CoverageFailure, match="malformed"):
        audit.new_uncovered_lines(current, baseline)


def test_new_uncovered_lines_missing_keys_record_no_ranges():
    # Absent per-source entries / range keys keep the previous
    # semantics: nothing recorded, so nothing is newly uncovered
    # from an empty current summary.
    assert audit.new_uncovered_lines({"files": {"src/lib.rs": {}}}, {}) == []
    assert audit.new_uncovered_lines({}, {"files": {"src/lib.rs": []}}) == []


def test_baseline_is_internally_consistent_and_matches_sources():
    assert BASELINE["schema_version"] == 3
    assert BASELINE["schema_version"] == audit.BASELINE_SCHEMA_VERSION
    assert BASELINE["source"] == "src/*.rs (non-test modules)"
    assert BASELINE["toolchain"].startswith("rustc 1.100.1")
    assert BASELINE["command"] == "python3 verification/coverage_audit.py"
    non_test = BASELINE["non_test_lines"]
    assert non_test["covered"] + non_test["uncovered"] == non_test["total"]
    assert non_test["percent"] == round(
        100.0 * non_test["covered"] / non_test["total"], 2
    )
    non_test_regions = BASELINE["non_test_regions"]
    assert (
        non_test_regions["covered"] + non_test_regions["uncovered"]
        == non_test_regions["total"]
    )
    assert non_test_regions["percent"] == round(
        100.0 * non_test_regions["covered"] / non_test_regions["total"], 2
    )
    # Region floor on the recorded baseline (the analogue of the 98%
    # line floor below): a re-record that silently drops region
    # coverage tests must fail here. Regions sit well below lines
    # because every `?` error edge is its own region (see the report).
    assert non_test_regions["percent"] >= 92.0
    # The recorded sources are exactly the production modules: every
    # src/*.rs file except the four test-only modules.
    expected_sources = sorted(
        f"src/{path.name}"
        for path in (ROOT / "src").glob("*.rs")
        if path.name
        not in {
            "boundary_sweep_tests.rs",
            "golden_tests.rs",
            "tests.rs",
            "wasm_tests.rs",
        }
    )
    assert BASELINE["sources"] == expected_sources
    assert sorted(BASELINE["files"]) == expected_sources
    total_uncovered = 0
    total_uncovered_regions = 0
    for name in expected_sources:
        summary = BASELINE["files"][name]
        file_non_test = summary["non_test_lines"]
        uncovered_lines = audit.expand_ranges(summary["uncovered_ranges_non_test"])
        assert len(uncovered_lines) == file_non_test["uncovered"], name
        total_uncovered += file_non_test["uncovered"]
        # Every recorded uncovered line is non-test code in the current
        # source, and the recorded cutoff is the real first test module
        # (or whole-file + 1 for a module with no test declaration).
        source_lines = (ROOT / name).read_text().splitlines()
        try:
            expected_cutoff = audit.non_test_cutoff(source_lines)
        except audit.CoverageFailure:
            expected_cutoff = len(source_lines) + 1
        assert summary["non_test_cutoff_line"] == expected_cutoff, name
        if uncovered_lines:
            assert max(uncovered_lines) < expected_cutoff, name
        # Regions: counts agree with the uncovered span list, spans are
        # the canonical sorted/unique form, and every span starts in
        # non-test code and ends inside the current source.
        for key in ("non_test_regions", "whole_file_regions"):
            regions = summary[key]
            assert regions["covered"] + regions["uncovered"] == regions["total"], (
                name,
                key,
            )
            expected_percent = (
                round(100.0 * regions["covered"] / regions["total"], 2)
                if regions["total"]
                else 0.0
            )
            assert regions["percent"] == expected_percent, (name, key)
        spans = [tuple(span) for span in summary["uncovered_regions_non_test"]]
        assert len(spans) == summary["non_test_regions"]["uncovered"], name
        assert spans == sorted(set(spans)), name
        total_uncovered_regions += len(spans)
        for start_line, _start_col, end_line, _end_col, _kind in spans:
            assert 1 <= start_line < expected_cutoff, (name, start_line)
            assert end_line <= len(source_lines), (name, end_line)
    assert total_uncovered == non_test["uncovered"]
    assert total_uncovered_regions == non_test_regions["uncovered"]
    whole_regions = BASELINE["whole_file_regions"]
    assert whole_regions["percent"] == round(
        100.0 * whole_regions["covered"] / whole_regions["total"], 2
    )
    for key in ("non_test_regions", "whole_file_regions"):
        for field in ("total", "covered", "uncovered"):
            assert BASELINE[key][field] == sum(
                BASELINE["files"][name][key][field] for name in expected_sources
            ), (key, field)
    # The audit found the wrappers worth covering: the recorded
    # baseline must not silently regress to wrapper-scale gaps. The
    # floor tracks the recorded baseline: the §10.15 VAR(p) module adds
    # 573 non-test lines at 93.7% (its remaining gaps are defensive
    # error edges), the §10.16 unobserved-components module adds
    # 496 non-test lines at 98.99%, the §10.11 Lomb-Scargle export
    # adds its native-covered core plus the usual WASM-only wrapper
    # lines, the §10.19 VECM module adds 667 non-test lines at 99.1%,
    # the §10.9 MSTL export adds its native-covered decomposition
    # plus one more WASM-only wrapper (its error edges run only under
    # wasm-pack), and the §10.9 Zivot-Andrews export adds its
    # native-covered break loop plus the usual WASM-only wrapper and
    # defensive pre-check guards; the §10.20 VARMAX module adds 1,219
    # non-test lines at 95.73% (multivariate Kalman MLE with its
    # defensive error edges, untaken trend spellings, the
    # observed-information repairs and the wasm-only wrappers), and
    # the global percentage is 96.38%. 96.3 still fails a
    # wrapper-scale regression.
    assert non_test["percent"] >= 96.3


def test_report_triages_every_baseline_range():
    for name, summary in BASELINE["files"].items():
        for start, end in summary["uncovered_ranges_non_test"]:
            rendered = f"{name}:{start}" if start == end else f"{name}:{start}-{end}"
            assert rendered in REPORT, (
                f"docs/coverage-report.md missing triage: {rendered}"
            )
        for span in summary["uncovered_regions_non_test"]:
            rendered = f"{name}:{audit.render_region(span)}"
            assert rendered in REPORT, (
                f"docs/coverage-report.md missing region triage: {rendered}"
            )
    for phrase in [
        "python3 verification/coverage_audit.py --compare docs/coverage-baseline.json",
        "python3 verification/coverage_audit.py --json-out docs/coverage-baseline.json",
        "rustup component add llvm-tools-preview",
        "rustc 1.100.1" if "rustc 1.100.1" in REPORT else "1.100.1",
        "not** a gate",
        "wasm-pack test --node",
        # Region increment (schema 3): the JSON export, the recorded
        # keys and the Branches-0 caveat the regions close around.
        "schema 3",
        "uncovered_regions_non_test",
        "llvm-cov",
        "Branches 0",
        "per-function regions",
    ]:
        assert phrase in REPORT, f"coverage report missing: {phrase!r}"


def test_coverage_audit_is_manual_only_not_a_hook():
    # Deliberately outside the commit/push hooks: a percentage gate
    # would be flaky, and the project has no CI/CD by owner decision.
    assert "coverage_audit" not in CONFIG
    # The sole workflow (pages.yml) builds site/ (site-test-gated) and deploys it.
    pages = (ROOT / ".github" / "workflows" / "pages.yml").read_text()
    assert "coverage_audit" not in pages
    readme = README.read_text()
    assert "python3 verification/coverage_audit.py" in readme
    assert "docs/coverage-report.md" in readme
    lib_text = LIB_RS.read_text()
    crate_docs = lib_text.split("\nmod error;", 1)[0]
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


def test_test_binary_skips_non_object_json_lines():
    # Cargo lines that are valid JSON but not message objects (bare
    # scalars/lists from interleaved output), compiler-artifact
    # messages with a non-object/missing profile, and one with no
    # executable are all skipped -- never an AttributeError -- and
    # the real test artifact still wins.
    stdout = "\n".join(
        [
            "123",
            '"just a string"',
            "null",
            "[]",
            json.dumps(
                {
                    "reason": "compiler-artifact",
                    "executable": "/bin/no-profile",
                }
            ),
            json.dumps(
                {
                    "reason": "compiler-artifact",
                    "executable": "/bin/list-profile",
                    "profile": [],
                }
            ),
            json.dumps(
                {
                    "reason": "compiler-artifact",
                    "profile": {"test": True},
                }
            ),
            json.dumps(
                {
                    "reason": "compiler-artifact",
                    "executable": "/bin/testbin",
                    "profile": {"test": True},
                }
            ),
        ]
    )
    assert audit._test_binary(stdout) == "/bin/testbin"
    with pytest.raises(audit.CoverageFailure, match="no test executable"):
        audit._test_binary('123\n"text"\nnull\n[]\n')


def _fake_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "lib.rs").write_text(
        "fn production() {}\n#[cfg(test)]\nmod tests {}\n"
    )
    # A production module with no #[cfg(test)] declaration counts in
    # full; a test-only module is excluded from the source list.
    (root / "src" / "stats.rs").write_text("pub(crate) fn helper() {}\n")
    (root / "src" / "tests.rs").write_text("#[test]\nfn it_works() {}\n")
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
    lcov = (
        "SF:/repo/src/lib.rs\nDA:1,3\nDA:2,0\nend_of_record\n"
        "SF:/repo/src/stats.rs\nDA:1,2\nend_of_record\n"
    )
    # The JSON export is the same llvm-cov export without
    # --format=lcov. lib.rs line 2 is its non-test cutoff, so the
    # region starting there counts only in the whole-file totals.
    llvm_json = _llvm_cov_json(
        [{"filename": "/repo/src/lib.rs"}, {"filename": "/repo/src/stats.rs"}],
        [
            {
                "filenames": ["/repo/src/lib.rs"],
                "regions": [[1, 5, 1, 20, 3, 0, 0, 0], [2, 5, 2, 9, 0, 0, 0, 0]],
            },
            {
                "filenames": ["/repo/src/stats.rs"],
                "regions": [[1, 5, 1, 20, 2, 0, 0, 0]],
            },
        ],
    )

    def fake_run_checked(command, root, label, **kwargs):
        if "commands" in outcomes:
            outcomes["commands"].append(list(command))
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
        if "--format=lcov" in command:
            return _fake_result(
                returncode=outcomes.get("export_rc", 0),
                stdout=outcomes.get("export_stdout", lcov),
                stderr="export boom",
            )
        return _fake_result(
            returncode=outcomes.get("json_export_rc", 0),
            stdout=outcomes.get("json_export_stdout", llvm_json),
            stderr="json export boom",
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
        ({"create_profraw": True, "json_export_rc": 1}, "llvm-cov JSON export failed"),
        ({"create_profraw": True, "json_export_stdout": ""}, "malformed llvm-cov JSON"),
        (
            {
                "create_profraw": True,
                "json_export_stdout": '{"data": [{"files": [], "functions": []}]}',
            },
            "reported no regions",
        ),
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
    commands: list[list[str]] = []
    _stub_run_coverage_steps(
        monkeypatch, tmp_path, workdir, create_profraw=True, commands=commands
    )
    current = audit.run_coverage(root, workdir)
    assert current["schema_version"] == 3
    assert current["toolchain"] == "rustc 1.100.1 (fake)"
    assert current["command"] == "python3 verification/coverage_audit.py"
    assert current["sources"] == ["src/lib.rs", "src/stats.rs"]
    # lib.rs line 1 (production) is covered; line 2 is the #[cfg(test)]
    # cutoff itself, counted only in the whole-file totals. The
    # stats.rs module has no test declaration, so its line counts.
    assert current["non_test_lines"] == {
        "total": 2,
        "covered": 2,
        "uncovered": 0,
        "percent": 100.0,
    }
    assert current["whole_file_lines"]["total"] == 3
    # Regions follow the same cutoff by start line: the lib.rs region
    # starting on line 2 is whole-file only, so both non-test regions
    # (lib.rs line 1, stats.rs line 1) are covered.
    assert current["non_test_regions"] == {
        "total": 2,
        "covered": 2,
        "uncovered": 0,
        "percent": 100.0,
    }
    assert current["whole_file_regions"] == {
        "total": 3,
        "covered": 2,
        "uncovered": 1,
        "percent": 66.67,
    }
    assert current["files"]["src/lib.rs"]["uncovered_regions_non_test"] == []
    assert (workdir / "coverage.lcov").is_file()
    assert (workdir / "coverage.json").is_file()
    # Two exports of the same binary/profile/sources: LCOV with
    # --format=lcov, JSON with no --format at all.
    exports = [cmd for cmd in commands if "export" in cmd]
    assert len(exports) == 2
    assert any("--format=lcov" in cmd for cmd in exports)
    assert any("--format=lcov" not in cmd for cmd in exports)
    for cmd in exports:
        assert "/bin/testbin" in cmd
        assert any("merged.profdata" in arg for arg in cmd)
        assert any(arg.endswith("lib.rs") for arg in cmd)


_SAMPLE_CURRENT = {
    "schema_version": 3,
    "non_test_lines": {"total": 3, "covered": 2, "uncovered": 1, "percent": 66.67},
    "whole_file_lines": {"total": 4, "covered": 3, "uncovered": 1, "percent": 75.0},
    "non_test_regions": {"total": 10, "covered": 8, "uncovered": 2, "percent": 80.0},
    "whole_file_regions": {"total": 12, "covered": 9, "uncovered": 3, "percent": 75.0},
    "files": {
        "src/lib.rs": {
            "uncovered_ranges_non_test": [[2, 3]],
            "uncovered_regions_non_test": [[2, 9, 2, 30, 0]],
        },
        "src/stats.rs": {
            "uncovered_ranges_non_test": [[5, 6]],
            "uncovered_regions_non_test": [[5, 1, 5, 2, 0]],
        },
    },
}


def _sample_baseline():
    # _SAMPLE_CURRENT is a JSON-shaped literal, so its inferred type
    # is a heterogeneous dict; name the per-file shape explicitly
    # instead of reaching through object-typed values.
    files = cast("dict[str, dict[str, list[list[int]]]]", _SAMPLE_CURRENT["files"])
    return {
        "files": {
            name: {
                "uncovered_ranges_non_test": summary["uncovered_ranges_non_test"],
                "uncovered_regions_non_test": summary["uncovered_regions_non_test"],
            }
            for name, summary in files.items()
        }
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
    assert "src/lib.rs: 2-3" in out
    assert "src/stats.rs: 5-6" in out
    assert "non-test regions: 8/10 regions covered (80.0%)" in out
    assert "src/lib.rs: 2:9-2:30" in out
    assert "src/stats.rs: 5:1-5:2" in out
    assert "coverage audit: OK" in out

    no_ranges = {
        **_SAMPLE_CURRENT,
        "files": {
            "src/lib.rs": {
                "uncovered_ranges_non_test": [],
                "uncovered_regions_non_test": [],
            },
            "src/stats.rs": {
                "uncovered_ranges_non_test": [],
                "uncovered_regions_non_test": [],
            },
        },
    }
    monkeypatch.setattr(audit, "run_coverage", lambda root, workdir: no_ranges)
    _set_main_argv(monkeypatch, "--root", str(tmp_path))
    assert audit.main() == 0
    out = capsys.readouterr().out
    assert "uncovered non-test ranges: none" in out
    assert "uncovered non-test regions: none" in out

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

    # Lines-only regression: the regions match, so only the line
    # section is reported.
    baseline = tmp_path / "baseline.json"
    lines_only = _sample_baseline()
    lines_only["files"]["src/lib.rs"]["uncovered_ranges_non_test"] = [[2, 2]]
    lines_only["files"]["src/stats.rs"]["uncovered_ranges_non_test"] = []
    baseline.write_text(json.dumps(lines_only))
    _set_main_argv(monkeypatch, "--root", str(tmp_path), "--compare", str(baseline))
    assert audit.main() == 1
    err = capsys.readouterr().err
    assert "newly uncovered non-test lines" in err
    assert "src/lib.rs:3" in err
    assert "src/stats.rs:5-6" in err
    assert "newly uncovered non-test regions" not in err

    # Regions-only regression: the lines match, so only the region
    # section is reported (the Branches-0 blind spot, now visible).
    regions_only = _sample_baseline()
    regions_only["files"]["src/lib.rs"]["uncovered_regions_non_test"] = []
    baseline.write_text(json.dumps(regions_only))
    _set_main_argv(monkeypatch, "--root", str(tmp_path), "--compare", str(baseline))
    assert audit.main() == 1
    err = capsys.readouterr().err
    assert "newly uncovered non-test regions" in err
    assert "src/lib.rs:2:9-2:30" in err
    assert "newly uncovered non-test lines" not in err

    baseline.write_text(json.dumps(_sample_baseline()))
    _set_main_argv(monkeypatch, "--root", str(tmp_path), "--compare", str(baseline))
    assert audit.main() == 0
    assert "no newly uncovered non-test lines or regions" in capsys.readouterr().out


def test_main_compare_rejects_malformed_baseline_shapes(monkeypatch, tmp_path, capsys):
    # A baseline that is valid JSON of the wrong shape (or invalid
    # JSON) fails loudly with exit 1 and no traceback, like a
    # missing baseline already does.
    monkeypatch.setattr(audit, "run_coverage", lambda root, workdir: _SAMPLE_CURRENT)
    baseline = tmp_path / "baseline.json"
    for text, phrase in [
        ("[]", "cannot compare against baseline"),
        ('{"files": []}', "malformed"),
        (
            '{"files": {"src/lib.rs": {"uncovered_ranges_non_test": [["a", "b"]]}}}',
            "malformed",
        ),
        (
            '{"files": {"src/lib.rs": {"uncovered_regions_non_test": [[2, 9, 2]]}}}',
            "malformed",
        ),
        ("{not json", "cannot read baseline"),
    ]:
        baseline.write_text(text)
        _set_main_argv(monkeypatch, "--root", str(tmp_path), "--compare", str(baseline))
        assert audit.main() == 1, text
        err = capsys.readouterr().err
        assert phrase in err, text
        assert "Traceback" not in err, text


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
        # Region increment (schema 3): the JSON export, its keys and
        # the deduplication contract.
        "per-function regions",
        "parse_llvm_cov_regions",
        "uncovered_regions_non_test",
        "new_uncovered_regions",
        "coverage.json",
    ]:
        assert phrase in script, f"coverage_audit.py missing: {phrase!r}"
