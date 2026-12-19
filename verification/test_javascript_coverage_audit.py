"""Static checks for the JavaScript line- and branch-coverage audit.

The audit itself (``verification/javascript_coverage_audit.py``) is
a manual, local-only command: it unions Node >= 20 ``NODE_V8_COVERAGE``
over the demo pure suite, the web-glue suite (real web package plus
stub-package scenarios) and ``test_check_javascript.py``, and is
deliberately not a hook or gate. These tests stay fast like
``test_python_coverage_audit.py`` (the Python counterpart): they
exercise the wrapper's V8 summarising (lines and branches), range/
branch rendering, Node-version requirement, subprocess-runner and
``run_coverage`` failure paths, and baseline comparison directly
(with subprocesses stubbed), run the script as a ``--help``
subprocess for its ``__main__`` entry, and pin the recorded
baseline (``docs/javascript-coverage-baseline.json``), the triage
report (``docs/javascript-coverage-report.md``) and the documented
command (README + verification harness) to each other. Run with:
python3 -m pytest verification/test_javascript_coverage_audit.py
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "verification" / "javascript_coverage_audit.py"
BASELINE_PATH = ROOT / "docs" / "javascript-coverage-baseline.json"
REPORT_PATH = ROOT / "docs" / "javascript-coverage-report.md"
README = ROOT / "README.md"
HARNESS_DOC = ROOT / "docs" / "verification-harness.md"
CONFIG = (ROOT / ".pre-commit-config.yaml").read_text()

EXPECTED_SOURCES = [
    "demo/demo.js",
    "verification/check_javascript.mjs",
]

EXPECTED_SUITE = [
    "demo/demo.test.mjs",
    "demo/demo.web.test.mjs",
    "verification/test_check_javascript.py",
]

# Floors recorded from the triaged baseline: a re-recorded baseline
# that drops a measured file below its floor has silently lost a
# triage test. These are pins on the *recorded baseline*, not a
# hook percentage gate: the audit itself never fails on a percentage.
BASELINE_LINE_PERCENT_FLOORS = {
    "demo/demo.js": 98.0,
    "verification/check_javascript.mjs": 98.0,
}
BASELINE_BRANCH_PERCENT_FLOORS = {
    "demo/demo.js": 98.0,
    "verification/check_javascript.mjs": 98.0,
}


def load_audit():
    spec = importlib.util.spec_from_file_location(
        "javascript_coverage_audit", SCRIPT_PATH
    )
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
    with pytest.raises(audit.JavascriptCoverageFailure, match="malformed"):
        audit.expand_ranges(ranges)


def test_render_branches_and_line_span_for_arc():
    assert audit.render_branches([[27667, 27764], [10, 20], [10, 20]]) == (
        "10-20, 27667-27764"
    )
    assert audit.render_branches([]) == "none"
    text = "aa\nbbbb\nc\n"
    # Code-unit offsets (ASCII here): line 1 at 0, line 2 at 3, line 3 at 8.
    assert audit.line_span_for_arc(text, [3, 8]) == (2, 2)
    assert audit.line_span_for_arc(text, [3, 9]) == (2, 3)
    assert audit.line_span_for_arc(text, [0, 1]) == (1, 1)


def test_line_starts_and_span_use_utf16_units_not_utf8_bytes():
    # V8 offsets are UTF-16 code units, not UTF-8 bytes: BMP
    # characters above U+007F ('é', '—') are 1 unit but 2-3 UTF-8
    # bytes, and an astral character ('😀', above U+FFFF) is
    # 2 units but 4 UTF-8 bytes. Line starts in the byte domain
    # drifted every later query in demo.js (em dashes, '§', '…').
    assert audit.line_starts("é\n") == [0, 2]
    assert audit.line_starts("—\n") == [0, 2]
    assert audit.line_starts("😀\n") == [0, 3]
    # Units: line 1 = é(0) 😀(1-2) \n(3); line 2 = a(4) b(5) \n(6);
    # line 3 = c(7).
    text = "é😀\nab\nc"
    assert audit.line_starts(text) == [0, 4, 7]
    assert audit.line_span_for_arc(text, [4, 6]) == (2, 2)
    # The arc's last unit is line 2's newline, still line 2.
    assert audit.line_span_for_arc(text, [4, 7]) == (2, 2)
    assert audit.line_span_for_arc(text, [7, 8]) == (3, 3)
    assert audit.line_span_for_arc(text, [0, 4]) == (1, 1)


def test_summarize_does_not_query_past_short_zero_ranges_after_multibyte():
    # Regression for the UTF-8 line-start drift: the byte-domain
    # start of line 3 below is 8, which would query past the
    # short zero-count range (6, 8) and read the line as covered
    # by the executed outer range. In code units line 3 starts
    # at 6, inside the zero range, so it is uncovered.
    text = "éé\nab\ncd\n"  # code-unit line starts 0, 3, 6
    summary = audit.summarize_source(text, [[("f", [(0, 9, 1), (6, 8, 0)])]])
    assert summary["uncovered_ranges"] == [[3, 3]]
    assert summary["lines"] == {
        "total": 3,
        "covered": 2,
        "uncovered": 1,
        "percent": 66.67,
    }
    assert summary["uncovered_branches"] == [[6, 8]]

    # Astral variant: '😀' is 2 units, so line 2 starts at unit 3
    # (byte offset 5 would again skip the (3, 5) zero range).
    text = "😀\nab\n"
    summary = audit.summarize_source(text, [[("f", [(0, 6, 1), (3, 5, 0)])]])
    assert summary["uncovered_ranges"] == [[2, 2]]
    assert summary["uncovered_branches"] == [[3, 5]]

    # And the end-of-file fabrication: line 3's first unit (4) is
    # inside the executed module range (0, 5), but its UTF-8 byte
    # offset (5) is not covered by any range at all.
    text = "é\nx\n}"
    summary = audit.summarize_source(text, [[("f", [(0, 5, 1)])]])
    assert summary["lines"]["percent"] == 100.0
    assert summary["uncovered_ranges"] == []


def test_normalise_source_resolves_copies_by_basename():
    demo = "demo/demo.js"
    checker = "verification/check_javascript.mjs"
    assert audit.normalise_source("file:///workspace/demo/demo.js") == demo
    assert audit.normalise_source("file:///workspace/pkg/demo.js") == demo
    assert audit.normalise_source("file:///tmp/demo-web-stub-AbC/demo.js") == demo
    assert (
        audit.normalise_source("file:///tmp/tree/verification/check_javascript.mjs")
        == checker
    )
    assert audit.normalise_source("file:///workspace/demo/demo.test.mjs") is None
    assert audit.normalise_source("file:///workspace/demo/web-glue-harness.mjs") is None
    assert (
        audit.normalise_source("file:///workspace/pkg/time_series_wasm_v3.js") is None
    )
    assert audit.normalise_source("node:internal/test_runner") is None
    assert audit.normalise_source(None) is None
    assert audit.normalise_source(42) is None


def test_parse_and_require_node_version(monkeypatch):
    assert audit.parse_node_version("v20.19.2\n") == "20.19.2"
    with pytest.raises(audit.JavascriptCoverageFailure, match="could not parse"):
        audit.parse_node_version("no version here")

    def fake_run_factory(returncode=0, stdout="", stderr="", raises=None):
        def fake_run(command, **kwargs):
            assert command[1] == "--version"
            if raises is not None:
                raise raises
            return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

        return fake_run

    monkeypatch.setattr(audit.shutil, "which", lambda _name: "/fake/node")
    monkeypatch.setattr(
        audit.subprocess,
        "run",
        fake_run_factory(stdout="v22.5.1\n"),
    )
    path, version = audit.require_node()
    assert (str(path), version) == ("/fake/node", "22.5.1")

    monkeypatch.setattr(audit.shutil, "which", lambda _name: None)
    with pytest.raises(audit.JavascriptCoverageFailure, match="not found on PATH"):
        audit.require_node()

    monkeypatch.setattr(audit.shutil, "which", lambda _name: "/fake/node")
    monkeypatch.setattr(audit.subprocess, "run", fake_run_factory(stdout="v18.19.0\n"))
    with pytest.raises(audit.JavascriptCoverageFailure, match="required"):
        audit.require_node()

    monkeypatch.setattr(
        audit.subprocess,
        "run",
        fake_run_factory(returncode=2, stdout="", stderr="boom"),
    )
    with pytest.raises(audit.JavascriptCoverageFailure, match="exit code 2"):
        audit.require_node()

    monkeypatch.setattr(
        audit.subprocess,
        "run",
        fake_run_factory(raises=OSError("cannot exec")),
    )
    with pytest.raises(audit.JavascriptCoverageFailure, match="node --version failed"):
        audit.require_node()


def _functions(*specs):
    """Fabricated V8 functions: (name, [(start, end, count), ...])."""
    return [(name, list(ranges)) for name, ranges in specs]


def test_summarize_source_lines_and_branches():
    text = "a\nb\nc\nd\n"  # lines at code-unit offsets 0, 2, 4, 6
    # One process: block (2,6) never runs; line 4 falls back to the
    # executed outer range (0,8).
    summary = audit.summarize_source(text, [[("f", [(0, 8, 1), (2, 6, 0)])]])
    assert summary["lines"] == {
        "total": 4,
        "covered": 2,
        "uncovered": 2,
        "percent": 50.0,
    }
    assert summary["uncovered_ranges"] == [[2, 3]]
    assert summary["branches"] == {
        "total": 2,
        "covered": 1,
        "uncovered": 1,
        "percent": 50.0,
    }
    assert summary["uncovered_branches"] == [[2, 6]]

    # A second process executing a sub-block (2,4) and the (4,6)
    # block covers lines 2-3 and every branch range by union.
    summary = audit.summarize_source(
        text,
        [
            _functions(("f", [(0, 8, 1), (2, 6, 0)]), ("g", [(2, 4, 5)])),
            _functions(("f", [(0, 8, 1), (4, 6, 3)])),
        ],
    )
    assert summary["lines"]["percent"] == 100.0
    assert summary["uncovered_ranges"] == []
    assert summary["branches"]["uncovered"] == 0
    assert summary["branches"]["total"] == 4

    # Zero totals: lines report 0.0%, branches 100.0% (no partial
    # branch to triage), as in the Python audit.
    summary = audit.summarize_source("", [[("f", [(0, 1, 0)])]])
    assert summary["lines"] == {
        "total": 0,
        "covered": 0,
        "uncovered": 0,
        "percent": 0.0,
    }
    assert summary["branches"]["percent"] == 100.0


def test_offset_covered_keeps_the_first_best_range_on_a_tie():
    # Two ranges covering the same offset with equal span/start:
    # the second candidate is not smaller, so the first range's
    # count decides (and the reverse order flips the verdict).
    covered_first = [("f", [(0, 8, 1)]), ("g", [(0, 8, 0)])]
    assert audit._offset_covered(covered_first, 0) is True
    zero_first = [("g", [(0, 8, 0)]), ("f", [(0, 8, 1)])]
    assert audit._offset_covered(zero_first, 0) is False
    # A wider later range never shadows a narrower executed one.
    wider_later = [("f", [(0, 8, 1)]), ("h", [(0, 12, 0)])]
    assert audit._offset_covered(wider_later, 0) is True
    assert audit._offset_covered([], 0) is False


def test_validate_functions_rejects_malformed_entries():
    path = Path("coverage-1.json")
    source = "demo/demo.js"
    for entry, phrase in [
        ({}, "'functions' must be a list"),
        ({"functions": "nope"}, "'functions' must be a list"),
        ({"functions": [42]}, "function entries must be objects"),
        (
            {"functions": [{"functionName": "f", "ranges": "nope"}]},
            "non-empty 'ranges' list",
        ),
        (
            {"functions": [{"functionName": "f", "ranges": []}]},
            "non-empty 'ranges' list",
        ),
        (
            {"functions": [{"functionName": "f", "ranges": [42]}]},
            "range entries must be objects",
        ),
    ]:
        with pytest.raises(audit.JavascriptCoverageFailure, match="malformed") as exc:
            audit._validate_functions(entry, path, source)
        assert phrase in str(exc.value), entry


def test_read_v8_processes_rejects_non_object_result_entries(tmp_path):
    v8_dir = tmp_path / "v8"
    v8_dir.mkdir()
    (v8_dir / "coverage-1.json").write_text(json.dumps({"result": [42]}))
    with pytest.raises(audit.JavascriptCoverageFailure, match="malformed"):
        audit._read_v8_processes(v8_dir)


def test_web_package_dir_honours_the_environment_override(monkeypatch, tmp_path):
    root = tmp_path / "repo"
    monkeypatch.delenv("DEMO_WEB_PKG_DIR", raising=False)
    assert audit._web_package_dir(root) == root / "pkg"
    absolute = tmp_path / "elsewhere" / "pkg"
    monkeypatch.setenv("DEMO_WEB_PKG_DIR", str(absolute))
    assert audit._web_package_dir(root) == absolute
    monkeypatch.setenv("DEMO_WEB_PKG_DIR", "elsewhere/pkg")
    assert audit._web_package_dir(root) == root / "elsewhere" / "pkg"


def test_summarize_coverage_requires_every_source():
    text = "a\n"
    processes = {source: [_functions(("", [(0, 2, 1)]))] for source in EXPECTED_SOURCES}
    texts = {source: text for source in EXPECTED_SOURCES}
    summary = audit.summarize_coverage(processes, texts)
    assert summary["overall"]["lines"] == {
        "total": 2,
        "covered": 2,
        "uncovered": 0,
        "percent": 100.0,
    }
    with pytest.raises(audit.JavascriptCoverageFailure, match="no processes"):
        audit.summarize_coverage(
            {EXPECTED_SOURCES[0]: processes[EXPECTED_SOURCES[0]]}, texts
        )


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
    with pytest.raises(audit.JavascriptCoverageFailure, match="malformed"):
        audit.new_uncovered_lines(current, baseline)


def test_new_uncovered_branches_rejects_malformed_arcs():
    source = EXPECTED_SOURCES[0]
    current = {"files": {source: {"uncovered_branches": [[2, 4]]}}}
    for baseline in [
        [],
        {"files": []},
        {"files": {source: []}},
        {"files": {source: {"uncovered_branches": "2-4"}}},
        {"files": {source: {"uncovered_branches": [23]}}},
        {"files": {source: {"uncovered_branches": [[2]]}}},
        {"files": {source: {"uncovered_branches": [["2", 4]]}}},
        {"files": {source: {"uncovered_branches": [[True, 4]]}}},
    ]:
        with pytest.raises(audit.JavascriptCoverageFailure, match="malformed"):
            audit.new_uncovered_branches(current, baseline)
    with pytest.raises(audit.JavascriptCoverageFailure, match="malformed"):
        audit.new_uncovered_branches(
            {"files": {source: {"uncovered_branches": [[2.5, 4]]}}},
            {"files": {}},
        )


def test_new_uncovered_branches_detects_only_unrecorded_arcs():
    current = {
        "files": {
            EXPECTED_SOURCES[0]: {"uncovered_branches": [[2, 4], [9, 10]]},
            EXPECTED_SOURCES[1]: {"uncovered_branches": []},
        }
    }
    baseline = {"files": {EXPECTED_SOURCES[0]: {"uncovered_branches": [[2, 4]]}}}
    assert audit.new_uncovered_branches(current, baseline) == {
        EXPECTED_SOURCES[0]: [[9, 10]]
    }
    assert audit.new_uncovered_branches(baseline, baseline) == {}
    # A baseline with no branch keys records no arcs, so every
    # current uncovered branch reads as new against it.
    schemaless = {"files": {EXPECTED_SOURCES[0]: {"uncovered_ranges": [[2, 3]]}}}
    assert audit.new_uncovered_branches(current, schemaless) == {
        EXPECTED_SOURCES[0]: [[2, 4], [9, 10]]
    }


def _v8_entry(url, functions):
    return {
        "url": url,
        "functions": [
            {
                "functionName": name,
                "ranges": [
                    {"startOffset": start, "endOffset": end, "count": count}
                    for start, end, count in ranges
                ],
            }
            for name, ranges in functions
        ],
    }


def test_read_v8_processes_groups_by_normalised_source(tmp_path):
    v8_dir = tmp_path / "v8"
    v8_dir.mkdir()
    (v8_dir / "coverage-1.json").write_text(
        json.dumps(
            {
                "result": [
                    _v8_entry("file:///repo/pkg/demo.js", [("", [(0, 2, 1)])]),
                    _v8_entry(
                        "file:///repo/verification/check_javascript.mjs",
                        [("", [(0, 2, 1)])],
                    ),
                    _v8_entry("file:///repo/demo/demo.test.mjs", []),
                ]
            }
        )
    )
    (v8_dir / "coverage-2.json").write_text(
        json.dumps(
            {"result": [_v8_entry("file:///tmp/stub/demo.js", [("", [(0, 2, 1)])])]}
        )
    )
    by_source = audit._read_v8_processes(v8_dir)
    assert len(by_source["demo/demo.js"]) == 2
    assert len(by_source["verification/check_javascript.mjs"]) == 1

    with pytest.raises(audit.JavascriptCoverageFailure, match="no V8 coverage files"):
        audit._read_v8_processes(tmp_path / "absent")

    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "coverage-1.json").write_text("{not json")
    with pytest.raises(audit.JavascriptCoverageFailure, match="could not read"):
        audit._read_v8_processes(bad)

    (bad / "coverage-1.json").write_text(json.dumps({"result": {"x": 1}}))
    with pytest.raises(audit.JavascriptCoverageFailure, match="malformed"):
        audit._read_v8_processes(bad)

    (bad / "coverage-1.json").write_text(
        json.dumps(
            {
                "result": [
                    {
                        "url": "file:///repo/demo/demo.js",
                        "functions": [
                            {
                                "functionName": "f",
                                "ranges": [
                                    {"startOffset": "0", "endOffset": 2, "count": 1}
                                ],
                            }
                        ],
                    }
                ]
            }
        )
    )
    with pytest.raises(audit.JavascriptCoverageFailure, match="malformed"):
        audit._read_v8_processes(bad)


def test_run_checked_prints_the_command_and_returns_the_result(
    monkeypatch, tmp_path, capsys
):
    def fake_run(command, **kwargs):
        assert kwargs["cwd"] == tmp_path
        assert kwargs["check"] is False
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(audit.subprocess, "run", fake_run)
    result = audit._run_checked([sys.executable, "-m", "pytest", "-q"], tmp_path)
    assert result.returncode == 0
    assert result.stdout == "ok\n"
    assert f"+ {sys.executable} -m pytest -q" in capsys.readouterr().out


def test_run_checked_oserror_fails_loudly(monkeypatch, tmp_path):
    def fake_run(command, **kwargs):
        raise OSError("no such executable")

    monkeypatch.setattr(audit.subprocess, "run", fake_run)
    with pytest.raises(audit.JavascriptCoverageFailure, match="could not run") as exc:
        audit._run_checked(["/fake/node", "--test"], tmp_path)
    assert "no such executable" in str(exc.value)


def _stub_root(tmp_path, *, pkg_demo_bytes=b"x\n") -> Path:
    root = tmp_path / "repo"
    (root / "demo").mkdir(parents=True)
    (root / "demo" / "demo.js").write_bytes(b"x\n")
    (root / "verification").mkdir(parents=True)
    (root / "verification" / "check_javascript.mjs").write_bytes(b"y\n")
    pkg = root / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "demo.js").write_bytes(pkg_demo_bytes)
    for name in ("index.html", "air_passengers.csv", "time_series_wasm_v3.js"):
        (pkg / name).write_text("stub\n")
    (pkg / "time_series_wasm_v3_bg.wasm").write_bytes(b"\x00\x01")
    return root


def _install_run_coverage_stubs(monkeypatch, *, fail_first=False, write_v8=True):
    seen: dict = {"commands": [], "envs": []}

    def fake_require_node():
        return Path("/fake/node"), "20.19.2"

    def fake_run_checked(command, _root, env=None):
        seen["commands"].append(list(command))
        seen["envs"].append(dict(env) if env is not None else None)
        if fail_first and "--test" in command:
            return SimpleNamespace(
                returncode=1, stdout="suite stdout\n", stderr="suite stderr\n"
            )
        if write_v8 and env is not None:
            v8_dir = Path(env["NODE_V8_COVERAGE"])
            (v8_dir / "coverage-1.json").write_text(
                json.dumps(
                    {
                        "result": [
                            _v8_entry(
                                f"file://{_root}/demo/demo.js", [("", [(0, 2, 1)])]
                            ),
                            _v8_entry(
                                f"file://{_root}/verification/check_javascript.mjs",
                                [("", [(0, 2, 1)])],
                            ),
                        ]
                    }
                )
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(audit, "require_node", fake_require_node)
    monkeypatch.setattr(audit, "_run_checked", fake_run_checked)
    monkeypatch.delenv("DEMO_WEB_PKG_DIR", raising=False)
    return seen


def test_run_coverage_rejects_a_missing_measured_source(tmp_path):
    with pytest.raises(audit.JavascriptCoverageFailure, match="not found under"):
        audit.run_coverage(tmp_path, tmp_path / "work")


def test_run_coverage_requires_a_built_web_package(tmp_path, monkeypatch):
    root = _stub_root(tmp_path)
    for name in audit.WEB_PACKAGE_FILES:
        (root / "pkg" / name).unlink(missing_ok=True)
    _install_run_coverage_stubs(monkeypatch)
    with pytest.raises(
        audit.JavascriptCoverageFailure, match="build it first with ./demo/build.sh"
    ):
        audit.run_coverage(root, tmp_path / "work")


def test_run_coverage_rejects_a_diverged_pkg_demo_copy(tmp_path, monkeypatch):
    root = _stub_root(tmp_path, pkg_demo_bytes=b"diverged\n")
    _install_run_coverage_stubs(monkeypatch)
    with pytest.raises(audit.JavascriptCoverageFailure, match="byte-identical"):
        audit.run_coverage(root, tmp_path / "work")


def test_run_coverage_unions_the_three_suites(tmp_path, monkeypatch):
    root = _stub_root(tmp_path)
    seen = _install_run_coverage_stubs(monkeypatch)
    current = audit.run_coverage(root, tmp_path / "work")
    commands = seen["commands"]
    assert commands[0] == ["/fake/node", "--test", "demo/demo.test.mjs"]
    assert commands[1] == ["/fake/node", "--test", "demo/demo.web.test.mjs"]
    assert commands[2][1:3] == ["-m", "pytest"]
    assert commands[2][3:] == [*audit.PYTEST_SUITE, "-q"]
    env = seen["envs"][0]
    assert env["NODE_V8_COVERAGE"].endswith("v8")
    assert env["DEMO_WEB_PKG_DIR"] == str((root / "pkg").resolve())
    assert current["schema_version"] == audit.BASELINE_SCHEMA_VERSION == 1
    assert current["node_version"] == "20.19.2"
    assert current["command"] == "python3 verification/javascript_coverage_audit.py"
    assert current["sources"] == EXPECTED_SOURCES
    assert current["suite"] == EXPECTED_SUITE
    for source in EXPECTED_SOURCES:
        assert current["files"][source]["lines"]["percent"] == 100.0
        assert current["files"][source]["branches"]["percent"] == 100.0


def test_run_coverage_clears_a_stale_workdir(tmp_path, monkeypatch):
    root = _stub_root(tmp_path)
    _install_run_coverage_stubs(monkeypatch)
    workdir = tmp_path / "work"
    (workdir / "v8").mkdir(parents=True)
    (workdir / "v8" / "stale.json").write_text("{}\n")
    audit.run_coverage(root, workdir)
    assert (workdir / "v8").is_dir()
    assert not (workdir / "v8" / "stale.json").exists()
    assert (workdir / "v8" / "coverage-1.json").is_file()


def test_run_coverage_fails_loudly_when_a_measured_suite_fails(
    monkeypatch, tmp_path, capsys
):
    root = _stub_root(tmp_path)
    _install_run_coverage_stubs(monkeypatch, fail_first=True)
    with pytest.raises(
        audit.JavascriptCoverageFailure, match="measured Node suite failed"
    ) as exc:
        audit.run_coverage(root, tmp_path / "work")
    captured = capsys.readouterr()
    assert "suite stdout" in captured.out
    assert "suite stderr" in captured.err
    assert "exit code 1" in str(exc.value)


def test_run_coverage_fails_loudly_without_v8_files(tmp_path, monkeypatch):
    root = _stub_root(tmp_path)
    _install_run_coverage_stubs(monkeypatch, write_v8=False)
    with pytest.raises(audit.JavascriptCoverageFailure, match="no V8 coverage files"):
        audit.run_coverage(root, tmp_path / "work")


def test_baseline_is_internally_consistent_and_matches_the_sources():
    assert BASELINE["schema_version"] == 1
    assert BASELINE["schema_version"] == audit.BASELINE_SCHEMA_VERSION
    assert BASELINE["tool"] == "Node V8 coverage (NODE_V8_COVERAGE merged union)"
    assert BASELINE["command"] == "python3 verification/javascript_coverage_audit.py"
    assert BASELINE["sources"] == EXPECTED_SOURCES
    assert BASELINE["suite"] == EXPECTED_SUITE
    assert int(BASELINE["node_version"].split(".")[0]) >= 20
    assert set(BASELINE["files"]) == set(EXPECTED_SOURCES)

    overall_total = overall_covered = 0
    overall_branch_total = overall_branch_covered = 0
    for source in EXPECTED_SOURCES:
        item = BASELINE["files"][source]
        text = (ROOT / source).read_text(encoding="utf-8")
        source_lines = len(text.splitlines())
        # Branch arcs are V8 UTF-16 code-unit offsets, not UTF-8
        # byte offsets: demo.js contains non-ASCII text, so its UTF-8
        # byte count exceeds its UTF-16 code-unit count. Recompute both
        # from the source when debugging offsets instead of trusting a
        # snapshot, which goes stale as the demo changes.
        source_units = len(text.encode("utf-16-le")) // 2
        lines = item["lines"]
        assert lines["covered"] + lines["uncovered"] == lines["total"]
        assert lines["percent"] == round(100.0 * lines["covered"] / lines["total"], 2)
        assert lines["percent"] >= BASELINE_LINE_PERCENT_FLOORS[source], source
        assert lines["total"] == source_lines, source
        uncovered = audit.expand_ranges(item["uncovered_ranges"])
        assert len(uncovered) == lines["uncovered"], source
        assert audit.compress_ranges(sorted(uncovered)) == item["uncovered_ranges"]
        assert not uncovered or max(uncovered) <= source_lines, source
        overall_total += lines["total"]
        overall_covered += lines["covered"]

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
        assert arcs == sorted(set(arcs)), source
        for start, end in arcs:
            assert 0 <= start < end <= source_units, (source, start, end)
        overall_branch_total += branches["total"]
        overall_branch_covered += branches["covered"]
    overall = BASELINE["overall"]["lines"]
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
    assert heading in REPORT, f"javascript coverage report missing section: {heading}"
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
                f"docs/javascript-coverage-report.md missing triage for "
                f"{source} range {rendered}"
            )
        text = (ROOT / source).read_text(encoding="utf-8")
        for arc in BASELINE["files"][source]["uncovered_branches"]:
            start_line, end_line = audit.line_span_for_arc(text, arc)
            rendered = (
                f"{start_line}"
                if start_line == end_line
                else f"{start_line}-{end_line}"
            )
            assert rendered in section, (
                f"docs/javascript-coverage-report.md missing triage for "
                f"{source} branch arc {arc} (lines {rendered})"
            )
    for phrase in [
        "python3 verification/javascript_coverage_audit.py --compare docs/javascript-coverage-baseline.json",
        "python3 verification/javascript_coverage_audit.py --json-out docs/javascript-coverage-baseline.json",
        "./demo/build.sh",
        "NODE_V8_COVERAGE",
        "byte-identical",
        "not** a gate",
        "1110 / 1110",
        "UTF-16 code units, not UTF-8",
    ]:
        assert phrase in REPORT, f"javascript coverage report missing: {phrase!r}"


def test_javascript_coverage_audit_is_manual_only():
    assert "javascript_coverage_audit" not in CONFIG
    # The sole workflow (pages.yml) builds site/ (site-test-gated) and deploys it.
    pages = (ROOT / ".github" / "workflows" / "pages.yml").read_text()
    assert "javascript_coverage_audit" not in pages
    readme = README.read_text()
    assert "python3 verification/javascript_coverage_audit.py" in readme
    assert "docs/javascript-coverage-report.md" in readme
    assert "docs/javascript-coverage-baseline.json" in readme
    harness = HARNESS_DOC.read_text()
    assert "javascript_coverage_audit.py" in harness
    assert "docs/javascript-coverage-baseline.json" in harness
    assert "docs/javascript-coverage-report.md" in harness


def _sample_current() -> dict:
    files = {}
    for source in EXPECTED_SOURCES:
        files[source] = {
            "lines": {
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
            "uncovered_branches": [[10, 20]],
        }
    return {
        "files": files,
        "overall": {
            "lines": {
                "total": 20,
                "covered": 18,
                "uncovered": 2,
                "percent": 90.0,
            },
            "branches": {
                "total": 12,
                "covered": 10,
                "uncovered": 2,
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
            sys,
            "argv",
            ["javascript_coverage_audit.py", "--root", str(tmp_path), *extra],
        )

    baseline_path.write_text(json.dumps(current))
    argv("--compare", str(baseline_path))
    assert audit.main() == 0
    assert "no newly uncovered lines or branches" in capsys.readouterr().out

    schemaless = json.loads(json.dumps(current))
    for item in schemaless["files"].values():
        del item["branches"]
        del item["uncovered_branches"]
    baseline_path.write_text(json.dumps(schemaless))
    argv("--compare", str(baseline_path))
    assert audit.main() == 1
    err = capsys.readouterr().err
    assert "newly uncovered branches" in err
    assert "10-20" in err

    argv("--compare", str(tmp_path / "absent.json"))
    assert audit.main() == 1
    assert "cannot read baseline" in capsys.readouterr().err


def test_main_compare_rejects_malformed_baseline_shapes(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(audit, "run_coverage", lambda root, workdir: _sample_current())
    baseline_path = tmp_path / "baseline.json"

    def argv(*extra):
        monkeypatch.setattr(
            sys,
            "argv",
            ["javascript_coverage_audit.py", "--root", str(tmp_path), *extra],
        )

    for text, phrase in [
        ("[]", "cannot compare against baseline"),
        ('{"files": []}', "malformed"),
        (
            '{"files": {"demo/demo.js": {"uncovered_ranges": [["a", "b"]]}}}',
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
        raise audit.JavascriptCoverageFailure("node not found on PATH")

    monkeypatch.setattr(audit, "run_coverage", boom)
    monkeypatch.setattr(
        sys, "argv", ["javascript_coverage_audit.py", "--root", str(tmp_path)]
    )
    assert audit.main() == 1
    err = capsys.readouterr().err
    assert "FAILED: node not found on PATH" in err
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
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "javascript_coverage_audit.py",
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
    assert "demo/demo.js: 9/10 lines covered" in out
    assert "verification/check_javascript.mjs: 9/10" in out

    absolute = tmp_path / "absolute.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "javascript_coverage_audit.py",
            "--root",
            str(tmp_path),
            "--json-out",
            str(absolute),
        ],
    )
    assert audit.main() == 0
    assert json.loads(absolute.read_text()) == current
    assert "javascript coverage audit: OK" in capsys.readouterr().out


def test_main_compare_relative_path_fails_on_newly_uncovered_lines_only(
    monkeypatch, tmp_path, capsys
):
    current = _sample_current()
    monkeypatch.setattr(audit, "run_coverage", lambda root, workdir: current)
    baseline = json.loads(json.dumps(current))
    for item in baseline["files"].values():
        item["uncovered_ranges"] = []
    (tmp_path / "baseline.json").write_text(json.dumps(baseline))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "javascript_coverage_audit.py",
            "--root",
            str(tmp_path),
            "--compare",
            "baseline.json",
        ],
    )
    assert audit.main() == 1
    err = capsys.readouterr().err
    assert "newly uncovered lines vs baseline.json" in err
    assert "demo/demo.js: 4" in err
    assert "newly uncovered branches" not in err


def test_javascript_coverage_audit_runs_as_a_script_for_help():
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


def test_script_documents_the_manual_node_only_method():
    script = SCRIPT_PATH.read_text()
    for phrase in [
        "manual, local-only",
        "never wired into a hook",
        "NODE_V8_COVERAGE",
        "byte-identical",
        "./demo/build.sh",
        "no npm",
        "package.json",
        "Node >= 20",
        "demo/demo.js",
        "verification/check_javascript.mjs",
        # V8 offsets are UTF-16 code units, not UTF-8 bytes: the
        # line-start arithmetic must stay in the V8 domain.
        "UTF-16 code-unit offset of the first unit",
        "code units, not UTF-8 bytes",
    ]:
        assert phrase in script, f"javascript_coverage_audit.py missing: {phrase!r}"
    for relative in (
        list(audit.JS_SOURCES) + list(audit.NODE_TEST_SUITE) + list(audit.PYTEST_SUITE)
    ):
        assert (ROOT / relative).is_file(), relative
