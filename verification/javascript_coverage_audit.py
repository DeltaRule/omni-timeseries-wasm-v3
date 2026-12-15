"""Run the manual JavaScript line- and branch-coverage audit.

The two production JavaScript sources are the browser demo's logic
and glue (``demo/demo.js``, whose byte-identical copy inside the
built ``pkg/`` web package is what the web-glue harness executes)
and the fast pre-commit JavaScript gate itself
(``verification/check_javascript.mjs``):

    demo/demo.js
    verification/check_javascript.mjs

Until this audit the JavaScript side had no coverage measurement at
all, while the Rust production code
(``verification/coverage_audit.py``, ``docs/coverage-baseline.json``)
and the seven Python gate scripts
(``verification/python_coverage_audit.py``, which also measures
this script itself, ``docs/python-coverage-baseline.json``) both
record baselines. This
script mirrors the Python audit: it records a machine-readable
baseline plus a human triage report in
``docs/javascript-coverage-baseline.json`` /
``docs/javascript-coverage-report.md``, and ``--compare`` fails only
when a fresh run uncovers lines or branches the baseline does not
record. Branch (V8 range) coverage is the point of the second
measure: line coverage alone cannot see a partial branch (a ternary
arm, a ``??`` fallback, a short-circuit operand never taken on a
covered line), which is exactly a failure branch silently not
exercising its other direction.

This is a manual, local-only command: it is deliberately *not* part
of the pre-commit hooks and there is no CI/CD gate on it (owner
decision there is no hosted pipeline at all). No percentage gate is
enforced by the commit hooks; ``--compare`` exists so a developer
who re-runs the audit can notice *newly* uncovered lines or branches
relative to the recorded baseline. It is never wired into a hook.

Tooling: Node >= 20 standard library only -- no npm packages and no
``package.json`` (matching the demo's dependency-free constraint),
and no network at test time. Measurement sets ``NODE_V8_COVERAGE``
to a generated directory and reads back the V8 coverage JSON every
measured Node process writes at exit, so subprocess runs (the
web-glue harness children spawned by ``demo/demo.web.test.mjs`` and
the ``node`` subprocesses spawned by
``verification/test_check_javascript.py``) are measured too, not
only the in-process imports. The web package must already be built
(the byte-identical ``pkg/demo.js`` copy is verified against
``demo/demo.js`` before anything runs)::

    ./demo/build.sh

Line attribution (this audit's definition, applied uniformly to
both sources): a line is covered when, in at least one measured
process, the innermost V8 range covering the line's first UTF-16
code unit has a positive count. The total is every line of the
source file. V8 ``startOffset``/``endOffset`` values are UTF-16
code-unit offsets into the source text (JavaScript string
indexing), *not* UTF-8 byte offsets: a BMP character above
U+007F is one code unit but several UTF-8 bytes, and an astral
character (above U+FFFF) is two code units. All line-offset
arithmetic here (``line_starts``/``line_span_for_arc``) therefore
works in code units; computing line starts in UTF-8 bytes drifts
every later line query by the accumulated multibyte excess
(``demo.js`` carries em dashes, ``§`` and ``…``), fabricating
uncovered lines near the end of the file and potentially querying
past short zero-count ranges, which reads as false-covered.
Branch attribution: a branch is a V8 block range of a function that
executed in at least one measured process (the same executed-only
rule Node's own ``--experimental-test-coverage`` reporter uses);
ranges are unioned across processes by their code-unit offsets,
and a range is covered when its first offset is covered (by the
line rule above) in at least one measured process. Offsets, not
lines, are a range's identity in the baseline because V8
splits/merges ranges around executed blocks differently in
different processes, while the code-unit offset where a block
starts is stable for an unchanged source. The union across the
pure suite (``demo/demo.test.mjs``), the web suite
(``demo/demo.web.test.mjs``, real ``--target web`` package plus the
stub-package harness scenarios) and the checker suite
(``verification/test_check_javascript.py``) is what is recorded:
a line or branch executed by any of them counts as covered.
Artifacts (the V8 JSON files) land in
``<root>/target/javascript-coverage/`` (gitignored with
``target/``) unless ``--workdir`` says otherwise.

Usage:
    ./demo/build.sh
    python3 verification/javascript_coverage_audit.py
    python3 verification/javascript_coverage_audit.py --json-out docs/javascript-coverage-baseline.json
    python3 verification/javascript_coverage_audit.py --compare docs/javascript-coverage-baseline.json

``--compare`` exits non-zero only when the fresh run uncovers lines
or branches in a measured source that the baseline does not record;
UTF-16 code-unit offsets are revision-specific, so re-record the
baseline (and update the triage report) in the same change that
edits a measured source.
"""

import argparse
import bisect
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

# Schema 1: per-file ``lines`` counts + ``uncovered_ranges`` and
# ``branches`` counts + ``uncovered_branches`` UTF-16 code-unit arcs.
BASELINE_SCHEMA_VERSION = 1
AUDIT_COMMAND = "python3 verification/javascript_coverage_audit.py"
NODE_MINIMUM_MAJOR = 20

# The two production JavaScript sources this audit measures. Test
# files (demo/demo.test.mjs, demo/demo.web.test.mjs,
# demo/web-glue-harness.mjs) are never measured sources; the
# byte-identical pkg/demo.js copy the web harness executes is
# normalised back to demo/demo.js (see normalise_source).
JS_SOURCES = (
    "demo/demo.js",
    "verification/check_javascript.mjs",
)

# Basename -> measured source. Copies of a measured source under a
# different path (pkg/demo.js in the built web package, a stub
# package's demo.js in a temporary directory, a scratch-tree copy of
# the checker) all carry the same bytes and resolve by basename.
_SOURCE_BY_BASENAME = {
    "demo.js": "demo/demo.js",
    "check_javascript.mjs": "verification/check_javascript.mjs",
}

# The offline suites run under NODE_V8_COVERAGE: the Node pure-logic
# tests and the web-glue tests (real web package plus stub-package
# scenarios; no network, needs the built pkg/ above), and the
# pytest file that runs the checker end-to-end (its node
# subprocesses inherit NODE_V8_COVERAGE).
NODE_TEST_SUITE = (
    "demo/demo.test.mjs",
    "demo/demo.web.test.mjs",
)
PYTEST_SUITE = ("verification/test_check_javascript.py",)

WEB_PACKAGE_FILES = (
    "index.html",
    "demo.js",
    "air_passengers.csv",
    "time_series_wasm_v3.js",
    "time_series_wasm_v3_bg.wasm",
)

_VERSION_RE = re.compile(r"v?(\d+(?:\.\d+)+)")


class JavascriptCoverageFailure(RuntimeError):
    """A step of the JavaScript coverage audit failed."""


def parse_node_version(output: str) -> str:
    """The ``x.y.z`` version from ``node --version`` output."""
    match = _VERSION_RE.search(output)
    if match is None:
        raise JavascriptCoverageFailure(
            f"could not parse a Node version from {output!r}"
        )
    return match.group(1)


def require_node() -> tuple[Path, str]:
    """``(node executable, version)`` for a Node >= 20 on PATH.

    Fails loudly when node is missing or too old, with the remedy,
    rather than measuring with a different coverage dialect.
    """
    node = shutil.which("node")
    if node is None:
        raise JavascriptCoverageFailure(
            "node not found on PATH; install Node >= 20 (standard "
            "library only, no npm needed) and re-run"
        )
    try:
        result = subprocess.run(  # noqa: S603 - argv list built from the shutil.which-resolved node; no shell
            [node, "--version"],
            check=False,
            text=True,
            capture_output=True,
        )
    except OSError as exc:
        raise JavascriptCoverageFailure(
            f"node --version failed ({exc}); install Node >= 20 and re-run"
        ) from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise JavascriptCoverageFailure(
            f"node --version failed with exit code {result.returncode} "
            f"({detail}); install Node >= 20 and re-run"
        )
    version = parse_node_version(result.stdout + result.stderr)
    major = int(version.split(".")[0])
    if major < NODE_MINIMUM_MAJOR:
        raise JavascriptCoverageFailure(
            f"Node >= {NODE_MINIMUM_MAJOR} is required for the "
            f"JavaScript coverage audit (found {version}); upgrade Node"
        )
    return Path(node), version


def compress_ranges(lines: list[int]) -> list[list[int]]:
    """Sorted line numbers -> ``[[start, end], ...]`` inclusive ranges."""
    ranges: list[list[int]] = []
    for number in sorted(lines):
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ranges


def expand_ranges(ranges: list[list[int]]) -> set[int]:
    """``[[start, end], ...]`` inclusive ranges -> the covered line set.

    The ranges usually come from a baseline JSON document, so a
    syntactically valid document with the wrong shape (a string where
    a pair belongs, a reversed pair, a boolean) is malformed input:
    fail with ``JavascriptCoverageFailure`` naming the shape, never a
    raw ``ValueError``/``TypeError`` traceback from unpacking it.
    """
    if not isinstance(ranges, list):
        raise JavascriptCoverageFailure(
            f"malformed uncovered ranges {ranges!r}: "
            "expected a list of [start, end] pairs"
        )
    lines: set[int] = set()
    for entry in ranges:
        if (
            not isinstance(entry, list)
            or len(entry) != 2
            or not all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in entry
            )
            or entry[0] > entry[1]
        ):
            raise JavascriptCoverageFailure(
                f"malformed uncovered range {entry!r}: "
                "expected a [start, end] pair of ints with start <= end"
            )
        lines.update(range(entry[0], entry[1] + 1))
    return lines


def render_ranges(lines: list[int]) -> str:
    """Line numbers -> ``1-3, 5, 9-10`` (or ``none`` when empty)."""
    ranges = compress_ranges(lines)
    if not ranges:
        return "none"
    return ", ".join(
        f"{start}" if start == end else f"{start}-{end}" for start, end in ranges
    )


def render_branches(branches: list[list[int]]) -> str:
    """Branch arcs ``[start_offset, end_offset]`` -> ``1234-5678``.

    Sorted/de-duplicated canonical rendering of the UTF-16
    code-unit-offset arcs recorded in the baseline; ``none`` when
    empty. (The human report renders the same arcs as source
    lines -- see ``line_span_for_arc``.)
    """
    arcs = sorted({(int(start), int(end)) for start, end in branches})
    if not arcs:
        return "none"
    return ", ".join(f"{start}-{end}" for start, end in arcs)


def line_starts(text: str) -> list[int]:
    """UTF-16 code-unit offset of the first unit of every line.

    V8 coverage offsets are UTF-16 code units, not UTF-8 bytes (see
    the module docstring): a BMP character above U+007F counts
    once, an astral character (above U+FFFF) counts twice. The
    returned list is indexed from line 1 (line 1 starts at 0).
    """
    starts = [0]
    offset = 0
    for char in text:
        offset += 2 if ord(char) > 0xFFFF else 1
        if char == "\n":
            starts.append(offset)
    return starts


def line_span_for_arc(text: str, arc: list[int]) -> tuple[int, int]:
    """``[start_offset, end_offset]`` -> ``(start_line, end_line)``.

    Offsets are UTF-16 code units (the V8 domain). The end line is
    the line containing the arc's last code unit, so a block range
    renders as the source lines it spans.
    """
    starts = line_starts(text)
    start_line = bisect.bisect_right(starts, arc[0])
    end_line = bisect.bisect_right(starts, max(arc[0], arc[1] - 1))
    return start_line, end_line


def normalise_source(url: object) -> str | None:
    """V8 script URL -> measured source path, or ``None``.

    Matching is on the basename (see ``_SOURCE_BY_BASENAME``): the
    real ``demo/demo.js``, its byte-identical ``pkg/demo.js`` copy
    and a stub package's ``demo.js`` are one measured source, as are
    scratch-tree copies of the checker. Anything else (test files,
    the generated wasm-bindgen loader, Node internals) is not a
    measured source.
    """
    if not isinstance(url, str):
        return None
    path = unquote(urlparse(url).path)
    return _SOURCE_BY_BASENAME.get(Path(path).name)


def _offset_covered(functions: list, offset: int) -> bool:
    """Whether ``offset`` is covered in one measured process.

    ``functions`` is one process's V8 entries for a source: a list of
    ``(name, [(start, end, count), ...])``. The innermost range
    covering the offset decides (smallest span, then latest start):
    an unexecuted block's zero-count range shadows the executed
    module/function range around it.
    """
    best: tuple[int, int, int] | None = None
    for _name, ranges in functions:
        for start, end, count in ranges:
            if start <= offset < end:
                candidate = (end - start, -start, count)
                if best is None or candidate[:2] < best[:2]:
                    best = candidate
    return best is not None and best[2] > 0


def _lines_stat(total: int, covered: int) -> dict:
    return {
        "total": total,
        "covered": covered,
        "uncovered": total - covered,
        "percent": round(100.0 * covered / total, 2) if total else 0.0,
    }


def _branches_stat(total: int, covered: int) -> dict:
    # Mirrors the Python audit: a branchless file reports 100.0
    # (there is no partial branch to triage), unlike lines where an
    # empty file is not 100%-covered code.
    return {
        "total": total,
        "covered": covered,
        "uncovered": total - covered,
        "percent": round(100.0 * covered / total, 2) if total else 100.0,
    }


def summarize_source(text: str, processes: list[list]) -> dict:
    """Baseline-shaped per-file dict from merged V8 processes.

    ``processes`` is one function's worth of evidence per measured
    process: a list (one entry per process that ran the source) of
    V8 function lists ``[(name, [(start, end, count), ...]), ...]``.
    A branch range enters the total when its function executed in at
    least one process (its outermost range count is positive there)
    -- Node's own reporter rule -- and is covered when its first
    offset is covered in any process (see ``_offset_covered``).
    """
    starts = line_starts(text)
    total_lines = len(text.splitlines())
    bounds: set[tuple[int, int]] = set()
    for functions in processes:
        for _name, ranges in functions:
            if ranges and ranges[0][2] > 0:
                bounds.update((start, end) for start, end, _count in ranges)
    uncovered_branches = [
        [start, end]
        for start, end in sorted(bounds)
        if not any(_offset_covered(functions, start) for functions in processes)
    ]
    branch_total = len(bounds)
    uncovered_lines: list[int] = []
    for line in range(1, total_lines + 1):
        offset = starts[line - 1]
        if not any(_offset_covered(functions, offset) for functions in processes):
            uncovered_lines.append(line)
    return {
        "lines": _lines_stat(total_lines, total_lines - len(uncovered_lines)),
        "uncovered_ranges": compress_ranges(uncovered_lines),
        "branches": _branches_stat(
            branch_total, branch_total - len(uncovered_branches)
        ),
        "uncovered_branches": uncovered_branches,
    }


def summarize_coverage(
    processes_by_source: dict[str, list[list]],
    texts_by_source: dict[str, str],
    sources: tuple[str, ...] = JS_SOURCES,
) -> dict:
    """Baseline-shaped summary from per-source V8 processes + texts.

    A measured source with no recorded processes is malformed for
    this audit (the suite did not actually run it), never silently
    recorded as zero lines/branches.
    """
    by_source: dict[str, dict] = {}
    for source in sources:
        processes = processes_by_source.get(source)
        if not processes:
            raise JavascriptCoverageFailure(
                f"V8 coverage reported no processes for {source}; "
                "check the suite actually imported/ran it"
            )
        by_source[source] = summarize_source(texts_by_source[source], processes)
    total = sum(item["lines"]["total"] for item in by_source.values())
    covered = sum(item["lines"]["covered"] for item in by_source.values())
    branch_total = sum(item["branches"]["total"] for item in by_source.values())
    branch_covered = sum(item["branches"]["covered"] for item in by_source.values())
    return {
        "files": by_source,
        "overall": {
            "lines": _lines_stat(total, covered),
            "branches": _branches_stat(branch_total, branch_covered),
        },
    }


def _files_by_source(document: dict, label: str) -> dict:
    """The ``files`` object of a summary/baseline-shaped document."""
    if not isinstance(document, dict):
        raise JavascriptCoverageFailure(
            f"malformed coverage {label}: expected a JSON object, "
            f"got {type(document).__name__}"
        )
    files = document.get("files", {})
    if not isinstance(files, dict):
        raise JavascriptCoverageFailure(
            f"malformed coverage {label}: 'files' must be an object"
        )
    return files


def _item_by_source(files: dict, source: str, label: str) -> dict:
    """The per-source entry (absent entry = no recorded ranges/arcs)."""
    item = files.get(source, {})
    if not isinstance(item, dict):
        raise JavascriptCoverageFailure(
            f"malformed coverage {label} for {source}: expected an object"
        )
    return item


def _branch_arcs(value: object, source: str, label: str) -> set[tuple[int, int]]:
    """``[[start, end], ...]`` branch arcs from a summary/baseline entry."""
    if not isinstance(value, list):
        raise JavascriptCoverageFailure(
            f"malformed uncovered branches for {source} in {label}: "
            "expected a list of [from, to] pairs"
        )
    arcs: set[tuple[int, int]] = set()
    for entry in value:
        if (
            not isinstance(entry, list)
            or len(entry) != 2
            or not all(
                isinstance(endpoint, int) and not isinstance(endpoint, bool)
                for endpoint in entry
            )
        ):
            raise JavascriptCoverageFailure(
                f"malformed uncovered branch {entry!r} for {source} in "
                f"{label}: expected a [from, to] pair of ints"
            )
        arcs.add((entry[0], entry[1]))
    return arcs


def new_uncovered_lines(current: dict, baseline: dict) -> dict[str, list[int]]:
    """Per-source lines uncovered now but not recorded in ``baseline``."""
    fresh: dict[str, list[int]] = {}
    current_files = _files_by_source(current, "summary")
    baseline_files = _files_by_source(baseline, "baseline")
    for source in current_files:
        item = _item_by_source(current_files, source, "summary")
        current_lines = expand_ranges(item.get("uncovered_ranges", []))
        baseline_item = _item_by_source(baseline_files, source, "baseline")
        baseline_lines = expand_ranges(baseline_item.get("uncovered_ranges", []))
        newly = sorted(current_lines - baseline_lines)
        if newly:
            fresh[source] = newly
    return fresh


def new_uncovered_branches(current: dict, baseline: dict) -> dict[str, list[list[int]]]:
    """Per-source branch arcs uncovered now but not in ``baseline``."""
    fresh: dict[str, list[list[int]]] = {}
    current_files = _files_by_source(current, "summary")
    baseline_files = _files_by_source(baseline, "baseline")
    for source in current_files:
        item = _item_by_source(current_files, source, "summary")
        current_branches = _branch_arcs(
            item.get("uncovered_branches", []), source, "summary"
        )
        baseline_item = _item_by_source(baseline_files, source, "baseline")
        baseline_branches = _branch_arcs(
            baseline_item.get("uncovered_branches", []), source, "baseline"
        )
        newly = sorted(current_branches - baseline_branches)
        if newly:
            fresh[source] = [list(pair) for pair in newly]
    return fresh


def _run_checked(
    command: list[str],
    root: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    print(f"+ {' '.join(command)}", flush=True)
    try:
        return subprocess.run(  # noqa: S603 - callers pass [node, "--test", ...] / [sys.executable, "-m", "pytest", ...] argv lists; no shell
            command, cwd=root, check=False, text=True, capture_output=True, env=env
        )
    except OSError as exc:
        raise JavascriptCoverageFailure(
            f"could not run {' '.join(command)}: {exc}"
        ) from exc


def _echo_and_check(
    result: subprocess.CompletedProcess, command: list[str], label: str
) -> None:
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-30:])
        raise JavascriptCoverageFailure(
            f"measured {label} suite failed with exit code "
            f"{result.returncode} ({' '.join(command)}); coverage of a "
            f"failing suite is meaningless.\n{tail}"
        )


def _validate_functions(entry: dict, path: Path, source: str) -> list:
    """One V8 script entry -> ``[(name, [(start, end, count), ...]), ...]``.

    A measured source's entry of the wrong shape is malformed input
    for this audit, never silently skipped.
    """
    functions = entry.get("functions")
    if not isinstance(functions, list):
        raise JavascriptCoverageFailure(
            f"V8 coverage entry for {source} in {path} is malformed: "
            "'functions' must be a list"
        )
    validated: list = []
    for function in functions:
        if not isinstance(function, dict):
            raise JavascriptCoverageFailure(
                f"V8 coverage entry for {source} in {path} is malformed: "
                "function entries must be objects"
            )
        ranges = function.get("ranges")
        if not isinstance(ranges, list) or not ranges:
            raise JavascriptCoverageFailure(
                f"V8 coverage entry for {source} in {path} is malformed: "
                "functions need a non-empty 'ranges' list"
            )
        checked_ranges = []
        for item in ranges:
            if not isinstance(item, dict):
                raise JavascriptCoverageFailure(
                    f"V8 coverage entry for {source} in {path} is malformed: "
                    "range entries must be objects"
                )
            values = (item.get("startOffset"), item.get("endOffset"), item.get("count"))
            if not all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in values
            ):
                raise JavascriptCoverageFailure(
                    f"V8 coverage entry for {source} in {path} is malformed: "
                    "ranges need int startOffset/endOffset/count"
                )
            checked_ranges.append((values[0], values[1], values[2]))
        validated.append((str(function.get("functionName", "")), checked_ranges))
    return validated


def _read_v8_processes(v8_dir: Path) -> dict[str, list[list]]:
    """``NODE_V8_COVERAGE`` directory -> per-source process list."""
    files = sorted(v8_dir.glob("coverage-*.json")) if v8_dir.is_dir() else []
    if not files:
        raise JavascriptCoverageFailure(
            f"no V8 coverage files under {v8_dir}; the measured suites "
            "did not run under NODE_V8_COVERAGE"
        )
    by_source: dict[str, list[list]] = {source: [] for source in JS_SOURCES}
    for path in files:
        try:
            document = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise JavascriptCoverageFailure(
                f"could not read V8 coverage report {path}: {exc}"
            ) from exc
        if not isinstance(document, dict) or not isinstance(
            document.get("result"), list
        ):
            raise JavascriptCoverageFailure(
                f"V8 coverage report {path} is malformed: "
                "expected an object with a 'result' list"
            )
        for entry in document["result"]:
            if not isinstance(entry, dict):
                raise JavascriptCoverageFailure(
                    f"V8 coverage report {path} is malformed: "
                    "'result' entries must be objects"
                )
            source = normalise_source(entry.get("url"))
            if source is None:
                continue
            by_source[source].append(_validate_functions(entry, path, source))
    return by_source


def _web_package_dir(root: Path) -> Path:
    raw = os.environ.get("DEMO_WEB_PKG_DIR")
    if raw:
        candidate = Path(raw)
        return candidate if candidate.is_absolute() else (root / candidate)
    return root / "pkg"


def run_coverage(root: Path, workdir: Path) -> dict:
    """Run the measured suites under ``NODE_V8_COVERAGE`` and summarise.

    Returns the baseline-shaped dict (also suitable for
    ``--json-out``); raw V8 artifacts stay in ``workdir``.
    """
    root = root.resolve()
    workdir = workdir.resolve()
    for source in JS_SOURCES:
        if not (root / source).is_file():
            raise JavascriptCoverageFailure(f"{source} not found under {root}")
    node, version = require_node()
    pkg_dir = _web_package_dir(root)
    missing = [name for name in WEB_PACKAGE_FILES if not (pkg_dir / name).is_file()]
    if missing:
        raise JavascriptCoverageFailure(
            f"web package in {pkg_dir} is missing: {', '.join(missing)}; "
            "build it first with ./demo/build.sh (or set "
            "DEMO_WEB_PKG_DIR to a built --target web package)"
        )
    if (pkg_dir / "demo.js").read_bytes() != (root / "demo" / "demo.js").read_bytes():
        raise JavascriptCoverageFailure(
            f"{pkg_dir / 'demo.js'} differs from demo/demo.js; the web "
            "package copy must be byte-identical -- rebuild it with "
            "./demo/build.sh"
        )

    if workdir.exists():
        shutil.rmtree(workdir)
    v8_dir = workdir / "v8"
    v8_dir.mkdir(parents=True)

    env = dict(os.environ)
    env["NODE_V8_COVERAGE"] = str(v8_dir)
    env["DEMO_WEB_PKG_DIR"] = str(pkg_dir)

    for test_file in NODE_TEST_SUITE:
        command = [str(node), "--test", test_file]
        _echo_and_check(_run_checked(command, root, env=env), command, "Node")
    pytest_command = [sys.executable, "-m", "pytest", *PYTEST_SUITE, "-q"]
    _echo_and_check(
        _run_checked(pytest_command, root, env=env), pytest_command, "pytest"
    )

    processes_by_source = _read_v8_processes(v8_dir)
    texts_by_source = {
        source: (root / source).read_text(encoding="utf-8") for source in JS_SOURCES
    }
    summary = summarize_coverage(processes_by_source, texts_by_source)
    return {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "tool": "Node V8 coverage (NODE_V8_COVERAGE merged union)",
        "node_version": version,
        "command": AUDIT_COMMAND,
        "sources": list(JS_SOURCES),
        "suite": [*NODE_TEST_SUITE, *PYTEST_SUITE],
        **summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root (default: the parent of verification/)",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help="Artifact directory (default: <root>/target/javascript-coverage)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write the baseline-shaped JSON summary to this path",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help=(
            "Fail if a measured line or branch is uncovered that this "
            "baseline JSON does not record (manual check, never a hook)"
        ),
    )
    args = parser.parse_args()
    root = args.root
    workdir = args.workdir or (root / "target" / "javascript-coverage")
    if not workdir.is_absolute():
        workdir = (root / workdir).resolve()
    try:
        current = run_coverage(root, workdir)
    except JavascriptCoverageFailure as exc:
        print(f"javascript coverage audit: FAILED: {exc}", file=sys.stderr)
        return 1

    for source in JS_SOURCES:
        item = current["files"][source]
        lines = item["lines"]
        print(
            f"{source}: {lines['covered']}/{lines['total']} "
            f"lines covered ({lines['percent']}%), "
            f"{lines['uncovered']} uncovered"
        )
        print(
            f"  uncovered ranges: {render_ranges(sorted(expand_ranges(item['uncovered_ranges'])))}"
        )
        branches = item["branches"]
        print(
            f"  branches: {branches['covered']}/{branches['total']} "
            f"covered ({branches['percent']}%), "
            f"{branches['uncovered']} uncovered"
        )
        print(f"  uncovered branches: {render_branches(item['uncovered_branches'])}")
    overall = current["overall"]["lines"]
    print(
        f"overall: {overall['covered']}/{overall['total']} lines "
        f"covered ({overall['percent']}%)"
    )
    overall_branches = current["overall"]["branches"]
    print(
        f"overall: {overall_branches['covered']}/{overall_branches['total']} "
        f"branches covered ({overall_branches['percent']}%)"
    )

    if args.json_out is not None:
        out = args.json_out if args.json_out.is_absolute() else root / args.json_out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(current, indent=2) + "\n")
        print(f"wrote {out}")

    if args.compare is not None:
        compare_path = (
            args.compare if args.compare.is_absolute() else root / args.compare
        )
        try:
            baseline = json.loads(compare_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(
                "javascript coverage audit: FAILED: cannot read baseline "
                f"{compare_path}: {exc}",
                file=sys.stderr,
            )
            return 1
        try:
            fresh_lines = new_uncovered_lines(current, baseline)
            fresh_branches = new_uncovered_branches(current, baseline)
        except JavascriptCoverageFailure as exc:
            print(
                "javascript coverage audit: FAILED: cannot compare against "
                f"baseline {compare_path}: {exc}",
                file=sys.stderr,
            )
            return 1
        if fresh_lines or fresh_branches:
            sections: list[str] = []
            if fresh_lines:
                rendered_lines = "\n".join(
                    f"  {source}: {render_ranges(lines)}"
                    for source, lines in fresh_lines.items()
                )
                sections.append(
                    f"newly uncovered lines vs {compare_path.name}:\n{rendered_lines}"
                )
            if fresh_branches:
                rendered_branches = "\n".join(
                    f"  {source}: {render_branches(arcs)}"
                    for source, arcs in fresh_branches.items()
                )
                sections.append(
                    f"newly uncovered branches vs {compare_path.name}:\n"
                    f"{rendered_branches}"
                )
            print(
                "javascript coverage audit: FAILED: "
                + "\n".join(sections)
                + "\nadd a targeted test, remove the dead code, or "
                "re-record the baseline and update "
                "docs/javascript-coverage-report.md in the same change",
                file=sys.stderr,
            )
            return 1
        print(
            f"javascript coverage audit: no newly uncovered lines or branches "
            f"vs {compare_path.name}"
        )

    print(
        "javascript coverage audit: OK (manual audit only; no percentage "
        "gate is enforced by the commit hooks)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
