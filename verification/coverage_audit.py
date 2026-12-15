"""Run the one-off Rust line- and region-coverage audit for ``src/*.rs``.

This is a manual, local-only command -- like the ignored
``scale_timing_report`` test, it is deliberately *not* part of the
fast pre-commit hooks and there is no CI/CD gate on it (by owner
decision there is no hosted pipeline at all). Coverage percentages
drift with the toolchain and with test timing, so a hard percentage
gate in the commit hooks would be flaky; instead this script records
a baseline (``docs/coverage-baseline.json``) and can optionally
compare a fresh run against it, failing only when a *new* non-test
line or region becomes uncovered relative to that recorded baseline.

Method (pinned toolchain only, no extra host tools to pin):
``cargo test --locked`` under ``RUSTFLAGS="-C instrument-coverage"``
(built into the Rust 1.100.1 toolchain pinned by
``rust-toolchain.toml``), profile data merged with the toolchain's
own ``llvm-profdata`` and exported as LCOV with ``llvm-cov``, plus a
second ``llvm-cov export`` (its default JSON format, emitted when no
``--format`` is given) carrying per-function regions. Those two
tools ship in the ``llvm-tools-preview`` rustup component of the
same pinned toolchain::

    rustup component add llvm-tools-preview

(cargo-llvm-cov would do the same steps, but it is a third-party
host binary needing its own pin; the toolchain-only route keeps this
repository's "exact pins, deliberate bumps" rule to one toolchain.)

Regions are the finer-grained edges the pinned export does emit:
line coverage alone cannot see a region that never runs on a line
counted as covered (an untaken ``if``/``match`` arm, a loop exit, a
short-circuit operand, or the error edge of a ``?``). ``llvm-cov``
still exports no branch records for this Rust build (``Branches
0`` in its summaries), so regions are not branches -- they are the
per-function spans (start/end line and column, plus kind) the JSON
export reports, deduplicated across generic instantiations by span
and kind and covered when any instantiation executed the span. The
baseline (schema 3) records those region counts and every uncovered
non-test region alongside the schema-2 line data; a schema-2
baseline records no regions, so every uncovered region reads as new
against it until the baseline is re-recorded.

Scope: the baseline counts *non-test* lines of every production
``src/*.rs`` module (``src/lib.rs`` plus the internal modules it
declares). Test-only source files (``src/tests.rs``,
``src/wasm_tests.rs``, ``src/boundary_sweep_tests.rs`` and
``src/golden_tests.rs``) are excluded entirely. Within a production
file, non-test lines are every line before its first ``#[cfg(test)]``
module declaration (only ``src/lib.rs`` still declares test modules);
a production file with no such declaration counts in full. Test
code lines say nothing about production coverage, and the wasm-only
test code cannot run in the native suite at all. The whole-file
numbers are still printed for context. Wrapper error paths that
construct a ``JsValue`` through a WASM extern cannot execute
natively (see ``src/boundary_sweep_tests.rs``); they are covered
under ``wasm-pack test --node`` instead, which the triage in
``docs/coverage-report.md`` records line by line.

Usage:
    python3 verification/coverage_audit.py
    python3 verification/coverage_audit.py --json-out docs/coverage-baseline.json
    python3 verification/coverage_audit.py --compare docs/coverage-baseline.json

Artifacts (merged ``.profdata``, LCOV and JSON) land in
``<root>/target/coverage/`` (gitignored with ``target/``) unless
``--workdir`` says otherwise. ``--compare`` exits non-zero only when
the fresh run uncovers non-test lines or regions that the baseline
does not record; line numbers are revision-specific, so re-record
the baseline in the same change that edits production ``src/*.rs``
code.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

LIB_RS_NAME = "src/lib.rs"
# Schema 3 (region coverage): per-file ``non_test_regions`` /
# ``whole_file_regions`` counts and ``uncovered_regions_non_test``
# spans alongside the schema-2 line data.
BASELINE_SCHEMA_VERSION = 3
BASELINE_SOURCE = "src/*.rs (non-test modules)"
TEST_ONLY_SOURCE_NAMES = {
    "boundary_sweep_tests.rs",
    "golden_tests.rs",
    "tests.rs",
    "wasm_tests.rs",
}
LLVM_TOOLS_INSTALL = "rustup component add llvm-tools-preview"


class CoverageFailure(RuntimeError):
    """A step of the coverage audit failed."""


def rustc_version() -> str:
    """First line of ``rustc --version`` (the pinned-toolchain check)."""
    try:
        result = subprocess.run(
            ["rustc", "--version"],  # noqa: S607 - pinned toolchain's rustc deliberately found via PATH; argv list, no shell
            check=False,
            text=True,
            capture_output=True,
        )
    except OSError as exc:
        raise CoverageFailure(
            f"rustc not found on PATH ({exc}); install the pinned "
            "toolchain from rust-toolchain.toml first"
        ) from exc
    if result.returncode != 0:
        raise CoverageFailure(
            f"rustc --version failed with exit code {result.returncode}: "
            f"{(result.stderr or result.stdout).strip()}"
        )
    return result.stdout.strip().splitlines()[0]


def find_llvm_tools() -> tuple[Path, Path]:
    """Locate the pinned toolchain's ``llvm-profdata`` / ``llvm-cov``."""
    try:
        result = subprocess.run(
            ["rustc", "--print", "sysroot"],  # noqa: S607 - pinned toolchain's rustc deliberately found via PATH; argv list, no shell
            check=False,
            text=True,
            capture_output=True,
        )
    except OSError as exc:
        raise CoverageFailure(
            f"rustc not found on PATH ({exc}); install the pinned "
            "toolchain from rust-toolchain.toml first"
        ) from exc
    if result.returncode != 0:
        raise CoverageFailure(
            f"rustc --print sysroot failed with exit code {result.returncode}: "
            f"{(result.stderr or result.stdout).strip()}"
        )
    sysroot = Path(result.stdout.strip())
    candidates = sorted(sysroot.rglob("llvm-profdata"))
    for profdata in candidates:
        cov = profdata.with_name("llvm-cov")
        if cov.is_file():
            return profdata, cov
    raise CoverageFailure(
        f"llvm-profdata/llvm-cov not found under the pinned toolchain "
        f"sysroot {sysroot}; install them with: {LLVM_TOOLS_INSTALL}"
    )


def non_test_cutoff(source_lines: list[str]) -> int:
    """1-based line number of the first ``#[cfg(test)] mod`` declaration.

    Non-test code is every line *before* this line. The boundary is
    the first module declaration guarded by ``#[cfg(test)]`` at
    column 0 (``mod boundary_sweep_tests`` in ``src/lib.rs``); plain
    ``#[cfg(test)]`` attributes elsewhere never declare a module.
    Production module files without any such declaration have no
    cutoff (the caller counts the whole file).
    """
    for index, line in enumerate(source_lines):
        if line.strip() != "#[cfg(test)]":
            continue
        following = [rest.strip() for rest in source_lines[index + 1 : index + 3]]
        if any(rest.startswith("mod ") for rest in following):
            return index + 1
    raise CoverageFailure(
        "no #[cfg(test)] module declaration found; cannot delimit "
        "non-test code in this source file"
    )


def parse_lcov(text: str, suffix: str = LIB_RS_NAME) -> dict[int, int]:
    """Line -> execution count for the ``SF:`` section ending in ``suffix``."""
    counts: dict[int, int] = {}
    in_section = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("SF:"):
            in_section = line[3:].strip().replace(os.sep, "/").endswith(suffix)
            continue
        if line == "end_of_record":
            in_section = False
            continue
        if in_section and line.startswith("DA:"):
            number, _, rest = line[3:].partition(",")
            count_text = rest.split(",", 1)[0]
            try:
                counts[int(number)] = int(count_text)
            except ValueError:
                continue
    return counts


def parse_lcov_multi(text: str, suffixes: list[str]) -> dict[str, dict[int, int]]:
    """Source name -> LCOV line map, one ``parse_lcov`` pass per source."""
    return {suffix: parse_lcov(text, suffix) for suffix in suffixes}


# One deduplicated region: (start_line, start_col, end_line, end_col,
# kind), mapped to its greatest execution count over instantiations.
RegionKey = tuple[int, int, int, int, int]


def parse_llvm_cov_regions(
    text: str, suffixes: list[str]
) -> dict[str, dict[RegionKey, int]]:
    """Source name -> deduplicated region spans from an ``llvm-cov`` JSON export.

    The JSON export (``llvm-cov export`` with no ``--format``) lists
    every function in the binary -- dependencies included -- under
    ``data[].functions``, each with per-function ``regions`` of the
    shape ``[start_line, start_col, end_line, end_col, count,
    file_id, expanded_file_id, kind]`` where ``file_id`` indexes the
    function's ``filenames``. Only files the export was asked for
    appear under ``data[].files``; a region counts only when its
    resolved file is one of those emitted files matching a requested
    ``suffix`` (matched at a ``/`` boundary), so a dependency file
    that merely ends in ``src/lib.rs`` can never be mistaken for the
    crate's own. The same span reached through several generic
    instantiations is one region, covered when any instantiation's
    count is positive (the greatest count is kept).

    A JSON document of the wrong shape (invalid JSON, no ``data``
    list, a region that is not eight ints, a ``file_id`` outside
    ``filenames``) is malformed input and fails with
    ``CoverageFailure`` naming the shape, never a raw traceback.
    """
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CoverageFailure(
            f"malformed llvm-cov JSON export: invalid JSON ({exc})"
        ) from exc
    if not isinstance(document, dict):
        raise CoverageFailure("malformed llvm-cov JSON export: expected a JSON object")
    data = document.get("data")
    if not isinstance(data, list) or not data:
        raise CoverageFailure(
            "malformed llvm-cov JSON export: 'data' must be a non-empty list"
        )
    regions_by_source: dict[str, dict[RegionKey, int]] = {
        suffix: {} for suffix in suffixes
    }
    for entry in data:
        if not isinstance(entry, dict):
            raise CoverageFailure(
                "malformed llvm-cov JSON export: 'data' entries must be objects"
            )
        files = entry.get("files")
        functions = entry.get("functions")
        if not isinstance(files, list) or not isinstance(functions, list):
            raise CoverageFailure(
                "malformed llvm-cov JSON export: 'files' and 'functions' must be lists"
            )
        emitted: dict[str, str] = {}
        for file_entry in files:
            if not isinstance(file_entry, dict) or not isinstance(
                file_entry.get("filename"), str
            ):
                raise CoverageFailure(
                    "malformed llvm-cov JSON export: "
                    "file entries need a 'filename' string"
                )
            filename = file_entry["filename"].replace(os.sep, "/")
            for suffix in suffixes:
                if filename == suffix or filename.endswith("/" + suffix):
                    emitted[filename] = suffix
                    break
        for function in functions:
            if not isinstance(function, dict):
                raise CoverageFailure(
                    "malformed llvm-cov JSON export: function entries must be objects"
                )
            filenames = function.get("filenames")
            regions = function.get("regions")
            if (
                not isinstance(filenames, list)
                or not filenames
                or not all(isinstance(name, str) for name in filenames)
                or not isinstance(regions, list)
            ):
                raise CoverageFailure(
                    "malformed llvm-cov JSON export: functions need a "
                    "non-empty 'filenames' list and a 'regions' list"
                )
            for region in regions:
                if (
                    not isinstance(region, list)
                    or len(region) != 8
                    or not all(
                        isinstance(value, int) and not isinstance(value, bool)
                        for value in region
                    )
                ):
                    raise CoverageFailure(
                        "malformed llvm-cov JSON export: regions must be "
                        "[start_line, start_col, end_line, end_col, count, "
                        "file_id, expanded_file_id, kind] int lists"
                    )
                file_id = region[5]
                if not 0 <= file_id < len(filenames):
                    raise CoverageFailure(
                        "malformed llvm-cov JSON export: region file_id "
                        f"{file_id} is outside the function's filenames"
                    )
                resolved = filenames[file_id].replace(os.sep, "/")
                source = emitted.get(resolved)
                if source is None:
                    continue
                key: RegionKey = (
                    region[0],
                    region[1],
                    region[2],
                    region[3],
                    region[7],
                )
                counts = regions_by_source[source]
                if region[4] > counts.get(key, -1):
                    counts[key] = region[4]
    return regions_by_source


def render_region(region) -> str:
    """One region span -> ``start_line:start_col-end_line:end_col``.

    A non-zero region ``kind`` (llvm-cov expansion/skip regions) is
    appended as ``#kind`` so the rendering stays unique; every region
    this toolchain emits for the crate has kind 0.
    """
    start_line, start_col, end_line, end_col, kind = region
    rendered = f"{start_line}:{start_col}-{end_line}:{end_col}"
    return rendered if kind == 0 else f"{rendered}#{kind}"


def render_regions(regions) -> str:
    """Region spans -> ``12:9-12:30, 20:1-21:2`` (or ``none`` when empty)."""
    rendered = [render_region(region) for region in sorted({tuple(r) for r in regions})]
    return ", ".join(rendered) if rendered else "none"


def _region_totals(regions: dict[RegionKey, int]) -> dict:
    """Total/covered/uncovered/percent for one deduplicated region map."""
    total = len(regions)
    covered = sum(1 for count in regions.values() if count > 0)
    return {
        "total": total,
        "covered": covered,
        "uncovered": total - covered,
        "percent": round(100.0 * covered / total, 2) if total else 0.0,
    }


def production_source_files(root: Path) -> list[Path]:
    """Every non-test ``src/*.rs`` file under ``root``, sorted by name."""
    return sorted(
        path
        for path in (root / "src").glob("*.rs")
        if path.name not in TEST_ONLY_SOURCE_NAMES
    )


def compress_ranges(lines: list[int]) -> list[list[int]]:
    """Sorted line numbers -> ``[[start, end], ...]`` inclusive ranges."""
    ranges: list[list[int]] = []
    for number in sorted(lines):
        if ranges and number == ranges[-1][1] + 1:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return ranges


def summarize(
    counts: dict[int, int], cutoff: int, regions: dict[RegionKey, int] | None = None
) -> dict:
    """Whole-file and non-test line totals from an LCOV line map.

    ``regions`` is the deduplicated region map of
    ``parse_llvm_cov_regions`` for the same source (empty when not
    given). A region is non-test when its *start* line precedes the
    cutoff -- the same delimitation lines use -- so a function region
    declared in non-test code counts even if it spans later lines.
    """
    non_test = {n: c for n, c in counts.items() if n < cutoff}
    uncovered = [n for n, c in non_test.items() if c == 0]
    covered = len(non_test) - len(uncovered)
    all_uncovered = [n for n, c in counts.items() if c == 0]
    total = len(counts)
    all_covered = total - len(all_uncovered)
    region_map = regions or {}
    non_test_regions = {k: c for k, c in region_map.items() if k[0] < cutoff}
    return {
        "non_test_cutoff_line": cutoff,
        "non_test_lines": {
            "total": len(non_test),
            "covered": covered,
            "uncovered": len(uncovered),
            "percent": round(100.0 * covered / len(non_test), 2) if non_test else 0.0,
        },
        "whole_file_lines": {
            "total": total,
            "covered": all_covered,
            "uncovered": len(all_uncovered),
            "percent": round(100.0 * all_covered / total, 2) if total else 0.0,
        },
        "uncovered_ranges_non_test": compress_ranges(uncovered),
        "non_test_regions": _region_totals(non_test_regions),
        "whole_file_regions": _region_totals(region_map),
        "uncovered_regions_non_test": [
            list(key) for key, count in sorted(non_test_regions.items()) if count == 0
        ],
    }


def summarize_sources(
    per_source: dict[str, dict[int, int]],
    cutoffs: dict[str, int],
    per_source_regions: dict[str, dict[RegionKey, int]] | None = None,
) -> dict:
    """Aggregate the per-source summaries of ``summarize`` over all files."""
    region_map = per_source_regions or {}
    files = {
        name: summarize(counts, cutoffs[name], region_map.get(name, {}))
        for name, counts in per_source.items()
    }
    non_test = {
        field: sum(summary["non_test_lines"][field] for summary in files.values())
        for field in ("total", "covered", "uncovered")
    }
    whole = {
        field: sum(summary["whole_file_lines"][field] for summary in files.values())
        for field in ("total", "covered", "uncovered")
    }
    non_test_regions = {
        field: sum(summary["non_test_regions"][field] for summary in files.values())
        for field in ("total", "covered", "uncovered")
    }
    whole_regions = {
        field: sum(summary["whole_file_regions"][field] for summary in files.values())
        for field in ("total", "covered", "uncovered")
    }
    return {
        "sources": sorted(files),
        "files": files,
        "non_test_lines": {
            **non_test,
            "percent": round(100.0 * non_test["covered"] / non_test["total"], 2),
        },
        "whole_file_lines": {
            **whole,
            "percent": round(100.0 * whole["covered"] / whole["total"], 2),
        },
        "non_test_regions": {
            **non_test_regions,
            "percent": round(
                100.0 * non_test_regions["covered"] / non_test_regions["total"], 2
            )
            if non_test_regions["total"]
            else 0.0,
        },
        "whole_file_regions": {
            **whole_regions,
            "percent": round(
                100.0 * whole_regions["covered"] / whole_regions["total"], 2
            )
            if whole_regions["total"]
            else 0.0,
        },
    }


def expand_ranges(ranges: list[list[int]]) -> set[int]:
    """``[[start, end], ...]`` inclusive ranges -> the covered line set.

    The ranges usually come from a baseline JSON document, so a
    syntactically valid document with the wrong shape (a string where
    a pair belongs, a reversed pair, a boolean) is malformed input:
    fail with ``CoverageFailure`` naming the shape, never a raw
    ``ValueError``/``TypeError`` traceback from unpacking it.
    """
    if not isinstance(ranges, list):
        raise CoverageFailure(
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
            raise CoverageFailure(
                f"malformed uncovered range {entry!r}: "
                "expected a [start, end] pair of ints with start <= end"
            )
        lines.update(range(entry[0], entry[1] + 1))
    return lines


def new_uncovered_lines(current: dict, baseline: dict) -> list[str]:
    """``source:start[-end]`` ranges uncovered now but not in ``baseline``.

    ``baseline`` is a parsed JSON document, so a valid-JSON document
    of the wrong shape (a list instead of an object, ``files`` not an
    object, a per-source entry that is not an object) is malformed
    input and fails with ``CoverageFailure`` -- the same loud failure
    as unparseable JSON, not an ``AttributeError`` traceback. A
    missing per-source entry (or a missing range key) still records
    no ranges, as before, so every current range reads as new.
    """
    if not isinstance(current, dict) or not isinstance(baseline, dict):
        raise CoverageFailure(
            "malformed coverage summary/baseline: expected JSON objects, "
            f"got summary={type(current).__name__}, "
            f"baseline={type(baseline).__name__}"
        )
    current_files = current.get("files", {})
    baseline_files = baseline.get("files", {})
    if not isinstance(current_files, dict) or not isinstance(baseline_files, dict):
        raise CoverageFailure(
            "malformed coverage summary/baseline: 'files' must be an object"
        )
    fresh = []
    for name, summary in current_files.items():
        if not isinstance(summary, dict):
            raise CoverageFailure(
                f"malformed coverage summary for {name}: expected an object"
            )
        recorded = baseline_files.get(name, {})
        if not isinstance(recorded, dict):
            raise CoverageFailure(
                f"malformed coverage baseline for {name}: expected an object"
            )
        uncovered = expand_ranges(
            summary.get("uncovered_ranges_non_test", [])
        ) - expand_ranges(recorded.get("uncovered_ranges_non_test", []))
        for start, end in compress_ranges(sorted(uncovered)):
            rendered = f"{start}" if start == end else f"{start}-{end}"
            fresh.append(f"{name}:{rendered}")
    return sorted(fresh)


def _region_set(value: object, source: str, label: str) -> set[RegionKey]:
    """``[[start_line, start_col, end_line, end_col, kind], ...]`` -> span set.

    The spans usually come from a baseline JSON document, so a
    syntactically valid document with the wrong shape (a string where
    a span belongs, a boolean coordinate) is malformed input: fail
    with ``CoverageFailure`` naming the shape, never a raw traceback.
    """
    if not isinstance(value, list):
        raise CoverageFailure(
            f"malformed uncovered regions for {source} in {label}: "
            "expected a list of "
            "[start_line, start_col, end_line, end_col, kind] lists"
        )
    regions: set[RegionKey] = set()
    for entry in value:
        if (
            not isinstance(entry, list)
            or len(entry) != 5
            or not all(
                isinstance(coordinate, int) and not isinstance(coordinate, bool)
                for coordinate in entry
            )
        ):
            raise CoverageFailure(
                f"malformed uncovered region {entry!r} for {source} in "
                f"{label}: expected a "
                "[start_line, start_col, end_line, end_col, kind] list of ints"
            )
        regions.add(tuple(entry))
    return regions


def _document_files(document: dict, label: str) -> dict:
    """The ``files`` object of a summary/baseline document (regions compare).

    Both documents arrive as parsed JSON, so valid JSON of the wrong
    shape (a list instead of an object, ``files`` not an object) is
    malformed input: fail with ``CoverageFailure``, not an
    ``AttributeError`` traceback. A missing ``files`` key still
    records no sources, as in ``new_uncovered_lines``.
    """
    if not isinstance(document, dict):
        raise CoverageFailure(
            f"malformed coverage {label}: expected a JSON object, "
            f"got {type(document).__name__}"
        )
    files = document.get("files", {})
    if not isinstance(files, dict):
        raise CoverageFailure(f"malformed coverage {label}: 'files' must be an object")
    return files


def _source_entry(files: dict, source: str, label: str) -> dict:
    """The per-source entry (absent entry = no recorded regions)."""
    entry = files.get(source, {})
    if not isinstance(entry, dict):
        raise CoverageFailure(
            f"malformed coverage {label} for {source}: expected an object"
        )
    return entry


def new_uncovered_regions(current: dict, baseline: dict) -> list[str]:
    """``source:start_line:start_col-end_line:end_col`` regions new vs ``baseline``.

    A baseline predating region measurement (schema 2, with no
    ``uncovered_regions_non_test`` key) records no regions, so every
    currently uncovered region reads as new against it: re-record
    the baseline rather than silently grandfathering uncovered
    regions.
    """
    current_files = _document_files(current, "summary")
    baseline_files = _document_files(baseline, "baseline")
    fresh = []
    for name in current_files:
        summary = _source_entry(current_files, name, "summary")
        recorded = _source_entry(baseline_files, name, "baseline")
        uncovered = _region_set(
            summary.get("uncovered_regions_non_test", []), name, "summary"
        ) - _region_set(
            recorded.get("uncovered_regions_non_test", []), name, "baseline"
        )
        for region in sorted(uncovered):
            fresh.append(f"{name}:{render_region(region)}")
    return sorted(fresh)


def _run_checked(
    command: list[str], root: Path, label: str, **kwargs
) -> subprocess.CompletedProcess:
    print(f"+ {' '.join(command)}", flush=True)
    try:
        return subprocess.run(  # noqa: S603 - callers pass fixed argv lists (cargo test, toolchain llvm-profdata/llvm-cov by absolute path); no shell
            command, cwd=root, check=False, text=True, capture_output=True, **kwargs
        )
    except OSError as exc:
        raise CoverageFailure(f"could not run {' '.join(command)}: {exc}") from exc


def _test_binary(stdout: str) -> str:
    """Executable path of the native test binary from cargo JSON messages."""
    binaries = []
    for raw in stdout.splitlines():
        try:
            message = json.loads(raw)
        except json.JSONDecodeError:
            continue
        # A line can be valid JSON without being a cargo message
        # object (a bare number/string/list from interleaved output):
        # like a non-JSON line, it simply is not a compiler-artifact
        # message, so skip it instead of crashing on ``.get``.
        if not isinstance(message, dict):
            continue
        if message.get("reason") != "compiler-artifact":
            continue
        executable = message.get("executable")
        profile = message.get("profile")
        if executable and isinstance(profile, dict) and profile.get("test"):
            binaries.append(executable)
    if not binaries:
        raise CoverageFailure(
            "cargo test --message-format=json reported no test executable; "
            "cannot locate the instrumented binary for llvm-cov"
        )
    return binaries[-1]


def run_coverage(root: Path, workdir: Path) -> dict:
    """Run the instrumented native suite and summarise ``src/*.rs``.

    Returns the baseline-shaped dict (also suitable for
    ``--json-out``); raw artifacts stay in ``workdir``.
    """
    lib_rs = root / LIB_RS_NAME
    if not lib_rs.is_file():
        raise CoverageFailure(f"{LIB_RS_NAME} not found under {root}")
    if shutil.which("cargo") is None:
        raise CoverageFailure(
            "cargo not found on PATH; install the pinned toolchain "
            "from rust-toolchain.toml first"
        )
    llvm_profdata, llvm_cov = find_llvm_tools()
    version = rustc_version()
    sources = production_source_files(root)
    source_names = [f"src/{path.name}" for path in sources]
    cutoffs = {}
    for path, name in zip(sources, source_names, strict=True):
        source_lines = path.read_text().splitlines()
        try:
            cutoffs[name] = non_test_cutoff(source_lines)
        except CoverageFailure:
            cutoffs[name] = len(source_lines) + 1

    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    env = dict(os.environ)
    prior_rustflags = env.get("RUSTFLAGS", "")
    env["RUSTFLAGS"] = f"-C instrument-coverage {prior_rustflags}".strip()
    env["LLVM_PROFILE_FILE"] = str(workdir / "cov-%m-%p.profraw")

    result = _run_checked(
        ["cargo", "test", "--locked", "--message-format=json"],
        root,
        "cargo test (instrumented)",
        env=env,
    )
    if result.returncode != 0:
        tail = "\n".join((result.stderr or "").splitlines()[-20:])
        raise CoverageFailure(
            f"instrumented cargo test failed with exit code "
            f"{result.returncode}; coverage of a failing suite is "
            f"meaningless.\n{tail}"
        )
    binary = _test_binary(result.stdout)

    profraws = sorted(workdir.glob("*.profraw"))
    if not profraws:
        raise CoverageFailure(
            f"no .profraw files under {workdir}; the test binary did "
            "not run under instrument-coverage"
        )
    merged = workdir / "merged.profdata"
    merge = _run_checked(
        [str(llvm_profdata), "merge", "-sparse"]
        + [str(path) for path in profraws]
        + ["-o", str(merged)],
        root,
        "llvm-profdata merge",
    )
    if merge.returncode != 0:
        raise CoverageFailure(
            f"llvm-profdata merge failed with exit code {merge.returncode}: "
            f"{(merge.stderr or merge.stdout).strip()}"
        )
    lcov_path = workdir / "coverage.lcov"
    export = _run_checked(
        [
            str(llvm_cov),
            "export",
            binary,
            f"--instr-profile={merged}",
            "--format=lcov",
            *[str(path) for path in sources],
        ],
        root,
        "llvm-cov export",
    )
    if export.returncode != 0:
        raise CoverageFailure(
            f"llvm-cov export failed with exit code {export.returncode}: "
            f"{(export.stderr or export.stdout).strip()}"
        )
    lcov_path.write_text(export.stdout)
    per_source = parse_lcov_multi(export.stdout, source_names)
    if not any(per_source.values()):
        raise CoverageFailure(
            f"llvm-cov reported no lines for {', '.join(source_names)}; "
            "check the binary/profile pairing"
        )
    # Second export of the same profile: with no --format the pinned
    # llvm-cov emits its default JSON export, whose per-function
    # regions expose the untaken edges line coverage cannot see.
    json_path = workdir / "coverage.json"
    json_export = _run_checked(
        [
            str(llvm_cov),
            "export",
            binary,
            f"--instr-profile={merged}",
            *[str(path) for path in sources],
        ],
        root,
        "llvm-cov JSON export",
    )
    if json_export.returncode != 0:
        raise CoverageFailure(
            f"llvm-cov JSON export failed with exit code "
            f"{json_export.returncode}: "
            f"{(json_export.stderr or json_export.stdout).strip()}"
        )
    json_path.write_text(json_export.stdout)
    per_source_regions = parse_llvm_cov_regions(json_export.stdout, source_names)
    if not any(per_source_regions.values()):
        raise CoverageFailure(
            f"llvm-cov JSON reported no regions for "
            f"{', '.join(source_names)}; check the binary/profile pairing"
        )
    summary = summarize_sources(per_source, cutoffs, per_source_regions)
    print(f"toolchain: {version}")
    print(f"test binary: {binary}")
    print(f"lcov: {lcov_path}")
    print(f"json: {json_path}")
    return {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "toolchain": version,
        "command": "python3 verification/coverage_audit.py",
        "source": BASELINE_SOURCE,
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
        help="Artifact directory (default: <root>/target/coverage)",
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
            "Fail if a non-test line or region is uncovered that this "
            "baseline JSON does not record (manual check, never a hook)"
        ),
    )
    args = parser.parse_args()
    root = args.root
    workdir = args.workdir or (root / "target" / "coverage")
    if not workdir.is_absolute():
        workdir = (root / workdir).resolve()
    try:
        current = run_coverage(root, workdir)
    except CoverageFailure as exc:
        print(f"coverage audit: FAILED: {exc}", file=sys.stderr)
        return 1

    non_test = current["non_test_lines"]
    whole = current["whole_file_lines"]
    print(
        f"non-test {BASELINE_SOURCE}: {non_test['covered']}/{non_test['total']} "
        f"lines covered ({non_test['percent']}%), "
        f"{non_test['uncovered']} uncovered"
    )
    print(
        f"whole files (incl. test code in production files): "
        f"{whole['covered']}/{whole['total']} "
        f"lines covered ({whole['percent']}%)"
    )
    rendered_parts = []
    for name in sorted(current.get("files", {})):
        ranges = current["files"][name]["uncovered_ranges_non_test"]
        if ranges:
            rendered = ", ".join(
                f"{start}" if start == end else f"{start}-{end}"
                for start, end in ranges
            )
            rendered_parts.append(f"{name}: {rendered}")
    print(
        "uncovered non-test ranges: "
        + ("; ".join(rendered_parts) if rendered_parts else "none")
    )
    non_test_regions = current["non_test_regions"]
    whole_regions = current["whole_file_regions"]
    print(
        f"non-test regions: {non_test_regions['covered']}/"
        f"{non_test_regions['total']} regions covered "
        f"({non_test_regions['percent']}%), "
        f"{non_test_regions['uncovered']} uncovered"
    )
    print(
        f"whole files (incl. test code in production files): "
        f"{whole_regions['covered']}/{whole_regions['total']} "
        f"regions covered ({whole_regions['percent']}%)"
    )
    rendered_region_parts = []
    for name in sorted(current.get("files", {})):
        spans = current["files"][name].get("uncovered_regions_non_test", [])
        if spans:
            rendered_region_parts.append(f"{name}: {render_regions(spans)}")
    print(
        "uncovered non-test regions: "
        + ("; ".join(rendered_region_parts) if rendered_region_parts else "none")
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
                f"coverage audit: FAILED: cannot read baseline {compare_path}: {exc}",
                file=sys.stderr,
            )
            return 1
        try:
            fresh = new_uncovered_lines(current, baseline)
            fresh_regions = new_uncovered_regions(current, baseline)
        except CoverageFailure as exc:
            print(
                f"coverage audit: FAILED: cannot compare against "
                f"baseline {compare_path}: {exc}",
                file=sys.stderr,
            )
            return 1
        if fresh or fresh_regions:
            sections: list[str] = []
            if fresh:
                sections.append(
                    f"newly uncovered non-test lines vs "
                    f"{compare_path.name}: {', '.join(fresh)}"
                )
            if fresh_regions:
                sections.append(
                    f"newly uncovered non-test regions vs "
                    f"{compare_path.name}: {', '.join(fresh_regions)}"
                )
            print(
                "coverage audit: FAILED: "
                + "\n".join(sections)
                + "\nadd a targeted test, remove the dead code, or "
                "re-record the baseline and update "
                "docs/coverage-report.md in the same change",
                file=sys.stderr,
            )
            return 1
        print(
            f"coverage audit: no newly uncovered non-test lines or "
            f"regions vs {compare_path.name}"
        )

    print(
        "coverage audit: OK (manual audit only; no percentage gate "
        "is enforced by the commit hooks)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
