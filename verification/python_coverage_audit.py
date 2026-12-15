"""Run the manual Python line- and branch-coverage audit for the gates.

These seven non-test scripts are the project's trust anchor -- they
decide whether fixtures may be regenerated, whether a release
artefact matches its record, whether the pinned stacks are free of
known vulnerabilities, whether the Rust coverage baseline is
honest, whether the Docker ``verify`` image's smoke check (its
default CMD) actually sees the pinned stack and the built WASM
package, whether the JavaScript coverage baseline is honest, and
whether this Python baseline itself is honest:

    verification/generate_fixtures.py (EXPECTED_CSV_SHA256 abort path)
    verification/check_release_artefact.py
    verification/audit_dependencies.py
    verification/coverage_audit.py
    verification/smoke_check.py
    verification/javascript_coverage_audit.py
    verification/python_coverage_audit.py (this script)

Their failure branches (a hash mismatch that writes nothing, a
missing or wrong-version audit tool, an artefact size mismatch, a
missing or incomplete WASM package, a stack import failure, a
subprocess failure) are exactly the paths that must work when
something goes wrong, so this script measures statement *and* branch
coverage of those seven files under the offline pytest suite that
exercises them (``PYTEST_SUITE`` below, stubbed
subprocesses/network included) and records a machine-readable
baseline plus a human triage report in
``docs/python-coverage-baseline.json`` / ``docs/python-coverage-report.md``,
mirroring the Rust audit in ``verification/coverage_audit.py`` /
``docs/coverage-baseline.json`` / ``docs/coverage-report.md``.
Branch coverage is the point of the second schema: statement
coverage alone cannot see a partial branch (an ``if`` whose else arm
never runs, a short-circuit path never taken), which is exactly a
failure branch silently not exercising its other direction.

This is a manual, local-only command: it is deliberately *not* part
of the pre-commit hooks and there is no CI/CD gate on it (owner
decision there is no hosted pipeline at all). No percentage gate is
enforced by the commit hooks; ``--compare`` exists so a developer
who re-runs the audit can notice *newly* uncovered lines or branches
relative to the recorded baseline. It is never wired into a hook.

Tooling: coverage.py is a pinned, dev-only host tool
(``COVERAGE_VERSION`` below, checked before any measurement runs and
failed loudly on a mismatch, like the pinned cargo-audit/pip-audit
versions in ``verification/audit_dependencies.py``). Following the
ruff precedent (pinned in ``.pre-commit-config.yaml``, not in
``requirements-verification.txt``) it is deliberately *not* added to
the pinned runtime verification stack in
``requirements-verification.txt`` and *not* installed in the Docker
``verify`` image (``Dockerfile``): install it once per machine, into
the interpreter the verification suite runs under, with::

    python3 -m pip install coverage==7.18.0

Measurement runs pytest under ``coverage run --branch`` with
subprocess coverage enabled (a generated ``sitecustomize.py`` calling
``coverage.process_startup()`` plus ``COVERAGE_PROCESS_START``
pointing at a generated rcfile carrying ``branch = True``, so
subprocess runs record branch arcs too), so the end-to-end subprocess
tests -- the stubbed ``wasm-pack``/``node`` and ``cargo``/``pip-audit``
runs -- are measured too, not only the in-process imports. A JSON
report without branch data is rejected loudly rather than recorded
as zero branches. Artifacts (parallel data files, the combined
data file and the coverage.py JSON export) land in
``<root>/target/python-coverage/`` (gitignored with ``target/``)
unless ``--workdir`` says otherwise.

This measuring script itself *is* one of the measured sources,
as are ``coverage_audit.py`` (the measuring tool for the Rust
baseline) and ``javascript_coverage_audit.py`` (the measuring
tool for the JavaScript baseline): the tool that produces the
Python baseline should
not be the one trust-anchor script with no statement/branch floor.
Its helpers and failure paths are exercised (offline, with the
tool and the subprocess boundary stubbed) by ``verification/
test_python_coverage_audit.py``, and its ``__main__`` entry by a
``--help`` subprocess run that subprocess coverage records. There
is no recursion problem: this script, run as the audit, measures
the fresh import of itself inside the measured pytest subprocess.

Usage:
    python3 verification/python_coverage_audit.py
    python3 verification/python_coverage_audit.py --json-out docs/python-coverage-baseline.json
    python3 verification/python_coverage_audit.py --compare docs/python-coverage-baseline.json

``--compare`` exits non-zero only when the fresh run uncovers lines
or branches in a measured source that the baseline does not record;
line numbers are revision-specific, so re-record the baseline (and
update the triage report) in the same change that edits a measured
source. Baseline schema version 2 adds per-file ``branches`` counts
and ``uncovered_branches`` arcs (``[from_line, to_line]``, with
``to_line == -1`` meaning exit, as in coverage.py's JSON); a schema-1
baseline records no branches, so every partial branch reads as new
against it until the baseline is re-recorded.
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Schema 2 (branch coverage): per-file ``branches`` counts and
# ``uncovered_branches`` arcs alongside the schema-1 statement data.
BASELINE_SCHEMA_VERSION = 2
AUDIT_COMMAND = "python3 verification/python_coverage_audit.py"

# Exact coverage.py version, checked before any measurement runs. To
# bump: install the new version, update this constant, the install
# command in this docstring, docs/python-coverage-report.md and
# README.md together, and re-record the baseline.
COVERAGE_VERSION = "7.18.0"
COVERAGE_INSTALL = f"python3 -m pip install coverage=={COVERAGE_VERSION}"

# The seven non-test gate scripts this audit measures (the trust
# anchor named in docs/python-coverage-report.md): the original
# four, the Docker ``verify`` smoke check, the JavaScript coverage
# audit script, and this measuring script itself (mirroring
# ``coverage_audit.py``, the Rust-baseline measuring tool, and
# ``javascript_coverage_audit.py``, the JavaScript-baseline
# measuring tool, which are likewise measured sources here).
# Test files under verification/ are never measured sources.
PYTHON_SOURCES = (
    "verification/generate_fixtures.py",
    "verification/check_release_artefact.py",
    "verification/audit_dependencies.py",
    "verification/coverage_audit.py",
    "verification/smoke_check.py",
    "verification/javascript_coverage_audit.py",
    "verification/python_coverage_audit.py",
)

# The offline suite run under coverage: exactly the pytest files
# that import, unit-test or run end-to-end (against stubbed tools)
# the seven measured scripts. No network, no Rust toolchain and no
# wasm-pack are needed; fixture regeneration itself stays manual.
PYTEST_SUITE = (
    "verification/test_fixture_hash_pins.py",
    "verification/test_release_artefact_check.py",
    "verification/test_dependency_audit.py",
    "verification/test_coverage_audit.py",
    "verification/test_smoke_check.py",
    "verification/test_javascript_coverage_audit.py",
    "verification/test_python_coverage_audit.py",
)

_VERSION_RE = re.compile(r"Coverage\.py, version (\d+(?:\.\d+)+)")


class PythonCoverageFailure(RuntimeError):
    """A step of the Python coverage audit failed."""


def parse_coverage_version(output: str) -> str:
    """The ``x.y.z`` version from ``coverage --version`` output."""
    match = _VERSION_RE.search(output)
    if match is None:
        raise PythonCoverageFailure(
            f"could not parse a coverage.py version from {output!r}"
        )
    return match.group(1)


def coverage_version() -> str:
    """Installed coverage.py version, or a loud failure with the pin."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "coverage", "--version"],
            check=False,
            text=True,
            capture_output=True,
        )
    except OSError as exc:
        raise PythonCoverageFailure(
            f"coverage.py not available ({exc}); install the pinned "
            f"dev-only tool with: {COVERAGE_INSTALL}"
        ) from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise PythonCoverageFailure(
            f"{sys.executable} -m coverage --version failed with exit "
            f"code {result.returncode} ({detail}); install the pinned "
            f"dev-only tool with: {COVERAGE_INSTALL}"
        )
    return parse_coverage_version(result.stdout + result.stderr)


def require_pinned_coverage() -> str:
    """Fail unless the installed coverage.py is the pinned version."""
    found = coverage_version()
    if found != COVERAGE_VERSION:
        raise PythonCoverageFailure(
            f"coverage.py {found} does not match the pinned version "
            f"{COVERAGE_VERSION}; install the pinned version with: "
            f"{COVERAGE_INSTALL}"
        )
    return found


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
    fail with ``PythonCoverageFailure`` naming the shape, never a raw
    ``ValueError``/``TypeError`` traceback from unpacking it.
    """
    if not isinstance(ranges, list):
        raise PythonCoverageFailure(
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
            raise PythonCoverageFailure(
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
    """Branch arcs ``[from, to]`` -> ``257->259, 2->exit``.

    Sorted for a canonical rendering; coverage.py encodes falling
    off the end of a function/file as a destination of ``-1``, which
    renders as ``exit`` (matching ``coverage report``). ``none`` when
    empty.
    """
    arcs = sorted({(int(start), int(end)) for start, end in branches})
    if not arcs:
        return "none"
    return ", ".join(f"{start}->{'exit' if end == -1 else end}" for start, end in arcs)


def _statements(total: int, covered: int) -> dict:
    return {
        "total": total,
        "covered": covered,
        "uncovered": total - covered,
        "percent": round(100.0 * covered / total, 2) if total else 0.0,
    }


def _branches(total: int, covered: int) -> dict:
    # A branchless file reports 100.0 here (as coverage.py itself
    # does): there is no partial branch to triage, unlike the
    # statement percent above where an empty file is not 100%-covered
    # code. Every measured source currently has branches, so the
    # distinction is only visible to fabricated reports.
    return {
        "total": total,
        "covered": covered,
        "uncovered": total - covered,
        "percent": round(100.0 * covered / total, 2) if total else 100.0,
    }


def summarize_coverage(report: dict, sources: tuple[str, ...] = PYTHON_SOURCES) -> dict:
    """Baseline-shaped per-file dict from a coverage.py JSON report.

    coverage.py keys its ``files`` by paths as recorded from the
    measured run (relative to the repository root here, absolute for
    subprocesses launched from a stub root); matching is on the
    ``/``-normalised suffix so either shape resolves to ``sources``.

    Branch data is required: a report produced without ``--branch``
    (``meta.branch_coverage`` false, or no branch counts/arcs in a
    file entry) is malformed for this audit, never silently recorded
    as zero branches.
    """
    if not isinstance(report, dict):
        raise PythonCoverageFailure(
            "coverage.py JSON report is malformed: expected a JSON object, "
            f"got {type(report).__name__}"
        )
    meta = report.get("meta")
    if isinstance(meta, dict) and meta.get("branch_coverage") is False:
        raise PythonCoverageFailure(
            "coverage.py JSON report has no branch data "
            "(meta.branch_coverage is false); re-run with branch "
            "measurement enabled (coverage run --branch)"
        )
    files = report.get("files")
    if not isinstance(files, dict):
        raise PythonCoverageFailure("coverage.py JSON report has no 'files' object")
    normalised = {
        str(key).replace(os.sep, "/").removeprefix("./"): value
        for key, value in files.items()
    }
    by_source: dict[str, dict] = {}
    for source in sources:
        entry = None
        for key, value in normalised.items():
            if key == source or key.endswith("/" + source):
                entry = value
                break
        if entry is None:
            raise PythonCoverageFailure(
                f"coverage.py reported no lines for {source}; "
                "check the suite actually imported/ran it"
            )
        try:
            summary = entry["summary"]
            total = int(summary["num_statements"])
            covered = int(summary["covered_lines"])
            missing = [int(line) for line in entry["missing_lines"]]
            branch_total = int(summary["num_branches"])
            branch_covered = int(summary["covered_branches"])
            missing_branches = sorted(
                {(int(start), int(end)) for start, end in entry["missing_branches"]}
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise PythonCoverageFailure(
                f"coverage.py JSON entry for {source} is malformed: {exc}"
            ) from exc
        if len(missing) != total - covered:
            raise PythonCoverageFailure(
                f"coverage.py JSON entry for {source} is malformed: "
                f"{len(missing)} missing lines for {total - covered} uncovered "
                "statements"
            )
        if len(missing_branches) != branch_total - branch_covered:
            raise PythonCoverageFailure(
                f"coverage.py JSON entry for {source} is malformed: "
                f"{len(missing_branches)} missing branches for "
                f"{branch_total - branch_covered} uncovered branches"
            )
        by_source[source] = {
            "statements": _statements(total, covered),
            "uncovered_ranges": compress_ranges(missing),
            "branches": _branches(branch_total, branch_covered),
            "uncovered_branches": [list(pair) for pair in missing_branches],
        }
    total = sum(item["statements"]["total"] for item in by_source.values())
    covered = sum(item["statements"]["covered"] for item in by_source.values())
    branch_total = sum(item["branches"]["total"] for item in by_source.values())
    branch_covered = sum(item["branches"]["covered"] for item in by_source.values())
    return {
        "files": by_source,
        "overall": {
            "statements": _statements(total, covered),
            "branches": _branches(branch_total, branch_covered),
        },
    }


def _files_by_source(document: dict, label: str) -> dict:
    """The ``files`` object of a summary/baseline-shaped document.

    Both documents arrive as parsed JSON, so valid JSON of the wrong
    shape (a list instead of an object, ``files`` not an object) is
    malformed input: fail with ``PythonCoverageFailure``, not an
    ``AttributeError`` traceback. A missing ``files`` key still
    records no sources, as before.
    """
    if not isinstance(document, dict):
        raise PythonCoverageFailure(
            f"malformed coverage {label}: expected a JSON object, "
            f"got {type(document).__name__}"
        )
    files = document.get("files", {})
    if not isinstance(files, dict):
        raise PythonCoverageFailure(
            f"malformed coverage {label}: 'files' must be an object"
        )
    return files


def _item_by_source(files: dict, source: str, label: str) -> dict:
    """The per-source entry (absent entry = no recorded ranges/arcs)."""
    item = files.get(source, {})
    if not isinstance(item, dict):
        raise PythonCoverageFailure(
            f"malformed coverage {label} for {source}: expected an object"
        )
    return item


def _branch_arcs(value: object, source: str, label: str) -> set[tuple[int, int]]:
    """``[[from, to], ...]`` branch arcs from a summary/baseline entry."""
    if not isinstance(value, list):
        raise PythonCoverageFailure(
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
            raise PythonCoverageFailure(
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
    """Per-source branch arcs uncovered now but not in ``baseline``.

    A baseline predating branch measurement (schema 1, with no
    ``uncovered_branches`` key) records none, so every currently
    partial branch reads as new against it: re-record the baseline
    rather than silently grandfathering partial branches.
    """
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
        return subprocess.run(  # noqa: S603 - callers pass [sys.executable, "-m", "coverage", ...] argv lists; no shell
            command, cwd=root, check=False, text=True, capture_output=True, env=env
        )
    except OSError as exc:
        raise PythonCoverageFailure(
            f"could not run {' '.join(command)}: {exc}"
        ) from exc


def run_coverage(root: Path, workdir: Path) -> dict:
    """Run the measured suite under coverage.py and summarise the gates.

    Returns the baseline-shaped dict (also suitable for
    ``--json-out``); raw artifacts stay in ``workdir``.
    """
    root = root.resolve()
    workdir = workdir.resolve()
    for source in PYTHON_SOURCES:
        if not (root / source).is_file():
            raise PythonCoverageFailure(f"{source} not found under {root}")
    require_pinned_coverage()

    if workdir.exists():
        shutil.rmtree(workdir)
    subprocess_dir = workdir / "subprocess"
    subprocess_dir.mkdir(parents=True)
    (subprocess_dir / "sitecustomize.py").write_text(
        "import coverage\ncoverage.process_startup()\n"
    )
    data_file = workdir / ".coverage"
    rcfile = workdir / "coveragepyrc"
    include = "\n".join(f"    {root / source}" for source in PYTHON_SOURCES)
    # ``branch = True`` in the rcfile (read by both this process and
    # subprocess ``process_startup()`` runs) plus ``--branch`` below,
    # so in-process and subprocess arcs are recorded identically.
    rcfile.write_text(
        f"[run]\nbranch = True\nparallel = True\ndata_file = {data_file}\n"
        f"include =\n{include}\n"
    )

    env = dict(os.environ)
    prior_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(subprocess_dir) + (
        os.pathsep + prior_pythonpath if prior_pythonpath else ""
    )
    env["COVERAGE_PROCESS_START"] = str(rcfile)

    result = _run_checked(
        [
            sys.executable,
            "-m",
            "coverage",
            "run",
            "--branch",
            "--parallel-mode",
            f"--rcfile={rcfile}",
            "-m",
            "pytest",
            *PYTEST_SUITE,
            "-q",
        ],
        root,
        env=env,
    )
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-30:])
        raise PythonCoverageFailure(
            f"measured pytest suite failed with exit code "
            f"{result.returncode}; coverage of a failing suite is "
            f"meaningless.\n{tail}"
        )

    combine = _run_checked(
        [sys.executable, "-m", "coverage", "combine", f"--rcfile={rcfile}"],
        root,
    )
    if combine.returncode != 0:
        raise PythonCoverageFailure(
            f"coverage combine failed with exit code {combine.returncode}: "
            f"{(combine.stderr or combine.stdout).strip()}"
        )
    json_path = workdir / "coverage.json"
    export = _run_checked(
        [
            sys.executable,
            "-m",
            "coverage",
            "json",
            f"--rcfile={rcfile}",
            "-o",
            str(json_path),
        ],
        root,
    )
    if export.returncode != 0:
        raise PythonCoverageFailure(
            f"coverage json failed with exit code {export.returncode}: "
            f"{(export.stderr or export.stdout).strip()}"
        )
    try:
        report = json.loads(json_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise PythonCoverageFailure(
            f"could not read coverage.py JSON report {json_path}: {exc}"
        ) from exc
    summary = summarize_coverage(report)
    return {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "tool": "coverage.py",
        "coverage_version": COVERAGE_VERSION,
        "python_version": platform.python_version(),
        "command": AUDIT_COMMAND,
        "sources": list(PYTHON_SOURCES),
        "suite": list(PYTEST_SUITE),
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
        help="Artifact directory (default: <root>/target/python-coverage)",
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
    workdir = args.workdir or (root / "target" / "python-coverage")
    if not workdir.is_absolute():
        workdir = (root / workdir).resolve()
    try:
        current = run_coverage(root, workdir)
    except PythonCoverageFailure as exc:
        print(f"python coverage audit: FAILED: {exc}", file=sys.stderr)
        return 1

    for source in PYTHON_SOURCES:
        item = current["files"][source]
        statements = item["statements"]
        print(
            f"{source}: {statements['covered']}/{statements['total']} "
            f"statements covered ({statements['percent']}%), "
            f"{statements['uncovered']} uncovered"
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
    overall = current["overall"]["statements"]
    print(
        f"overall: {overall['covered']}/{overall['total']} statements "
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
                "python coverage audit: FAILED: cannot read baseline "
                f"{compare_path}: {exc}",
                file=sys.stderr,
            )
            return 1
        try:
            fresh_lines = new_uncovered_lines(current, baseline)
            fresh_branches = new_uncovered_branches(current, baseline)
        except PythonCoverageFailure as exc:
            print(
                "python coverage audit: FAILED: cannot compare against "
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
                "python coverage audit: FAILED: "
                + "\n".join(sections)
                + "\nadd a targeted test, remove the dead code, or "
                "re-record the baseline and update "
                "docs/python-coverage-report.md in the same change",
                file=sys.stderr,
            )
            return 1
        print(
            f"python coverage audit: no newly uncovered lines or branches "
            f"vs {compare_path.name}"
        )

    print(
        "python coverage audit: OK (manual audit only; no percentage "
        "gate is enforced by the commit hooks)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
