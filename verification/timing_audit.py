"""Run the manual timing-baseline audit for the work-budgeted exports.

The super-linear exports are bounded by deterministic work budgets
(``src/limits.rs``) and were optimised (Bluestein FFT, FFT
autocovariances, streaming SSE), but golden tests assert
correctness only and the budgets bound visit counts -- a
constant-factor regression would pass every fast check. Until now
performance protection rested on a single ignored Rust test
(``scale_timing_report`` in ``src/wasm_tests.rs``, printing
single-run timings to stderr) and on hand-copied indicative numbers
in ``docs/api-reference.md`` section 2.6, with no machine-readable
baseline, no compare mode, and no committed script behind the Node
WASM column. This audit closes that gap in the same pattern as the
coverage audits (``verification/coverage_audit.py`` and its Python
and JavaScript mirrors):

- deterministic shapes mirroring ``scale_timing_report`` --
  including its two over-budget reject shapes (ADF at ``n=1201``
  lag 200 and AR at ``n=300`` order 100 horizon 1,000,000, which
  must keep rejecting in pre-check time) -- measured natively from
  a release build of that ignored test, which now runs each shape
  ``TIMING_AUDIT_REPETITIONS`` times (default 5), prints the median,
  and emits one ``timing_audit_json: {...}`` line per shape;
- the Node WASM subset currently tabulated in
  ``docs/api-reference.md`` section 2.6, measured by the committed
  ``examples/node_timing.cjs`` script (``performance.now()``
  around the ``--target nodejs`` package calls, same median-of-k
  rule, same deterministic series generator);
- a recorded machine-readable baseline
  (``docs/timing-baseline.json``, schema 1: per-target/per-shape
  outcome, every run, and the median) plus a generated human
  report (``docs/timing-report.md``, rendered from the baseline by
  ``render_markdown`` -- regenerate both together, never edit one
  by hand);
- a ``--compare`` mode with generous factor-plus-absolute-floor
  thresholds (default: a median must exceed both ``2.0x`` the
  baseline median *and* it by more than ``25`` ms), so it is a
  regression signal on the machine that recorded the baseline
  rather than a flaky gate: microsecond reject shapes and small
  absolute wobbles never trip it, while the documented constant
  -factor regressions (the pre-FFT 784 ms at ``n=8,000``, the
  pre-streaming rolling-features 384 ms at ``n=4,000``) trip it
  immediately. An outcome flip (``ok`` <-> ``err``) or a
  missing/new shape is always a regression, whatever the times.

This is a manual, local-only command: it is deliberately *not*
part of the fast or pre-push pre-commit hooks and there is no
CI/CD gate or bench service on it (owner non-goals). Timing
stays opt-in; the fast suite only pins this script's logic
offline (``verification/test_timing_audit.py``) and never sleeps
or measures wall-clock time. The baseline is machine-specific
(the recorded ``rustc``/Node versions and the development
machine's speed are part of its context): ``--compare`` is
meaningful on the recording machine, and a slower machine is
expected to trip it -- re-record deliberately, in the same change
as any intentional performance change, after reviewing the diff.

Usage:
    wasm-pack build --release --locked --target nodejs --out-dir pkg
    python3 verification/timing_audit.py
    python3 verification/timing_audit.py --json-out docs/timing-baseline.json --md-out docs/timing-report.md
    python3 verification/timing_audit.py --compare docs/timing-baseline.json

Artifacts (raw native test output, the Node script's JSON) land in
``<root>/target/timing-audit/`` (gitignored with ``target/``)
unless ``--workdir`` says otherwise.
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TypeGuard

# Schema 1: per-target/per-shape outcome + error, repetitions,
# every run's milliseconds and the median, over the top-level
# repetitions/thresholds/toolchain context.
BASELINE_SCHEMA_VERSION = 1
AUDIT_COMMAND = "python3 verification/timing_audit.py"
NODE_SCRIPT = "examples/node_timing.cjs"
NATIVE_TEST = "scale_timing_report"
NATIVE_TARGET = "native"
NODE_TARGET = "node_wasm"
TARGETS = (NATIVE_TARGET, NODE_TARGET)
OUTCOMES = ("ok", "err")

DEFAULT_REPETITIONS = 5
# Generous regression thresholds: both must be exceeded (see the
# module docstring for the reasoning and the historical
# constant-factor regressions these numbers are calibrated to
# catch without flaking on a developer machine).
DEFAULT_FACTOR = 2.0
DEFAULT_ABSOLUTE_FLOOR_MS = 25.0

NODE_MINIMUM_MAJOR = 20
_VERSION_RE = re.compile(r"v?(\d+(?:\.\d+)+)")


class TimingFailure(RuntimeError):
    """A step of the timing audit failed."""


def _round6(value: float) -> float:
    return round(value, 6)


def median_ms(runs_ms: list[float]) -> float:
    """Median of a non-empty run list, rounded to 6 decimal places.

    The recorded statistic for every shape. An even count averages
    the two middle values (the Rust and Node runners use the same
    rule, so the median recomputed here from the recorded runs
    must agree with the runners' own medians).
    """
    if not runs_ms:
        raise TimingFailure("median of an empty run list is undefined")
    ordered = sorted(runs_ms)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return _round6(ordered[middle])
    return _round6((ordered[middle - 1] + ordered[middle]) / 2)


def _is_number(value: object) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _validate_thresholds(value: object, label: str) -> dict:
    """``{"factor": ..., "absolute_floor_ms": ...}`` (defaults filled)."""
    thresholds = {
        "factor": DEFAULT_FACTOR,
        "absolute_floor_ms": DEFAULT_ABSOLUTE_FLOOR_MS,
    }
    if value is None:
        return thresholds
    if not isinstance(value, dict):
        raise TimingFailure(f"malformed timing {label}: 'thresholds' must be an object")
    for key in thresholds:
        if key not in value:
            continue
        number = value[key]
        if not _is_number(number):
            raise TimingFailure(
                f"malformed timing {label}: threshold {key!r} must be "
                f"a finite number, got {number!r}"
            )
        if key == "factor" and number < 1:
            raise TimingFailure(
                f"malformed timing {label}: threshold 'factor' must "
                f"be >= 1, got {number!r}"
            )
        if key == "absolute_floor_ms" and number < 0:
            raise TimingFailure(
                f"malformed timing {label}: threshold "
                f"'absolute_floor_ms' must be >= 0, got {number!r}"
            )
        thresholds[key] = float(number)
    return thresholds


def validate_result(entry: object, context: str) -> dict:
    """One measured shape -> its canonical baseline-shaped dict.

    ``entry`` arrives from a runner's JSON (or a baseline file), so
    a document of the wrong shape -- a boolean where a millisecond
    count belongs, runs that do not match the repetitions, a
    median that is not the median of its runs -- is malformed
    input and fails with ``TimingFailure`` naming the shape, never
    a raw traceback.
    """
    if not isinstance(entry, dict):
        raise TimingFailure(
            f"malformed timing result in {context}: expected an object, "
            f"got {type(entry).__name__}"
        )
    target = entry.get("target")
    if target not in TARGETS:
        raise TimingFailure(
            f"malformed timing result in {context}: 'target' must be "
            f"one of {TARGETS}, got {target!r}"
        )
    label = entry.get("label")
    if not isinstance(label, str) or not label:
        raise TimingFailure(
            f"malformed timing result in {context}: 'label' must be a "
            f"non-empty string, got {label!r}"
        )
    where = f"{target} {label} in {context}"
    outcome = entry.get("outcome")
    if outcome not in OUTCOMES:
        raise TimingFailure(
            f"malformed timing result for {where}: 'outcome' must be "
            f"one of {OUTCOMES}, got {outcome!r}"
        )
    error = entry.get("error")
    if outcome == "ok" and error is not None:
        raise TimingFailure(
            f"malformed timing result for {where}: outcome 'ok' must "
            f"record error null, got {error!r}"
        )
    if outcome == "err" and (not isinstance(error, str) or not error):
        raise TimingFailure(
            f"malformed timing result for {where}: outcome 'err' must "
            f"record the error string, got {error!r}"
        )
    repetitions = entry.get("repetitions")
    if (
        not isinstance(repetitions, int)
        or isinstance(repetitions, bool)
        or repetitions < 1
    ):
        raise TimingFailure(
            f"malformed timing result for {where}: 'repetitions' must "
            f"be a positive int, got {repetitions!r}"
        )
    runs = entry.get("runs_ms")
    if not isinstance(runs, list) or not runs:
        raise TimingFailure(
            f"malformed timing result for {where}: 'runs_ms' must be a non-empty list"
        )
    runs_ms: list[float] = []
    for value in runs:
        if not _is_number(value) or value < 0:
            raise TimingFailure(
                f"malformed timing result for {where}: runs_ms entries "
                f"must be finite numbers >= 0, got {value!r}"
            )
        runs_ms.append(_round6(float(value)))
    if len(runs_ms) != repetitions:
        raise TimingFailure(
            f"malformed timing result for {where}: {len(runs_ms)} runs "
            f"recorded for {repetitions} repetitions"
        )
    median = entry.get("median_ms")
    if not _is_number(median) or median < 0:
        raise TimingFailure(
            f"malformed timing result for {where}: 'median_ms' must be "
            f"a finite number >= 0, got {median!r}"
        )
    expected_median = median_ms(runs_ms)
    if abs(float(median) - expected_median) > 2e-6:
        raise TimingFailure(
            f"malformed timing result for {where}: median_ms {median!r} "
            f"is not the median of its runs ({expected_median})"
        )
    return {
        "target": target,
        "label": label,
        "outcome": outcome,
        "error": error,
        "repetitions": repetitions,
        "runs_ms": runs_ms,
        "median_ms": expected_median,
    }


def validate_document(document: object, label: str = "document") -> dict:
    """A timing summary/baseline document -> its canonical form.

    Results are sorted by ``(target, label)`` and duplicates are
    malformed. A missing ``thresholds`` object fills the defaults
    (so a schemaless baseline still compares under the documented
    thresholds); a missing top-level ``repetitions`` is inferred
    only when every result agrees on one.
    """
    if not isinstance(document, dict):
        raise TimingFailure(
            f"malformed timing {label}: expected a JSON object, "
            f"got {type(document).__name__}"
        )
    schema_version = document.get("schema_version", BASELINE_SCHEMA_VERSION)
    if schema_version != BASELINE_SCHEMA_VERSION or isinstance(schema_version, bool):
        raise TimingFailure(
            f"malformed timing {label}: unsupported schema_version "
            f"{schema_version!r} (expected {BASELINE_SCHEMA_VERSION})"
        )
    raw_results = document.get("results")
    if not isinstance(raw_results, list) or not raw_results:
        raise TimingFailure(
            f"malformed timing {label}: 'results' must be a non-empty list"
        )
    results = [validate_result(entry, label) for entry in raw_results]
    keys = [(item["target"], item["label"]) for item in results]
    if len(set(keys)) != len(keys):
        raise TimingFailure(
            f"malformed timing {label}: duplicate (target, label) results"
        )
    results.sort(key=lambda item: (item["target"], item["label"]))
    repetitions = document.get("repetitions")
    recorded = {item["repetitions"] for item in results}
    if repetitions is None:
        if len(recorded) != 1:
            raise TimingFailure(
                f"malformed timing {label}: results disagree on "
                "'repetitions' and the document records none"
            )
        repetitions = recorded.pop()
    elif (
        not isinstance(repetitions, int)
        or isinstance(repetitions, bool)
        or repetitions < 1
        or recorded != {repetitions}
    ):
        raise TimingFailure(
            f"malformed timing {label}: top-level 'repetitions' "
            f"{repetitions!r} does not match the results"
        )
    versions = {}
    for key in ("rustc_version", "node_version"):
        version = document.get(key)
        if version is not None and not isinstance(version, str):
            raise TimingFailure(
                f"malformed timing {label}: {key!r} must be a string "
                f"or null, got {version!r}"
            )
        versions[key] = version
    targets = document.get("targets")
    measured = sorted({item["target"] for item in results})
    if targets is not None and (
        not isinstance(targets, list)
        or targets != measured
        or not all(isinstance(item, str) for item in targets)
    ):
        raise TimingFailure(
            f"malformed timing {label}: 'targets' {targets!r} does not "
            f"match the measured targets {measured}"
        )
    return {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "command": AUDIT_COMMAND,
        "repetitions": repetitions,
        "thresholds": _validate_thresholds(document.get("thresholds"), label),
        "rustc_version": versions["rustc_version"],
        "node_version": versions["node_version"],
        "targets": measured,
        "results": results,
    }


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
        raise TimingFailure(
            f"rustc not found on PATH ({exc}); install the pinned "
            "toolchain from rust-toolchain.toml first"
        ) from exc
    if result.returncode != 0:
        raise TimingFailure(
            f"rustc --version failed with exit code {result.returncode}: "
            f"{(result.stderr or result.stdout).strip()}"
        )
    return result.stdout.strip().splitlines()[0]


def parse_node_version(output: str) -> str:
    """The ``x.y.z`` version from ``node --version`` output."""
    match = _VERSION_RE.search(output)
    if match is None:
        raise TimingFailure(f"could not parse a Node version from {output!r}")
    return match.group(1)


def require_node() -> tuple[Path, str]:
    """``(node executable, version)`` for a Node >= 20 on PATH."""
    node = shutil.which("node")
    if node is None:
        raise TimingFailure(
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
        raise TimingFailure(
            f"node --version failed ({exc}); install Node >= 20 and re-run"
        ) from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise TimingFailure(
            f"node --version failed with exit code {result.returncode} "
            f"({detail}); install Node >= 20 and re-run"
        )
    version = parse_node_version(result.stdout + result.stderr)
    major = int(version.split(".")[0])
    if major < NODE_MINIMUM_MAJOR:
        raise TimingFailure(
            f"Node >= {NODE_MINIMUM_MAJOR} is required for the timing "
            f"audit (found {version}); upgrade Node"
        )
    return Path(node), version


def _run_checked(
    command: list[str],
    root: Path,
    label: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    print(f"+ {' '.join(command)}", flush=True)
    try:
        return subprocess.run(  # noqa: S603 - callers pass fixed argv lists (cargo test release, node examples/node_timing.cjs by resolved path); no shell
            command, cwd=root, check=False, text=True, capture_output=True, env=env
        )
    except OSError as exc:
        raise TimingFailure(f"could not run {' '.join(command)}: {exc}") from exc


def parse_native_timing_lines(text: str) -> list[dict]:
    """``timing_audit_json: {...}`` lines -> validated native results.

    Every other line (cargo chatter, the human ``scale_timing``
    lines) is ignored; a prefixed line that is not valid JSON of a
    native result is malformed input, never silently skipped.
    """
    results = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line.startswith("timing_audit_json:"):
            continue
        payload = line[len("timing_audit_json:") :].strip()
        try:
            entry = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise TimingFailure(
                f"malformed timing_audit_json line {number}: invalid JSON ({exc})"
            ) from exc
        result = validate_result(entry, f"native timing line {number}")
        if result["target"] != NATIVE_TARGET:
            raise TimingFailure(
                f"malformed timing_audit_json line {number}: target "
                f"must be {NATIVE_TARGET!r}, got {result['target']!r}"
            )
        results.append(result)
    return results


def run_native_timings(root: Path, workdir: Path, repetitions: int) -> list[dict]:
    """Median-of-k native release timings from ``scale_timing_report``."""
    if shutil.which("cargo") is None:
        raise TimingFailure(
            "cargo not found on PATH; install the pinned toolchain "
            "from rust-toolchain.toml first"
        )
    workdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["TIMING_AUDIT_REPETITIONS"] = str(repetitions)
    command = [
        "cargo",
        "test",
        "--release",
        "--locked",
        NATIVE_TEST,
        "--",
        "--ignored",
        "--nocapture",
    ]
    result = _run_checked(command, root, "cargo test (release timing)", env=env)
    captured = (result.stdout or "") + (result.stderr or "")
    (workdir / "native-timing-output.txt").write_text(captured)
    if result.returncode != 0:
        tail = "\n".join(captured.splitlines()[-30:])
        raise TimingFailure(
            f"native release timing test failed with exit code "
            f"{result.returncode}; timings of a failing suite are "
            f"meaningless.\n{tail}"
        )
    results = parse_native_timing_lines(captured)
    if not results:
        raise TimingFailure(
            "no timing_audit_json lines in the native release timing "
            "output; scale_timing_report must emit one per shape "
            "(see src/wasm_tests.rs)"
        )
    for entry in results:
        if entry["repetitions"] != repetitions:
            raise TimingFailure(
                f"native timing for {entry['label']} recorded "
                f"{entry['repetitions']} repetitions, expected {repetitions} "
                "(TIMING_AUDIT_REPETITIONS was not honoured)"
            )
    return results


def run_node_timings(
    root: Path, workdir: Path, repetitions: int
) -> tuple[list[dict], str]:
    """Median-of-k Node WASM timings from ``examples/node_timing.cjs``."""
    node, version = require_node()
    pkg_js = root / "pkg" / "time_series_wasm_v3.js"
    pkg_wasm = root / "pkg" / "time_series_wasm_v3_bg.wasm"
    if not pkg_js.is_file() or not pkg_wasm.is_file():
        raise TimingFailure(
            f"Node WASM package missing under {root / 'pkg'} "
            f"(time_series_wasm_v3.js present: {pkg_js.is_file()}, "
            f"time_series_wasm_v3_bg.wasm present: {pkg_wasm.is_file()}); "
            "build it first with: wasm-pack build --release --locked "
            "--target nodejs --out-dir pkg"
        )
    workdir.mkdir(parents=True, exist_ok=True)
    json_out = workdir / "node-timings.json"
    command = [
        str(node),
        NODE_SCRIPT,
        f"--repetitions={repetitions}",
        f"--json-out={json_out}",
        f"--pkg={pkg_js}",
    ]
    result = _run_checked(command, root, "node timing script")
    captured = (result.stdout or "") + (result.stderr or "")
    if result.returncode != 0:
        tail = "\n".join(captured.splitlines()[-30:])
        raise TimingFailure(
            f"Node timing script failed with exit code "
            f"{result.returncode}; timings of a failing run are "
            f"meaningless.\n{tail}"
        )
    try:
        document = json.loads(json_out.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise TimingFailure(
            f"could not read Node timing JSON {json_out}: {exc}"
        ) from exc
    if not isinstance(document, dict) or not isinstance(document.get("results"), list):
        raise TimingFailure(
            f"malformed Node timing JSON {json_out}: expected an "
            "object with a 'results' list"
        )
    results = []
    for entry in document["results"]:
        result_item = validate_result(entry, "Node timing JSON")
        if result_item["target"] != NODE_TARGET:
            raise TimingFailure(
                f"malformed Node timing JSON {json_out}: target must "
                f"be {NODE_TARGET!r}, got {result_item['target']!r}"
            )
        if result_item["repetitions"] != repetitions:
            raise TimingFailure(
                f"Node timing for {result_item['label']} recorded "
                f"{result_item['repetitions']} repetitions, expected "
                f"{repetitions}"
            )
        results.append(result_item)
    if not results:
        raise TimingFailure(f"Node timing JSON {json_out} recorded no results")
    return results, version


def run_timings(
    root: Path,
    workdir: Path,
    repetitions: int = DEFAULT_REPETITIONS,
    include_native: bool = True,
    include_node: bool = True,
) -> dict:
    """Run the requested targets and return the baseline-shaped dict."""
    if (
        not isinstance(repetitions, int)
        or isinstance(repetitions, bool)
        or repetitions < 1
    ):
        raise TimingFailure(f"repetitions must be a positive int, got {repetitions!r}")
    if not include_native and not include_node:
        raise TimingFailure("no timing target selected (both skipped)")
    root = root.resolve()
    workdir = workdir.resolve()
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    results: list[dict] = []
    rustc: str | None = None
    node_version: str | None = None
    if include_native:
        rustc = rustc_version()
        results.extend(run_native_timings(root, workdir, repetitions))
    if include_node:
        node_results, node_version = run_node_timings(root, workdir, repetitions)
        results.extend(node_results)
    print(f"toolchain: {rustc}")
    print(f"node: {node_version}")
    return validate_document(
        {
            "schema_version": BASELINE_SCHEMA_VERSION,
            "command": AUDIT_COMMAND,
            "repetitions": repetitions,
            "thresholds": {
                "factor": DEFAULT_FACTOR,
                "absolute_floor_ms": DEFAULT_ABSOLUTE_FLOOR_MS,
            },
            "rustc_version": rustc,
            "node_version": node_version,
            "results": results,
        },
        "summary",
    )


def _resolve_thresholds(baseline: dict, factor, floor_ms) -> tuple[float, float]:
    thresholds = baseline["thresholds"]
    resolved_factor = thresholds["factor"] if factor is None else factor
    resolved_floor = thresholds["absolute_floor_ms"] if floor_ms is None else floor_ms
    if not _is_number(resolved_factor) or resolved_factor < 1:
        raise TimingFailure(
            f"malformed timing factor threshold: expected a finite "
            f"number >= 1, got {resolved_factor!r}"
        )
    if not _is_number(resolved_floor) or resolved_floor < 0:
        raise TimingFailure(
            f"malformed timing absolute-floor threshold: expected a "
            f"finite number >= 0, got {resolved_floor!r}"
        )
    return float(resolved_factor), float(resolved_floor)


def find_regressions(
    current: dict,
    baseline: dict,
    factor: float | None = None,
    floor_ms: float | None = None,
) -> list[str]:
    """Regression lines for ``current`` vs ``baseline`` (empty = none).

    A shape regresses when its outcome flips, when it is missing
    from either document, or when its median exceeds the baseline
    median by more than ``factor`` *and* by more than
    ``floor_ms`` milliseconds (both conditions, so small absolute
    wobbles on microsecond shapes never trip it). Thresholds
    default to the baseline's recorded values. Both documents are
    validated first: malformed input fails with ``TimingFailure``,
    never a raw traceback.
    """
    current_doc = validate_document(current, "summary")
    baseline_doc = validate_document(baseline, "baseline")
    factor_value, floor_value = _resolve_thresholds(baseline_doc, factor, floor_ms)
    current_by_key = {
        (item["target"], item["label"]): item for item in current_doc["results"]
    }
    baseline_by_key = {
        (item["target"], item["label"]): item for item in baseline_doc["results"]
    }
    regressions: list[str] = []
    for key in sorted(set(current_by_key) | set(baseline_by_key)):
        target, label = key
        rendered = f"{target} {label}"
        if key not in baseline_by_key:
            regressions.append(
                f"{rendered}: shape missing from the baseline "
                "(new or renamed shape; re-record the baseline)"
            )
            continue
        if key not in current_by_key:
            regressions.append(
                f"{rendered}: shape missing from the current run "
                "(a measured target was skipped or the shape renamed)"
            )
            continue
        fresh = current_by_key[key]
        recorded = baseline_by_key[key]
        if fresh["outcome"] != recorded["outcome"]:
            regressions.append(
                f"{rendered}: outcome changed {recorded['outcome']} -> "
                f"{fresh['outcome']}"
                + (f" (error: {fresh['error']})" if fresh["outcome"] == "err" else "")
            )
            continue
        base_median = recorded["median_ms"]
        fresh_median = fresh["median_ms"]
        if (
            fresh_median > base_median * factor_value
            and fresh_median - base_median > floor_value
        ):
            ratio = fresh_median / base_median if base_median > 0 else math.inf
            regressions.append(
                f"{rendered}: median {fresh_median:.6f} ms exceeds "
                f"baseline {base_median:.6f} ms by {ratio:.2f}x "
                f"(+{fresh_median - base_median:.6f} ms; threshold "
                f"{factor_value}x + {floor_value:g} ms)"
            )
    return sorted(regressions)


def _escape_cell(text: str) -> str:
    return text.replace("|", "\\|")


def render_markdown(document: dict) -> str:
    """The generated human timing report (``docs/timing-report.md``).

    Deterministic in the recorded document (no timestamps): the
    same baseline renders byte-identical markdown, so the fast
    suite can pin the committed report to the committed baseline
    exactly as the parity report is pinned.
    """
    doc = validate_document(document, "baseline")
    thresholds = doc["thresholds"]
    lines = [
        "# Timing-baseline audit — work-budgeted exports (native + Node WASM)",
        "",
        "Manual, local-only timing baseline for the super-linear exports",
        "bounded in `src/limits.rs`. **Generated** from",
        "`docs/timing-baseline.json` (schema 1) by",
        "`python3 verification/timing_audit.py --md-out docs/timing-report.md`",
        "— do not hand-edit the tables; re-record the baseline and",
        "regenerate this report in the same change.",
        "",
        "This is **not** a gate: no timing is enforced by the fast or",
        "pre-push hooks and there is no CI/CD bench service (owner",
        "non-goals). `--compare` is a manual regression signal on the",
        "machine that recorded the baseline (constants below); the fast",
        "suite (`verification/test_timing_audit.py`) pins only this",
        "script's offline logic and the baseline/report consistency,",
        "never wall-clock time.",
        "",
        "## Command",
        "",
        "```sh",
        "wasm-pack build --release --locked --target nodejs --out-dir pkg",
        "python3 verification/timing_audit.py --compare docs/timing-baseline.json",
        "```",
        "",
        "Regenerate the recorded baseline and this report (after any",
        "change that legitimately moves timings, in the same change):",
        "",
        "```sh",
        "python3 verification/timing_audit.py --json-out docs/timing-baseline.json --md-out docs/timing-report.md",
        "```",
        "",
        "## Method and scope",
        "",
        "- Native shapes mirror the ignored Rust `scale_timing_report`",
        "  test (`cargo test --release --locked scale_timing_report",
        "  -- --ignored --nocapture`): its deterministic generator and",
        "  every shape, including the two over-budget reject shapes",
        "  (ADF `n=1201` lag 200; AR `n=300` order 100 horizon",
        "  1,000,000) whose outcome must stay `err` (a `TooMuchWork`",
        "  rejection in pre-check time, timed like every other shape).",
        "- Node WASM shapes are the subset tabulated in",
        "  `docs/api-reference.md` §2.6, run by the committed",
        "  `examples/node_timing.cjs` script (`performance.now()` over",
        "  the release `--target nodejs` package) with the same",
        "  generator. The FFT shape is the native `n=100007`",
        "  (tabulated rounded as @100,000).",
        f"- Statistic: median of {doc['repetitions']} timed runs per shape",
        "  (after one untimed warmup in the Node script), in",
        "  milliseconds; every run is recorded in the baseline JSON,",
        "  never a single run.",
        "- Raw artifacts (native test output, the Node script's JSON)",
        "  land in `target/timing-audit/` (gitignored).",
        "",
        "## Regression thresholds (`--compare`)",
        "",
        f"- factor: {thresholds['factor']:g}x the baseline median, **and**",
        f"  absolute floor: more than {thresholds['absolute_floor_ms']:g} ms above",
        "  the baseline median — both must be exceeded. Improvements are",
        "  not regressions. An outcome flip (`ok` <-> `err`) or a",
        "  missing/new shape always is.",
        "- The baseline is machine-specific: `--compare` is meaningful",
        "  on the recording machine. A different/slower machine is",
        "  expected to trip it; re-record deliberately rather than",
        "  loosening the thresholds.",
        f"- Recorded with: rustc `{doc['rustc_version']}`; Node",
        f"  `{doc['node_version']}`; repetitions {doc['repetitions']}.",
        "",
    ]
    headings = {
        NATIVE_TARGET: "## Native release timings",
        NODE_TARGET: "## Node WASM timings (`--target nodejs`)",
    }
    for target in TARGETS:
        lines.append(headings[target])
        lines.append("")
        items = [item for item in doc["results"] if item["target"] == target]
        if not items:
            lines.append("Not recorded in this baseline.")
            lines.append("")
            continue
        lines.append("| Shape | Outcome | Median ms | Runs ms |")
        lines.append("| --- | --- | --- | --- |")
        for item in items:
            runs = ", ".join(f"{value:.6f}" for value in item["runs_ms"])
            lines.append(
                f"| `{_escape_cell(item['label'])}` | {item['outcome']} "
                f"| {item['median_ms']:.6f} | {runs} |"
            )
        lines.append("")
    lines.append("## Reading the baseline")
    lines.append("")
    lines.append("- `err` rows are the over-budget rejects: their medians time")
    lines.append("  the pre-check only, so a jump there means a budget check")
    lines.append("  silently stopped rejecting before the heavy computation.")
    lines.append("- A constant-factor regression (e.g. per-window allocation")
    lines.append("  creeping back into rolling/seasonal code) moves the affected")
    lines.append("  `ok` rows past the factor-plus-floor thresholds above while")
    lines.append("  golden tests stay green — that is the failure this audit")
    lines.append("  exists to notice.")
    lines.append("- The historical indicative single-run table in")
    lines.append("  `docs/api-reference.md` §2.6 (2026-12-15) is kept for the")
    lines.append("  pre/post-optimisation comparison; this baseline supersedes")
    lines.append("  it as the reproducible record.")
    lines.append("")
    return "\n".join(lines)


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
        help="Artifact directory (default: <root>/target/timing-audit)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write the baseline-shaped JSON summary to this path",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Write the generated Markdown report to this path",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help=(
            "Fail if a shape regresses vs this baseline JSON under "
            "the factor-plus-absolute-floor thresholds (manual "
            "check, never a hook)"
        ),
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=DEFAULT_REPETITIONS,
        help=f"Timed runs per shape (default: {DEFAULT_REPETITIONS})",
    )
    parser.add_argument(
        "--factor",
        type=float,
        default=None,
        help="Regression factor threshold (default: the baseline's, else 2.0)",
    )
    parser.add_argument(
        "--absolute-floor-ms",
        type=float,
        default=None,
        help="Regression absolute-floor threshold in ms (default: the baseline's, else 25)",
    )
    parser.add_argument(
        "--skip-native",
        action="store_true",
        help="Measure only the Node WASM shapes",
    )
    parser.add_argument(
        "--skip-node",
        action="store_true",
        help="Measure only the native release shapes",
    )
    args = parser.parse_args()
    if args.skip_native and args.skip_node:
        parser.error("--skip-native and --skip-node cannot both be given")
    root = args.root
    workdir = args.workdir or (root / "target" / "timing-audit")
    if not workdir.is_absolute():
        workdir = (root / workdir).resolve()
    try:
        current = run_timings(
            root,
            workdir,
            repetitions=args.repetitions,
            include_native=not args.skip_native,
            include_node=not args.skip_node,
        )
    except TimingFailure as exc:
        print(f"timing audit: FAILED: {exc}", file=sys.stderr)
        return 1

    for item in current["results"]:
        print(
            f"{item['target']} {item['label']}: {item['outcome']} "
            f"median {item['median_ms']:.6f} ms "
            f"(runs: {', '.join(f'{value:.6f}' for value in item['runs_ms'])})"
        )

    if args.json_out is not None:
        out = args.json_out if args.json_out.is_absolute() else root / args.json_out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(current, indent=2) + "\n")
        print(f"wrote {out}")

    if args.md_out is not None:
        out = args.md_out if args.md_out.is_absolute() else root / args.md_out
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_markdown(current))
        print(f"wrote {out}")

    if args.compare is not None:
        compare_path = (
            args.compare if args.compare.is_absolute() else root / args.compare
        )
        try:
            baseline = json.loads(compare_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            print(
                f"timing audit: FAILED: cannot read baseline {compare_path}: {exc}",
                file=sys.stderr,
            )
            return 1
        try:
            regressions = find_regressions(
                current,
                baseline,
                factor=args.factor,
                floor_ms=args.absolute_floor_ms,
            )
        except TimingFailure as exc:
            print(
                f"timing audit: FAILED: cannot compare against "
                f"baseline {compare_path}: {exc}",
                file=sys.stderr,
            )
            return 1
        thresholds = _validate_thresholds(
            baseline.get("thresholds") if isinstance(baseline, dict) else None,
            "baseline",
        )
        factor_value, floor_value = _resolve_thresholds(
            {"thresholds": thresholds}, args.factor, args.absolute_floor_ms
        )
        if regressions:
            print(
                f"timing audit: FAILED: regressions vs {compare_path.name} "
                f"(threshold {factor_value}x + {floor_value:g} ms):\n"
                + "\n".join(regressions)
                + "\ninvestigate the constant-factor change, or "
                "re-record the baseline and regenerate "
                "docs/timing-report.md in the same change if the "
                "new timings are intentional (same machine)",
                file=sys.stderr,
            )
            return 1
        print(
            f"timing audit: no regressions vs {compare_path.name} "
            f"(threshold {factor_value}x + {floor_value:g} ms)"
        )

    print("timing audit: OK (manual audit only; never wired into the commit hooks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
