"""Audit the pinned Rust and Python stacks for known vulnerabilities.

This is the entry point of the ``cargo-audit`` and ``pip-audit``
pre-commit hooks (stage ``pre-push`` in ``.pre-commit-config.yaml``);
it is a local-only check, not CI. Every dependency in this repository
is pinned exactly (``Cargo.toml``/``Cargo.lock`` and
``requirements-verification.txt``), but exact pins age silently
between deliberate stack bumps, so this script checks the pins
against the advisory databases on every push:

- ``cargo audit`` (pinned ``cargo-audit`` version below) over
  ``Cargo.lock`` -- the RustSec advisory database;
- ``pip-audit`` (pinned version below) over
  ``requirements-verification.txt`` -- the PyPI/OSV vulnerability
  data for the full pinned Python verification stack, direct and
  transitive packages alike.

The tools themselves are host-installed and exact-version pinned
here (``language: system`` hooks, like the ``cargo``/``wasm-pack``
hooks): the pinned version is checked before either audit runs, and
a missing or differently-versioned tool fails with the exact install
command. Install them once per machine with::

    cargo install --locked cargo-audit --version 0.23.0
    python3 -m pip install pip-audit==2.10.1

Both tools fetch advisory data, so -- unlike the offline test
suites -- this audit needs the network (cargo-audit clones/fetches
the RustSec database under ``~/.cargo/advisory-db`` on first use;
pip-audit queries the PyPI vulnerability service). Neither tool is
ever run with an auto-fix flag: pins change deliberately, in the
same change as the lockfile/requirements file, the regenerated
fixtures and parity report where needed, and the recorded artefact
size where the release build moves.

When a finding has no fixed release to bump to, record it in
``verification/dependency_audit_allowlist.json`` instead: one entry
per advisory id with a non-empty reason. Entries are passed through
to the tools (``cargo audit --ignore``, ``pip-audit
--ignore-vuln``) and printed, with their reasons, on every run, so
an allowlist is a reviewed, visible record -- never a silent skip.
Remove an entry as soon as the pin is bumped past it.

Usage:
    python3 verification/audit_dependencies.py [--cargo-only | --pip-only]
                                                [--root PATH]
                                                [--allowlist PATH]

The underlying raw tool commands (after installing the pinned
versions above) are::

    cargo audit --file Cargo.lock
    pip-audit -r requirements-verification.txt
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

# Exact tool versions, checked before any audit runs. To bump, install
# the new version, update these constants and the documented install
# commands in README.md/this docstring (and .omni/worker/Dockerfile)
# together, and re-run the audit.
CARGO_AUDIT_VERSION = "0.23.0"
PIP_AUDIT_VERSION = "2.10.1"

CARGO_AUDIT_INSTALL = (
    f"cargo install --locked cargo-audit --version {CARGO_AUDIT_VERSION}"
)
PIP_AUDIT_INSTALL = f"python3 -m pip install pip-audit=={PIP_AUDIT_VERSION}"

CARGO_LOCK_NAME = "Cargo.lock"
REQUIREMENTS_NAME = "requirements-verification.txt"
ALLOWLIST_NAME = "dependency_audit_allowlist.json"

# Advisory-id shapes pip-audit/cargo-audit report: RustSec ids for
# crates, GHSA/PYSEC (or CVE alias) ids for Python packages.
CARGO_ADVISORY_ID_RE = re.compile(r"RUSTSEC-\d{4}-\d{4}")
PIP_VULN_ID_RE = re.compile(
    r"(?:GHSA-[a-z0-9]+(?:-[a-z0-9]+)*|PYSEC-\d{4}-\d+|CVE-\d{4}-\d{4,})"
)
VERSION_RE = re.compile(r"\d+\.\d+\.\d+")

REMEDIATION_HINT = (
    "remediate by bumping the affected pin deliberately "
    "(Cargo.toml + Cargo.lock, or requirements-verification.txt "
    "plus the verify image/fixtures/docs that move with it), "
    "or record a reasoned entry in "
    "verification/dependency_audit_allowlist.json; "
    "never auto-fix (`pip-audit --fix`, unpinned upgrades) -- "
    "pins change in reviewed changes only"
)


class AuditFailure(RuntimeError):
    """A step of the dependency audit failed."""


def parse_version_output(text: str, label: str) -> str:
    """Last ``x.y.z`` in a tool's ``--version`` output."""
    versions = VERSION_RE.findall(text)
    if not versions:
        raise AuditFailure(f"{label}: could not parse a version from {text!r}")
    return versions[-1]


def _run_version_command(command: list[str], label: str, hint: str) -> str:
    try:
        result = subprocess.run(command, check=False, text=True, capture_output=True)  # noqa: S603 - callers pass [shutil.which-resolved pinned tool, "--version"]; argv list, no shell
    except OSError as exc:
        raise AuditFailure(
            f"{label}: could not run {' '.join(command)}: {exc}; {hint}"
        ) from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise AuditFailure(
            f"{label}: {' '.join(command)} failed with exit code "
            f"{result.returncode} ({detail}); {hint}"
        )
    return result.stdout + result.stderr


def require_pinned_version(
    command: list[str], expected: str, label: str, hint: str
) -> None:
    """Fail unless ``command`` reports exactly the pinned version."""
    found = parse_version_output(_run_version_command(command, label, hint), label)
    if found != expected:
        raise AuditFailure(
            f"{label} {found} does not match the pinned version "
            f"{expected}; install the pinned version with: {hint}"
        )


def _validate_entries(raw: object, stack: str, pattern: re.Pattern, path: Path):
    if not isinstance(raw, list):
        raise AuditFailure(
            f"{path}: '{stack}' must be a list of "
            '{"id": ..., "reason": ...} entries'
        )
    entries = []
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        where = f"{path}: {stack}[{index}]"
        if not isinstance(entry, dict) or set(entry) != {"id", "reason"}:
            raise AuditFailure(
                f'{where} must be an object with exactly "id" and '
                f'"reason" keys, got {entry!r}'
            )
        advisory_id, reason = entry["id"], entry["reason"]
        if not isinstance(advisory_id, str) or pattern.fullmatch(advisory_id) is None:
            raise AuditFailure(
                f"{where}: malformed advisory id {advisory_id!r} for the {stack} stack"
            )
        if not isinstance(reason, str) or not reason.strip():
            raise AuditFailure(
                f"{where}: {advisory_id} needs a non-empty reason "
                "explaining why the pinned vulnerable version stays"
            )
        if advisory_id in seen:
            raise AuditFailure(f"{where}: duplicate advisory id {advisory_id}")
        seen.add(advisory_id)
        entries.append({"id": advisory_id, "reason": reason.strip()})
    return entries


def load_allowlist(path: Path) -> dict[str, list[dict[str, str]]]:
    """Load and validate the audit allowlist at ``path``.

    Schema: ``{"cargo": [{"id": "RUSTSEC-YYYY-NNNN", "reason": ...}],
    "pip": [{"id": "GHSA-...", "reason": ...}]}`` plus an optional
    ``"_comment"`` string. Anything else is a loud failure: an
    allowlist that cannot be read exactly as reviewed must never
    silently audit less than the reviewer thought.
    """
    try:
        data = json.loads(path.read_text())
    except OSError as exc:
        raise AuditFailure(f"could not read allowlist {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise AuditFailure(f"allowlist {path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise AuditFailure(f"{path}: allowlist must be a JSON object")
    unknown = set(data) - {"_comment", "cargo", "pip"}
    if unknown:
        raise AuditFailure(
            f"{path}: unknown allowlist keys {sorted(unknown)}; "
            'expected only "_comment", "cargo" and "pip"'
        )
    if "_comment" in data and not isinstance(data["_comment"], str):
        raise AuditFailure(f'{path}: "_comment" must be a string')
    for stack in ("cargo", "pip"):
        if stack not in data:
            raise AuditFailure(f"{path}: missing '{stack}' allowlist")
    return {
        "cargo": _validate_entries(data["cargo"], "cargo", CARGO_ADVISORY_ID_RE, path),
        "pip": _validate_entries(data["pip"], "pip", PIP_VULN_ID_RE, path),
    }


def cargo_audit_command(cargo: str, allowlist: list[dict[str, str]]) -> list[str]:
    """``cargo audit`` over Cargo.lock; warnings also fail the audit."""
    command = [
        cargo,
        "audit",
        "--file",
        CARGO_LOCK_NAME,
        "--deny",
        "warnings",
        "--color",
        "never",
    ]
    for entry in allowlist:
        command += ["--ignore", entry["id"]]
    return command


def pip_audit_command(pip_audit: str, allowlist: list[dict[str, str]]) -> list[str]:
    """``pip-audit`` over the pinned requirements file. Never ``--fix``."""
    command = [
        pip_audit,
        "-r",
        REQUIREMENTS_NAME,
        "--strict",
        "--progress-spinner",
        "off",
    ]
    for entry in allowlist:
        command += ["--ignore-vuln", entry["id"]]
    return command


def _print_allowlist(stack: str, entries: list[dict[str, str]]) -> None:
    if not entries:
        print(f"{stack}: no allowlisted advisories")
        return
    print(f"{stack}: allowlisted advisories (suppressed, with reasons):")
    for entry in entries:
        print(f"  {entry['id']}: {entry['reason']}")


def _run_checked(command: list[str], root: Path, label: str) -> None:
    print(f"+ {' '.join(command)}", flush=True)
    try:
        result = subprocess.run(  # noqa: S603 - argv built by cargo_audit_command/pip_audit_command from shutil.which-resolved pinned tools; no shell
            command, cwd=root, check=False, text=True, capture_output=True
        )
    except OSError as exc:
        raise AuditFailure(f"could not run {' '.join(command)}: {exc}") from exc
    # Echo both streams either way: on failure they are the diagnostic
    # (the advisory ids/titles/solutions), on success they are the
    # "no vulnerabilities" record.
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode != 0:
        raise AuditFailure(
            f"{label} failed with exit code {result.returncode} "
            f"(ran in {root}): {REMEDIATION_HINT}"
        )


def _require_input(root: Path, name: str, label: str) -> None:
    if not (root / name).is_file():
        raise AuditFailure(f"{label}: {name} not found under {root}")


def audit_cargo(root: Path, allowlist: list[dict[str, str]]) -> None:
    """Run the pinned cargo-audit over ``root/Cargo.lock``."""
    _require_input(root, CARGO_LOCK_NAME, "cargo-audit")
    cargo = shutil.which("cargo")
    if cargo is None:
        raise AuditFailure(
            f"cargo not found on PATH; install the pinned Rust "
            f"toolchain (rust-toolchain.toml) plus cargo-audit with: "
            f"{CARGO_AUDIT_INSTALL}"
        )
    require_pinned_version(
        [cargo, "audit", "--version"],
        CARGO_AUDIT_VERSION,
        "cargo-audit",
        CARGO_AUDIT_INSTALL,
    )
    print(
        f"cargo-audit {CARGO_AUDIT_VERSION} over {CARGO_LOCK_NAME} "
        "(RustSec advisory database):"
    )
    _print_allowlist("cargo-audit", allowlist)
    _run_checked(cargo_audit_command(cargo, allowlist), root, "cargo audit")


def audit_pip(root: Path, allowlist: list[dict[str, str]]) -> None:
    """Run the pinned pip-audit over ``root/requirements-verification.txt``."""
    _require_input(root, REQUIREMENTS_NAME, "pip-audit")
    pip_audit = shutil.which("pip-audit")
    if pip_audit is None:
        raise AuditFailure(
            f"pip-audit not found on PATH; install the pinned version "
            f"with: {PIP_AUDIT_INSTALL}"
        )
    require_pinned_version(
        [pip_audit, "--version"],
        PIP_AUDIT_VERSION,
        "pip-audit",
        PIP_AUDIT_INSTALL,
    )
    print(
        f"pip-audit {PIP_AUDIT_VERSION} over {REQUIREMENTS_NAME} "
        "(PyPI vulnerability service):"
    )
    _print_allowlist("pip-audit", allowlist)
    _run_checked(pip_audit_command(pip_audit, allowlist), root, "pip-audit")


def audit_dependencies(
    root: Path,
    allowlist_path: Path,
    *,
    cargo_only: bool = False,
    pip_only: bool = False,
) -> None:
    """Audit the selected stacks; both by default."""
    allowlist = load_allowlist(allowlist_path)
    ran: list[str] = []
    if not pip_only:
        audit_cargo(root, allowlist["cargo"])
        ran.append(f"cargo-audit {CARGO_AUDIT_VERSION} over {CARGO_LOCK_NAME}")
    if not cargo_only:
        audit_pip(root, allowlist["pip"])
        ran.append(f"pip-audit {PIP_AUDIT_VERSION} over {REQUIREMENTS_NAME}")
    suppressed = 0
    if not pip_only:
        suppressed += len(allowlist["cargo"])
    if not cargo_only:
        suppressed += len(allowlist["pip"])
    note = f" ({suppressed} allowlisted)" if suppressed else ""
    print(
        "dependency audit: OK ("
        + " and ".join(ran)
        + " found no non-allowlisted vulnerabilities"
        + note
        + ")"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help=(
            "Repository root holding Cargo.lock/"
            "requirements-verification.txt (default: the parent of "
            "verification/)"
        ),
    )
    parser.add_argument(
        "--allowlist",
        type=Path,
        default=None,
        help=(f"Allowlist JSON (default: <root>/verification/{ALLOWLIST_NAME})"),
    )
    stack = parser.add_mutually_exclusive_group()
    stack.add_argument(
        "--cargo-only",
        action="store_true",
        help="run only the cargo-audit half (the cargo-audit hook)",
    )
    stack.add_argument(
        "--pip-only",
        action="store_true",
        help="run only the pip-audit half (the pip-audit hook)",
    )
    args = parser.parse_args()
    allowlist_path = args.allowlist
    if allowlist_path is None:
        allowlist_path = args.root / "verification" / ALLOWLIST_NAME
    try:
        audit_dependencies(
            args.root,
            allowlist_path,
            cargo_only=args.cargo_only,
            pip_only=args.pip_only,
        )
    except AuditFailure as exc:
        print(f"dependency audit: FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
