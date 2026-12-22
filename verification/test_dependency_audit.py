"""Checks for the pinned dependency-vulnerability audit.

The audit itself (``verification/audit_dependencies.py``, run by the
``cargo-audit``/``pip-audit`` pre-push hooks) checks the exact pins
in ``Cargo.lock`` and ``requirements-verification.txt`` against the
RustSec/PyPI advisory databases with host-installed, exact-version
pinned tools. These tests stay fast and toolchain-/network-free,
like ``test_release_artefact_check.py``: they exercise the wrapper's
version pinning, allowlist validation and command construction
directly, and run the whole script end-to-end against stub
``cargo``/``pip-audit`` executables, including the failure paths (a
vulnerability exit, a wrong tool version, a missing tool, and
malformed allowlist entries must all fail loudly). Run with:
python3 -m pytest verification/test_dependency_audit.py
"""

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "verification" / "audit_dependencies.py"
ALLOWLIST_PATH = ROOT / "verification" / "dependency_audit_allowlist.json"
CONFIG = (ROOT / ".pre-commit-config.yaml").read_text()
README = (ROOT / "README.md").read_text()
CARGO_TOML = (ROOT / "Cargo.toml").read_text()
HOOK_HEADERS = list(re.finditer(r"(?m)^\s*- id: (\S+)\s*$", CONFIG))


def load_audit():
    spec = importlib.util.spec_from_file_location("audit_dependencies", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = load_audit()


def hook_block(hook_id: str) -> str:
    """Config text from a hook's ``- id:`` line to the next hook/EOF."""
    for index, match in enumerate(HOOK_HEADERS):
        if match.group(1) == hook_id:
            end = (
                HOOK_HEADERS[index + 1].start()
                if index + 1 < len(HOOK_HEADERS)
                else len(CONFIG)
            )
            return CONFIG[match.start() : end]
    raise AssertionError(f"hook not found in pre-commit config: {hook_id}")


def test_pinned_tool_versions_match_docs_config_and_install_commands():
    script = SCRIPT_PATH.read_text()
    # The constants in the wrapper are the single pin; README, the
    # pre-commit comment, and the worker image must carry the same
    # documented install commands so the versions cannot drift apart.
    assert audit.CARGO_AUDIT_INSTALL in README
    assert audit.PIP_AUDIT_INSTALL in README
    assert audit.CARGO_AUDIT_INSTALL in script
    assert audit.PIP_AUDIT_INSTALL in script
    assert f"cargo-audit {audit.CARGO_AUDIT_VERSION}" in CONFIG
    assert f"pip-audit {audit.PIP_AUDIT_VERSION}" in CONFIG
    dockerfile = (ROOT / ".omni" / "worker" / "Dockerfile").read_text()
    assert f"cargo-audit --version {audit.CARGO_AUDIT_VERSION}" in dockerfile
    assert f"pip-audit=={audit.PIP_AUDIT_VERSION}" in dockerfile
    # Local only: the audit is a pre-push hook, never hosted CI. The
    # sole workflow (pages.yml) builds site/ (site-test-gated) and deploys it.
    pages = (ROOT / ".github" / "workflows" / "pages.yml").read_text()
    assert "audit_dependencies" not in pages and "cargo-audit" not in pages
    assert "--fix" not in audit.pip_audit_command("pip-audit", [])
    assert "--fix" not in audit.cargo_audit_command("cargo", [])


def test_pre_push_hooks_run_the_wrapper_per_stack():
    expected = {
        "cargo-audit": "python3 verification/audit_dependencies.py --cargo-only",
        "pip-audit": "python3 verification/audit_dependencies.py --pip-only",
    }
    for hook_id, entry in expected.items():
        block = hook_block(hook_id)
        assert f"entry: {entry}" in block, hook_id
        assert "language: system" in block, hook_id
        assert "pass_filenames: false" in block, hook_id
        assert "always_run: true" in block, hook_id
        assert "stages: [pre-push]" in block, hook_id


def test_committed_allowlist_is_valid_and_only_holds_reasoned_entries():
    # The findings the audit was introduced with were remediated by
    # bumping the pin (see the README record), not allowlisted. A later
    # entry must be a conscious, reasoned change to the allowlist file:
    # today the only one is the still-unfixed Pillow advisory.
    allowlist = audit.load_allowlist(ALLOWLIST_PATH)
    assert allowlist["cargo"] == []
    assert [entry["id"] for entry in allowlist["pip"]] == ["CVE-2026-137940"]
    assert all(entry["reason"].strip() for entry in allowlist["pip"])
    assert 'serde_json = "=1.0.157"' in CARGO_TOML
    for advisory_id in ("RUSTSEC-2026-0649", "RUSTSEC-2026-0650", "RUSTSEC-2026-0659"):
        assert advisory_id in README, advisory_id


def test_readme_documents_manual_commands_and_remediation_workflow():
    for phrase in [
        "python3 verification/audit_dependencies.py",
        "--cargo-only",
        "--pip-only",
        "cargo audit --file Cargo.lock",
        "pip-audit -r requirements-verification.txt",
        "dependency_audit_allowlist.json",
        "cargo-audit",
        "pip-audit",
    ]:
        assert phrase in README, f"README missing: {phrase!r}"


def test_parse_version_output():
    assert (
        audit.parse_version_output("cargo-audit-audit 0.23.0", "cargo-audit")
        == "0.23.0"
    )
    assert audit.parse_version_output("pip-audit 2.10.1", "pip-audit") == "2.10.1"
    with pytest.raises(audit.AuditFailure, match="could not parse"):
        audit.parse_version_output("no version here", "cargo-audit")


def test_command_builders_target_the_pinned_files():
    cargo_entries = [{"id": "RUSTSEC-2026-0649", "reason": "stub"}]
    assert audit.cargo_audit_command("/bin/cargo", cargo_entries) == [
        "/bin/cargo",
        "audit",
        "--file",
        "Cargo.lock",
        "--deny",
        "warnings",
        "--color",
        "never",
        "--ignore",
        "RUSTSEC-2026-0649",
    ]
    pip_entries = [{"id": "GHSA-1234-abcd", "reason": "stub"}]
    assert audit.pip_audit_command("/bin/pip-audit", pip_entries) == [
        "/bin/pip-audit",
        "-r",
        "requirements-verification.txt",
        "--strict",
        "--progress-spinner",
        "off",
        "--ignore-vuln",
        "GHSA-1234-abcd",
    ]


def _write_allowlist(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "allowlist.json"
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize(
    "data,match",
    [
        ({"cargo": [], "pip": [], "surprise": []}, "unknown allowlist keys"),
        ({"cargo": []}, "missing 'pip'"),
        ({"cargo": {}, "pip": []}, "must be a list"),
        (
            {"cargo": [{"id": "RUSTSEC-2026-0649"}], "pip": []},
            'exactly "id" and "reason"',
        ),
        (
            {
                "cargo": [{"id": "RUSTSEC-2026-0649", "reason": "x", "extra": 1}],
                "pip": [],
            },
            'exactly "id" and "reason"',
        ),
        (
            {"cargo": [{"id": "GHSA-1234-abcd", "reason": "wrong stack"}], "pip": []},
            "malformed advisory id",
        ),
        (
            {"cargo": [{"id": "RUSTSEC-2026-0649", "reason": "  "}], "pip": []},
            "non-empty reason",
        ),
        (
            {
                "cargo": [
                    {"id": "RUSTSEC-2026-0649", "reason": "one"},
                    {"id": "RUSTSEC-2026-0649", "reason": "two"},
                ],
                "pip": [],
            },
            "duplicate advisory id",
        ),
        (
            {"cargo": [], "pip": [{"id": "RUSTSEC-2026-0649", "reason": "wrong"}]},
            "malformed advisory id",
        ),
    ],
)
def test_load_allowlist_rejects_malformed_entries(tmp_path, data, match):
    path = _write_allowlist(tmp_path, data)
    with pytest.raises(audit.AuditFailure, match=re.escape(match)):
        audit.load_allowlist(path)


def test_load_allowlist_accepts_reasoned_entries(tmp_path):
    path = _write_allowlist(
        tmp_path,
        {
            "_comment": "stub",
            "cargo": [{"id": "RUSTSEC-2026-0649", "reason": "  no fix yet  "}],
            "pip": [{"id": "PYSEC-2026-1", "reason": "test-only"}],
        },
    )
    assert audit.load_allowlist(path) == {
        "cargo": [{"id": "RUSTSEC-2026-0649", "reason": "no fix yet"}],
        "pip": [{"id": "PYSEC-2026-1", "reason": "test-only"}],
    }
    with pytest.raises(audit.AuditFailure, match="not valid JSON"):
        bad = tmp_path / "bad.json"
        bad.write_text("{not json")
        audit.load_allowlist(bad)
    with pytest.raises(audit.AuditFailure, match="could not read"):
        audit.load_allowlist(tmp_path / "absent.json")


def _write_executable(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(0o755)


def _stub_tools(
    tmp_path: Path,
    cargo_version: str | None = None,
    pip_version: str | None = None,
) -> dict[str, str]:
    """Fake cargo/pip-audit on PATH with known version/exit behaviour."""
    if os.name != "posix":
        pytest.skip("stub executables need a POSIX shell")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(
        bin_dir / "cargo",
        "#!/bin/sh\n"
        'if [ "$1" = "audit" ] && [ "$2" = "--version" ]; then\n'
        f'  echo "cargo-audit-audit {cargo_version or audit.CARGO_AUDIT_VERSION}"\n'
        "  exit 0\n"
        "fi\n"
        'echo "stub cargo ran: $@"\n'
        'exit "${STUB_CARGO_EXIT:-0}"\n',
    )
    _write_executable(
        bin_dir / "pip-audit",
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then\n'
        f'  echo "pip-audit {pip_version or audit.PIP_AUDIT_VERSION}"\n'
        "  exit 0\n"
        "fi\n"
        'echo "stub pip-audit ran: $@"\n'
        'exit "${STUB_PIP_AUDIT_EXIT:-0}"\n',
    )
    env = dict(os.environ)
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    return env


def _stub_root(tmp_path: Path, allowlist: dict) -> Path:
    root = tmp_path / "repo"
    (root / "verification").mkdir(parents=True)
    (root / "Cargo.lock").write_text("# stub lockfile\n")
    (root / "requirements-verification.txt").write_text("stub==1.0\n")
    (root / "verification" / "dependency_audit_allowlist.json").write_text(
        json.dumps(allowlist)
    )
    return root


def _run_audit(
    root: Path, env: dict[str, str], *extra: str
) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 - test helper builds an argv list from sys.executable, the audit script and test-supplied args; no shell
        [sys.executable, str(SCRIPT_PATH), "--root", str(root), *extra],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_end_to_end_with_stubbed_tools(tmp_path):
    env = _stub_tools(tmp_path)
    root = _stub_root(
        tmp_path,
        {
            "cargo": [{"id": "RUSTSEC-2026-0649", "reason": "stub cargo reason"}],
            "pip": [{"id": "GHSA-1234-abcd", "reason": "stub pip reason"}],
        },
    )
    result = _run_audit(root, env)
    assert result.returncode == 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    # Each tool ran over its pinned file, with its advisory ignored
    # via the tool's own flag and the reason printed for review.
    assert "stub cargo ran: audit --file Cargo.lock" in output
    assert "--ignore RUSTSEC-2026-0649" in output
    assert "stub cargo reason" in output
    assert "stub pip-audit ran: -r requirements-verification.txt" in output
    assert "--ignore-vuln GHSA-1234-abcd" in output
    assert "stub pip reason" in output
    assert "--fix" not in output.split("stub pip-audit ran:")[1]
    assert "dependency audit: OK" in output
    assert "(2 allowlisted)" in output

    cargo_only = _run_audit(root, env, "--cargo-only")
    assert cargo_only.returncode == 0, cargo_only.stdout + cargo_only.stderr
    assert "stub cargo ran" in cargo_only.stdout
    assert "stub pip-audit ran" not in cargo_only.stdout

    # Branch triage (257->259 is in _run_checked below; these cover
    # the pip-only arcs 330->333 / 337->339 in audit_dependencies():
    # with --pip-only the cargo half and its allowlist count are
    # skipped entirely, so only the pip advisory is reported.
    pip_only = _run_audit(root, env, "--pip-only")
    assert pip_only.returncode == 0, pip_only.stdout + pip_only.stderr
    assert "stub pip-audit ran" in pip_only.stdout
    assert "stub cargo ran" not in pip_only.stdout
    assert "stub cargo reason" not in pip_only.stdout
    assert "(1 allowlisted)" in pip_only.stdout

    # An explicit --allowlist path is honoured as given (the
    # 382->384 arc: the default-path assignment is skipped).
    explicit = _run_audit(
        root,
        env,
        "--pip-only",
        "--allowlist",
        str(root / "verification" / "dependency_audit_allowlist.json"),
    )
    assert explicit.returncode == 0, explicit.stdout + explicit.stderr
    assert "stub pip-audit ran" in explicit.stdout


def test_end_to_end_fails_when_a_tool_reports_vulnerabilities(tmp_path):
    env = _stub_tools(tmp_path)
    env["STUB_CARGO_EXIT"] = "1"
    root = _stub_root(tmp_path, {"cargo": [], "pip": []})
    result = _run_audit(root, env, "--cargo-only")
    assert result.returncode != 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "dependency audit: FAILED" in output
    assert "cargo audit failed with exit code 1" in output
    # The failure says how to remediate, in this repo's terms.
    assert "bumping the affected pin" in output
    assert "dependency_audit_allowlist.json" in output


def test_end_to_end_fails_on_tool_version_mismatch(tmp_path):
    env = _stub_tools(tmp_path, cargo_version="0.0.0")
    root = _stub_root(tmp_path, {"cargo": [], "pip": []})
    result = _run_audit(root, env, "--cargo-only")
    assert result.returncode != 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "cargo-audit 0.0.0 does not match the pinned version" in output
    assert audit.CARGO_AUDIT_INSTALL in output


def test_load_allowlist_rejects_non_object_and_bad_comment(tmp_path):
    with pytest.raises(audit.AuditFailure, match="must be a JSON object"):
        audit.load_allowlist(_write_allowlist(tmp_path, [1, 2]))
    with pytest.raises(audit.AuditFailure, match='"_comment" must be a string'):
        audit.load_allowlist(
            _write_allowlist(tmp_path, {"_comment": 42, "cargo": [], "pip": []})
        )


def test_version_command_failures_name_the_install_hint(tmp_path):
    # A tool that cannot even be executed fails with the pin hint,
    # never as a bare OSError traceback.
    with pytest.raises(audit.AuditFailure, match="could not run") as exc:
        audit._run_version_command(
            [str(tmp_path / "absent-tool")],
            "cargo-audit",
            audit.CARGO_AUDIT_INSTALL,
        )
    assert audit.CARGO_AUDIT_INSTALL in str(exc.value)
    # A tool that runs but exits non-zero is likewise a loud failure
    # carrying its stderr and the install hint.
    with pytest.raises(audit.AuditFailure, match="failed with exit code 3") as exc:
        audit._run_version_command(
            [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('boom'); raise SystemExit(3)",
            ],
            "cargo-audit",
            audit.CARGO_AUDIT_INSTALL,
        )
    assert "boom" in str(exc.value)
    assert audit.CARGO_AUDIT_INSTALL in str(exc.value)


def test_run_checked_echoes_stderr_and_wraps_oserror(tmp_path, capsys):
    audit._run_checked(
        [
            sys.executable,
            "-c",
            "import sys; print('out'); print('err', file=sys.stderr)",
        ],
        tmp_path,
        "stub tool",
    )
    captured = capsys.readouterr()
    assert "out" in captured.out
    assert "err" in captured.err
    # Empty stdout is not echoed (the 257->259 branch arc): only the
    # command echo line is on stdout, stderr still reaches stderr.
    audit._run_checked(
        [sys.executable, "-c", "import sys; sys.stderr.write('err-only\\n')"],
        tmp_path,
        "stub tool",
    )
    captured = capsys.readouterr()
    assert "err-only" in captured.err
    assert captured.out.splitlines()[1:] == []
    with pytest.raises(audit.AuditFailure, match="could not run"):
        audit._run_checked([str(tmp_path / "absent-tool")], tmp_path, "stub")


def test_missing_pip_tool_and_missing_input_fail_loudly(tmp_path, monkeypatch):
    # The pinned input file itself must exist before any tool runs.
    with pytest.raises(audit.AuditFailure, match="not found under"):
        audit._require_input(tmp_path, "Cargo.lock", "cargo-audit")
    (tmp_path / "requirements-verification.txt").write_text("stub==1.0\n")
    monkeypatch.setattr(audit.shutil, "which", lambda _name: None)
    with pytest.raises(audit.AuditFailure, match="pip-audit not found on PATH") as exc:
        audit.audit_pip(tmp_path, [])
    assert audit.PIP_AUDIT_INSTALL in str(exc.value)


def test_missing_tools_fail_with_install_hint(tmp_path):
    if os.name != "posix":
        pytest.skip("PATH manipulation needs a POSIX shell")
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    if shutil.which("cargo", path=str(empty_bin)) is not None:
        pytest.skip("cargo still resolvable from the empty PATH stub")
    env = dict(os.environ)
    env["PATH"] = str(empty_bin)
    root = _stub_root(tmp_path, {"cargo": [], "pip": []})
    result = _run_audit(root, env, "--cargo-only")
    assert result.returncode != 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "cargo not found on PATH" in output
    assert audit.CARGO_AUDIT_INSTALL in output
