"""Checks for the release-artefact pre-push gate.

The gate itself (``verification/check_release_artefact.py``, run by the
``release-artefact-check`` pre-push hook) builds the release nodejs
and web packages with the real toolchain, executes
``node examples/node_placeholder.cjs``, verifies the measured
``.wasm`` size/SHA-256 against the record in ``README.md``/``DOCKER.md``,
copies the demo assets into the scratch web package, and executes the
demo browser glue against it (``node --test demo/demo.web.test.mjs``).

These tests stay fast and toolchain-free, like the other static
verification tests: they exercise the checker's parsing/measuring
logic directly, and run the whole script end-to-end against stub
``wasm-pack``/``node`` executables whose output is known, including
the failure path (a recorded value that disagrees with the measured
artefact must fail and say how to re-record it). Run with:
python3 -m pytest verification/test_release_artefact_check.py
"""

import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CHECKER_PATH = ROOT / "verification" / "check_release_artefact.py"
CONFIG = (ROOT / ".pre-commit-config.yaml").read_text()
README = (ROOT / "README.md").read_text()
DOCKER_MD = (ROOT / "DOCKER.md").read_text()

FAKE_WASM = b"fake-wasm-bytes-for-the-release-gate"


def load_checker():
    spec = importlib.util.spec_from_file_location(
        "check_release_artefact", CHECKER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checker = load_checker()


def doc_text(size: int, sha256: str) -> str:
    return (
        f"`time_series_wasm_v3_bg.wasm` is **{size:,} bytes** "
        f"(SHA-256 `{sha256}`; the wasm binary is identical)."
    )


def test_script_wires_the_documented_release_commands():
    script = CHECKER_PATH.read_text()
    for command in [
        "wasm-pack build --release --locked --target nodejs --out-dir pkg",
        "node examples/node_placeholder.cjs",
        "wasm-pack build --release --locked --target web",
        "demo/demo.web.test.mjs",
        "DEMO_WEB_PKG_DIR",
    ]:
        assert command in script, command
    # The check measures the artefact: it hashes and sizes the file
    # rather than trusting a hard-coded expectation.
    assert "hashlib.sha256" in script
    assert "recorded_artefact_from_docs" in script


def test_pre_push_hook_runs_the_script_and_cargo_hooks_use_locked():
    assert "entry: python3 verification/check_release_artefact.py" in CONFIG
    hook = re.search(
        r"(?ms)^\s*- id: release-artefact-check\n(.*?)(?=^\s*- id: |\Z)", CONFIG
    )
    assert hook, "release-artefact-check hook missing"
    assert "stages: [pre-push]" in hook.group(1)
    assert "always_run: true" in hook.group(1)
    # The hooks must match the --locked commands documented in README.
    assert "entry: cargo clippy --locked --all-targets -- -D warnings" in CONFIG
    assert "entry: cargo test --locked\n" in CONFIG
    assert "cargo clippy --locked --all-targets -- -D warnings" in README
    assert "cargo test --locked" in README


def test_recorded_artefact_is_parsed_from_readme_and_docker():
    sha = hashlib.sha256(FAKE_WASM).hexdigest()
    recorded = checker.parse_recorded_artefact(
        doc_text(len(FAKE_WASM), sha), doc_text(len(FAKE_WASM), sha)
    )
    assert recorded.size == len(FAKE_WASM)
    assert recorded.sha256 == sha
    # The committed documents agree with each other on one record,
    # whatever its current value is (no stale literal pinned here).
    committed = checker.recorded_artefact_from_docs(ROOT)
    assert f"{committed.size:,} bytes" in README
    assert f"{committed.size:,} bytes" in DOCKER_MD
    assert committed.sha256 in README
    assert committed.sha256 in DOCKER_MD


def test_recorded_artefact_rejects_missing_or_conflicting_records():
    sha = hashlib.sha256(FAKE_WASM).hexdigest()
    other = hashlib.sha256(b"different bytes").hexdigest()
    good_size = len(FAKE_WASM)
    # Size missing from one document.
    with pytest.raises(checker.CheckFailure, match="README.md"):
        checker.parse_recorded_artefact(
            "no artefact record here", doc_text(good_size, sha)
        )
    # SHA-256 missing.
    with pytest.raises(checker.CheckFailure, match="SHA-256"):
        checker.parse_recorded_artefact(
            f"`time_series_wasm_v3_bg.wasm` is **{good_size:,} bytes**",
            doc_text(good_size, sha),
        )
    # Two different sizes inside one document (e.g. a stale demo mention).
    with pytest.raises(checker.CheckFailure, match="conflicting"):
        checker.parse_recorded_artefact(
            doc_text(good_size, sha) + " " + doc_text(good_size + 1, sha),
            doc_text(good_size, sha),
        )
    # README and DOCKER.md disagree (size, then hash).
    with pytest.raises(checker.CheckFailure, match="disagree"):
        checker.parse_recorded_artefact(
            doc_text(good_size + 1, sha), doc_text(good_size, sha)
        )
    with pytest.raises(checker.CheckFailure, match="disagree"):
        checker.parse_recorded_artefact(
            doc_text(good_size, other), doc_text(good_size, sha)
        )


def test_verify_wasm_measures_size_and_sha(tmp_path):
    wasm = tmp_path / "time_series_wasm_v3_bg.wasm"
    wasm.write_bytes(FAKE_WASM)
    recorded = checker.RecordedArtefact(
        size=len(FAKE_WASM), sha256=hashlib.sha256(FAKE_WASM).hexdigest()
    )
    assert checker.verify_wasm(wasm, recorded, "test build") == (
        len(FAKE_WASM),
        recorded.sha256,
    )
    # A changed artefact fails loudly with re-record instructions.
    wasm.write_bytes(FAKE_WASM + b"x")
    with pytest.raises(checker.ArtefactMismatch) as excinfo:
        checker.verify_wasm(wasm, recorded, "test build")
    message = str(excinfo.value)
    assert f"{len(FAKE_WASM) + 1:,} bytes" in message
    assert f"{len(FAKE_WASM):,} bytes" in message
    assert "README.md" in message and "DOCKER.md" in message
    assert "same change" in message
    # A missing artefact is a failure, not a silent pass.
    with pytest.raises(checker.ArtefactMismatch, match="not built"):
        checker.verify_wasm(tmp_path / "absent.wasm", recorded, "test build")


def test_copy_demo_assets_mirrors_build_sh_and_fails_on_missing(tmp_path):
    root = _stub_root(tmp_path, len(FAKE_WASM), hashlib.sha256(FAKE_WASM).hexdigest())
    web_pkg = tmp_path / "web-pkg"
    web_pkg.mkdir()
    checker.copy_demo_assets(root, web_pkg)
    for name in [
        "index.html",
        "styles.css",
        "demo.js",
        "air_passengers.csv",
        "LICENSE",
        "NOTICE",
    ]:
        assert (web_pkg / name).is_file(), name
    # A missing demo asset is a loud failure, not a silent skip of the
    # web-glue execution.
    (root / "demo" / "demo.js").unlink()
    with pytest.raises(checker.CheckFailure, match="demo asset"):
        checker.copy_demo_assets(root, web_pkg)


def test_recorded_artefact_rejects_conflicting_shas_in_one_doc():
    sha = hashlib.sha256(FAKE_WASM).hexdigest()
    other = hashlib.sha256(b"different bytes").hexdigest()
    good_size = len(FAKE_WASM)
    with pytest.raises(
        checker.CheckFailure, match="conflicting recorded artefact SHA-256"
    ):
        checker.parse_recorded_artefact(
            doc_text(good_size, sha) + " " + doc_text(good_size, other),
            doc_text(good_size, sha),
        )


def test_recorded_artefact_from_docs_rejects_a_missing_document(tmp_path):
    with pytest.raises(checker.CheckFailure, match="README.md not found"):
        checker.recorded_artefact_from_docs(tmp_path)


def test_require_package_files_rejects_an_incomplete_package(tmp_path):
    # A build that produced only a bare .wasm (no JS glue/types) must
    # fail here rather than passing the size check with nothing usable.
    (tmp_path / "time_series_wasm_v3.js").write_text("// stub\n")
    with pytest.raises(checker.CheckFailure, match="time_series_wasm_v3.d.ts"):
        checker.require_package_files(tmp_path, "test build")
    (tmp_path / "time_series_wasm_v3.d.ts").write_text("// stub\n")
    checker.require_package_files(tmp_path, "test build")


def test_run_command_and_run_checked_failure_paths(tmp_path, capsys):
    with pytest.raises(checker.CheckFailure, match="could not run"):
        checker.run_command([str(tmp_path / "absent-tool")], tmp_path)
    # Both streams are echoed either way; a non-zero exit fails loudly
    # naming the command and its exit code.
    result = checker.run_checked(
        [
            sys.executable,
            "-c",
            "import sys; print('out'); print('err', file=sys.stderr)",
        ],
        tmp_path,
    )
    assert result.returncode == 0
    captured = capsys.readouterr()
    assert "out" in captured.out
    assert "err" in captured.err
    with pytest.raises(checker.CheckFailure, match="failed with exit code 2"):
        checker.run_checked([sys.executable, "-c", "import sys; sys.exit(2)"], tmp_path)


def _write_executable(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(0o755)


def _stub_toolchain(tmp_path: Path, placeholder_ok: bool = True) -> dict[str, str]:
    """Fake wasm-pack/node on PATH producing a known .wasm."""
    if os.name != "posix":
        pytest.skip("stub executables need a POSIX shell")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(
        bin_dir / "wasm-pack",
        "#!/bin/sh\n"
        'out=""\nprev=""\n'
        'for arg in "$@"; do\n'
        '  if [ "$prev" = "--out-dir" ]; then out="$arg"; fi\n'
        '  prev="$arg"\n'
        "done\n"
        'mkdir -p "$out"\n'
        "cat > \"$out/time_series_wasm_v3_bg.wasm\" <<'EOF'\n"
        + FAKE_WASM.decode()
        + "\nEOF\n"
        'printf "// stub package\\n" > "$out/time_series_wasm_v3.js"\n'
        'printf "// stub types\\n" > "$out/time_series_wasm_v3.d.ts"\n',
    )
    _write_executable(
        bin_dir / "node",
        '#!/bin/sh\necho "stub node ran $@"\n'
        + (
            'echo "node_placeholder: OK"\n'
            if placeholder_ok
            else 'echo "placeholder ran without the OK marker"\n'
        ),
    )
    env = dict(os.environ)
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    return env


def _stub_root(tmp_path: Path, size: int, sha256: str) -> Path:
    root = tmp_path / "repo"
    (root / "examples").mkdir(parents=True)
    (root / "examples" / "node_placeholder.cjs").write_text("// stub\n")
    # The gate copies the demo assets into its scratch web package
    # before running the web-glue tests, so the stub root carries them.
    demo = root / "demo"
    demo.mkdir()
    for name in ("index.html", "styles.css", "demo.js", "air_passengers.csv"):
        (demo / name).write_text("// stub demo asset\n")
    (root / "demo" / "demo.web.test.mjs").write_text("// stub web glue tests\n")
    (root / "LICENSE").write_text("stub licence\n")
    (root / "NOTICE").write_text("stub notice\n")
    text = doc_text(size, sha256)
    (root / "README.md").write_text(text + "\n")
    (root / "DOCKER.md").write_text(text + "\n")
    return root


def _run_checker(root: Path, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 - test runs sys.executable on the checker script with a fixed argv list; no shell
        [sys.executable, str(CHECKER_PATH), "--root", str(root)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_end_to_end_with_stubbed_toolchain(tmp_path):
    env = _stub_toolchain(tmp_path)
    # The stub wasm-pack writes FAKE_WASM plus the heredoc newline.
    measured = FAKE_WASM + b"\n"
    measured_sha = hashlib.sha256(measured).hexdigest()
    root = _stub_root(tmp_path, len(measured), measured_sha)

    result = _run_checker(root, env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "node_placeholder: OK" in result.stdout
    assert "release artefact check: OK" in result.stdout
    assert f"{len(measured):,} bytes" in result.stdout
    # Both release builds were exercised against their documented
    # commands, and the nodejs build landed in pkg/ for the example.
    assert "--target nodejs --out-dir pkg" in result.stdout
    assert "--target web" in result.stdout
    # The web package was executed, not just measured: demo assets were
    # copied into the scratch build and the glue tests were invoked.
    assert "--test demo/demo.web.test.mjs" in result.stdout
    assert "demo web glue harness passed" in result.stdout
    assert (root / "pkg" / "time_series_wasm_v3_bg.wasm").is_file()


def test_end_to_end_fails_when_record_is_stale(tmp_path):
    env = _stub_toolchain(tmp_path)
    measured = FAKE_WASM + b"\n"
    measured_sha = hashlib.sha256(measured).hexdigest()
    # Record a size/sha one byte/a hash away from what is built.
    root = _stub_root(tmp_path, len(measured) + 1, measured_sha)

    result = _run_checker(root, env)
    assert result.returncode != 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "FAILED" in output
    assert "mismatch" in output
    assert f"{len(measured):,} bytes" in output  # measured value printed
    assert "README.md" in output and "DOCKER.md" in output
    assert "same change" in output


def test_end_to_end_fails_when_node_example_does_not_confirm(tmp_path):
    # `node examples/node_placeholder.cjs` exiting 0 without printing
    # its OK marker means the JS example did not run to completion
    # against the release package; the gate must fail, not pass on
    # exit code alone.
    env = _stub_toolchain(tmp_path, placeholder_ok=False)
    measured = FAKE_WASM + b"\n"
    measured_sha = hashlib.sha256(measured).hexdigest()
    root = _stub_root(tmp_path, len(measured), measured_sha)

    result = _run_checker(root, env)
    assert result.returncode != 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "FAILED" in output
    assert "did not print 'node_placeholder: OK'" in output


def test_missing_tools_fail_with_install_hint(tmp_path):
    if os.name != "posix":
        pytest.skip("PATH manipulation needs a POSIX shell")
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    env = dict(os.environ)
    env["PATH"] = str(empty_bin)
    sha = hashlib.sha256(FAKE_WASM).hexdigest()
    root = _stub_root(tmp_path, len(FAKE_WASM), sha)

    if shutil.which("wasm-pack", path=str(empty_bin)) is not None:
        pytest.skip("wasm-pack still resolvable from the empty PATH stub")
    result = _run_checker(root, env)
    assert result.returncode != 0, result.stdout + result.stderr
    assert "wasm-pack not found on PATH" in result.stderr
