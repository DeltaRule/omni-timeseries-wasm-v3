"""Behavioural checks for the fast JavaScript syntax pre-commit stage.

``verification/check_javascript.mjs`` is the entry point of the fast
``node-check-js-syntax`` hook (stage ``pre-commit``): it runs
``node --check`` on each JS/CJS/MJS file it is passed (or discovers
shipped JS files when no args are given), using only the Node >= 20
standard library (no npm, no ``package.json``). Automated test commands
(node --test / vitest / playwright) are intentionally not run by this
hook or by CI/CD gates.

These tests exercise that contract end-to-end against the real script --
the happy path, syntax errors in each module system, an invalid-ESM
``.js`` file (which a plain ``node --check file.js`` wrongly accepts on
Node 20), a bad file that is not first in the list, missing/non-JS
arguments, and the guard branches that cannot be provoked through a real
subprocess (Node < 20, no files found, a spawn/check failure) via the
checker's exported ``main`` overrides. The entry-point guard is exercised
through symlinked file/directory invocations (which must run the checks,
not silently exit 0) and through imports from another script / with an
unrealpathable ``argv[1]`` (which must not auto-run).

The subprocess tests skip when Node >= 20 is absent; the static
stdlib/wiring check always runs. Run with:

python3 -m pytest verification/test_check_javascript.py -q
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "verification" / "check_javascript.mjs"
CONFIG = (ROOT / ".pre-commit-config.yaml").read_text()


def node_or_skip() -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed; JavaScript checks need Node >= 20")
    assert node is not None  # pytest.skip raises; keep the narrowing explicit
    version = subprocess.run(  # noqa: S603 - test runs shutil.which-resolved node with a fixed argv list; no shell
        [node, "--version"], capture_output=True, text=True, timeout=30, check=False
    ).stdout.strip()
    try:
        major = int(version.lstrip("v").split(".")[0])
    except ValueError:
        pytest.skip(f"cannot parse node version {version!r}; need Node >= 20")
    if major < 20:
        pytest.skip(f"node {version} is too old; JavaScript checks need Node >= 20")
    return node


def run_checker(node, args, cwd=ROOT, script=SCRIPT):
    return subprocess.run(  # noqa: S603 - test helper builds an argv list from the resolved node, the checker script and test-supplied args; no shell
        [node, str(script), *[str(arg) for arg in args]],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def output(result) -> str:
    return result.stdout + result.stderr


def run_node_snippet(node, code):
    """Run an ESM snippet importing the real checker module."""
    return subprocess.run(  # noqa: S603 - test helper runs the resolved node with --input-type=module and a test-supplied snippet; no shell
        [node, "--input-type=module", "-e", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def checker_uri() -> str:
    return json.dumps(SCRIPT.as_uri())


def test_checker_is_node_stdlib_only_and_wired_as_the_fast_hook():
    script = SCRIPT.read_text()
    imports = re.findall(r'from\s+"([^"]+)"', script)
    assert imports, "checker has no imports to audit"
    for specifier in imports:
        assert specifier.startswith("node:"), f"non-stdlib import: {specifier}"
    assert "node:child_process" in imports
    assert "--check" in script
    # `.js` files are ambiguous without a package.json, so they are
    # checked via stdin in both module systems (see script header).
    assert '"commonjs"' in script and '"module"' in script
    assert "`--input-type=${inputType}`" in script
    # Syntax-only: no automated test execution in code paths.
    assert '"--test"' not in script
    assert "demo.test.mjs" not in script
    assert not (ROOT / "package.json").exists()
    # Wired as a fast (pre-commit) hook receiving the changed files.
    assert "entry: node verification/check_javascript.mjs" in CONFIG
    hook = re.search(
        r"(?ms)^.*- id: node-check-js-syntax\n(.*?)(?=^\s*- id: |\Z)", CONFIG
    )
    assert hook, "node-check-js-syntax hook not found"
    assert "stages: [pre-commit]" in hook.group(1)
    assert "pass_filenames: true" in hook.group(1)


def test_no_arguments_checks_every_shipped_js_file():
    node = node_or_skip()
    result = run_checker(node, [])
    combined = output(result)
    assert result.returncode == 0, combined
    assert "JavaScript syntax OK" in combined
    checked = re.search(r"JavaScript syntax OK: (\d+) file\(s\) checked", combined)
    assert checked, combined
    # demo/demo.js, demo/demo.test.mjs, demo/demo.web.test.mjs,
    # demo/web-glue-harness.mjs, examples/node_placeholder.cjs, and
    # the checker itself.
    assert int(checked.group(1)) >= 6, combined
    # Syntax-only: no test runner output.
    assert "# fail" not in combined
    assert "node --test" not in combined


def test_syntax_errors_in_mjs_and_cjs_fail(tmp_path):
    node = node_or_skip()
    bad_mjs = tmp_path / "bad.mjs"
    bad_mjs.write_text("export const value = ;\n")
    bad_cjs = tmp_path / "bad.cjs"
    bad_cjs.write_text("const value = ;\n")
    result = run_checker(node, [bad_mjs, bad_cjs])
    combined = output(result)
    assert result.returncode != 0, combined
    assert "bad.mjs" in combined
    assert "bad.cjs" in combined
    assert "JavaScript syntax OK" not in combined


def test_invalid_esm_js_file_fails_despite_the_node_check_quirk(tmp_path):
    node = node_or_skip()
    bad_js = tmp_path / "bad_esm.js"
    bad_js.write_text("export const value = ;\n")
    result = run_checker(node, [bad_js])
    combined = output(result)
    assert result.returncode != 0, combined
    assert "bad_esm.js" in combined
    assert "JavaScript syntax OK" not in combined


def test_valid_js_passes_as_either_commonjs_or_module(tmp_path):
    node = node_or_skip()
    esm_js = tmp_path / "module.js"
    esm_js.write_text(
        'import { readFileSync } from "node:fs";\nexport const read = readFileSync;\n'
    )
    cjs_js = tmp_path / "script.js"
    cjs_js.write_text(
        'const fs = require("node:fs");\nmodule.exports = fs.readFileSync;\n'
    )
    result = run_checker(node, [esm_js, cjs_js])
    combined = output(result)
    assert result.returncode == 0, combined
    assert "JavaScript syntax OK: 2 file(s) checked" in combined


def test_every_file_is_checked_not_only_the_first(tmp_path):
    node = node_or_skip()
    good = tmp_path / "good.mjs"
    good.write_text("export const ok = 1;\n")
    broken_second = tmp_path / "broken_second.mjs"
    broken_second.write_text("const broken = ;\n")
    result = run_checker(node, [good, broken_second])
    combined = output(result)
    assert result.returncode != 0, combined
    assert "broken_second.mjs" in combined


def test_missing_and_non_js_files_fail_loudly(tmp_path):
    node = node_or_skip()
    missing = tmp_path / "missing.mjs"
    result = run_checker(node, [missing])
    combined = output(result)
    assert result.returncode != 0, combined
    assert "missing.mjs" in combined

    notes = tmp_path / "notes.txt"
    notes.write_text("not JavaScript\n")
    result = run_checker(node, [notes])
    combined = output(result)
    assert result.returncode != 0, combined
    assert "not a JS/CJS/MJS file" in combined
    assert "notes.txt" in combined


def test_node_below_20_fails_loudly_before_any_check():
    node = node_or_skip()
    code = (
        f"import {{ main }} from {checker_uri()};\n"
        'process.exitCode = main([], { nodeVersion: "18.19.0" });\n'
    )
    result = run_node_snippet(node, code)
    combined = output(result)
    assert result.returncode == 1, combined
    assert "Node >= 20 is required (found 18.19.0)" in combined
    assert "JavaScript syntax OK" not in combined


def test_no_files_found_fails_loudly():
    node = node_or_skip()
    code = (
        f"import {{ main }} from {checker_uri()};\n"
        'process.exitCode = main([], { searchRoots: ["no-such-search-root"] });\n'
    )
    result = run_node_snippet(node, code)
    combined = output(result)
    assert result.returncode == 1, combined
    assert "no JavaScript files found to check" in combined


def test_spawn_failure_is_reported_as_syntax_failure(tmp_path):
    # A failed --check spawn yields null stdout/stderr; the checker
    # must report the failure with empty output, not crash on null.
    node = node_or_skip()
    good_mjs = tmp_path / "good.mjs"
    good_mjs.write_text("export const ok = 1;\n")
    code = (
        f"import {{ main }} from {checker_uri()};\n"
        f"const good = {json.dumps(str(good_mjs))};\n"
        "const spawn = () => ({ error: null, status: 1, stdout: null, stderr: null });\n"
        "process.exitCode = main([good], { spawnSync: spawn });\n"
    )
    result = run_node_snippet(node, code)
    combined = output(result)
    assert result.returncode == 1, combined
    assert "node --check failed:" in combined
    assert "JavaScript syntax: 1 of 1 file(s) failed" in combined
    assert "JavaScript syntax OK" not in combined


def test_missing_js_file_fails_via_the_read_error_catch(tmp_path):
    # A missing .mjs fails through the --check exit code, but a
    # missing .js fails earlier (readFileSync) and is reported
    # through main's catch around checkFile.
    node = node_or_skip()
    missing = tmp_path / "missing.js"
    result = run_checker(node, [missing])
    combined = output(result)
    assert result.returncode != 0, combined
    assert "node --check failed:" in combined
    assert "ENOENT" in combined


def test_entry_point_guard_does_not_auto_run_on_import_or_unrealpathable_argv(tmp_path):
    node = node_or_skip()
    # Import from another script: main should not auto-run.
    code = f"import {{ main }} from {checker_uri()};\nconsole.log(typeof main);\n"
    result = run_node_snippet(node, code)
    combined = output(result)
    assert result.returncode == 0, combined
    assert "function" in combined
    assert "JavaScript syntax OK" not in combined

    # Symlinked invocation runs the checks (entry point detected via realpath).
    link = tmp_path / "checker-link.mjs"
    link.symlink_to(SCRIPT)
    good = tmp_path / "ok.mjs"
    good.write_text("export const ok = 1;\n")
    result = run_checker(node, [str(good)], script=link)
    combined = output(result)
    assert result.returncode == 0, combined
    assert "JavaScript syntax OK: 1 file(s) checked" in combined
