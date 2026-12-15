"""Behavioural checks for the fast JavaScript pre-commit stage.

``verification/check_javascript.mjs`` is the entry point of the fast
``node-check-demo-test`` hook (stage ``pre-commit``): it runs
``node --check`` on each JS/CJS/MJS file it is passed and then
``node --test demo/demo.test.mjs``, using only the Node >= 20
standard library (no npm, no ``package.json``). These tests exercise
that contract end-to-end against the real script -- the happy path,
syntax errors in each module system, an invalid-ESM ``.js`` file
(which a plain ``node --check file.js`` wrongly accepts on Node 20),
a bad file that is not first in the list, missing/non-JS arguments,
and demo-test failure propagation in a scratch tree whose web-glue
sentinel proves ``demo/demo.web.test.mjs`` is not executed in the fast
stage (it stays behind the pre-push release-artefact gate); and the
guard branches that cannot be provoked through a real subprocess
(Node < 20, no files found, a ``node --test`` spawn failure) are
exercised through the checker's exported ``main`` overrides from an
importing Node process, and the entry-point guard is exercised
through symlinked file/directory invocations (which must run the
checks, not silently exit 0) and through imports from another
script / with an unrealpathable ``argv[1]`` (which must not
auto-run). The subprocess tests skip when Node >= 20 is absent; the static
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
    assert "--check" in script and "--test" in script
    # `.js` files are ambiguous without a package.json, so they are
    # checked via stdin in both module systems (see script header).
    assert '"commonjs"' in script and '"module"' in script
    assert "`--input-type=${inputType}`" in script
    # The only test file executed is the demo pure-logic suite.
    assert '"demo", "demo.test.mjs"' in script
    assert not (ROOT / "package.json").exists()
    # Wired as a fast (pre-commit) hook receiving the changed files.
    assert "entry: node verification/check_javascript.mjs" in CONFIG
    hook = re.search(
        r"(?ms)^.*- id: node-check-demo-test\n(.*?)(?=^\s*- id: |\Z)", CONFIG
    )
    assert hook, "node-check-demo-test hook not found"
    assert "stages: [pre-commit]" in hook.group(1)


def test_no_arguments_checks_every_shipped_js_file_and_runs_demo_tests():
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
    # Lower bound only, like the file count above: the demo suite grew
    # from 10 to 16 tests when dataset-parsing cases were added, and
    # the previous exact "# pass 10" pin then failed on main for
    # adding a test. The count must stay at least the original 10 so
    # a silently dropped demo test still fails here.
    passed = re.search(r"# pass (\d+)", combined)
    assert passed, combined
    assert int(passed.group(1)) >= 10, combined
    assert "# fail 0" in combined


def test_syntax_errors_in_mjs_and_cjs_fail_without_running_demo_tests(tmp_path):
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
    # The syntax gate fails first: the demo tests are not run.
    assert "# fail 0" not in combined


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
    assert "# fail 0" in combined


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


def make_mini_tree(tmp_path, demo_test_source):
    """Scratch repo: copied checker + demo tests (web glue is a sentinel)."""
    verification_dir = tmp_path / "verification"
    verification_dir.mkdir(parents=True)
    copied_script = verification_dir / "check_javascript.mjs"
    copied_script.write_text(SCRIPT.read_text())
    demo_dir = tmp_path / "demo"
    demo_dir.mkdir()
    (demo_dir / "demo.test.mjs").write_text(demo_test_source)
    (demo_dir / "demo.web.test.mjs").write_text(
        'throw new Error("web-glue sentinel must not run in the fast stage");\n'
    )
    good_js = tmp_path / "good.js"
    good_js.write_text("export const ok = 1;\n")
    return copied_script, good_js


def test_demo_test_failure_propagates_and_web_glue_is_not_run(tmp_path):
    node = node_or_skip()
    script, good_js = make_mini_tree(
        tmp_path,
        'import assert from "node:assert/strict";\n'
        'import { test } from "node:test";\n\n'
        'test("deliberate failure", () => {\n'
        "  assert.equal(1, 2);\n"
        "});\n",
    )
    result = run_checker(node, [good_js], cwd=tmp_path, script=script)
    combined = output(result)
    assert result.returncode != 0, combined
    assert "# fail 1" in combined
    assert "web-glue sentinel" not in combined


def test_passing_demo_tests_do_not_run_the_web_glue_sentinel(tmp_path):
    node = node_or_skip()
    script, good_js = make_mini_tree(
        tmp_path,
        'import assert from "node:assert/strict";\n'
        'import { test } from "node:test";\n\n'
        'test("passes", () => {\n'
        "  assert.equal(1, 1);\n"
        "});\n",
    )
    result = run_checker(node, [good_js], cwd=tmp_path, script=script)
    combined = output(result)
    assert result.returncode == 0, combined
    assert "# fail 0" in combined
    assert "web-glue sentinel" not in combined


def test_node_below_20_fails_loudly_before_any_check():
    # A second, old Node binary cannot be assumed present, so the
    # version guard is exercised through the exported main() with a
    # nodeVersion override (importing the module must not itself run
    # the checks: the snippet only exits via the explicit call).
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


def test_no_files_found_fails_loudly(tmp_path):
    # An absent search root is skipped by discovery (partial tree),
    # leaving nothing to check: that must fail, not pass vacuously.
    node = node_or_skip()
    code = (
        f"import {{ main }} from {checker_uri()};\n"
        'process.exitCode = main([], { searchRoots: ["no-such-search-root"] });\n'
    )
    result = run_node_snippet(node, code)
    combined = output(result)
    assert result.returncode == 1, combined
    assert "no JavaScript files found to check" in combined


def test_missing_demo_test_fails_after_syntax_passes(tmp_path):
    node = node_or_skip()
    verification_dir = tmp_path / "verification"
    verification_dir.mkdir(parents=True)
    script = verification_dir / "check_javascript.mjs"
    script.write_text(SCRIPT.read_text())
    (tmp_path / "demo").mkdir()  # deliberately no demo/demo.test.mjs
    good_js = tmp_path / "good.js"
    good_js.write_text("export const ok = 1;\n")
    result = run_checker(node, [good_js], cwd=tmp_path, script=script)
    combined = output(result)
    assert result.returncode != 0, combined
    assert "JavaScript syntax OK: 1 file(s) checked" in combined
    assert "demo test file missing: demo/demo.test.mjs" in combined


def test_spawn_error_running_demo_tests_fails_loudly(tmp_path):
    # The real process.execPath cannot be made to fail spawning, so
    # the spawnSync seam is stubbed: syntax checks delegate to the
    # real spawn, the --test spawn reports an error instead.
    node = node_or_skip()
    good_mjs = tmp_path / "good.mjs"
    good_mjs.write_text("export const ok = 1;\n")
    code = (
        'import { spawnSync } from "node:child_process";\n'
        f"import {{ main }} from {checker_uri()};\n"
        f"const good = {json.dumps(str(good_mjs))};\n"
        "const spawn = (command, args, options) =>\n"
        '  args.includes("--test")\n'
        '    ? { error: new Error("spawn fake-node ENOENT"), status: null, stdout: null, stderr: null }\n'
        "    : spawnSync(command, args, options);\n"
        "process.exitCode = main([good], { spawnSync: spawn });\n"
    )
    result = run_node_snippet(node, code)
    combined = output(result)
    assert result.returncode == 1, combined
    assert "JavaScript syntax OK: 1 file(s) checked" in combined
    assert "failed to run node --test: spawn fake-node ENOENT" in combined


def test_spawn_without_output_falls_back_to_empty_strings(tmp_path):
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


def test_checker_invoked_via_symlinked_paths_still_runs_checks(tmp_path):
    # Regression: the entry-point guard compared import.meta.url
    # (realpathed by Node) against the merely resolved argv[1]
    # path, so invoking the checker through a symlinked file or a
    # symlinked directory silently exited 0 running no checks at
    # all. Realpathing argv[1] makes both links run the gate: a
    # bad file fails (not a silent pass) and a good file is
    # syntax-checked and runs the demo tests.
    node = node_or_skip()
    bad = tmp_path / "bad.mjs"
    bad.write_text("const bad = ;\n")
    good = tmp_path / "good.mjs"
    good.write_text("export const ok = 1;\n")
    file_link = tmp_path / "check_link.mjs"
    file_link.symlink_to(SCRIPT)
    dir_link = tmp_path / "repo-link"
    dir_link.symlink_to(ROOT, target_is_directory=True)
    dir_script = dir_link / "verification" / "check_javascript.mjs"
    for script in (file_link, dir_script):
        result = run_checker(node, [bad], script=script)
        combined = output(result)
        assert result.returncode != 0, (script, combined)
        assert "node --check failed:" in combined, combined
        assert "bad.mjs" in combined, combined
    result = run_checker(node, [good], script=dir_script)
    combined = output(result)
    assert result.returncode == 0, combined
    assert "JavaScript syntax OK: 1 file(s) checked" in combined
    assert "# fail 0" in combined


def test_importing_checker_from_another_script_does_not_auto_run(tmp_path):
    # The entry point is this file only: importing it from a real
    # script (argv[1] realpaths to a different file) must expose
    # main without running the checks.
    node = node_or_skip()
    importer = tmp_path / "importer.mjs"
    importer.write_text(
        f"import {{ main }} from {checker_uri()};\n"
        'console.log("main is", typeof main);\n'
    )
    result = run_checker(node, [], script=importer)
    combined = output(result)
    assert result.returncode == 0, combined
    assert "main is function" in combined
    assert "JavaScript syntax OK" not in combined


def test_importing_checker_with_unrealpathable_argv1_does_not_crash():
    # An importing process whose argv[1] points at a nonexistent
    # path cannot be realpathed: the guard answers "not the entry
    # point" instead of throwing on realpathSync during import.
    node = node_or_skip()
    code = (
        'process.argv[1] = "/definitely/missing/check_javascript.mjs";\n'
        f"const loaded = await import({checker_uri()});\n"
        'console.log("main is", typeof loaded.main);\n'
    )
    result = run_node_snippet(node, code)
    combined = output(result)
    assert result.returncode == 0, combined
    assert "main is function" in combined
    assert "JavaScript syntax OK" not in combined
