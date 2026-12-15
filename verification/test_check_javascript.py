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
stage (it stays behind the pre-push release-artefact gate). The
subprocess tests skip when Node >= 20 is absent; the static
stdlib/wiring check always runs. Run with:

python3 -m pytest verification/test_check_javascript.py -q
"""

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
