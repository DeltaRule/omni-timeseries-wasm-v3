"""Static checks for the local-only pre-commit configuration.

These tests need no network, Docker daemon, or installed pre-commit:
they assert that ``.pre-commit-config.yaml`` runs the documented fast
checks (cargo fmt/clippy/doc, trailing-whitespace/end-of-file, Ruff
lint/format, the pinned mypy type check, and the JavaScript
syntax-check hook) by default,
keeps the slow release-artefact packaging check and
the dependency-vulnerability audits (cargo-audit/pip-audit over the
exact pins) in the separate ``pre-push`` stage, pins every remote
hook repository,
and is local-only (the sole workflow, pages.yml, builds the site
and deploys it to GitHub Pages). Automated test commands are
intentionally NOT wired into hooks/CI/CD gates. PyYAML is not part of the pinned
verification stack, so the config is checked textually, like
``test_dockerfile.py`` checks the Dockerfile. Run with:
python3 -m pytest verification/test_precommit_config.py
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = (ROOT / ".pre-commit-config.yaml").read_text()
PYPROJECT = (ROOT / "pyproject.toml").read_text()
README = (ROOT / "README.md").read_text()
HOOK_HEADERS = list(re.finditer(r"(?m)^\s*- id: (\S+)\s*$", CONFIG))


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


def hook_stages(hook_id: str) -> list[str]:
    match = re.search(r"(?m)^\s*stages:\s*\[([^\]]*)\]\s*$", hook_block(hook_id))
    return [] if match is None else [s.strip() for s in match.group(1).split(",")]


FAST_LOCAL_HOOKS = ["cargo-fmt", "cargo-clippy", "cargo-doc"]
FAST_JAVASCRIPT_HOOKS = ["node-check-js-syntax"]
SLOW_HOOKS = [
    "release-artefact-check",
    "cargo-audit",
    "pip-audit",
]


def test_config_is_local_only_and_not_ci():
    assert "local-only" in CONFIG.lower()
    assert "not ci/cd" in CONFIG.lower()
    # The hooks themselves are never hosted: the sole workflow
    # (pages.yml) builds site/ (site-test-gated) and deploys it.
    workflows = ROOT / ".github" / "workflows"
    assert {path.name for path in workflows.iterdir()} == {"pages.yml"}
    assert "pre-commit run" not in (workflows / "pages.yml").read_text()


def test_every_remote_hook_repository_is_pinned():
    assert "https://github.com/pre-commit/pre-commit-hooks" in CONFIG
    assert "https://github.com/astral-sh/ruff-pre-commit" in CONFIG
    assert "https://github.com/pre-commit/mirrors-mypy" in CONFIG
    revs = re.findall(r"(?m)^\s+rev:\s*(\S+)\s*$", CONFIG)
    assert revs, "no pinned remote hook repositories found"
    for rev in revs:
        assert re.fullmatch(r"v\d+\.\d+\.\d+", rev), f"unpinned hook repo rev: {rev}"


def test_fast_hooks_cover_rust_python_and_whitespace():
    for hook_id in [
        "trailing-whitespace",
        "end-of-file-fixer",
        "check-yaml",
        "check-toml",
        "ruff-check",
        "ruff-format",
        "mypy",
        *FAST_LOCAL_HOOKS,
        *FAST_JAVASCRIPT_HOOKS,
    ]:
        hook_block(hook_id)  # raises AssertionError if absent
    assert "entry: cargo fmt --all --check" in hook_block("cargo-fmt")
    # Clippy carries --locked, matching the documented commands.
    assert "entry: cargo clippy --locked --all-targets -- -D warnings" in hook_block(
        "cargo-clippy"
    )
    assert "name: cargo clippy --locked --all-targets -- -D warnings" in hook_block(
        "cargo-clippy"
    )
    # The clippy hook additionally denies the named pedantic/nursery subset
    # for the non-test lib (the cfg(test) crate allow in src/lib.rs keeps
    # the --all-targets run green for test code). The subset's deliberate
    # non-members (mul_add/FMA via suboptimal_flops and the split's
    # explicit pub(crate) visibility via redundant_pub_crate) are
    # documented in the config comment directly above the hook.
    clippy_block = hook_block("cargo-clippy")
    for lint in [
        "clippy::manual_midpoint",
        "clippy::redundant_clone",
        "clippy::redundant_closure",
        "clippy::redundant_closure_for_method_calls",
        "clippy::cast_lossless",
        "clippy::cast_precision_loss",
        "clippy::doc_markdown",
        "clippy::missing_errors_doc",
        "clippy::float_cmp",
        "clippy::wildcard_imports",
    ]:
        assert f"-D {lint}" in clippy_block, lint
    assert "suboptimal_flops" in CONFIG
    assert "-D clippy::suboptimal_flops" not in clippy_block
    assert "redundant_pub_crate" in CONFIG
    assert "-D clippy::redundant_pub_crate" not in clippy_block
    # Automated test commands are intentionally not wired into hooks/CI.
    for removed in [
        "cargo-test",
        "wasm-pack-test",
        "verification-pytest",
        "node-check-demo-test",
    ]:
        assert removed not in CONFIG, f"removed test hook still present: {removed}"
    assert (
        "Automated test commands (cargo test, wasm-pack test, pytest, node --test,"
        in CONFIG
    )
    assert "intentionally not wired into these hooks or CI/CD" in CONFIG
    # The fast rustdoc hook runs the documented command with warnings
    # denied, in the pre-commit stage like the other cargo hooks.
    assert 'RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps' in hook_block(
        "cargo-doc"
    )

    # The JavaScript hook delegates to the Node >= 20 stdlib wrapper,
    # which syntax-checks each JS/CJS/MJS file (no automated test commands).
    assert "entry: node verification/check_javascript.mjs" in hook_block(
        "node-check-js-syntax"
    )
    assert "node --check" in hook_block("node-check-js-syntax")
    assert "node --test" not in hook_block("node-check-js-syntax")


def test_fast_rust_hooks_run_on_the_whole_workspace_at_commit_stage():
    for hook_id in FAST_LOCAL_HOOKS:
        block = hook_block(hook_id)
        assert "pass_filenames: false" in block, hook_id
        assert hook_stages(hook_id) == ["pre-commit"], hook_id


def test_fast_javascript_hook_runs_at_commit_stage_on_each_js_file():
    block = hook_block("node-check-js-syntax")
    assert hook_stages("node-check-js-syntax") == ["pre-commit"]
    assert "language: system" in block
    # Changed filenames are passed through (unlike the whole-workspace
    # cargo hooks), so the wrapper checks each changed JS file, and
    # the files filter keeps it off unrelated commits (no always_run).
    assert "pass_filenames: true" in block
    assert "always_run: true" not in block
    files_match = re.search(r"(?m)^\s*files:\s*(\S+)\s*$", block)
    assert files_match, "node-check-js-syntax has no files filter"
    pattern = files_match.group(1)
    for shipped in [
        "demo/demo.js",
        "demo/demo.test.mjs",
        "demo/demo.web.test.mjs",
        "demo/web-glue-harness.mjs",
        "examples/node_placeholder.cjs",
        "verification/check_javascript.mjs",
    ]:
        assert re.search(pattern, shipped), shipped
    # Syntax-only: no demo/web test execution in the hook.
    entry = re.search(r"(?m)^\s*entry:\s*(.+)$", block)
    assert entry, "node-check-js-syntax has no entry"
    assert "demo.web.test.mjs" not in entry.group(1)
    assert "demo.test.mjs" not in entry.group(1)


def test_slow_release_and_audit_checks_stay_out_of_the_commit_stage():
    # The release gate is a script entry point: it builds the release
    # nodejs + web packages and verifies the measured .wasm size/SHA-256
    # (see verification/check_release_artefact.py). No test commands.
    assert "entry: python3 verification/check_release_artefact.py" in hook_block(
        "release-artefact-check"
    )
    rel = hook_block("release-artefact-check")
    assert "pytest" not in rel
    assert "wasm-pack test" not in rel
    assert "node --test" not in rel
    # The dependency audits are host-toolchain slow hooks over the
    # pinned files (exact tool versions checked by the wrapper; see
    # verification/audit_dependencies.py).
    assert "entry: python3 verification/audit_dependencies.py --cargo-only" in (
        hook_block("cargo-audit")
    )
    assert "entry: python3 verification/audit_dependencies.py --pip-only" in (
        hook_block("pip-audit")
    )
    for hook_id in SLOW_HOOKS:
        assert hook_stages(hook_id) == ["pre-push"], hook_id
        assert "always_run: true" in hook_block(hook_id), hook_id
    install = re.search(r"(?m)^default_install_hook_types:\s*\[([^\]]*)\]", CONFIG)
    assert install, "default_install_hook_types not set"
    assert "pre-commit" in install.group(1)
    assert "pre-push" in install.group(1)


def test_ruff_is_configured_for_the_verification_harness():
    assert "[tool.ruff]" in PYPROJECT
    assert 'target-version = "py313"' in PYPROJECT
    requirements = (ROOT / "requirements-verification.txt").read_text().lower()
    assert "ruff== " not in requirements and "ruff==" not in requirements
    # The selection is pinned exactly: the bug-class (B), pyupgrade
    # (UP), import-order (I) and security (S) families run alongside
    # the default E4/E7/E9/F, while style-only families (PLR/SIM/RET)
    # stay out deliberately so enabling them needs a conscious change
    # to this pin (and the pyproject comment that records why). No
    # global `ignore` may creep in to silence a family wholesale.
    lint = tomllib.loads(PYPROJECT)["tool"]["ruff"]["lint"]
    assert lint["select"] == ["E4", "E7", "E9", "F", "B", "UP", "I", "S"]
    assert "ignore" not in lint
    # The only scoped ignore is S101 (assert) in test files, where
    # assert is the test mechanism. In particular S603/S607/S310 are
    # never ignored per-file: the by-design subprocess/URL sites in
    # the trust-anchor scripts (argv lists, no shell; pinned tools;
    # pinned https URL) each carry a per-site noqa with its reason,
    # pinned by count below so a new such site must be reviewed and
    # given its own noqa instead of widening a blanket ignore.
    assert lint["per-file-ignores"] == {"verification/test_*.py": ["S101"]}
    expected_noqa = {
        "verification/audit_dependencies.py": {"S603": 2},
        "verification/check_release_artefact.py": {"S603": 1},
        "verification/coverage_audit.py": {"S603": 1, "S607": 2},
        "verification/generate_fixtures.py": {"S310": 1},
        "verification/python_coverage_audit.py": {"S603": 1},
        "verification/test_browser_demo.py": {"S603": 3},
        "verification/test_check_javascript.py": {"S603": 3},
        "verification/test_coverage_audit.py": {"S603": 1},
        "verification/test_dependency_audit.py": {"S603": 1},
        "verification/test_fixture_hash_pins.py": {"S603": 1},
        "verification/javascript_coverage_audit.py": {"S603": 2},
        "verification/test_javascript_coverage_audit.py": {"S603": 1},
        "verification/test_python_coverage_audit.py": {"S603": 1},
        "verification/test_release_artefact_check.py": {"S603": 1},
        "verification/test_smoke_check.py": {"S603": 1},
    }
    for path, codes in expected_noqa.items():
        text = (ROOT / path).read_text()
        for code, count in codes.items():
            assert text.count(f"# noqa: {code}") == count, (path, code)
    # B905 regression pin: the adjacent-pair check over the bundled
    # dataset timestamps uses itertools.pairwise (strict=True on a
    # zip with timestamps[1:] would be wrong), not a bare zip().
    demo_test = (ROOT / "verification" / "test_browser_demo.py").read_text()
    assert "itertools.pairwise(timestamps)" in demo_test
    assert "zip(timestamps" not in demo_test


def test_mypy_is_a_pinned_fast_hook_and_a_dev_only_tool():
    # The mypy hook is a fast (pre-commit stage) remote hook pinned
    # by rev, following the Ruff precedent: the pin in the config is
    # the version (v1.18.2 == mypy 1.18.2), so no host install and
    # no wrapper-script version check are needed for the hook.
    block = hook_block("mypy")
    assert hook_stages("mypy") == ["pre-commit"]
    assert "mypy (verification/, pinned 1.18.2)" in block
    assert "rev: v1.18.2" in CONFIG
    assert "https://github.com/pre-commit/mirrors-mypy" in CONFIG
    # Scoped to the verification harness python files, like Ruff.
    files_match = re.search(r"(?m)^\s*files:\s*(\S+)\s*$", block)
    assert files_match, "mypy hook has no files filter"
    assert re.search(files_match.group(1), "verification/generate_fixtures.py")
    assert not re.search(files_match.group(1), "demo/demo.js")
    # Dev-only, exactly like Ruff/coverage.py: never in the pinned
    # runtime stack or the Docker verify image, and no CI/CD.
    requirements = (ROOT / "requirements-verification.txt").read_text().lower()
    assert "mypy" not in requirements
    dockerfile = (ROOT / "Dockerfile").read_text().lower()
    assert "mypy" not in dockerfile
    # The sole workflow (pages.yml) builds site/ (site-test-gated) and deploys it.
    pages = (ROOT / ".github" / "workflows" / "pages.yml").read_text()
    assert "mypy" not in pages
    # The [tool.mypy] settings are pinned exactly: py313 target,
    # missing third-party stubs ignored at the import boundary only
    # (the stub-less scientific stack; the harness's own code is
    # fully checked), and untyped bodies checked too. Widening any
    # of these needs a conscious change to this pin.
    mypy_config = tomllib.loads(PYPROJECT)["tool"]["mypy"]
    assert mypy_config == {
        "python_version": "3.13",
        "ignore_missing_imports": True,
        "check_untyped_defs": True,
    }
    # The probed errors were fixed at their boundaries, not escaped:
    # no per-site error-suppression comments anywhere in the
    # harness, and the generator's heterogeneous dataset dicts are
    # a TypedDict whose seed is explicitly int | None.
    generator = (ROOT / "verification" / "generate_fixtures.py").read_text()
    for phrase in [
        "class FixtureDataset(TypedDict)",
        "seed: int | None",
        "dataset: FixtureDataset",
        'dataset_id = dataset["id"]',
    ]:
        assert phrase in generator, phrase
    suppression_comment = "type: " + "ignore"
    for path in sorted((ROOT / "verification").glob("*.py")):
        assert suppression_comment not in path.read_text(), path.name
    # Documented in README and the harness doc with the exact pin
    # and the manual host command.
    for document, text in [
        ("README.md", README),
        (
            "docs/verification-harness.md",
            (ROOT / "docs" / "verification-harness.md").read_text(),
        ),
    ]:
        for phrase in [
            "mypy",
            "1.18.2",
            "python3 -m mypy verification/",
            "requirements-verification.txt",
        ]:
            assert phrase in text, (document, phrase)


def test_readme_documents_install_and_the_fast_slow_split():
    assert "pre-commit install" in README
    assert "run --hook-stage pre-push --all-files" in README
    assert "cargo fmt --all --check" in README
    # The pre-commit table documents the same --locked cargo commands
    # as the rest of the README/quickstart.
    assert "cargo clippy --locked --all-targets -- -D warnings" in README
    assert "-D clippy::manual_midpoint" in README
    assert "cargo test --locked" in README
    # The documented rustdoc command carries -D warnings and matches the
    # fast cargo-doc hook.
    assert 'RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps' in README
    assert "cargo-doc" in README
    # ... and the slow stage's release gate.
    assert "release-artefact-check" in README
    assert "verification/check_release_artefact.py" in README
    assert "cargo-audit" in README and "pip-audit" in README
    assert "verification/audit_dependencies.py" in README
    assert "node examples/node_placeholder.cjs" in README
    # The fast stage additionally documents the JavaScript hook (syntax only).
    assert "node-check-js-syntax" in README
    assert "node verification/check_javascript.mjs" in README
    assert "node --check" in README
    # The fast stage additionally documents the pinned mypy hook.
    assert "mypy" in README
    assert "mypy==1.18.2" in README
    assert "python3 -m mypy verification/" in README
    assert "not CI" in README or "no CI" in README


def test_non_test_lib_has_no_wildcard_imports_and_probe_claim_is_current():
    # Post-split re-probe pin: the non-test lib uses explicit imports
    # (the one remaining glob is the wasm-bindgen prelude, which the
    # wildcard_imports lint exempts), the ffi re-export is explicit,
    # and the three places that used to claim a full pedantic/nursery
    # probe reported a single lint now record the measured counts:
    # 213 before the wildcard fix (71 suboptimal_flops, 128
    # redundant_pub_crate, 14 wildcard_imports), 199 after it.
    non_test_sources = [
        "lib.rs",
        "error.rs",
        "features.rs",
        "ffi.rs",
        "forecast.rs",
        "limits.rs",
        "resampling.rs",
        "special_functions.rs",
        "stats.rs",
        "validation.rs",
    ]
    for name in non_test_sources:
        text = (ROOT / "src" / name).read_text()
        for line in text.splitlines():
            if "::*" in line:
                assert name == "ffi.rs", (name, line)
                assert line.strip() == "use wasm_bindgen::prelude::*;", line
    lib_rs = (ROOT / "src" / "lib.rs").read_text()
    assert "pub use ffi::*" not in lib_rs
    assert "pub use ffi::{" in lib_rs
    assert "clippy::wildcard_imports," in lib_rs
    for documented, text in [
        ("src/lib.rs", lib_rs),
        (".pre-commit-config.yaml", CONFIG),
        ("README.md", README),
    ]:
        assert "reports only that lint" not in text, documented
        assert "213" in text, documented
        assert "199" in text, documented
        assert "wildcard_imports" in text, documented
        assert "redundant_pub_crate" in text, documented
        assert "suboptimal_flops" in text, documented
