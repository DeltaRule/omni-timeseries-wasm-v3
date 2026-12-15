"""Static checks for the GitHub Pages-ready site (site/).

These tests need no network, npm install, or browser: they assert
that ``site/`` is a Vite + React + shadcn-style app whose build output
(``site/dist/``) is a self-contained, relative-base directory that
*could* be hosted on GitHub Pages (GitHub Pages itself is deliberately
NOT enabled: no workflow, no `.github/` hosting config), that the
build script wires the WASM web package and the existing fixture
datasets into that directory, that the pre-commit hooks auto-build
the site and check every WASM export is used from it, and that the
showcase registry covers exactly the exports parsed out of
``src/ffi.rs`` with a real call site in non-test ``site/src`` sources
(the same contract ``site/scripts/check-wasm-coverage.mjs``
enforces at commit time; the site unit tests under Vitest and the
Node-stdlib checker tests cover the runtime behaviour).

Run with: python3 -m pytest verification/test_github_pages_site.py
"""

import json
import re
import stat
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "site"
README = (ROOT / "README.md").read_text()
SITE_README = (SITE / "README.md").read_text() if (SITE / "README.md").is_file() else ""

EXPECTED_EXPORTS = {
    "crate_version",
    "placeholder_summary",
    "placeholder_mean",
    "placeholder_count_in_window",
    "largest_gap_ms",
    "count_gaps_over_ms",
    "rolling_mean_series",
    "downsample_series",
    "upsample_series_linear",
    "descriptive_stats_series",
    "rolling_std_series",
    "autocorrelation_series",
    "partial_autocorrelation_series",
    "augmented_dickey_fuller_series",
    "seasonal_decompose_series",
    "lag_features_series",
    "differenced_series",
    "rolling_features_series",
    "dominant_fft_series",
    "feature_selection_series",
    "seasonal_naive_forecast_series",
    "simple_exponential_smoothing_forecast_series",
    "holt_forecast_series",
    "holt_winters_forecast_series",
    "ar_forecast_series",
    "infer_frequency_series",
    "has_regular_grid_series",
    "iso_timestamp_to_epoch_ms",
    "zoned_timestamp_to_epoch_ms",
    "epoch_ms_to_iso_timestamp",
    "business_day_grid_series",
    "resample_onto_inferred_grid_series",
    "sort_series",
    "deduplicate_series",
    "concat_series",
    "merge_series",
    "align_series",
    "align_series_onto_inferred_grid",
    "impute_series",
    "interpolate_series",
    "upsample_series",
}

SHADCN_COMPONENTS = [
    "button.tsx",
    "card.tsx",
    "badge.tsx",
    "input.tsx",
    "label.tsx",
    "select.tsx",
    "table.tsx",
    "tabs.tsx",
    "alert.tsx",
    "separator.tsx",
    "skeleton.tsx",
    "chart.tsx",
]


def _skip_rust_string(text: str, start: int) -> int:
    """Index just past the Rust string literal starting at ``start``."""
    i = start + 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
        elif text[i] == '"':
            return i + 1
        else:
            i += 1
    return len(text)


def _skip_rust_block_comment(text: str, start: int) -> int:
    """Index just past the (possibly nested) block comment at ``start``."""
    depth = 0
    i = start
    while i < len(text):
        if text[i] == "/" and text[i + 1 : i + 2] == "*":
            depth += 1
            i += 2
        elif text[i] == "*" and text[i + 1 : i + 2] == "/":
            depth -= 1
            i += 2
            if depth == 0:
                return i
        else:
            i += 1
    return len(text)


def _parse_rust_attribute(text: str, start: int) -> tuple[str, int]:
    """``(content, end)`` for the attribute at ``start`` (``#[...]``).

    Honours string literals, comments and nested brackets when finding
    the matching ``]``; ``end`` is just past it.
    """
    depth = 1
    i = start + 2
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1 : i + 2]
        if ch == "/" and nxt == "/":
            while i < len(text) and text[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i = _skip_rust_block_comment(text, i)
        elif ch == '"':
            i = _skip_rust_string(text, i)
        elif ch == "[":
            depth += 1
            i += 1
        elif ch == "]":
            depth -= 1
            i += 1
            if depth == 0:
                return text[start + 2 : i - 1], i
        else:
            i += 1
    return text[start + 2 :], len(text)


def _skip_attribute_interlude(text: str, start: int) -> int:
    """Index of the first significant token after ``start``.

    Skips whitespace, comments (including doc comments) and further outer
    attributes between a ``#[wasm_bindgen]`` attribute and its item.
    """
    i = start
    while True:
        while i < len(text) and text[i].isspace():
            i += 1
        if text[i : i + 2] == "//":
            while i < len(text) and text[i] != "\n":
                i += 1
            continue
        if text[i : i + 2] == "/*":
            i = _skip_rust_block_comment(text, i)
            continue
        if text[i : i + 2] == "#[":
            i = _parse_rust_attribute(text, i)[1]
            continue
        return i


def _wasm_bindgen_js_name(content: str) -> str | None:
    """JS-visible name from a ``js_name = "..."`` argument, else None.

    wasm-bindgen exports the function under ``js_name``, not the Rust
    fn name, so the gate must expect a showcase entry / call site for
    the renamed export. Mirrors ``wasmBindgenJsName`` in the Node gate.
    """
    match = re.search(r'\bjs_name\s*=\s*"((?:\\.|[^"\\])*)"', content, re.DOTALL)
    if not match:
        return None
    raw = match.group(1)

    def _replace(m: re.Match) -> str:
        esc = m.group(1)
        if esc.startswith("u{") and esc.endswith("}"):
            return chr(int(esc[2:-1], 16))
        if esc.startswith("x"):
            return chr(int(esc[1:], 16))
        return {"n": "\n", "t": "\t", "r": "\r"}.get(esc, esc)

    unescaped = re.sub(
        r"\\(u\{[0-9a-fA-F]+\}|x[0-9a-fA-F]{2}|.)", _replace, raw, flags=re.DOTALL
    )
    return unescaped or None


def parse_ffi_exports(text: str) -> set[str]:
    """Every ``#[wasm_bindgen]`` function export in Rust source text.

    Named by the JS-visible export name (``js_name`` when present,
    else the Rust fn name). Tolerant of the valid spellings rustc
    accepts: arguments on the attribute
    (``#[wasm_bindgen(js_name = "...")]``, possibly multi-line, with
    other arguments around ``js_name``), doc comments / other
    attributes between the attribute and the ``fn``, and ``pub fn``
    on the same line. Attribute-looking text inside comments or
    string literals is ignored. This mirrors ``parseExports`` in
    ``site/scripts/check-wasm-coverage.mjs`` — the pre-commit gate
    and this static test must agree on the export set, or an export
    could be missed by both.
    """
    names: set[str] = set()
    i = 0
    while i < len(text):
        ch = text[i]
        nxt = text[i + 1 : i + 2]
        if ch == "/" and nxt == "/":
            while i < len(text) and text[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i = _skip_rust_block_comment(text, i)
        elif ch == '"':
            i = _skip_rust_string(text, i)
        elif ch == "#" and nxt == "[":
            content, end = _parse_rust_attribute(text, i)
            path = re.split(r"[\s(=]", content.strip(), maxsplit=1)[0]
            if path != "wasm_bindgen":
                i = end
                continue
            item_start = _skip_attribute_interlude(text, end)
            match = re.match(
                r"pub\s*(?:\(\s*crate\s*\))?\s*(?:const\s+|unsafe\s+|async\s+)?"
                r"fn\s+([A-Za-z_][A-Za-z0-9_]*)",
                text[item_start:],
            )
            if match:
                names.add(_wasm_bindgen_js_name(content) or match.group(1))
                i = item_start + match.end()
            else:
                i = end
        else:
            i += 1
    return names


def ffi_exports() -> set[str]:
    return parse_ffi_exports((ROOT / "src" / "ffi.rs").read_text())


def strip_ts_comments(
    text: str, *, strip_strings: bool = False, strip_template_text: bool = False
) -> str:
    """Comments removed from TS source, template-aware (mirrors the
    ``stripComments`` scanner in ``check-wasm-coverage.mjs``).

    Template *text* is string content, but ``${...}`` interpolations
    are real code — kept (with comments stripped) even when
    ``strip_strings`` blanks literal contents. Nested templates and
    strings/braces inside interpolations are tracked with a frame
    stack, so a genuine ``wasm.foo()`` that lives only inside an
    interpolation counts, while ``.ghost(`` in template text, in a
    quoted string, or in a comment does not.
    """
    out: list[str] = []
    i = 0
    # Frames: ["code", braces, is_interpolation] or ["template", 0, False].
    stack: list[list] = [["code", 0, False]]

    def emit_string(*parts: str) -> None:
        if not strip_strings:
            out.extend(parts)

    def emit_template_text(*parts: str) -> None:
        if not strip_strings and not strip_template_text:
            out.extend(parts)

    while i < len(text):
        frame = stack[-1]
        ch = text[i]
        nxt = text[i + 1 : i + 2]
        if frame[0] == "template":
            if ch == "\\":
                emit_template_text(ch, nxt)
                i += 2
            elif ch == "`":
                emit_template_text(ch)
                stack.pop()
                i += 1
            elif ch == "$" and nxt == "{":
                out.append("${")
                stack.append(["code", 1, True])
                i += 2
            else:
                emit_template_text(ch)
                i += 1
            continue
        # Code frame (top level, or inside a template interpolation).
        if ch == "/" and nxt == "/":
            out.append(" ")
            while i < len(text) and text[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i < len(text) and not (text[i] == "*" and text[i + 1 : i + 2] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            out.append(" ")
        elif ch in ('"', "'"):
            quote = ch
            emit_string(ch)
            i += 1
            while i < len(text) and text[i] != quote and text[i] != "\n":
                if text[i] == "\\":
                    emit_string(text[i], text[i + 1 : i + 2])
                    i += 2
                else:
                    emit_string(text[i])
                    i += 1
            if i < len(text) and text[i] == quote:
                emit_string(text[i])
                i += 1
        elif ch == "`":
            emit_template_text(ch)
            stack.append(["template", 0, False])
            i += 1
        elif ch == "{":
            if frame[2]:
                frame[1] += 1
            out.append(ch)
            i += 1
        elif ch == "}":
            out.append(ch)
            i += 1
            if frame[2]:
                frame[1] -= 1
                if frame[1] == 0:
                    stack.pop()
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_showcase_names(text: str) -> list[str]:
    """Registry ``name: "..."`` literals (template text blanked)."""
    code = strip_ts_comments(text, strip_template_text=True)
    return re.findall(r'name:\s*"([a-z][a-z0-9_]*)"', code)


def find_called_exports(texts) -> set[str]:
    """``.<name>(`` call sites in real code (strings/templates blanked,
    interpolation code kept). Mirrors ``findCalledExports`` in the Node gate."""
    called: set[str] = set()
    for text in texts:
        code = strip_ts_comments(text, strip_strings=True)
        called.update(re.findall(r"\.([A-Za-z_][A-Za-z0-9_]*)\s*\(", code))
    return called


def test_parse_ffi_exports_tolerates_valid_wasm_bindgen_spellings():
    # Mirror of site/scripts/check-wasm-coverage.test.mjs: the export
    # parser must not silently miss valid forms, or the coverage gate
    # could pass while an export is unshowcased.
    cases = [
        ("#[wasm_bindgen]\npub fn plain() {}\n", {"plain"}),
        # js_name is the JS-visible export name, not the Rust fn name:
        # a renamed export is showcased/called as "renamed", and
        # expecting the Rust name would demand a call JS cannot make.
        ('#[wasm_bindgen(js_name = "renamed")] pub fn same_line() {}\n', {"renamed"}),
        (
            '#[wasm_bindgen(\n    js_name = "renamed",\n)]\npub fn multi_line() {}\n',
            {"renamed"},
        ),
        (
            '#[wasm_bindgen(inspectable, js_name = "renamed")] pub fn a() {}\n',
            {"renamed"},
        ),
        (
            '#[wasm_bindgen(js_name="renamed", inspectable)] pub fn b() {}\n',
            {"renamed"},
        ),
        (
            "#[wasm_bindgen]\n/// Doc comment between.\npub fn doc_between() {}\n",
            {"doc_between"},
        ),
        (
            "#[wasm_bindgen]\n// Line comment between.\n#[must_use]\npub fn attr_between() {}\n",
            {"attr_between"},
        ),
        (
            "#[wasm_bindgen]\n/* Block comment. */\n#[allow(clippy::all)]\npub fn block_between() {}\n",
            {"block_between"},
        ),
        (
            "#[must_use]\n#[wasm_bindgen]\npub fn stacked_before() {}\n",
            {"stacked_before"},
        ),
        ("#[inline]\npub fn not_an_export() {}\n", set()),
        ("// #[wasm_bindgen]\n// pub fn commented_out() {}\n", set()),
        ('const S: &str = "#[wasm_bindgen] pub fn in_string()";\n', set()),
    ]
    for text, expected in cases:
        assert parse_ffi_exports(text) == expected, text


def test_ts_stripping_is_template_interpolation_aware():
    # Mirror of the Node gate's scanner: template text is string
    # content, ${...} interpolations are real code.
    assert find_called_exports(["const s = `${wasm.foo()}`;"]) == {"foo"}
    assert find_called_exports(["const s = `a ${`b ${wasm.inner()}`} c`;"]) == {"inner"}
    assert find_called_exports(
        ['const s = `${fn("} ` wasm.ghost()")} ${wasm.real()}`;']
    ) == {"real"}
    assert find_called_exports(["const s = `wasm.ghost()`; wasm.plain();"]) == {"plain"}
    assert find_called_exports(["// wasm.ghost()\nwasm.plain();"]) == {"plain"}
    # Registry names: template text does not count, interpolations do.
    assert parse_showcase_names('const a = `name: "ghost"`;') == []
    assert parse_showcase_names('const b = `x ${ { name: "real" } }`;') == ["real"]


def site_source_texts() -> dict[Path, str]:
    texts = {}
    for path in sorted(SITE.glob("src/**/*.*")):
        if path.suffix not in {".ts", ".tsx"}:
            continue
        if ".test." in path.name or path.name.endswith(".d.ts"):
            continue
        texts[path] = path.read_text()
    return texts


def hook_block(hook_id: str) -> str:
    config = (ROOT / ".pre-commit-config.yaml").read_text()
    headers = list(re.finditer(r"(?m)^\s*- id: (\S+)\s*$", config))
    for index, match in enumerate(headers):
        if match.group(1) == hook_id:
            end = (
                headers[index + 1].start() if index + 1 < len(headers) else len(config)
            )
            return config[match.start() : end]
    raise AssertionError(f"hook not found in pre-commit config: {hook_id}")


def test_site_is_a_vite_react_shadcn_app():
    package = json.loads((SITE / "package.json").read_text())
    assert package["name"] == "time-series-wasm-site"
    deps = {**package.get("dependencies", {}), **package.get("devDependencies", {})}
    for dependency in [
        "vite",
        "@vitejs/plugin-react",
        "react",
        "react-dom",
        "typescript",
        "tailwindcss",
        "recharts",
        "class-variance-authority",
        "clsx",
        "tailwind-merge",
        "lucide-react",
        "@radix-ui/react-slot",
        "@radix-ui/react-select",
        "@radix-ui/react-tabs",
    ]:
        assert dependency in deps, dependency
    for script in ["dev", "build", "test", "typecheck", "check:wasm-coverage"]:
        assert script in package["scripts"], script
    # The lockfile pins the whole install (npm ci in build.sh); the
    # repo-root package.json stays absent (demo/ constraint).
    assert (SITE / "package-lock.json").is_file()
    assert not (ROOT / "package.json").exists()
    vite_config = (SITE / "vite.config.ts").read_text()
    assert 'base: "./"' in vite_config, "relative base for sub-path hosting"
    assert '"dist"' in vite_config or "outDir" in vite_config
    assert "@vitejs/plugin-react" in vite_config
    components = json.loads((SITE / "components.json").read_text())
    assert components["style"] == "new-york"
    assert components["aliases"]["ui"] == "@/components/ui"
    assert components["tailwind"]["css"] == "src/index.css"
    for name in SHADCN_COMPONENTS:
        assert (SITE / "src" / "components" / "ui" / name).is_file(), name
    assert (SITE / "src" / "index.css").is_file()
    assert "@tailwind" in (SITE / "src" / "index.css").read_text()


def test_github_pages_itself_is_not_enabled():
    # Ready to host, not hosted: no workflow and no Pages config.
    assert not (ROOT / ".github" / "workflows").exists()
    assert not (ROOT / ".github").exists()
    for text in [README, SITE_README]:
        assert "site/dist" in text
    assert (
        "not" in SITE_README.lower()
        and "github pages is not set up" in SITE_README.lower()
    )
    # The hostable directory carries the no-Jekyll marker and relative
    # asset paths (index.html references the bundle relatively via the
    # Vite base; the WASM/dataset fetches are `./`-relative in source).
    assert (SITE / "public" / ".nojekyll").is_file()
    app_text = "\n".join(site_source_texts().values())
    assert (
        '"./wasm/time_series_wasm_v3_bg.wasm"' in app_text
        or "./wasm/time_series_wasm_v3_bg.wasm" in app_text
    )
    assert "./data/" in app_text


def test_build_script_produces_the_hostable_dist_directory():
    build = (SITE / "build.sh").read_text()
    assert build.startswith("#!/bin/sh")
    assert build_stat_is_executable()
    for marker in [
        "wasm-pack build --release --locked --target web --out-dir site/public/wasm",
        "node site/scripts/prepare-data.mjs",
        "node site/scripts/check-wasm-coverage.mjs",
        "npm --prefix site ci",
        "npm --prefix site test",
        "npm --prefix site run build",
        "site/dist",
    ]:
        assert marker in build, marker
    # Build output is never committed.
    gitignore = (ROOT / ".gitignore").read_text()
    for entry in ["site/dist/", "site/node_modules/", "site/public/wasm/"]:
        assert entry in gitignore, entry


def build_stat_is_executable() -> bool:
    return bool((SITE / "build.sh").stat().st_mode & stat.S_IXUSR)


def test_prepare_data_uses_the_existing_fixture_datasets():
    prepare = (SITE / "scripts" / "prepare-data.mjs").read_text()
    assert "verification" in prepare and "fixtures" in prepare
    assert "datasets.json" in prepare
    assert "LICENSE" in prepare and "NOTICE" in prepare
    fixture_ids = {
        path.stem for path in (ROOT / "verification" / "fixtures").glob("*.csv")
    }
    app_text = (SITE / "src" / "App.tsx").read_text()
    for fixture_id in fixture_ids:
        assert fixture_id in app_text, fixture_id


def test_every_wasm_export_is_showcased_and_called_from_the_site():
    exports = ffi_exports()
    assert exports == EXPECTED_EXPORTS, sorted(exports ^ EXPECTED_EXPORTS)
    showcase = (SITE / "src" / "lib" / "showcase.ts").read_text()
    names = parse_showcase_names(showcase)
    assert set(names) == EXPECTED_EXPORTS, sorted(set(names) ^ EXPECTED_EXPORTS)
    assert len(names) == len(set(names)), "duplicate showcase entries"
    # Template-aware call detection, mirroring the Node gate: a call
    # that lives only in a comment, a string, or template *text* does
    # not count; one inside a `${...}` interpolation does.
    called = find_called_exports(site_source_texts().values())
    for name in sorted(EXPECTED_EXPORTS):
        assert name in called, name


def test_precommit_auto_builds_and_checks_wasm_coverage():
    coverage = hook_block("site-wasm-coverage")
    assert "entry: node site/scripts/check-wasm-coverage.mjs" in coverage
    assert "stages: [pre-commit]" in coverage
    assert "pass_filenames: false" in coverage
    files_match = re.search(r"(?m)^\s*files:\s*(\S+)\s*$", coverage)
    assert files_match, "site-wasm-coverage has no files filter"
    pattern = files_match.group(1)
    for relevant in ["site/src/lib/showcase.ts", "src/ffi.rs"]:
        assert re.search(pattern, relevant), relevant
    assert not re.search(pattern, "README.md")

    build = hook_block("site-build")
    assert "entry: sh site/build.sh" in build
    assert "stages: [pre-commit]" in build
    assert "pass_filenames: false" in build
    files_match = re.search(r"(?m)^\s*files:\s*(\S+)\s*$", build)
    assert files_match, "site-build has no files filter"
    pattern = files_match.group(1)
    for relevant in ["site/package.json", "site/src/App.tsx", "src/ffi.rs"]:
        assert re.search(pattern, relevant), relevant


def test_drop_in_csv_pipeline_is_wired_to_the_real_exports():
    sources = "\n".join(site_source_texts().values())
    for marker in [
        "parseDroppedCsv",
        "iso_timestamp_to_epoch_ms",
        "sort_series",
        "deduplicate_series",
        "impute_series",
        "interpolate_series",
        "descriptive_stats_series",
        "feature_selection_series",
        "lag_features_series",
    ]:
        assert marker in sources, marker
    # Drag-and-drop plus a file picker both feed the same parser.
    app = (SITE / "src" / "App.tsx").read_text()
    assert "onDrop" in app and 'type="file"' in app


def test_readme_documents_the_site_without_claiming_pages_is_enabled():
    for marker in [
        "GitHub Pages-ready site",
        "./site/build.sh",
        "site/dist",
        "site-wasm-coverage",
        "site-build",
        "node site/scripts/check-wasm-coverage.mjs",
        "npm --prefix site test",
    ]:
        assert marker in README, marker
    assert "site/README.md" in README
