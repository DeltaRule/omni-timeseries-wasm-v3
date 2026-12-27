"""Static checks for the GitHub Pages site (site/).

These tests need no network, npm install, or browser: they assert
that ``site/`` is a Vite + React + shadcn-style app whose build output
(``site/dist/``) is a self-contained, relative-base directory hosted
on GitHub Pages by the sole GitHub Actions workflow
(``.github/workflows/pages.yml``: builds ``site/dist/`` — gated by
the site tests ``site/build.sh`` runs — and deploys it with the
official Pages actions on pushes to ``main``; it is a hosting
deploy, not a general CI/test pipeline), that the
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
import math
import re
import stat
import tomllib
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
    "kpss_test_series",
    "phillips_perron_series",
    "arch_lm_test_series",
    "garch_volatility_series",
    "gjr_garch_volatility_series",
    "egarch_volatility_series",
    "granger_causality_series",
    "seasonal_decompose_series",
    "stl_decompose_series",
    "mstl_decompose_series",
    "lag_features_series",
    "differenced_series",
    "rolling_features_series",
    "dominant_fft_series",
    "feature_selection_series",
    "multi_series_feature_selection_series",
    "rfe_series",
    "calendar_sine_series",
    "seasonal_naive_forecast_series",
    "simple_exponential_smoothing_forecast_series",
    "holt_forecast_series",
    "holt_winters_forecast_series",
    "ar_forecast_series",
    "theta_forecast_series",
    "forecast_backtest_series",
    "ets_forecast_series",
    "unobserved_components_forecast_series",
    "seasonal_naive_forecast_options_series",
    "simple_exponential_smoothing_forecast_options_series",
    "holt_forecast_options_series",
    "holt_winters_forecast_options_series",
    "ar_forecast_options_series",
    "arima_forecast_series",
    "ar_exog_forecast_series",
    "ar_direct_forecast_series",
    "residual_diagnostics_series",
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
    "rolling_mean_window_series",
    "rolling_std_window_series",
    "rolling_features_window_series",
    "ewma_series",
    "ewma_std_series",
    "lag_lead_features_series",
    "calendar_features_series",
    "scale_matrix_series",
    "one_hot_encode_series",
    "rolling_features_selected_series",
    "rolling_features_window_selected_series",
    "welch_psd_series",
    "spectrogram_series",
    "dominant_windowed_fft_series",
    "lomb_scargle_series",
    "var_fit_series",
    "var_select_order_series",
    "var_forecast_series",
    "var_irf_fevd_series",
    "johansen_cointegration_series",
    "vecm_fit_series",
    "vecm_forecast_series",
    "varmax_fit_series",
    "varmax_forecast_series",
    "zivot_andrews_test_series",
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


def _rust_char_literal_end(text: str, start: int) -> int | None:
    """End of a Rust char literal at ``start`` (``'x'``, ``'"'``), or
    None for a lifetime apostrophe (``'a``). Mirrors
    ``rustCharLiteralEnd`` in the Node gate."""
    match = re.match(r"'(?:\\[\s\S]|[^'\\\n])'", text[start:])
    return start + match.end() if match else None


def _rust_raw_string_end(text: str, start: int) -> int | None:
    """End of a Rust raw string at ``start`` (``r"..."``, ``r#"..."#``,
    ``br"..."``), or None when it does not begin one. Mirrors
    ``rustRawStringEnd`` in the Node gate."""
    i = start
    if i < len(text) and text[i] == "b":
        i += 1
    if i >= len(text) or text[i] != "r":
        return None
    i += 1
    hashes = 0
    while i < len(text) and text[i] == "#":
        hashes += 1
        i += 1
    if i >= len(text) or text[i] != '"':
        return None
    closing = '"' + "#" * hashes
    end = text.find(closing, i + 1)
    return len(text) if end == -1 else end + len(closing)


def _rust_string_literal_end(text: str, start: int) -> int | None:
    """End index when a Rust string/char/raw-string literal starts at
    ``start``, else None. Mirrors ``rustStringLiteralEnd``."""
    ch = text[start]
    if ch == '"':
        return _skip_rust_string(text, start)
    if ch == "'":
        return _rust_char_literal_end(text, start)
    if ch == "r":
        return _rust_raw_string_end(text, start)
    if ch == "b":
        if text[start + 1 : start + 2] == '"':
            return _skip_rust_string(text, start + 1)
        if text[start + 1 : start + 2] == "'":
            return _rust_char_literal_end(text, start + 1)
        if text[start + 1 : start + 2] == "r":
            return _rust_raw_string_end(text, start)
    return None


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
        elif ch in ('"', "'", "r", "b"):
            literal_end = _rust_string_literal_end(text, i)
            i = literal_end if literal_end is not None else i + 1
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
    # Raw-string spellings (`r"foo"`, `r#"foo"#`) included: the \\2
    # backreference requires the same hash count at the closing quote.
    match = re.search(
        r'\bjs_name\s*=\s*(br|r|b)?(#*)"((?:\\.|[^"\\])*)"\2', content, re.DOTALL
    )
    if not match:
        return None
    if match.group(1) and "r" in match.group(1):
        # Raw-string content is literal: no escape processing.
        return match.group(3) or None
    raw = match.group(3)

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
        elif ch in ('"', "'", "r", "b"):
            literal_end = _rust_string_literal_end(text, i)
            i = literal_end if literal_end is not None else i + 1
        elif ch == "#" and nxt == "[":
            content, end = _parse_rust_attribute(text, i)
            path = re.split(r"[\s(=]", content.strip(), maxsplit=1)[0]
            if path != "wasm_bindgen":
                i = end
                continue
            item_start = _skip_attribute_interlude(text, end)
            match = re.match(
                r"pub\s*(?:\(\s*crate\s*\))?\s*(?:(?:const|unsafe|async)\s+)*"
                r'(?:extern\s+"[^"]*"\s+)?(?:(?:const|unsafe|async)\s+)?'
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
    text: str,
    *,
    strip_strings: bool = False,
    strip_template_text: bool = False,
    keep_registry_strings: bool = False,
) -> str:
    """Comments removed from TS source, template-aware (mirrors the
    ``stripComments`` scanner in ``check-wasm-coverage.mjs``).

    Template *text* is string content, but ``${...}`` interpolations
    are real code — kept (with comments stripped) even when
    ``strip_strings`` blanks literal contents. Nested templates and
    strings/braces inside interpolations are tracked with a frame
    stack, so a genuine ``wasm.foo()`` that lives only inside an
    interpolation counts, while ``.ghost(`` in template text, in a
    quoted string, or in a comment does not. Regex literals are
    honoured (a ``/`` where no value can end starts one; after a
    value it is division), and with ``keep_registry_strings`` a
    quoted string is kept verbatim only when it is the value of a
    real-code ``name:`` key — so ``name: "ghost"`` inside a quoted
    string, template, regex or comment never poses as a registry
    entry.
    """
    out: list[str] = []
    i = 0
    # Frames: ["code", braces, is_interpolation], ["template", 0, False],
    # ["jsxText", 0, False] or ["jsxTag", 0, False] (JSX children/tag).
    stack: list[list] = [["code", 0, False]]

    def emit_template_text(*parts: str) -> None:
        if not strip_strings and not strip_template_text:
            out.extend(parts)

    def emit_jsx_text(*parts: str) -> None:
        # JSX text/tag source behaves like template text.
        if not strip_strings and not strip_template_text:
            out.extend(parts)

    # Significant-code tail (for keep_registry_strings) and previous
    # significant token kind (for regex-vs-division), in a mutable
    # cell the nested helpers can update.
    state = {"tail": "", "last": "operator"}
    regex_allowed_keywords = {
        "return",
        "typeof",
        "case",
        "delete",
        "void",
        "in",
        "of",
        "instanceof",
        "new",
        "throw",
        "yield",
        "await",
        "do",
        "else",
    }

    def append_code(part: str) -> None:
        out.append(part)
        state["tail"] = (state["tail"] + part)[-96:]

    def append_placeholder() -> None:
        state["tail"] = (state["tail"] + '""')[-96:]

    def is_ident_start(c: str) -> bool:
        return bool(c) and (c.isalpha() or c in "_$" or ord(c) > 127)

    def is_ident_char(c: str) -> bool:
        return bool(c) and (is_ident_start(c) or c.isdigit())

    def looks_like_generic_params(src: str, start: int) -> bool:
        # `<T,>(...) => ...` / `<T>(...) => ...` are type-parameter
        # lists, not JSX tags (mirrors looksLikeGenericParams).
        j = start + 1
        if j >= len(src) or not is_ident_start(src[j]):
            return False
        while j < len(src) and is_ident_char(src[j]):
            j += 1
        while j < len(src) and src[j].isspace():
            j += 1
        if j < len(src) and src[j] == ",":
            return True
        if j >= len(src) or src[j] != "(":
            return False
        depth = 0
        while j < len(src):
            if src[j] == "(":
                depth += 1
            elif src[j] == ")":
                depth -= 1
                if depth == 0:
                    j += 1
                    break
            elif src[j] in ("\n", ";"):
                return False
            j += 1
        while j < len(src) and src[j].isspace():
            j += 1
        return src.startswith("=>", j)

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
                state["last"] = "value"
                append_placeholder()
            elif ch == "$" and nxt == "{":
                append_code("${")
                state["last"] = "operator"
                stack.append(["code", 1, True])
                i += 2
            else:
                emit_template_text(ch)
                i += 1
            continue
        if frame[0] == "jsxText":
            # Element children are text except `{...}` containers
            # and nested tags; quotes/apostrophes here are characters.
            if ch == "<" and nxt == "/":
                j = i + 2
                while j < len(text) and text[j] != ">":
                    j += 1
                emit_jsx_text(text[i : min(j + 1, len(text))])
                i = j + 1 if j < len(text) else j
                stack.pop()
                state["last"] = "value"
            elif ch == "<" and (is_ident_start(nxt) or nxt == ">"):
                emit_jsx_text(ch)
                stack.append(["jsxTag", 0, False])
                state["last"] = "operator"
                i += 1
            elif ch == "{":
                append_code(ch)
                state["last"] = "operator"
                stack.append(["code", 1, True])
                i += 1
            else:
                emit_jsx_text(ch)
                i += 1
            continue
        if frame[0] == "jsxTag":
            # Inside `< ... >`: names are text, quoted attribute
            # values are strings, `{...}` containers are code.
            if ch in ('"', "'"):
                quote = ch
                j = i + 1
                while j < len(text) and text[j] != quote and text[j] != "\n":
                    j += 2 if text[j] == "\\" else 1
                closed = j < len(text) and text[j] == quote
                if not strip_strings:
                    out.append(text[i : j + 1 if closed else j])
                i = j + 1 if closed else j
                append_placeholder()
            elif ch == "{":
                append_code(ch)
                state["last"] = "operator"
                stack.append(["code", 1, True])
                i += 1
            elif ch == "/" and nxt == ">":
                emit_jsx_text("/>")
                stack.pop()
                state["last"] = "value"
                i += 2
            elif ch == ">":
                emit_jsx_text(ch)
                stack.pop()
                stack.append(["jsxText", 0, False])
                state["last"] = "value"
                i += 1
            else:
                emit_jsx_text(ch)
                i += 1
            continue
        # Code frame (top level, or inside a template interpolation).
        if ch == "/" and nxt == "/":
            append_code(" ")
            while i < len(text) and text[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i < len(text) and not (text[i] == "*" and text[i + 1 : i + 2] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            append_code(" ")
        elif ch == "/" and state["last"] != "value":
            # Regex literal: to the closing `/` outside a character
            # class (escapes honoured), plus trailing flags.
            j = i + 1
            in_class = False
            while j < len(text):
                c = text[j]
                if c == "\\":
                    j += 2
                    continue
                if c == "\n":
                    break
                if c == "[":
                    in_class = True
                elif c == "]":
                    in_class = False
                elif c == "/" and not in_class:
                    j += 1
                    break
                j += 1
            while j < len(text) and text[j].isalpha():
                j += 1
            if not strip_strings:
                out.append(text[i:j])
            i = j
            state["last"] = "value"
            append_placeholder()
        elif ch in ('"', "'"):
            quote = ch
            j = i + 1
            while j < len(text) and text[j] != quote and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            closed = j < len(text) and text[j] == quote
            raw = text[i : j + 1 if closed else j]
            preserve = keep_registry_strings and bool(
                re.search(r"(^|[^A-Za-z0-9_$])name\s*:\s*$", state["tail"])
            )
            if preserve or not strip_strings:
                out.append(raw)
            i = j + 1 if closed else j
            state["last"] = "value"
            append_placeholder()
        elif ch == "`":
            emit_template_text(ch)
            stack.append(["template", 0, False])
            i += 1
            state["last"] = "operator"
        elif (
            ch == "<"
            and state["last"] != "value"
            and (is_ident_start(nxt) or nxt == ">")
            and not looks_like_generic_params(text, i)
        ):
            # JSX element in expression position; a `<` after a
            # value is a comparison / generic list (else branch).
            emit_jsx_text(ch)
            stack.append(["jsxTag", 0, False])
            state["last"] = "operator"
            i += 1
        elif ch == "{":
            if frame[2]:
                frame[1] += 1
            append_code(ch)
            state["last"] = "operator"
            i += 1
        elif ch == "}":
            append_code(ch)
            i += 1
            state["last"] = "value"
            if frame[2]:
                frame[1] -= 1
                if frame[1] == 0:
                    stack.pop()
        elif ch in ("+", "-") and nxt == ch:
            append_code(ch + ch)
            i += 2
            if state["last"] != "value":
                state["last"] = "operator"
        elif is_ident_start(ch):
            j = i + 1
            while j < len(text) and is_ident_char(text[j]):
                j += 1
            word = text[i:j]
            append_code(word)
            state["last"] = "operator" if word in regex_allowed_keywords else "value"
            i = j
        elif ch.isdigit():
            j = i + 1
            while j < len(text) and (text[j].isalnum() or text[j] in "._"):
                j += 1
            append_code(text[i:j])
            state["last"] = "value"
            i = j
        else:
            append_code(ch)
            if ch in (")", "]"):
                state["last"] = "value"
            elif not ch.isspace():
                state["last"] = "operator"
            i += 1
    return "".join(out)


def parse_showcase_names(text: str) -> list[str]:
    """Registry ``name: "..."`` literals: only strings that are the
    value of a real-code ``name:`` key survive stripping (see
    ``keep_registry_strings``)."""
    code = strip_ts_comments(
        text,
        strip_strings=True,
        strip_template_text=True,
        keep_registry_strings=True,
    )
    return re.findall(r"""name:\s*["']([a-z][a-z0-9_]*)["']""", code)


def find_called_exports(texts) -> set[str]:
    """``wasm.<name>(`` call sites on the WASM module receiver in real
    code (strings/templates blanked, interpolation code kept; calls on
    any other receiver do not count). Mirrors ``findCalledExports``
    in the Node gate."""
    called: set[str] = set()
    for text in texts:
        code = strip_ts_comments(text, strip_strings=True)
        called.update(re.findall(r"\bwasm\.([A-Za-z_][A-Za-z0-9_]*)\s*\(", code))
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
        # Raw-string js_name spellings are literal (no unescaping).
        ('#[wasm_bindgen(js_name = r"renamed")] pub fn raw_js() {}\n', {"renamed"}),
        (
            '#[wasm_bindgen(js_name = r#"renamed"#)] pub fn raw_hash_js() {}\n',
            {"renamed"},
        ),
        # Combined fn modifiers and extern "C".
        ("#[wasm_bindgen]\npub async unsafe fn async_unsafe() {}\n", {"async_unsafe"}),
        ('#[wasm_bindgen]\npub extern "C" fn extern_c() {}\n', {"extern_c"}),
        # A '"' char literal / raw string with quotes must not swallow
        # the real export after it (or invent the fake one inside).
        (
            "const C: char = '\"';\n"
            'const S: &str = r#"a "quoted" #[wasm_bindgen] pub fn ghost() {}"#;\n'
            "#[wasm_bindgen]\npub fn real_export() {}\n",
            {"real_export"},
        ),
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
    # Regex literals are string-like; division is not a regex start.
    assert find_called_exports(["const r = /wasm.ghost(/; wasm.foo();"]) == {"foo"}
    assert find_called_exports(["const r = /`/; wasm.foo();"]) == {"foo"}
    assert find_called_exports(['const r = /"/; wasm.foo();']) == {"foo"}
    assert find_called_exports(["const r = /\\//; wasm.foo();"]) == {"foo"}
    assert find_called_exports(["const r = /[/]/; wasm.foo();"]) == {"foo"}
    assert find_called_exports(["const q = a / b / c; wasm.foo();"]) == {"foo"}
    assert find_called_exports(["let i = 0; i++; const q = i / 2; wasm.foo();"]) == {
        "foo"
    }
    assert find_called_exports(
        ["function f() { return /wasm.ghost(/; } wasm.foo();"]
    ) == {"foo"}
    # Registry-looking text inside a quoted string / regex is content.
    assert parse_showcase_names("const a = 'name: \"ghost_single\"';") == []
    assert parse_showcase_names('const b = "name: \\"ghost_double\\"";') == []
    assert parse_showcase_names('const c = /name: "ghost_regex"/;') == []
    assert parse_showcase_names(
        'const a = \'name: "ghost"\';\nexport const X = [{ name: "crate_version" }];'
    ) == ["crate_version"]
    assert parse_showcase_names("export const X = [{ name: 'single_quoted' }];") == [
        "single_quoted"
    ]
    # JSX text is not code (mirrors the Node gate): `.name(` in JSX
    # children is prose, an apostrophe there starts no phantom
    # string, and `{...}` containers / attribute expressions are code.
    assert find_called_exports(["const el = <p>wasm.foo()</p>;"]) == set()
    assert find_called_exports(
        ["const el = <p>don't call wasm.foo() here</p>; wasm.bar();"]
    ) == {"bar"}
    assert find_called_exports(
        [
            'const el = <div title="wasm.ghost()" data-x={wasm.attr()}>'
            "don't {wasm.child()}<span>{wasm.nested()}</span></div>; wasm.after();"
        ]
    ) == {"attr", "child", "nested", "after"}
    assert find_called_exports(["const ok = a < b ? wasm.cond() : wasm.other();"]) == {
        "cond",
        "other",
    }
    assert find_called_exports(["const el = <>wasm.ghost2(){wasm.frag()}</>;"]) == {
        "frag"
    }
    assert parse_showcase_names('const el = <p>name: "ghost_jsx"</p>;') == []
    assert parse_showcase_names('const el = <div>{ { name: "real" } }</div>;') == [
        "real"
    ]
    assert find_called_exports(['const el = <div title="a > b">{wasm.x()}</div>;']) == {
        "x"
    }
    assert find_called_exports(
        ["const el = <p>{/* wasm.ghost() */}text</p>; wasm.y();"]
    ) == {"y"}
    assert find_called_exports(
        ["const el = <div>{items.map((x) => <span>{wasm.z(x)}</span>)}</div>;"]
    ) == {"z"}
    # Only calls on the wasm receiver count (mirrors the Node gate):
    # another receiver's `.name(` — or an identifier merely containing
    # "wasm" — never poses as showcase coverage.
    assert find_called_exports(
        ["other.sort_series(a); notwasm.foo(b); wasm.bar(); ctx.wasm.baz();"]
    ) == {"bar", "baz"}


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


def test_github_pages_workflow_deploys_the_hostable_dist_directory():
    # The sole hosted workflow builds site/dist/ and deploys it to
    # GitHub Pages. It is a hosting/deploy workflow, not a CI/test
    # pipeline: automated test commands are intentionally not run by
    # the workflow or by site/build.sh (test suites remain in the
    # source tree for manual/local runs).
    workflows = ROOT / ".github" / "workflows"
    assert {path.name for path in workflows.iterdir()} == {"pages.yml"}
    workflow = (workflows / "pages.yml").read_text()
    for marker in [
        "push:",
        "branches: [main]",
        "workflow_dispatch:",
        "pages: write",
        "id-token: write",
        "actions/checkout@",
        "actions/setup-node@",
        'node-version: "20"',
        "dtolnay/rust-toolchain@",
        "wasm32-unknown-unknown",
        "jetli/wasm-pack-action@",
        "actions/configure-pages@",
        "./site/build.sh",
        "actions/upload-pages-artifact@",
        "path: site/dist",
        "actions/deploy-pages@",
        "environment:",
        "github-pages",
    ]:
        assert marker in workflow, marker
    # The workflow itself runs no test commands and no general-check
    # commands directly: it only builds and deploys the site.
    for forbidden in [
        "cargo test",
        "cargo clippy",
        "pytest",
        "pre-commit run",
        "npm test",
        "vitest",
        "playwright",
        "wasm-pack test",
        "node --test",
        "test-gated",
    ]:
        assert forbidden not in workflow, forbidden
    # The build script is a build/package script, not a test gate.
    # Automated test suites are intentionally not run by build.sh or CI/CD.
    build = (SITE / "build.sh").read_text()
    build_commands = "\n".join(
        line for line in build.splitlines() if not line.lstrip().startswith("#")
    )
    for forbidden in [
        "npm --prefix site test",
        "npm test",
        "vitest",
        "playwright test",
        "node --test",
    ]:
        assert forbidden not in build_commands, forbidden
    api_ref = (ROOT / "docs" / "api-reference.md").read_text()
    for text in [README, SITE_README, api_ref, workflow, build]:
        assert "runs no test gate" not in text
        assert "runs none of those checks" not in text
        assert "gated by the site tests" not in text
        assert "test-gated" not in text
    for text in [README, SITE_README]:
        assert "site/dist" in text
        assert ".github/workflows/pages.yml" in text
    assert "hosted on github pages" in SITE_README.lower()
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


def test_pages_workflow_toolchain_is_sha_pinned_and_guarded_against_repo_pins():
    # Behavioural/structural workflow check (no PyYAML in the pinned
    # stack, so the workflow is parsed textually — but versions are
    # derived from their source-of-truth files at runtime, so a bump
    # in rust-toolchain.toml/Dockerfile that forgets pages.yml fails
    # here instead of passing on hardcoded strings).
    workflow = (ROOT / ".github" / "workflows" / "pages.yml").read_text()
    # Every action is pinned to a full commit SHA — no floating
    # branch/tag refs such as @master or @v4.
    uses_refs = re.findall(r"(?m)^\s*uses:\s*(\S+)", workflow)
    assert len(uses_refs) == 7, uses_refs
    for ref in uses_refs:
        assert re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+@[0-9a-f]{40}", ref), ref
    assert "dtolnay/rust-toolchain@master" not in workflow
    assert "@master" not in workflow and "@main" not in workflow
    # Versioned runner image, not the floating latest image.
    assert "runs-on: ubuntu-latest" not in workflow
    assert workflow.count("runs-on: ubuntu-24.04") == 2
    # Rust channel: workflow pin must equal rust-toolchain.toml.
    channel = tomllib.loads((ROOT / "rust-toolchain.toml").read_text())["toolchain"][
        "channel"
    ]
    toolchain_match = re.search(r'(?m)^\s*toolchain:\s*"([^"]+)"', workflow)
    assert toolchain_match and toolchain_match.group(1) == channel
    # wasm-pack: workflow pin must equal the Dockerfile ARG pin.
    dockerfile = (ROOT / "Dockerfile").read_text()
    wasm_pack_match = re.search(r"(?m)^ARG WASM_PACK_VERSION=([0-9.]+)$", dockerfile)
    assert wasm_pack_match, "Dockerfile WASM_PACK_VERSION pin not found"
    wasm_pack_version = wasm_pack_match.group(1)
    assert f'version: "v{wasm_pack_version}"' in workflow
    # Node major pinned in setup-node must match the guard's check.
    node_match = re.search(r'(?m)^\s*node-version:\s*"(\d+)"', workflow)
    assert node_match, "setup-node node-version not found"
    node_major = node_match.group(1)
    # The guard step sits between toolchain setup and the build, and
    # asserts every pin above against the installed tools (so drift
    # fails the workflow before anything is built).
    guard_start = workflow.index("- name: Verify pinned toolchain versions")
    guard_block = workflow[guard_start:].split("- name: Build the hostable", 1)[0]
    for marker in [
        f'channel = "{channel}"',
        f"rustc {channel}",
        f"cargo {channel}",
        "wasm32-unknown-unknown",
        f"wasm-pack {wasm_pack_version}",
        f"^v{node_major}\\.",
    ]:
        assert marker in guard_block, marker
    build_index = workflow.index("run: ./site/build.sh")
    assert guard_start < build_index
    # Step order in the build job, and deploy needs build.
    order_markers = [
        "uses: actions/checkout@",
        "uses: actions/setup-node@",
        "uses: dtolnay/rust-toolchain@",
        "uses: jetli/wasm-pack-action@",
        "- name: Verify pinned toolchain versions",
        "run: ./site/build.sh",
        "uses: actions/upload-pages-artifact@",
    ]
    positions = [workflow.index(marker) for marker in order_markers]
    assert positions == sorted(positions), list(
        zip(order_markers, positions, strict=False)
    )
    deploy_block = workflow.split("\n  deploy:", 1)[1]
    assert "needs: build" in deploy_block
    assert "actions/deploy-pages@" in deploy_block


def test_build_script_produces_the_hostable_dist_directory():
    build = (SITE / "build.sh").read_text()
    assert build.startswith("#!/bin/sh")
    assert build_stat_is_executable()
    for marker in [
        "wasm-pack build --release --locked --target web --out-dir site/public/wasm",
        "node site/scripts/prepare-data.mjs",
        "node site/scripts/generate-icons.mjs",
        "node site/scripts/check-wasm-coverage.mjs",
        "node site/scripts/check-manual-forecast-models.mjs",
        "npm --prefix site ci",
        "npm --prefix site run lint",
        "npm --prefix site run build",
        "node site/scripts/check-dist-pwa.mjs",
        "site/dist",
    ]:
        assert marker in build, marker
    # Automated test suites are intentionally not run by the build
    # script or CI/CD gates (they remain in the source tree for manual runs).
    build_commands = "\n".join(
        line for line in build.splitlines() if not line.lstrip().startswith("#")
    )
    for forbidden in [
        "npm --prefix site test",
        "npm test",
        "vitest",
        "playwright test",
        "node --test",
    ]:
        assert forbidden not in build_commands, forbidden
    # The real-WASM smoke suite exists and is skipped (not failed)
    # only when the built package is absent.
    real_wasm = (SITE / "src" / "lib" / "real-wasm.test.ts").read_text()
    assert "runAnalysisBundle" in real_wasm and "runShowcase" in real_wasm
    assert "skipIf" in real_wasm
    assert "public/wasm/time_series_wasm_v3.js" in real_wasm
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

    # The manual-pick gate runs in the same fast stage, is filtered to
    # every input it reads (both pickers and the Rust boundary), and
    # documents its allowlist policy in the hook comment.
    manual = hook_block("site-manual-forecast-models")
    assert "entry: node site/scripts/check-manual-forecast-models.mjs" in manual
    assert "stages: [pre-commit]" in manual
    assert "pass_filenames: false" in manual
    manual_files = re.search(r"(?m)^\s*files:\s*(\S+)\s*$", manual)
    assert manual_files, "site-manual-forecast-models has no files filter"
    manual_pattern = manual_files.group(1)
    for relevant in [
        "site/src/lib/pipeline.ts",
        "site/src/App.tsx",
        "demo/demo.js",
        "demo/index.html",
        "src/ffi.rs",
    ]:
        assert re.search(manual_pattern, relevant), relevant
    assert not re.search(manual_pattern, "README.md")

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


def test_review_fixes_main_landmark_iso_period_zones_and_fresh_deps():
    # Page semantics: the content lives in a <main> landmark.
    app = (SITE / "src" / "App.tsx").read_text()
    assert "<main>" in app and "</main>" in app
    # Load-timing-independent ISO parsing: dropped files await the
    # WASM module and always parse ISO through its export; the CSV
    # parser's own fallback is deterministic UTC, never Date.parse.
    assert "await loadWasmOnce()" in app
    assert "wasm ? (s) => wasm.iso_timestamp_to_epoch_ms(s) : undefined" not in app
    csv_src = (SITE / "src" / "lib" / "csv.ts").read_text()
    assert "Date.parse(" not in csv_src
    # Constant/exact-trend series have no detected seasonal period.
    pipeline_src = (SITE / "src" / "lib" / "pipeline.ts").read_text()
    assert re.search(
        r"export function estimatePeriod\(.*?\)\s*:\s*number \| null",
        pipeline_src,
        re.DOTALL,
    )
    assert "hasDetectableVariation" in pipeline_src
    # tryZones (now in pipeline.ts, shared by bundle + showcase)
    # trials zones until one succeeds; showcase imports it.
    pipeline_src = (SITE / "src" / "lib" / "pipeline.ts").read_text()
    showcase_src = (SITE / "src" / "lib" / "showcase.ts").read_text()
    assert "export function tryZones" in pipeline_src
    assert "tryZones" in showcase_src
    # Dependencies are reinstalled from the lockfile on every build:
    # no "install only if node_modules is missing" stale-tree guard.
    build = (SITE / "build.sh").read_text()
    assert "[ ! -d site/node_modules ]" not in build
    assert "\nnpm --prefix site ci\n" in build


def test_latest_review_fixes_dash_jsx_stale_data_dead_bundle_columns_tables_years():
    # (1) Chart series differ by dash pattern (by index), not colour alone.
    charts = (SITE / "src" / "components" / "Charts.tsx").read_text()
    assert "strokeDasharrayForSeries" in charts
    assert "SERIES_DASH_PATTERNS" in charts
    assert (SITE / "src" / "components" / "Charts.test.tsx").is_file()
    # (2) The coverage scanner (and its Python mirror above) is JSX-aware.
    checker = (SITE / "scripts" / "check-wasm-coverage.mjs").read_text()
    assert "jsxText" in checker and "jsxTag" in checker
    assert "looksLikeGenericParams" in checker
    # (4) prepare-data clears stale generated datasets before copying.
    prepare = (SITE / "scripts" / "prepare-data.mjs").read_text()
    assert "removeStaleDatasets" in prepare and "rmSync" in prepare
    assert (SITE / "scripts" / "prepare-data.test.mjs").is_file()
    # (5) No dead bundle computations the page never renders.
    pipeline = (SITE / "src" / "lib" / "pipeline.ts").read_text()
    for dead in [
        "rollingStd",
        "rollingFeaturesHead",
        "upsampledLinearTimestamps",
        "upsampledNearestTimestamps",
        "resid: raw.slice",
    ]:
        assert dead not in pipeline, dead
    # (6) Multi-column CSVs: an explicit value-column selector
    # threads the chosen column through bundle + showcase.
    app = (SITE / "src" / "App.tsx").read_text()
    analysis_job = (SITE / "src" / "lib" / "runtime" / "analysis-job.ts").read_text()
    showcase_job = (SITE / "src" / "lib" / "runtime" / "showcase-job.ts").read_text()
    assert "Value column to analyse" in app
    # The compute moved into the worker job: it still selects the chosen
    # value column and threads it through the bundle and the showcase.
    assert "selectCleanColumn" in analysis_job
    assert re.search(
        r"selectCleanColumn\(\s*clean,\s*payload\.columnIndex", analysis_job
    )
    assert re.search(r"runAnalysisBundle\(\s*wasm,\s*activeClean,", analysis_job)
    assert re.search(r"makeShowcaseContext\(\s*wasm,\s*payload\.clean", showcase_job)
    assert re.search(r"clean:\s*activeClean", app)
    assert "columnNames" in pipeline and "selectedColumnIndex" in pipeline
    # (7) ACF/PACF/seasonal/downsampled charts have data tables.
    for marker in ["LabelledValuesTable", "SeriesDataTable"]:
        assert marker in app, marker
    # (8) Date labels are component-built (expanded years), never sliced.
    fmt = (SITE / "src" / "lib" / "format.ts").read_text()
    assert "utcDateKeyOf" in fmt and "getUTCFullYear" in fmt
    assert "toISOString().slice" not in fmt
    assert "iso.slice(0, 10)" not in fmt and "iso.slice(11, 16)" not in fmt


def test_latest_review_fixes_acf_stride_dash_race_column_reset_vitest_fixtures():
    app = (SITE / "src" / "App.tsx").read_text()
    showcase = (SITE / "src" / "lib" / "showcase.ts").read_text()
    fmt = (SITE / "src" / "lib" / "format.ts").read_text()
    charts = (SITE / "src" / "components" / "Charts.tsx").read_text()
    dropzone = (SITE / "src" / "lib" / "dropzone.ts").read_text()

    # (1)+(2) ACF/PACF runners handle maxLag 0 (a UI-offered value) by
    # reporting the export's lag-0 value, never a bogus ok/NaN lag-1
    # summary. Exactly ACF and PACF guard the lag-1 summary on maxLag > 0.
    assert "acf[1] ?? Number.NaN" not in showcase
    assert "pacf[1] ?? Number.NaN" not in showcase
    assert "if (maxLag < 1)" not in showcase
    assert "ACF needs at least 2 samples" not in showcase
    assert "PACF needs at least 2 samples" not in showcase
    assert showcase.count("maxLag > 0 && acf[1] === undefined") == 1
    assert showcase.count("maxLag > 0 && pacf[1] === undefined") == 1
    assert "lag-0 ACF = " in showcase
    assert "lag-0 PACF = " in showcase

    # (3)+(4) One shared ceil-stride helper caps points and always
    # includes the final point; both chart builders use it (no floor
    # stride remains in showcase or App).
    assert "export function stridedIndices(" in fmt
    assert "Math.ceil((count - 1) / (cap - 1))" in fmt
    assert "stridedIndices(values.length, MAX_CHART_POINTS)" in showcase
    assert "stridedIndices(values.length, MAX_CHART_POINTS)" in app
    assert "Math.floor(values.length / MAX_CHART_POINTS)" not in showcase
    assert "Math.floor(values.length / MAX_CHART_POINTS)" not in app

    # (5) A dashed primary has its own pattern, distinct from the
    # pattern series index 1 receives.
    assert "DASHED_PRIMARY_PATTERN" in charts
    dashed_primary = re.search(r'DASHED_PRIMARY_PATTERN\s*=\s*"([^"]+)"', charts)
    assert dashed_primary, "dashed-primary pattern is defined"
    listed = re.search(r"SERIES_DASH_PATTERNS[^=]*=\s*\[([^\]]*)\]", charts)
    assert listed and dashed_primary.group(1) not in listed.group(1)
    assert "return DASHED_PRIMARY_PATTERN;" in charts

    # (6) handleFile is sequenced: every await is followed by a
    # staleness check before publishing state/errors.
    assert "createLatestRequestTracker" in app
    assert "fileRequestTracker.begin()" in app
    assert "isCurrent(token: number)" in dropzone
    assert "fileRequestTracker.isCurrent(requestToken)" in app
    assert app.count("if (isStale())") >= 4

    # (7) The value-column selection resets synchronously at both
    # setParsed call sites; no passive [parsed] effect remains.
    assert (
        "useEffect(() => {\n    setSelectedColumnIndex(null);\n  }, [parsed])"
        not in app
    )
    assert app.count("setSelectedColumnIndex(null);") == 2
    handle_file_section = app.split("const handleFile", 1)[1].split(
        "// Intercept file drags", 1
    )[0]
    assert "setSelectedColumnIndex(null);" in handle_file_section

    # (8) vitest is on a patched release (>= 4.1.12: the tinypool and
    # @vitest/mocker advisories fixed; also Node-20 compatible, unlike
    # vitest 5 which needs Node >= 22) and the lockfile agrees, with
    # react-is pinned explicitly (recharts peer auto-install was the
    # only reason it existed in the old tree).
    package = json.loads((SITE / "package.json").read_text())
    vitest_spec = package["devDependencies"]["vitest"]
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", vitest_spec)
    assert match and tuple(int(p) for p in match.groups()) >= (4, 1, 12), vitest_spec
    assert "react-is" in package["dependencies"]
    lock = json.loads((SITE / "package-lock.json").read_text())
    locked_vitest = lock["packages"]["node_modules/vitest"]["version"]
    parts = tuple(int(p) for p in locked_vitest.split("."))
    assert parts >= (4, 1, 12), locked_vitest
    assert "node_modules/tinypool" not in lock["packages"]

    # (9) The site-build pre-commit hook also triggers on fixture
    # changes (prepare-data copies them into the hostable output).
    build = hook_block("site-build")
    pattern_match = re.search(r"(?m)^\s*files:\s*(\S+)\s*$", build)
    assert pattern_match, "site-build has no files filter"
    pattern = pattern_match.group(1)
    for relevant in [
        "verification/fixtures/air_passengers.csv",
        "verification/fixtures/air_passengers.json",
    ]:
        assert re.search(pattern, relevant), relevant


def test_latest_review_fixes_zero_forecast_csv_zones_receiver_sort_noscript():
    csv_src = (SITE / "src" / "lib" / "csv.ts").read_text()
    pipeline = (SITE / "src" / "lib" / "pipeline.ts").read_text()
    showcase = (SITE / "src" / "lib" / "showcase.ts").read_text()
    app = (SITE / "src" / "App.tsx").read_text()
    checker = (SITE / "scripts" / "check-wasm-coverage.mjs").read_text()

    # (1) Zero-containing series still forecast + score: the
    # [ZERO_ACTUAL_VALUE] shift retry and nullable MAPE live in the
    # pipeline (and its real-WASM regression test names sunspots).
    assert "ZERO_ACTUAL_VALUE" in pipeline
    assert "callForecastWithZeroActualShift" in pipeline
    assert "zeroActualShift" in pipeline
    assert "mape: number | null" in pipeline
    assert "callForecastWithZeroActualShift" in showcase
    real_wasm = (SITE / "src" / "lib" / "real-wasm.test.ts").read_text()
    assert "zero-containing sunspots" in real_wasm
    assert "NON_POSITIVE_VALUE" in real_wasm

    # (2) Drop-in CSV: delimiter sniffing (; / tab), whole-text
    # tokenizing for quoted multiline fields, ignored text columns.
    assert "detectCsvDelimiter" in csv_src
    assert "tokenizeCsvRecords" in csv_src
    assert '";"' in csv_src and "\\t" in csv_src
    assert "ignoredColumns" in csv_src
    assert "DECIMAL_COMMA" in csv_src
    csv_test = (SITE / "src" / "lib" / "csv.test.ts").read_text()
    for marker in [
        "semicolon-delimited",
        "tab-delimited",
        "quoted multiline",
        "extra text column",
    ]:
        assert marker in csv_test, marker

    # (3) Calendar zones are trialled (UTC first, first success wins)
    # in both the bundle and the showcase; the bundle reports zones.
    assert "export function tryZones" in pipeline
    assert "hasRegularGridInAnyZone" in pipeline
    assert "frequencyZone" in pipeline and "inferredGridZone" in pipeline
    assert '"America/New_York"' in pipeline
    assert "tryZones" in showcase and "hasRegularGridInAnyZone" in showcase
    assert "frequencyZone" in app

    # (4) The coverage gate (Node checker here; the Python mirror is
    # exercised above) counts only `wasm.<name>(` receiver calls.
    assert r"\bwasm\.(" in checker
    assert "ctx.wasm" in checker

    # (5) cleanSeries uses the sort_series result (no discarded
    # `void wasmSorted`) and verifies element-for-element.
    assert "void wasmSorted" not in pipeline
    assert "sameValues" in pipeline
    assert "stable-sorted axis" in pipeline

    # (6) index.html explains the no-JavaScript case.
    index_html = (SITE / "index.html").read_text()
    assert "<noscript" in index_html
    assert "JavaScript is required" in index_html


def test_latest_review_fixes_lag_labels_decimal_comma_timestamps_shared_sequencing_missing_filled_by():
    csv_src = (SITE / "src" / "lib" / "csv.ts").read_text()
    pipeline = (SITE / "src" / "lib" / "pipeline.ts").read_text()
    showcase = (SITE / "src" / "lib" / "showcase.ts").read_text()
    app = (SITE / "src" / "App.tsx").read_text()
    dropzone = (SITE / "src" / "lib" / "dropzone.ts").read_text()

    # (1)+(2) ACF/PACF descriptions derive their lag range from the
    # returned array (App lagSectionLabel) or say "up to lag 20"
    # (showcase blurbs); no hardcoded 0..20 / 0…20 range remains.
    assert "export function lagRangeLabel" in app
    assert "export function lagSectionLabel" in app
    assert "lagSectionLabel(bundle.acf)" in app
    assert "lagSectionLabel(bundle.pacf)" in app
    assert "lags 0…20" not in app
    assert "at observation lags 0..20" not in showcase
    assert "at observation lags 0 up to lag 20" in showcase
    assert showcase.count("up to lag 20") == 2
    assert showcase.count("up to lag 12") == 2
    assert '"lags 0 up to lag 20"' in app

    # (3) lag_features head is limited to min(3, rows) rows and
    # labels only min(3, maxLag) lags.
    assert "const shownRows = Math.min(3, rows);" in showcase
    assert "const shownLags = Math.min(3, maxLag);" in showcase
    assert "first ${shownRows} row(s) (${lagLabel})" in showcase

    # (4) Decimal-comma fractional epoch-seconds timestamps: the
    # delimiter is threaded through parseTimestampCell and the
    # headerless-scale helper, and normalization happens before the
    # decimal parse.
    timestamp_fn = csv_src.split("function parseTimestampCell(", 1)[1].split(
        "function headerlessTimestampScale(", 1
    )[0]
    assert 'delimiter = ","' in timestamp_fn
    assert "normalizeDecimalComma(text, delimiter)" in timestamp_fn
    assert "parseDecimalTimestampToMs(normalizedText" in timestamp_fn
    assert (
        "parseTimestampCell(timestampText, 0, false, isoToEpochMs, delimiter)"
        in csv_src
    )
    assert "isoToEpochMs,\n        delimiter," in csv_src
    csv_test = (SITE / "src" / "lib" / "csv.test.ts").read_text()
    assert "decimal-comma fractional epoch-seconds" in csv_test
    assert "1700000000,5" in csv_test

    # (5) The bundled loader shares fileRequestTracker with
    # handleFile: the selector handler begins/stashes a token and
    # the loader effect consumes, rechecks, and finishes it, so a
    # bundled selection supersedes an in-flight drop (and vice
    # versa). peek/finish let an automated load avoid superseding
    # a drop begun while WASM was loading.
    assert "pendingBundledSelectionRef" in app
    assert "bundledLoadTokenRef" in app
    bundled_section = app.split("// Load the selected bundled dataset", 1)[1].split(
        "const cleanOutcome", 1
    )[0]
    assert "fileRequestTracker.peek()" in bundled_section
    assert "fileRequestTracker.begin()" in bundled_section
    assert "fileRequestTracker.isCurrent(requestToken)" in bundled_section
    assert "fileRequestTracker.finish(requestToken)" in bundled_section
    selector_section = app.split("onValueChange={(value) => {", 1)[1].split("}}", 1)[0]
    # The dataset selector is the first onValueChange; its handler
    # must begin the shared token before setting the dataset key.
    assert "fileRequestTracker.begin()" in selector_section
    assert "pendingBundledSelectionRef.current" in selector_section
    assert "peek(): number" in dropzone
    assert "finish(token: number): void" in dropzone

    # (6) missingFilledBy collects distinct methods across columns
    # instead of overwriting per column.
    assert "missingFilledByMethods" in pipeline
    assert "missingFilledByMethods.add(result.filledBy)" in pipeline
    assert '[...missingFilledByMethods].join(", ")' in pipeline
    assert "missingFilledBy = result.filledBy" not in pipeline
    pipeline_test = (SITE / "src" / "lib" / "pipeline.test.ts").read_text()
    assert "every distinct missing-fill method" in pipeline_test
    app_test = (SITE / "src" / "App.chart.test.tsx").read_text()
    assert "lagRangeLabel" in app_test
    showcase_test = (SITE / "src" / "lib" / "showcase.test.ts").read_text()
    assert "lag-features summary shows only" in showcase_test


def test_latest_review_fixes_upsample_endpoint_unterminated_quote_sniffing_headerless_and_all_missing():
    csv_src = (SITE / "src" / "lib" / "csv.ts").read_text()
    pipeline = (SITE / "src" / "lib" / "pipeline.ts").read_text()
    showcase = (SITE / "src" / "lib" / "showcase.ts").read_text()

    # (1)+(2) Upsample grids are half-open in the WASM API
    # (`grid_start + k*step < grid_end`): the bundle and both
    # showcase runners pass the i64-guarded exclusive end
    # (last + 1) instead of `last`, which dropped the endpoint.
    assert "export function exclusiveEndAfterMs(lastMs: bigint): bigint" in pipeline
    assert "lastMs >= I64_MAX_MS ? I64_MAX_MS : lastMs + 1n" in pipeline
    assert "exclusiveEndAfterMs(last)" in pipeline
    assert "upsampleGridEnd," in pipeline
    assert "        first,\n        last,\n        upsampleStep" not in pipeline
    assert "exclusiveEndAfterMs," in showcase
    assert showcase.count("exclusiveEndAfterMs(last)") == 2
    pipeline_test = (SITE / "src" / "lib" / "pipeline.test.ts").read_text()
    assert "last+1 as the exclusive upsample grid end" in pipeline_test
    assert "exclusiveEndAfterMs(i64Max)" in pipeline_test
    showcase_test = (SITE / "src" / "lib" / "showcase.test.ts").read_text()
    assert "pass last+1 as the exclusive grid end" in showcase_test
    real_wasm = (SITE / "src" / "lib" / "real-wasm.test.ts").read_text()
    assert "upsample grids include the final observed point" in real_wasm
    assert "directExcluded" in real_wasm and "directIncluded" in real_wasm

    # (3) An unterminated quoted field at EOF is an error naming
    # the record's start line (tokenizer and line splitter alike),
    # never a silently swallowed remainder.
    assert "unterminated quoted field" in csv_src
    assert "CSV line ${recordLine}: unterminated quoted field" in csv_src
    csv_test = (SITE / "src" / "lib" / "csv.test.ts").read_text()
    assert "unterminated quoted field at EOF" in csv_test

    # (4) Delimiter sniffing does not count digit,digit decimal
    # commas as separators, so headerless semicolon+decimal-comma
    # files sniff as `;` (and a fractional headerless timestamp
    # reads as fractional seconds, magnitude-guarded).
    assert "countDelimiterOutsideQuotes" in csv_src
    assert "skipDecimalCommas" in csv_src
    assert "prevIsDigit && nextIsDigit" in csv_src
    assert "export function detectCsvDelimiter" in csv_src
    assert "sniffs semicolon/tab delimiters in headerless decimal-comma" in csv_test
    assert "1700000000,5;1,5" in csv_test
    assert "headerlessTimestampScale" in csv_src
    assert "Math.abs(numeric) >= 1e11" in csv_src
    # The adjusted-count winner is parseability-checked across
    # sampled lines in the contested (decimal-comma) case, so a
    # comma file with a semicolon in a text field is not stolen.
    assert "parseableFirstFields" in csv_src
    assert "modalWidth" in csv_src
    assert "must not steal a genuine comma" in csv_test

    # (5) Headerless detection keys off the timestamp cell alone:
    # a text placeholder value in row 1 is data (then strict /
    # ignored-column handling deals with it), not a dropped header.
    assert "firstCells.slice(1)" not in csv_src
    assert (
        "treats a headerless first row as data when only its timestamp cell parses"
        in csv_test
    )

    # (6) An all-missing column is a cleaning error, never a
    # fabricated zero-filled series; zero-fill remains only for
    # holes around finite observed samples.
    assert "no finite observed sample" in pipeline
    assert "Number.isFinite(value)" in pipeline
    assert (
        "refuses an all-missing column instead of fabricating a zero series"
        in pipeline_test
    )
    assert "an all-missing column is a cleaning error against real WASM" in real_wasm
    assert "parser probes (unterminated quote" in real_wasm


def test_readme_documents_the_site_and_its_pages_hosting():
    for marker in [
        "## GitHub Pages site",
        "./site/build.sh",
        "site/dist",
        ".github/workflows/pages.yml",
        "site-wasm-coverage",
        "site-manual-forecast-models",
        "site-build",
        "node site/scripts/check-wasm-coverage.mjs",
        "node site/scripts/check-manual-forecast-models.mjs",
        "sh site/build.sh",
    ]:
        assert marker in README, marker
    assert "site/README.md" in README


def test_auto_mode_runs_nan_removal_then_features_then_prediction():
    # Auto mode (ticket: upload one CSV, analyse completely, everything
    # automatic): the pure pipeline module exists, is wired into App,
    # and executes clean -> features -> forecast in that order.
    auto = (SITE / "src" / "lib" / "auto-pipeline.ts").read_text()
    for marker in [
        "export function runAutoPipeline(",
        "export function runAutoPipelineFromParsed(",
        "export function consensusRanking(",
        "export function pickBestForecast(",
        "export function rankForecastCandidates(",
        "export function resolveHeadlineForecast(",
        "export function resolveHeadlineBestLag(",
        "export function resolveHeadlineAdf(",
        "export function buildPipelineSteps(",
        "export function analysisBundleReuseFromAuto(",
        "export function autoFeatureMethodsForLength(",
        "cleanSeries(wasm, parsed)",
        "runFeatureRanking(wasm, timestamps, values, method)",
        "runForecastModel(wasm, model, timestamps, values, period)",
        "FORECAST_MODEL_KEYS.map(",
        "NaN removal & cleaning",
        "2 · NaN removal & cleaning",
        "4 · Feature selection",
        "5 · Prediction",
    ]:
        assert marker in auto, marker
    # Held-out and training RMSEs are never ranked in one pool: the
    # old mixed-key fallback is gone from both auto-pipeline and App,
    # and the leaderboard ordering comes from the shared ranker.
    for mixed in [
        "testMetrics?.rmse ?? outcome.trainMetrics.rmse",
        "testMetrics?.rmse ??\n                                  candidate.outcome.value.trainMetrics.rmse",
    ]:
        assert mixed not in auto, mixed
    app_text = (SITE / "src" / "App.tsx").read_text()
    assert ".sort((a, b) => a.score - b.score)" not in app_text
    assert "value.testMetrics?.rmse ??" not in app_text
    # Inside runAutoPipeline the feature stage runs before prediction:
    # the runFeatureRanking call textually precedes the forecast map,
    # and both precede nothing that cleans (cleaning is stage 1,
    # derived from the already-cleaned series / FromParsed wrapper).
    assert auto.index(
        "runFeatureRanking(wasm, timestamps, values, method)"
    ) < auto.index("runForecastModel(wasm, model, timestamps, values, period)")
    # The stage list is emitted clean -> analyse -> features -> forecast.
    stages_start = auto.index('id: "clean"', auto.index("clean,\n    period,"))
    stages_block = auto[stages_start : auto.index("],", stages_start)]
    assert stages_block.index("analyseStage") < stages_block.index("featuresStage")
    assert stages_block.index("featuresStage") < stages_block.index("forecastStage")
    # An all-missing column skips every later stage (no invented data).
    assert "skipped — ${reason}" in auto
    assert 'skippedStages("clean", "cleaning failed")' in auto

    app = (SITE / "src" / "App.tsx").read_text()
    analysis_job = (SITE / "src" / "lib" / "runtime" / "analysis-job.ts").read_text()
    # The auto pipeline call and bundle reuse now live in the worker job;
    # the UI markers below stay in App.tsx.
    wiring = app + "\n" + analysis_job
    for marker in [
        "runAutoPipeline(wasm, activeClean",
        "Auto — do everything for me",
        "Automatic pipeline — one CSV, complete analysis",
        "Feature selection — auto consensus",
        "Prediction — automatically picked best model",
        "auto-selected best",
        'disabled={mode === "auto"}',
        # Behavioural wiring (the logic itself is unit-tested below):
        "buildPipelineSteps({",
        "<PipelineStepsList steps={pipelineSteps} />",
        "resolveHeadlineForecast(",
        "resolveHeadlineBestLag(",
        "resolveHeadlineAdf(",
        "rankForecastCandidates(autoResult.forecastCandidates)",
        "analysisBundleReuseFromAuto(",
    ]:
        assert marker in wiring, marker
    # Headline auto metrics never fall back to the manual model: the
    # old cross-mode ?? chains are gone.
    for fallback in [
        "autoBestForecast?.testMetrics ??",
        'forecastSection?.status === "ok" ? forecastSection.value.testMetrics',
    ]:
        assert fallback not in app, fallback

    # The stub suite proves the call order + consensus/best picks; the
    # real-WASM suite proves the same against the built package.
    auto_test = (SITE / "src" / "lib" / "auto-pipeline.test.ts").read_text()
    for marker in [
        "cleans/fills missing first, then feature-selects, then forecasts",
        "picks the consensus lag and the best held-out model",
        "all-missing column as a cleaning error",
        "never ranks training RMSE against held-out RMSE",
        "rankForecastCandidates orders held-out pool",
        "reports analyse as error naming ADF when descriptive ok but ADF fails",
        "headline resolvers are mode-exclusive",
        "buildPipelineSteps faithfulness",
        "runs descriptive/ADF/period-estimate/pearson once and HW-additive as auto's train+refit pair across auto+bundle",
    ]:
        assert marker in auto_test, marker
    app_test = (SITE / "src" / "App.chart.test.tsx").read_text()
    for marker in ["PipelineStepsList", "renderToStaticMarkup", "Needs attention"]:
        assert marker in app_test, marker
    real_wasm = (SITE / "src" / "lib" / "real-wasm.test.ts").read_text()
    assert "runAutoPipelineFromParsed" in real_wasm
    assert "rankForecastCandidates" in real_wasm

    # Multivariate auto path (external + internal features): relevance
    # selection, a hard future-exog requirement with an explanation, an
    # overlay of every method, and the same path exercised on the hourly
    # weather fixture against the real WASM package.
    multivariate = (SITE / "src" / "lib" / "multivariate.ts").read_text()
    for marker in [
        "export function selectMultivariateFeatures(",
        "export function planFutureExog(",
        "export function buildTrainingExog(",
        "export function buildFutureExog(",
        "export function runMultivariateModels(",
        "export function runMultivariatePipeline(",
        "Future values are required for exogenous column(s)",
        "never silently dropped",
        'arima: "ARIMAX (ARIMA with exogenous features)"',
        "varx:",
    ]:
        assert marker in multivariate, marker
    assert "runMultivariatePipeline(wasm, clean" in auto
    assert "futureRows: options.futureRows ?? null" in auto
    assert "MultivariateAutoCard" in app
    assert "onApplyFutureRows" in app
    multivariate_test = (SITE / "src" / "lib" / "multivariate.test.ts").read_text()
    for marker in [
        "blocks external features without future rows",
        "is ready with future rows carrying every selected external column",
        "hourly weather performance / work budget",
        "744-row hourly weather run bounded",
        "drops a near-duplicate candidate",
    ]:
        assert marker in multivariate_test, marker
    assert "multivariate stage in auto mode" in auto_test
    assert "multivariate auto path" in real_wasm


def test_results_placeholder_distinguishes_loading_failed_and_ready():
    # Regression: the fallback card branched only on `wasm`, so a
    # failed load read "Loading WebAssembly…" forever, contradicting
    # the header's failed-load status. Loading/failed/ready are now
    # distinct via resultsPlaceholderMessage (error precedence,
    # mirroring the header), and the skeleton no longer claims
    # aria-busy after a failure.
    app = (SITE / "src" / "App.tsx").read_text()
    assert "export function resultsPlaceholderMessage(" in app
    assert "resultsPlaceholderMessage(wasm !== null, wasmError)" in app
    for message in [
        "WebAssembly failed to load — choose or drop a CSV file above to retry loading it.",
        "Load or drop a dataset above to run the analysis.",
        "Loading WebAssembly…",
    ]:
        assert message in app, message
    assert "!wasmError && (!wasm || !parsed)" in app
    app_test = (SITE / "src" / "App.chart.test.tsx").read_text()
    assert "resultsPlaceholderMessage(false, null)" in app_test
    assert 'resultsPlaceholderMessage(false, "HTTP 404")' in app_test
    assert "resultsPlaceholderMessage(true, null)" in app_test


def test_latest_review_fixes_readme_mutual_info_threshold_adf_lag_and_mode_label():
    # (1) site/README mutual-info threshold: derived from the WASM
    # pair-visit budget (pipeline.ts constants) exactly as
    # AUTO_MUTUAL_INFO_MAX_SAMPLES derives it in auto-pipeline.ts —
    # not a hardcoded round number that can drift (the stale
    # "<= 2,000 samples" claim, where 1838..2000 always failed).
    pipeline_src = (SITE / "src" / "lib" / "pipeline.ts").read_text()
    budget_match = re.search(
        r"MAX_MUTUAL_INFO_PAIR_VISITS\s*=\s*([0-9_]+)", pipeline_src
    )
    lag_match = re.search(r"MAX_FEATURE_LAG\s*=\s*([0-9_]+)", pipeline_src)
    assert budget_match and lag_match
    budget = int(budget_match.group(1).replace("_", ""))
    max_lag = int(lag_match.group(1).replace("_", ""))
    expected = math.isqrt(budget // max_lag) + max_lag
    assert expected == 1837, expected
    assert f"≤ {expected:,} samples" in SITE_README
    assert "≤ 2,000 samples" not in SITE_README
    assert "AUTO_MUTUAL_INFO_MAX_SAMPLES" in SITE_README
    auto_src = (SITE / "src" / "lib" / "auto-pipeline.ts").read_text()
    definition = auto_src.split("AUTO_MUTUAL_INFO_MAX_SAMPLES =", 1)[1].split(";", 1)[0]
    assert "MAX_MUTUAL_INFO_PAIR_VISITS" in definition
    assert "MAX_FEATURE_LAG" in definition
    assert definition.count("MAX_FEATURE_LAG") >= 2

    # (2) ADF-lag contract (behavioural coverage in the Vitest
    # suites): a failed ADF labels the largest valid lag in auto,
    # in reuse, and in the bundle alike — never auto-only null.
    for marker in [
        "labels a failed ADF with the largest valid lag in auto, headline, reuse and bundle alike",
        "an ok ADF reuse supplies the lag actually used",
    ]:
        assert marker in (SITE / "src" / "lib" / "auto-pipeline.test.ts").read_text(), (
            marker
        )
    for marker in [
        "falls back to the largest valid ADF lag for a reused failed ADF",
        "honours a reused ok ADF lag below the largest valid lag",
    ]:
        assert marker in (SITE / "src" / "lib" / "pipeline.test.ts").read_text(), marker
    assert "adfLagForLength(values.length)" in auto_src

    # (3) Analysis-mode label is associated with its group: the
    # visible label carries the id, the group points at it with
    # aria-labelledby, and neither the orphan <Label> nor the
    # duplicate aria-label remains.
    app = (SITE / "src" / "App.tsx").read_text()
    assert '<Label id="analysis-mode-label">Analysis mode</Label>' in app
    assert 'aria-labelledby="analysis-mode-label"' in app
    assert "<Label>Analysis mode</Label>" not in app
    assert 'aria-label="Analysis mode"' not in app


def test_help_center_documents_every_export_and_major_control_offline():
    # The docs framework is part of the page, not just a library:
    # HelpCenter renders the tutorials/docs/gallery, RunTracePanel shows
    # what ran, and the advanced settings are progressive disclosure.
    app = (SITE / "src" / "App.tsx").read_text()
    for marker in [
        "<HelpCenter",
        "<RunTracePanel groups={runTraceGroups}",
        'id="advanced-settings"',
        "buildRunTrace({",
    ]:
        assert marker in app, marker

    docs_path = SITE / "src" / "lib" / "docs.ts"
    docs = docs_path.read_text()
    # Everything is bundled: no fetch in the docs module, so search and
    # navigation work offline on GitHub Pages.
    assert "fetch(" not in docs
    # One generated entry per live export, from the same registry the
    # coverage gate enforces.
    assert "SHOWCASE.map(exportEntry)" in docs
    # Every major control has a docs entry AND an InfoTip at its use site.
    match = re.search(
        r"export const MAJOR_CONTROL_IDS = \[(.*?)\] as const", docs, re.DOTALL
    )
    assert match, "MAJOR_CONTROL_IDS not found"
    control_ids = re.findall(r'"([^"]+)"', match.group(1))
    assert len(control_ids) >= 10
    all_sources = "\n".join(site_source_texts().values())
    for control_id in control_ids:
        assert f'controlId: "{control_id}"' in docs, control_id
        assert f'controlId="{control_id}"' in all_sources, control_id

    # The gallery and tutorials are wired with one-click actions.
    for marker in [
        "EXAMPLE_DATASETS",
        "onSelectDataset",
        "TUTORIALS",
        "onTutorialAction",
    ]:
        assert marker in all_sources, marker
    tutorials = (SITE / "src" / "lib" / "tutorials.ts").read_text()
    for tutorial_id in [
        "auto",
        "manual-exog",
        "chain-builder",
        "configuration-sharing",
    ]:
        assert f'id: "{tutorial_id}"' in tutorials, tutorial_id
