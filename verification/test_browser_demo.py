"""Static checks for the browser demo (demo/).

These tests need no network, Docker daemon, or browser: they assert
that the demo page is plain dependency-free HTML/CSS/JS served from the
WASM build output, that demo/demo.js wires the real exported API
(analysis, lag feature selection, and prediction) to the bundled
AirPassengers dataset, that invalid input is demonstrated as catchable
errors, that the artefact size is read from the fetched .wasm bytes,
and that the build/serve commands are documented. The demo's pure
logic is additionally exercised by demo/demo.test.mjs under Node's
built-in test runner (run below when Node is available), and the real
browser glue is exercised against the built web package by
demo/demo.web.test.mjs (Node stdlib only, minimal DOM, no network;
wired into the pre-push release-artefact gate, which builds the
package it runs against).
Run with: python3 -m pytest verification/test_browser_demo.py
"""

import csv
import io
import itertools
import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
HTML = (DEMO / "index.html").read_text()
CSS = (DEMO / "styles.css").read_text()
JS = (DEMO / "demo.js").read_text()
BUILD_SH = (DEMO / "build.sh").read_text()
README = (ROOT / "README.md").read_text()

DEMO_ASSETS = ["index.html", "styles.css", "demo.js", "air_passengers.csv"]


def is_web_target_js(text):
    """Whether wasm-pack JS output is the browser (`--target web`) glue.

    wasm-pack 0.15.1 emits the default export in an export list --
    ``export { initSync, __wbg_init as default };`` -- rather than the
    older ``export default __wbg_init;``. The nodejs target instead
    emits CommonJS (``module.exports``), and the bundler target imports
    the ``.wasm`` file itself; neither can be loaded by the browser demo
    harness, so only the ESM web shape counts.
    """
    if "module.exports" in text:
        return False
    if re.search(r"from\s+['\"][^'\"]+_bg\.wasm['\"]", text):
        return False
    return bool(
        re.search(r"export\s*\{[^}]*\b__wbg_init\s+as\s+default\b", text)
        or re.search(r"export\s+default\s+__wbg_init\b", text)
    )


# The three export families the ticket requires end-to-end in a browser.
REQUIRED_EXPORTS = [
    # Analysis.
    "descriptive_stats_series",
    "augmented_dickey_fuller_series",
    # Feature selection (past-only lag matrix, then ranking).
    "lag_features_series",
    "feature_selection_series",
    # Prediction.
    "seasonal_naive_forecast_series",
    "simple_exponential_smoothing_forecast_series",
    "holt_forecast_options_series",
    "holt_winters_forecast_series",
    "ar_forecast_series",
    # Artefact identity.
    "crate_version",
]

REQUIRED_IDS = [
    "demo-status",
    "dataset-summary",
    "chart",
    "demo-controls",
    "feature-method",
    "prediction-model",
    "run-demo",
    "run-invalid",
    "run-error",
    "analysis-body",
    "adf-body",
    "feature-caption",
    "feature-body",
    "forecast-model-name",
    "forecast-body",
    "error-body",
    "crate-version",
    "artifact-size",
    "artifact-sha",
]


def test_demo_files_exist_and_pull_in_no_external_resources():
    for name in DEMO_ASSETS + [
        "build.sh",
        "demo.test.mjs",
        "demo.web.test.mjs",
        "web-glue-harness.mjs",
    ]:
        assert (DEMO / name).is_file(), f"demo/{name} is missing"
    # No framework, CDN, chart library, or any other external fetch: the
    # served page/styles/script/dataset reference no URLs at all (the
    # build script may mention the localhost serve address in a comment,
    # but it fetches nothing external either).
    for name in DEMO_ASSETS + ["demo.web.test.mjs", "web-glue-harness.mjs"]:
        text = (DEMO / name).read_text()
        assert "http://" not in text, name
        assert "https://" not in text, name
    assert "curl" not in BUILD_SH and "wget" not in BUILD_SH
    # The only script the page loads is the local ES module.
    assert HTML.count("<script") == 1
    assert '<script type="module" src="./demo.js"></script>' in HTML
    # Word-boundary match, so e.g. "lineChartSvg" cannot trip "echarts".
    for library in ["chart.js", "d3", "echarts", "plotly", "react", "vue", "jquery"]:
        assert not re.search(rf"\b{re.escape(library)}\b", JS.lower()), library


def test_html_has_landmarks_controls_and_a_noscript_fallback():
    # Landmarks in order (a single-page demo needs no <nav>).
    for landmark in ["<header", "<main", "<footer"]:
        assert landmark in HTML, landmark
    assert "<h1" in HTML and HTML.count("<h1") == 1
    assert "<noscript>" in HTML
    assert 'type="module"' in HTML and 'src="./demo.js"' in HTML
    assert 'href="./styles.css"' in HTML
    # Results land in tables (the no-chart-library data view), and the
    # chart container is distinct from its explanatory caption.
    assert HTML.count("<table") >= 5
    assert 'id="chart"' in HTML


def test_every_dom_id_used_by_demo_js_exists_in_the_html():
    html_ids = set(re.findall(r'id="([^"]+)"', HTML))
    for element_id in REQUIRED_IDS:
        assert element_id in html_ids, element_id
    js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', JS))
    assert js_ids <= html_ids, js_ids - html_ids
    # The method select offers the four documented selection methods; the
    # chosen value is passed straight to feature_selection_series (which
    # validates it), so only the model select needs dispatch keys in JS.
    for method in ["pearson", "spearman", "f_regression", "mutual_info"]:
        assert f'value="{method}"' in HTML, method
    assert 'getElementById("feature-method").value' in JS
    assert 'getElementById("prediction-model").value' in JS
    for model in [
        "holt-winters-additive",
        "holt-winters-multiplicative",
        "seasonal-naive",
        "ar",
        "ses",
        "holt",
    ]:
        assert f'value="{model}"' in HTML, model
        # Dispatch key in FORECAST_MODELS (quoted or bare identifier).
        assert re.search(rf'(?m)^\s*"?{re.escape(model)}"?:\s*\{{', JS), model


def test_demo_js_uses_the_real_exports_inline_svg_and_bigint_timestamps():
    for export in REQUIRED_EXPORTS:
        assert export in JS, export
    # i64 epoch-ms crosses the boundary as bigint, never plain numbers.
    assert "BigInt64Array" in JS
    # The dataset and the WASM bytes are fetched relative to the page
    # (served from the build output), and the artefact size is measured
    # from the fetched bytes rather than hard-coded.
    assert 'fetchChecked("./air_passengers.csv")' in JS
    assert 'fetchChecked("./time_series_wasm_v3_bg.wasm")' in JS
    assert "wasmBytes.byteLength" in JS
    assert "SHA-256" in JS
    # Chart drawn without a library: the page builds an inline SVG string.
    assert "<svg" in JS and "viewBox" in JS
    assert "chart-forecast" in JS


def test_demo_js_demonstrates_catchable_invalid_input():
    # Deliberately invalid calls, each expected to throw from WASM.
    for marker in [
        "empty input",
        "duplicate timestamps",
        "NaN value",
        '"kendall"',
        "horizon 0",
    ]:
        assert marker in JS, marker
    # Caught (not re-thrown to abort the page), with an unexpected success
    # reported rather than silently passing.
    assert 'outcome: "caught"' in JS
    assert "unexpected-success" in JS
    # Stable machine-readable codes are surfaced alongside the messages:
    # parsed from the `[CODE] ` prefix in the pure logic, and given their
    # own column in the invalid-input table.
    assert "extractErrorCode" in JS
    assert "code: extractErrorCode(message)" in JS
    assert "Stable code" in HTML
    assert "EMPTY_INPUT" in (DEMO / "demo.test.mjs").read_text()


def test_bundled_dataset_matches_the_canonical_fixture():
    bundled = (DEMO / "air_passengers.csv").read_bytes()
    canonical = (ROOT / "verification" / "fixtures" / "air_passengers.csv").read_bytes()
    assert bundled == canonical, "demo dataset diverged from the verified fixture"

    rows = list(csv.DictReader(io.StringIO(bundled.decode())))
    assert len(rows) == 144
    timestamps = [int(row["timestamp_ms"]) for row in rows]
    values = [float(row["value"]) for row in rows]
    assert all(b > a for a, b in itertools.pairwise(timestamps))
    assert all(math.isfinite(v) and v > 0 for v in values)

    fixture = json.loads(
        (ROOT / "verification" / "fixtures" / "air_passengers.json").read_text()
    )
    summary = next(
        case["expected"] for case in fixture["cases"] if case["id"] == "summary"
    )
    assert summary["count"] == len(rows)
    assert summary["start_ms"] == timestamps[0]
    assert summary["end_ms"] == timestamps[-1]
    assert summary["min"] == min(values)
    assert summary["max"] == max(values)
    assert summary["mean"] == pytest.approx(sum(values) / len(values), rel=1e-12)


def test_build_script_copies_the_demo_into_the_wasm_output():
    assert "wasm-pack build --release --locked --target web" in BUILD_SH
    for asset in DEMO_ASSETS:
        assert f"demo/{asset}" in BUILD_SH, asset
    assert (
        "cp demo/index.html demo/styles.css demo/demo.js "
        "demo/air_passengers.csv pkg/" in BUILD_SH
    )
    assert BUILD_SH.startswith("#!/bin/sh")
    # Executable bit is part of the documented invocation (./demo/build.sh).
    assert (DEMO / "build.sh").stat().st_mode & 0o111


def test_docker_image_carries_the_demo_in_the_wasm_package():
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "COPY demo ./demo" in dockerfile
    assert (
        "cp demo/index.html demo/styles.css demo/demo.js "
        "demo/air_passengers.csv /out/pkg/" in dockerfile
    )


def test_css_is_responsive_and_keeps_focus_visible():
    assert ":focus-visible" in CSS
    assert "@media" in CSS


def test_readme_documents_how_to_build_serve_and_test_the_demo():
    for snippet in [
        "## Browser demo",
        "./demo/build.sh",
        "python3 -m http.server 8000 --directory pkg",
        "http://localhost:8000/",
        "demo/air_passengers.csv",
        "node --test demo/demo.test.mjs",
        "node --test demo/demo.web.test.mjs",
        "python3 -m pytest verification/test_browser_demo.py",
    ]:
        assert snippet in README, snippet
    # The manual real-browser check is replaced by the offline harness.
    assert "remains the manual real-browser check" not in README
    assert "not exercised by the Node tests" not in JS
    # The artefact size is documented in the recorded shape; the
    # figure itself is measured against the built .wasm by the
    # pre-push release-artefact-check hook, not pinned to a literal
    # here (see verification/test_release_artefact_check.py).
    assert re.search(r"time_series_wasm_v3_bg\.wasm` is \*\*\d[\d,]* bytes\*\*", README)


def test_web_glue_harness_is_offline_stdlib_only_and_wired_into_release_gate():
    harness = (DEMO / "web-glue-harness.mjs").read_text()
    wrapper = (DEMO / "demo.web.test.mjs").read_text()
    # Pinned tooling: Node >= 20 standard library only, no npm/browser
    # downloads, no network at test time.
    for marker in [
        "node:assert/strict",
        "node:crypto",
        "web-glue-harness",
        "time_series_wasm_v3_bg.wasm",
        '"./time_series_wasm_v3_bg.wasm"',
        "SHA-256",
        "unavailable on this origin (see README figure)",
        "no-subtle",
        "fetch-404",
        "Node >= 20",
    ]:
        assert marker in harness, marker
    for banned in ["jsdom", "puppeteer", "playwright", "selenium"]:
        assert banned not in harness.lower(), banned
        assert banned not in wrapper.lower(), banned
    for scenario in ["ready", "no-subtle", "fetch-404"]:
        assert f'runHarness("{scenario}")' in wrapper, scenario
    assert "DEMO_WEB_PKG_DIR" in wrapper
    # The pre-push release gate builds the web package, copies the demo
    # assets into it, and runs exactly this wrapper against it.
    checker = (ROOT / "verification" / "check_release_artefact.py").read_text()
    assert "--test" in checker and "demo/demo.web.test.mjs" in checker
    assert "DEMO_WEB_PKG_DIR" in checker
    assert "copy_demo_assets" in checker


def test_web_target_detection_matches_wasm_pack_output():
    # wasm-pack 0.15.1 web target: default export in an export list.
    assert is_web_target_js(
        "let wasm;\nexport function initSync(module) {}\n"
        "export { initSync, __wbg_init as default };\n"
    )
    # Older wasm-bindgen web output: a literal default export.
    assert is_web_target_js("function __wbg_init() {}\nexport default __wbg_init;\n")
    # nodejs target: CommonJS, no ESM default export for the harness.
    assert not is_web_target_js("let wasm;\nmodule.exports = __wbg_init;\n")
    # bundler target: ESM default export, but it imports the .wasm module.
    assert not is_web_target_js(
        'import * as wasm from "./time_series_wasm_v3_bg.wasm";\n'
        "export { initSync, __wbg_init as default };\n"
    )


def test_web_glue_tests_fail_loudly_without_a_built_web_package(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed; demo web-glue tests need Node >= 20")
    assert node is not None  # pytest.skip raises; keep the narrowing explicit
    env = dict(os.environ)
    env["DEMO_WEB_PKG_DIR"] = str(tmp_path / "no-such-pkg")
    result = subprocess.run(  # noqa: S603 - test runs shutil.which-resolved node with a fixed argv list; no shell
        [node, "--test", "demo/demo.web.test.mjs"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode != 0, result.stdout + result.stderr
    output = result.stdout + result.stderr
    assert "demo/build.sh" in output
    assert "is missing" in output


def test_web_glue_tests_pass_against_a_built_web_package_when_present():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed; demo web-glue tests need Node >= 20")
    assert node is not None  # pytest.skip raises; keep the narrowing explicit
    pkg = ROOT / "pkg"
    web_package_files = [
        "index.html",
        "demo.js",
        "air_passengers.csv",
        "time_series_wasm_v3.js",
        "time_series_wasm_v3_bg.wasm",
    ]
    if not all((pkg / name).is_file() for name in web_package_files):
        pytest.skip(
            "web demo package not built in pkg/ (run ./demo/build.sh); "
            "the pre-push release-artefact-check gate builds a scratch "
            "web package and runs the same harness in the pre-push stage"
        )
    # pkg/ may hold the nodejs-target release build instead: the
    # release-artefact-check hook writes it there for the Node example,
    # and it has no ESM default export for the browser glue to
    # initialise. Only a web-target package is usable here; otherwise
    # skip (the release gate already ran the same harness against its
    # scratch web build).
    if not is_web_target_js(
        (pkg / "time_series_wasm_v3.js").read_text(encoding="utf-8")
    ):
        pytest.skip(
            "pkg/ holds a nodejs/bundler-target release build, not the web "
            "package the browser demo loads (run ./demo/build.sh to rebuild it)"
        )
    result = subprocess.run(  # noqa: S603 - test runs shutil.which-resolved node with a fixed argv list; no shell
        [node, "--test", "demo/demo.web.test.mjs"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "# fail 0" in result.stdout


def test_node_demo_core_tests_pass_when_node_is_available():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed; demo core tests need Node >= 18")
    assert node is not None  # pytest.skip raises; keep the narrowing explicit
    result = subprocess.run(  # noqa: S603 - test runs shutil.which-resolved node with a fixed argv list; no shell
        [node, "--test", "demo/demo.test.mjs"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "# fail 0" in result.stdout
