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


def ffi_exports() -> set[str]:
    text = (ROOT / "src" / "ffi.rs").read_text()
    return set(re.findall(r"#\[wasm_bindgen\]\s*\npub fn (\w+)", text))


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
    names = re.findall(r'name:\s*"([a-z][a-z0-9_]*)"', showcase)
    assert set(names) == EXPECTED_EXPORTS, sorted(set(names) ^ EXPECTED_EXPORTS)
    assert len(names) == len(set(names)), "duplicate showcase entries"
    sources = site_source_texts()
    joined = "\n".join(sources.values())
    for name in sorted(EXPECTED_EXPORTS):
        assert re.search(rf"\.{re.escape(name)}\s*\(", joined), name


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
