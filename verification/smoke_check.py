"""Smoke check for the Docker ``verify`` target.

Imports the pinned SciPy/statsmodels/scikit-learn verification stack and
checks that the ``wasm-pack`` output copied into the image is present and
non-empty. The full comparison harness lives in
``verification/generate_fixtures.py`` + ``verification/fixtures/`` +
``verification/test_golden_fixtures.py`` and ``src/golden_tests.rs``
(see ``docs/verification-harness.md``); this check proves the Docker
environment and the built artefact are wired together correctly.

Usage:
    python3 verification/smoke_check.py [--pkg PATH]
"""

import argparse
import hashlib
import importlib
import sys
from pathlib import Path

EXPECTED_PACKAGES = [
    "numpy",
    "scipy",
    "pandas",
    "sklearn",
    "statsmodels",
    "matplotlib",
    "pytest",
    "requests",
]


def check_python_stack() -> list[str]:
    versions = []
    for name in EXPECTED_PACKAGES:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "unknown")
        versions.append(f"{name}=={version}")
    return versions


def check_wasm_pkg(pkg_dir: Path) -> list[str]:
    if not pkg_dir.is_dir():
        raise SystemExit(f"WASM package directory not found: {pkg_dir}")
    wasm_files = sorted(pkg_dir.glob("*.wasm"))
    js_files = sorted(pkg_dir.glob("*.js"))
    dts_files = sorted(pkg_dir.glob("*.d.ts"))
    if not wasm_files or not js_files or not dts_files:
        raise SystemExit(
            f"WASM package in {pkg_dir} is incomplete "
            f"(wasm={wasm_files}, js={js_files}, d.ts={dts_files})"
        )
    lines = []
    for path in wasm_files + js_files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{path.name}: {path.stat().st_size} bytes sha256={digest}")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pkg",
        default="/app/pkg",
        help="Directory containing the wasm-pack output (default: /app/pkg)",
    )
    args = parser.parse_args()

    for line in check_python_stack():
        print(line)
    for line in check_wasm_pkg(Path(args.pkg)):
        print(line)
    print("verify smoke check: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
