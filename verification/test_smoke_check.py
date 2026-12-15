"""Offline checks for the Docker ``verify`` smoke check.

``verification/smoke_check.py`` is the ``verify`` image's default
CMD (``Dockerfile``): it proves the pinned Python verification
stack imports and the ``wasm-pack`` output copied into the image
is present. Its failure branches -- a missing package directory,
an incomplete package (no ``.wasm``/``.js``/``.d.ts``), and a stack
package that fails to import -- are exactly the paths that must
fail loudly in Docker, so they are exercised here with the import
boundary stubbed (no real SciPy/statsmodels imports, no network)
and a synthetic package directory under ``tmp_path``. Run with:
python3 -m pytest verification/test_smoke_check.py
"""

import hashlib
import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = ROOT / "verification" / "smoke_check.py"


def load_smoke_check():
    spec = importlib.util.spec_from_file_location("smoke_check", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


smoke = load_smoke_check()


def _stub_stack(monkeypatch, versions):
    """Stub ``importlib.import_module`` in the smoke check.

    ``versions`` maps package name to its ``__version__`` (or
    ``None`` for a module with no ``__version__`` attribute); a
    value that is an exception instance is raised instead.
    """

    def fake_import(name):
        value = versions[name]
        if isinstance(value, BaseException):
            raise value
        module = types.ModuleType(name)
        if value is not None:
            # ModuleType has no declared __version__ attribute; set
            # it in the stub module's namespace directly.
            module.__dict__["__version__"] = value
        return module

    monkeypatch.setattr(smoke.importlib, "import_module", fake_import)


def _all_versions(**overrides):
    versions = {name: "1.0" for name in smoke.EXPECTED_PACKAGES}
    versions.update(overrides)
    return versions


def _make_pkg(tmp_path, wasm=("app.wasm",), js=("app.js",), dts=("app.d.ts",)):
    pkg = tmp_path / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    for name in wasm:
        (pkg / name).write_bytes(b"\x00asm\x01\x00\x00\x00")
    for name in js:
        (pkg / name).write_text("// glue\n")
    for name in dts:
        (pkg / name).write_text("// types\n")
    return pkg


def test_expected_packages_are_the_pinned_verify_stack():
    # The Docker verify CMD imports exactly the pinned stack in
    # requirements-verification.txt (import names, not dist names).
    assert smoke.EXPECTED_PACKAGES == [
        "numpy",
        "scipy",
        "pandas",
        "sklearn",
        "statsmodels",
        "matplotlib",
        "pytest",
        "requests",
    ]


def test_check_python_stack_reports_each_package_version(monkeypatch):
    _stub_stack(monkeypatch, _all_versions(numpy="2.5.5", scipy="1.18.1"))
    assert smoke.check_python_stack() == [
        "numpy==2.5.5",
        "scipy==1.18.1",
        "pandas==1.0",
        "sklearn==1.0",
        "statsmodels==1.0",
        "matplotlib==1.0",
        "pytest==1.0",
        "requests==1.0",
    ]


def test_check_python_stack_reports_unknown_without_version(monkeypatch):
    _stub_stack(monkeypatch, _all_versions(requests=None))
    versions = smoke.check_python_stack()
    assert versions[-1] == "requests==unknown"
    assert len(versions) == len(smoke.EXPECTED_PACKAGES)


def test_check_python_stack_propagates_an_import_failure(monkeypatch):
    failure = ModuleNotFoundError("No module named 'scipy'")
    _stub_stack(monkeypatch, _all_versions(scipy=failure))
    with pytest.raises(ModuleNotFoundError, match="No module named 'scipy'"):
        smoke.check_python_stack()


def test_check_wasm_pkg_missing_directory_fails(tmp_path):
    missing = tmp_path / "no-such-pkg"
    with pytest.raises(SystemExit, match="WASM package directory not found") as exc:
        smoke.check_wasm_pkg(missing)
    assert str(missing) in str(exc.value)


def test_check_wasm_pkg_a_file_is_not_a_directory(tmp_path):
    a_file = tmp_path / "pkg"
    a_file.write_text("not a directory\n")
    with pytest.raises(SystemExit, match="not found"):
        smoke.check_wasm_pkg(a_file)


@pytest.mark.parametrize(
    "wasm,js,dts",
    [
        ((), ("app.js",), ("app.d.ts",)),  # no .wasm
        (("app.wasm",), (), ("app.d.ts",)),  # no .js
        (("app.wasm",), ("app.js",), ()),  # no .d.ts
        ((), (), ()),  # empty directory
    ],
)
def test_check_wasm_pkg_incomplete_package_fails(tmp_path, wasm, js, dts):
    pkg = _make_pkg(tmp_path, wasm=wasm, js=js, dts=dts)
    with pytest.raises(SystemExit, match="incomplete") as exc:
        smoke.check_wasm_pkg(pkg)
    message = str(exc.value)
    assert str(pkg) in message
    assert "wasm=" in message and "js=" in message and "d.ts=" in message


def test_check_wasm_pkg_reports_size_and_sha256_for_wasm_and_js(tmp_path):
    pkg = _make_pkg(
        tmp_path,
        wasm=("app.wasm", "extra.wasm"),
        js=("app.js",),
        dts=("app.d.ts", "extra.d.ts"),
    )
    lines = smoke.check_wasm_pkg(pkg)
    # Hash/size lines cover the .wasm and .js files (sorted); the
    # .d.ts presence is required but .d.ts files are not hashed.
    names = [line.split(":")[0] for line in lines]
    assert names == ["app.wasm", "extra.wasm", "app.js"]
    for path in (pkg / "app.wasm", pkg / "extra.wasm", pkg / "app.js"):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = f"{path.name}: {path.stat().st_size} bytes sha256={digest}"
        assert expected in lines
    assert all(".d.ts" not in line for line in lines)


def test_main_prints_stack_and_package_then_ok(monkeypatch, tmp_path, capsys):
    _stub_stack(monkeypatch, _all_versions(numpy="2.5.5"))
    pkg = _make_pkg(tmp_path)
    monkeypatch.setattr(sys, "argv", ["smoke_check.py", "--pkg", str(pkg)])
    assert smoke.main() == 0
    out = capsys.readouterr().out
    assert "numpy==2.5.5" in out
    assert "app.wasm: " in out and "sha256=" in out
    assert out.rstrip().endswith("verify smoke check: OK")


def test_main_propagates_a_missing_package_failure(monkeypatch, tmp_path):
    _stub_stack(monkeypatch, _all_versions())
    monkeypatch.setattr(
        sys, "argv", ["smoke_check.py", "--pkg", str(tmp_path / "absent")]
    )
    with pytest.raises(SystemExit, match="not found"):
        smoke.main()


def test_main_propagates_a_stack_import_failure(monkeypatch, tmp_path):
    _stub_stack(
        monkeypatch,
        _all_versions(pandas=ImportError("broken pandas install")),
    )
    pkg = _make_pkg(tmp_path)
    monkeypatch.setattr(sys, "argv", ["smoke_check.py", "--pkg", str(pkg)])
    with pytest.raises(ImportError, match="broken pandas install"):
        smoke.main()


def test_smoke_check_runs_as_a_script_for_help():
    # The __main__ entry point (the Docker CMD shape) at least
    # starts and advertises --pkg; the full run stays in Docker,
    # where the real stack and package exist.
    result = subprocess.run(  # noqa: S603 - test runs sys.executable on the harness script with a fixed argv list; no shell
        [sys.executable, str(SCRIPT_PATH), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--pkg" in result.stdout
