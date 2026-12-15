"""Gate the release WASM artefacts in the local pre-push stage.

This is the entry point of the ``release-artefact-check`` pre-commit
hook (stage ``pre-push`` in ``.pre-commit-config.yaml``); it is a
local-only check, not CI. It exercises the artefacts that actually
ship (the release packages in ``pkg/`` and in the Docker image), which
the debug ``wasm-pack test --node`` hook alone cannot catch
release-only or JS-glue regressions in:

    wasm-pack build --release --locked --target nodejs --out-dir pkg
    node examples/node_placeholder.cjs
    wasm-pack build --release --locked --target web --out-dir <tmpdir>
    node --test demo/demo.web.test.mjs   (against that scratch web pkg)

It then measures the ``.wasm`` output of *both* release builds and
compares each file's size and SHA-256 against the values recorded in
``README.md`` ("Release artefact size") and ``DOCKER.md`` (the same
record). The recorded values are parsed from the documents rather
than hard-coded here, so the documents are the single record.

The web build is also *executed*, not just measured: the demo assets
are copied into the scratch web package (the same copy
``demo/build.sh`` makes) and ``demo/demo.web.test.mjs`` runs the real
``demo.js`` browser glue against it in Node with a minimal DOM and no
network (see ``demo/web-glue-harness.mjs``), so web-target loader and
glue regressions (init signature, byte fetching, artefact-size/SHA
display, rendered tables, submit/click handlers) fail this gate
instead of needing a manual real-browser check.

When the artefact legitimately changes (a code, dependency, or pin
change), this check fails and prints the measured size/SHA-256:
re-record those measured values in *both* ``README.md`` and
``DOCKER.md`` in the same change -- the same update-in-the-same-change
workflow as the generated parity report
(``cargo test --locked generate_parity_report``) -- and re-run this
check. The web and nodejs release binaries are expected to be
identical, so both must match the one recorded value.

Requires ``wasm-pack`` (pinned 0.15.1, see README) and Node >= 20 on
``PATH`` (the web-glue harness is stdlib-only); both are already
required by the other pre-push hooks.

Usage:
    python3 verification/check_release_artefact.py [--root PATH]
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

WASM_NAME = "time_series_wasm_v3_bg.wasm"

# The static demo files demo/build.sh (and the Dockerfile) copy next to
# the generated web package so pkg/ is servable as-is. The release gate
# makes the same copy into its scratch web package before executing
# the demo glue against it.
DEMO_ASSETS = ("index.html", "styles.css", "demo.js", "air_passengers.csv")

# README.md/DOCKER.md record the artefact as:
#   `time_series_wasm_v3_bg.wasm` is **<N,NNN> bytes** (SHA-256 `<hex>`)
# possibly wrapped across lines. Every such mention (README repeats
# the size in the browser-demo section) must agree on one value.
SIZE_RE = re.compile(r"time_series_wasm_v3_bg\.wasm`?\s+is\s+\*\*([\d,]+)\s+bytes\*\*")
SHA_RE = re.compile(r"SHA-256\s*`([0-9a-f]{64})`")

RE_RECORD_HINT = (
    "re-record the measured size/SHA-256 in both README.md and "
    "DOCKER.md in the same change (the same update-in-the-same-change "
    "workflow as the generated parity report), then re-run "
    "`python3 verification/check_release_artefact.py`"
)


class RecordedArtefact(NamedTuple):
    size: int
    sha256: str


class CheckFailure(RuntimeError):
    """A step of the release-artefact check failed."""


class ArtefactMismatch(CheckFailure):
    """A built .wasm differs from the recorded size/SHA-256."""


def _recorded_values(label: str, text: str) -> tuple[int, str]:
    sizes = {int(match.group(1).replace(",", "")) for match in SIZE_RE.finditer(text)}
    if not sizes:
        raise CheckFailure(
            f"{label}: no recorded artefact size found "
            f"(expected ``time_series_wasm_v3_bg.wasm`` is **<N,NNN> bytes**)"
        )
    if len(sizes) > 1:
        raise CheckFailure(
            f"{label}: conflicting recorded artefact sizes {sorted(sizes)}; "
            f"record one size everywhere and {RE_RECORD_HINT}"
        )
    shas = {match.group(1) for match in SHA_RE.finditer(text)}
    if not shas:
        raise CheckFailure(
            f"{label}: no recorded artefact SHA-256 found "
            "(expected `(SHA-256 `<64 hex digits>`)`)"
        )
    if len(shas) > 1:
        raise CheckFailure(
            f"{label}: conflicting recorded artefact SHA-256 values; "
            f"record one hash everywhere and {RE_RECORD_HINT}"
        )
    return sizes.pop(), shas.pop()


def parse_recorded_artefact(readme_text: str, docker_text: str) -> RecordedArtefact:
    """The single artefact size/SHA-256 recorded in README + DOCKER.md."""
    readme = _recorded_values("README.md", readme_text)
    docker = _recorded_values("DOCKER.md", docker_text)
    if readme != docker:
        raise CheckFailure(
            "README.md and DOCKER.md disagree on the recorded release "
            f"artefact: README.md records {readme[0]:,} bytes / "
            f"SHA-256 {readme[1]}, DOCKER.md records {docker[0]:,} bytes / "
            f"SHA-256 {docker[1]}; make both documents record the same "
            f"measured values and {RE_RECORD_HINT}"
        )
    return RecordedArtefact(size=readme[0], sha256=readme[1])


def recorded_artefact_from_docs(root: Path) -> RecordedArtefact:
    """Parse the recorded artefact from ``README.md``/``DOCKER.md``."""
    texts = []
    for name in ("README.md", "DOCKER.md"):
        path = root / name
        if not path.is_file():
            raise CheckFailure(f"{name} not found under {root}")
        texts.append(path.read_text())
    return parse_recorded_artefact(*texts)


def measure_wasm(path: Path) -> tuple[int, str]:
    """(size in bytes, SHA-256 hex) of the .wasm at ``path``."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def verify_wasm(path: Path, recorded: RecordedArtefact, label: str) -> tuple[int, str]:
    """Check one built .wasm against the recorded size/SHA-256."""
    if not path.is_file():
        raise ArtefactMismatch(
            f"{label}: expected WASM artefact {path} was not built; "
            "the release build must produce it before it can be checked"
        )
    size, sha256 = measure_wasm(path)
    differences = []
    if size != recorded.size:
        differences.append(
            f"size is {size:,} bytes (recorded: {recorded.size:,} bytes)"
        )
    if sha256 != recorded.sha256:
        differences.append(f"SHA-256 is {sha256} (recorded: {recorded.sha256})")
    if differences:
        raise ArtefactMismatch(
            f"{label} {WASM_NAME} mismatch: {'; '.join(differences)}; {RE_RECORD_HINT}"
        )
    return size, sha256


def require_tool(name: str, hint: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise CheckFailure(
            f"{name} not found on PATH ({hint}); it is required by the "
            "pre-push release-artefact-check hook (see README.md "
            "'Pre-commit (local only)')"
        )
    return path


def run_command(
    command: list[str],
    root: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    print(f"+ {' '.join(command)}", flush=True)
    try:
        return subprocess.run(  # noqa: S603 - callers build argv lists from require_tool-resolved wasm-pack/node; no shell
            command, cwd=root, check=False, text=True, capture_output=True, env=env
        )
    except OSError as exc:
        raise CheckFailure(f"could not run {' '.join(command)}: {exc}") from exc


def run_checked(
    command: list[str],
    root: Path,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    result = run_command(command, root, env=env)
    # Echo both streams either way: on failure they are the
    # diagnostic, and wasm-pack's progress lines (stderr) are useful
    # context on success too.
    if result.stdout:
        print(result.stdout, end="" if result.stdout.endswith("\n") else "\n")
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode != 0:
        raise CheckFailure(
            f"{' '.join(command)} failed with exit code {result.returncode} "
            f"(ran in {root})"
        )
    return result


def require_package_files(pkg_dir: Path, label: str) -> None:
    """The JS glue + types wasm-pack generated must actually be present.

    Building successfully already implies generation, so this guards
    against a build that produces only a bare .wasm (e.g. a future
    output-dir/target mishap) passing the size check with no usable
    JS package beside it.
    """
    for name in ("time_series_wasm_v3.js", "time_series_wasm_v3.d.ts"):
        if not (pkg_dir / name).is_file():
            raise CheckFailure(
                f"{label}: expected generated file {pkg_dir / name} is "
                "missing; the release build must produce the full "
                "wasm-pack JS package, not just the .wasm"
            )


def copy_demo_assets(root: Path, web_out_dir: Path) -> None:
    """Copy the static demo into a built web package (as demo/build.sh).

    Mirrors the copy in ``demo/build.sh`` and the ``Dockerfile`` so the
    scratch package the glue harness executes is the package that
    ships, licence files included.
    """
    sources = [(root / "demo" / name, name) for name in DEMO_ASSETS]
    sources += [(root / name, name) for name in ("LICENSE", "NOTICE")]
    for source, name in sources:
        if not source.is_file():
            raise CheckFailure(
                f"demo asset {source} is missing; the release gate copies "
                "demo/index.html, demo/styles.css, demo/demo.js and "
                "demo/air_passengers.csv (plus LICENSE/NOTICE) into the "
                "web package so the browser glue can execute against it"
            )
        shutil.copyfile(source, web_out_dir / name)


def run_demo_web_glue_tests(root: Path, web_out_dir: Path, node: str) -> None:
    """Execute demo.js's browser glue against the scratch web package.

    ``node --test demo/demo.web.test.mjs`` spawns
    ``demo/web-glue-harness.mjs`` per scenario (ready, no-SubtleCrypto,
    fetch-404) with ``DEMO_WEB_PKG_DIR`` pointing at the web build
    above: real wasm-bindgen web loader, fetched-bytes init, rendered
    tables, and submit/click handlers, offline and with no browser.
    """
    copy_demo_assets(root, web_out_dir)
    env = dict(os.environ)
    env["DEMO_WEB_PKG_DIR"] = str(web_out_dir)
    run_checked([node, "--test", "demo/demo.web.test.mjs"], root, env=env)


def check_release_artefact(root: Path) -> RecordedArtefact:
    """Build both release packages, run JS checks, verify sizes."""
    wasm_pack = require_tool(
        "wasm-pack",
        "install the pinned wasm-pack 0.15.1 (see README.md Quickstart)",
    )
    node = require_tool("node", "install Node.js (see README.md Quickstart)")

    recorded = recorded_artefact_from_docs(root)
    print(
        f"recorded release artefact (README.md/DOCKER.md): "
        f"{recorded.size:,} bytes, SHA-256 {recorded.sha256}"
    )

    # The nodejs package must land in pkg/: examples/node_placeholder.cjs
    # require()s ../pkg/time_series_wasm_v3.js relative to examples/.
    run_checked(
        [
            wasm_pack,
            "build",
            "--release",
            "--locked",
            "--target",
            "nodejs",
            "--out-dir",
            "pkg",
        ],
        root,
    )

    node_result = run_checked([node, "examples/node_placeholder.cjs"], root)
    if "node_placeholder: OK" not in node_result.stdout:
        raise CheckFailure(
            "node examples/node_placeholder.cjs exited 0 but did not "
            "print 'node_placeholder: OK'; the end-to-end JS check "
            "must run to completion against the release nodejs package"
        )

    # Build the web package (what Docker/the browser demo ship) into a
    # scratch directory so it does not clobber the nodejs pkg/ above.
    with tempfile.TemporaryDirectory(prefix="time-series-wasm-web-") as tmp:
        web_out_dir = Path(tmp) / "pkg"
        run_checked(
            [
                wasm_pack,
                "build",
                "--release",
                "--locked",
                "--target",
                "web",
                "--out-dir",
                str(web_out_dir),
            ],
            root,
        )
        require_package_files(root / "pkg", "--target nodejs release build")
        require_package_files(web_out_dir, "--target web release build")
        verify_wasm(root / "pkg" / WASM_NAME, recorded, "--target nodejs release build")
        verify_wasm(web_out_dir / WASM_NAME, recorded, "--target web release build")
        # Execute the web package (not just measure it): the real demo
        # glue must load it from fetched bytes and render every table.
        run_demo_web_glue_tests(root, web_out_dir, node)

    print(
        f"release artefact check: OK ({WASM_NAME} from both release "
        f"builds is {recorded.size:,} bytes, SHA-256 {recorded.sha256}; "
        "node examples/node_placeholder.cjs printed "
        "'node_placeholder: OK'; demo web glue harness passed against "
        "the web build)"
    )
    return recorded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help=(
            "Repository root holding README.md/DOCKER.md "
            "(default: the parent of verification/)"
        ),
    )
    args = parser.parse_args()
    try:
        check_release_artefact(args.root)
    except CheckFailure as exc:
        print(f"release artefact check: FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
