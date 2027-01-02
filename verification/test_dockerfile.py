"""Static checks for the pinned multi-stage Dockerfile.

These tests need no Docker daemon: they assert that every base image is
pinned by tag and digest, the stage/target layout is as documented, the
runtime stage is non-root and toolchain-free, the Python verification
stack is fully pinned, and the Rust toolchain files agree with the
Dockerfile. Run with:  python3 -m pytest verification/test_dockerfile.py
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = (ROOT / "Dockerfile").read_text()
STAGES = re.findall(r"(?m)^FROM\s+\S+\s+AS\s+(\S+)\s*$", DOCKERFILE)
FROM_LINES = re.findall(r"(?m)^FROM\s+(\S+)\s+AS\s+(\S+)\s*$", DOCKERFILE)


def stage_body(name: str) -> str:
    """Dockerfile text from the stage's FROM line to the next FROM (or EOF)."""
    match = re.search(rf"(?m)^FROM\s+\S+\s+AS\s+{name}\s*$", DOCKERFILE)
    assert match, f"stage {name} not found"
    rest = DOCKERFILE[match.start() :]
    nxt = re.search(r"(?m)^FROM\s+", rest[len(match.group(0)) :])
    return rest if nxt is None else rest[: len(match.group(0)) + nxt.start()]


def test_stages_exist_and_runtime_is_default():
    assert STAGES == ["wasm-builder", "python-verify", "verify", "runtime"]


def test_every_base_image_is_pinned_by_tag_and_digest():
    assert FROM_LINES, "no FROM stages parsed"
    for image, _stage in FROM_LINES:
        if image in STAGES:
            continue  # FROM <earlier-stage>: internal reference, already pinned
        assert ":latest" not in image
        assert "@sha256:" in image, f"unpinned base image: {image}"
        name_tag, digest = image.rsplit("@sha256:", 1)
        assert ":" in name_tag.rsplit("/", 1)[-1], f"missing version tag: {image}"
        assert re.fullmatch(r"[0-9a-f]{64}", digest), f"bad digest: {image}"


def test_wasm_builder_stage_builds_release_artefact_with_locked_deps():
    body = stage_body("wasm-builder")
    assert "WASM_PACK_VERSION=0.15.1" in body
    assert "cargo install --locked wasm-pack" in body
    assert "cargo fetch --locked --target wasm32-unknown-unknown" in body
    assert "wasm-pack build --release --locked --target web" in body
    assert "COPY Cargo.toml Cargo.lock ./" in body


def test_rust_toolchain_file_matches_dockerfile_rust_version():
    rust_image = next(img for img, stage in FROM_LINES if stage == "wasm-builder")
    rust_match = re.search(r"rust:([0-9.]+)-", rust_image)
    assert rust_match, f"no rust:<version>- tag in wasm-builder image {rust_image!r}"
    version = rust_match.group(1)
    toolchain = (ROOT / "rust-toolchain.toml").read_text()
    assert f'channel = "{version}"' in toolchain
    assert "wasm32-unknown-unknown" in toolchain


def test_wasm_bindgen_version_in_cargo_toml_matches_lockfile():
    cargo_toml = (ROOT / "Cargo.toml").read_text()
    pinned_match = re.search(
        r'(?m)^wasm-bindgen = \{ version = "=([0-9.]+)", optional = true \}', cargo_toml
    )
    assert pinned_match, "no pinned wasm-bindgen version in Cargo.toml"
    pinned = pinned_match.group(1)
    lock = (ROOT / "Cargo.lock").read_text()
    assert f'name = "wasm-bindgen"\nversion = "{pinned}"' in lock


def test_verify_stage_is_separate_from_runtime_and_runs_smoke_check():
    verify = stage_body("verify")
    assert "COPY --from=wasm-builder" in verify
    assert "verification/smoke_check.py" in verify
    assert '"--pkg", "/app/pkg"' in verify

    python_verify = stage_body("python-verify")
    assert "requirements-verification.txt" in python_verify
    assert '"pip==25.1.1"' in python_verify


def test_runtime_stage_is_minimal_and_non_root():
    body = stage_body("runtime")
    assert "apt-get install" not in body
    assert "COPY --from=wasm-builder" in body
    assert "--uid 10001" in body
    assert re.search(r"(?m)^USER appuser$", body)
    assert "USER root" not in body


def test_python_verification_requirements_are_fully_pinned():
    lines = [
        line.strip()
        for line in (ROOT / "requirements-verification.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert lines, "no requirements parsed"
    for line in lines:
        assert re.fullmatch(r"[A-Za-z0-9_.-]+==[0-9][A-Za-z0-9.+!]*", line), line
    direct = {
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
        "statsmodels",
        "matplotlib",
        "requests",
        "pytest",
    }
    pinned = {line.split("==")[0].lower() for line in lines}
    assert direct <= pinned


def test_dockerignore_excludes_build_context_noise():
    ignored = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert {".git", "target", "pkg", ".omni"} <= ignored
