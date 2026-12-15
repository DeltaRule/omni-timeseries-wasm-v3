"""Static checks for crate licence metadata and dataset NOTICE.

These tests need no Rust/WASM toolchain and no network: they assert
that ``Cargo.toml`` declares a licence and the canonical repository
(the metadata ``wasm-pack`` warns about when missing), that the
``LICENSE`` file carries the licence text matching the declared SPDX
expression, that ``NOTICE`` attributes every bundled dataset with
the source, citation, and licence copied exactly from its fixture
manifest in ``verification/fixtures/*.json``, that the README/rustdoc
document the split between the crate licence and the dataset terms,
and that ``LICENSE``/``NOTICE`` travel with the redistributed
``pkg/`` package (``demo/build.sh`` and the Docker image).

Run with:  python3 -m pytest verification/test_licence_metadata.py
"""

import json
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "Cargo.toml"
LICENSE = ROOT / "LICENSE"
NOTICE = ROOT / "NOTICE"
README_MD = ROOT / "README.md"
DOCKER_MD = ROOT / "DOCKER.md"
DOCKERFILE = ROOT / "Dockerfile"
BUILD_SH = ROOT / "demo" / "build.sh"
LIB_RS = ROOT / "src" / "lib.rs"
API_REFERENCE = ROOT / "docs" / "api-reference.md"
DOCKERIGNORE = ROOT / ".dockerignore"
FIXTURES_DIR = ROOT / "verification" / "fixtures"

EXPECTED_REPOSITORY = "https://github.com/DeltaRule/omni-timeseries-wasm-v3"
EXPECTED_FIXTURE_IDS = {
    "air_passengers",
    "mauna_loa_co2",
    "sunspots",
    "synthetic_seeded",
    "calendar_dst_business_day",
}

MIT_MARKERS = [
    "MIT License",
    "Permission is hereby granted, free of charge",
    "The above copyright notice and this permission notice shall be "
    "included in all copies or substantial portions of the Software",
    'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND',
]

APACHE_MARKERS = [
    "Apache License",
    "Version 2.0, January 2004",
    "TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION",
]

# Licence file(s) that must carry the text for each supported SPDX
# expression. To change the crate licence, update Cargo.toml, the
# licence file(s), README/NOTICE, and this mapping in the same change.
LICENCE_FILES = {
    "MIT": [("LICENSE", MIT_MARKERS)],
    "Apache-2.0": [("LICENSE", APACHE_MARKERS)],
    "MIT OR Apache-2.0": [
        ("LICENSE-MIT", MIT_MARKERS),
        ("LICENSE-APACHE", APACHE_MARKERS),
    ],
}


def collapsed(path: Path) -> str:
    assert path.is_file(), f"{path.relative_to(ROOT)} is missing"
    # Collapse line wraps so phrase checks do not depend on wrapping.
    return " ".join(path.read_text().split())


def cargo_package() -> dict:
    with CARGO_TOML.open("rb") as handle:
        return tomllib.load(handle)["package"]


def normalize_repository(url: str) -> str:
    normalized = url.strip().rstrip("/")
    if normalized.endswith(".git"):
        normalized = normalized[: -len(".git")]
    return normalized


def test_cargo_declares_licence_and_repository():
    package = cargo_package()
    licence = package.get("license")
    assert isinstance(licence, str) and licence.strip(), (
        'Cargo.toml [package] must declare a licence (e.g. license = "MIT"); '
        "wasm-pack warns 'Optional fields missing from Cargo.toml: license' "
        "otherwise and downstream redistributors have no licence to rely on"
    )
    assert licence.strip() in LICENCE_FILES, (
        f"unsupported licence expression {licence!r}: update LICENSE, "
        "README/NOTICE, and LICENCE_FILES in this test in the same change"
    )
    # SPDX `license` and a `license-file` must not conflict.
    assert "license-file" not in package, (
        "declare the licence as SPDX `license`, not `license-file`"
    )
    repository = package.get("repository")
    assert isinstance(repository, str) and repository.strip(), (
        "Cargo.toml [package] must declare `repository` (the canonical "
        "repo URL); wasm-pack warns when it is missing"
    )
    assert normalize_repository(repository) == EXPECTED_REPOSITORY, (
        f"repository {repository!r} is not the canonical {EXPECTED_REPOSITORY!r}"
    )


def test_license_file_matches_declared_spdx():
    licence = cargo_package()["license"].strip()
    files = LICENCE_FILES[licence]
    if licence == "MIT OR Apache-2.0" and LICENSE.is_file():
        # A single LICENSE carrying both texts is also acceptable.
        single = collapsed(LICENSE)
        if all(marker in single for marker in MIT_MARKERS + APACHE_MARKERS):
            files = [("LICENSE", MIT_MARKERS + APACHE_MARKERS)]
    for name, markers in files:
        text = collapsed(ROOT / name)
        for marker in markers:
            assert marker in text, f"{name} missing licence text: {marker!r}"
    # Every supported licence text carries a copyright holder line.
    licence_text = (ROOT / files[0][0]).read_text()
    assert re.search(r"(?m)^Copyright \(c\) \d{4} \S", licence_text), (
        "LICENSE must carry a 'Copyright (c) <year> <holder>' line"
    )


def test_notice_attributes_every_dataset_exactly_as_in_fixtures():
    notice = collapsed(NOTICE)
    fixture_paths = sorted(FIXTURES_DIR.glob("*.json"))
    fixture_ids = set()
    for path in fixture_paths:
        dataset = json.loads(path.read_text())["dataset"]
        fixture_ids.add(dataset["id"])
        # Every attribution field must appear in NOTICE word-for-word
        # (modulo line wrapping, collapsed away above): the dataset
        # id, title, description, units, period, source name/URL/
        # citation, licence, retrieval method, and CSV SHA-256 that
        # ties the attribution to the exact bundled CSV.
        fields = [
            dataset["id"],
            dataset["title"],
            dataset["description"],
            dataset["units"],
            dataset["period"],
            dataset["retrieved_via"],
            dataset["sha256_csv"],
            dataset["source"]["name"],
            dataset["source"]["url"],
            dataset["source"]["citation"],
            dataset["licence"],
            f"verification/fixtures/{dataset['id']}.csv",
        ]
        for field in fields:
            expected = " ".join(str(field).split())
            assert expected in notice, (
                f"NOTICE missing exact fixture text for {dataset['id']}: {expected!r}"
            )
    # Pin the bundled set: adding a fixture must force a NOTICE entry.
    assert fixture_ids == EXPECTED_FIXTURE_IDS, (
        f"fixture set drifted: {sorted(fixture_ids ^ EXPECTED_FIXTURE_IDS)} "
        "(update NOTICE in the same change)"
    )


def test_notice_and_readme_state_the_licence_split():
    licence = cargo_package()["license"].strip()
    notice = collapsed(NOTICE)
    # The NOTICE must say the crate licence does not cover the datasets.
    assert "does NOT licence the third-party datasets" in notice
    assert "LICENSE" in notice
    readme = collapsed(README_MD)
    for phrase in [
        "## Licence and dataset attribution",
        "MIT License",
        f'license = "{licence}"',
        EXPECTED_REPOSITORY,
        "NOTICE",
        "Bundled datasets keep their own terms",
        "verification/fixtures/<id>.json",
    ]:
        assert phrase in readme, f"README missing: {phrase!r}"
    # The crate rustdoc carries the same split.
    lib = LIB_RS.read_text()
    crate_docs = lib.split("\nmod error;", 1)[0]
    stripped = "\n".join(
        line.removeprefix("//!").strip() for line in crate_docs.splitlines()
    )
    rustdoc = " ".join(stripped.split())
    for phrase in [
        "# Real-data sources and licences",
        "MIT-licensed",
        "LICENSE",
        "NOTICE",
    ]:
        assert phrase in rustdoc, f"crate rustdoc missing: {phrase!r}"
    # The API reference points at the shipped NOTICE copy.
    api = collapsed(API_REFERENCE)
    assert "NOTICE" in api and "MIT licence" in api, (
        "docs/api-reference.md §4 must point at NOTICE"
    )


def test_licence_files_travel_with_pkg_and_docker_image():
    licence = cargo_package()["license"].strip()
    # Local demo build: pkg/ must carry LICENSE + NOTICE.
    assert "cp LICENSE NOTICE pkg/" in BUILD_SH.read_text(), (
        "demo/build.sh must copy LICENSE and NOTICE into pkg/"
    )
    # Docker build: the files must enter the builder stage and land in
    # /out/pkg, which the runtime image ships as /app/pkg.
    dockerfile = DOCKERFILE.read_text()
    assert "COPY LICENSE NOTICE ./" in dockerfile, (
        "Dockerfile wasm-builder stage must COPY LICENSE and NOTICE"
    )
    assert "cp LICENSE NOTICE /out/pkg/" in dockerfile, (
        "Dockerfile must copy LICENSE and NOTICE into /out/pkg"
    )
    # Machine-readable image metadata agrees with Cargo.toml.
    assert f'org.opencontainers.image.licenses="{licence}"' in dockerfile
    assert "org.opencontainers.image.source=" in dockerfile
    assert EXPECTED_REPOSITORY in dockerfile
    # The build context must not exclude the licence files.
    ignored = {
        line.strip()
        for line in DOCKERIGNORE.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    assert "LICENSE" not in ignored and "NOTICE" not in ignored
    docker = collapsed(DOCKER_MD)
    assert "LICENSE" in docker and "NOTICE" in docker
