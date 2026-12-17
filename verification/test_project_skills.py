"""Static checks for the project-skills record.

These tests need no network or installed skill catalog: they assert
that ``docs/project-skills.md`` records every skill chosen during
planning (found via ``omni-skill-search``), the concrete rules taken
from each one, the searches that returned no match, and the re-search
procedure for future topics — and that the README links to the file.
Run with:  python3 -m pytest verification/test_project_skills.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILLS_DOC = ROOT / "docs" / "project-skills.md"


def doc() -> str:
    assert SKILLS_DOC.is_file(), "docs/project-skills.md is missing"
    return SKILLS_DOC.read_text().lower()


CHOSEN_SKILLS = [
    "rust-wasm",
    "timeseries-analysis",
    "rust-code-quality",
    "automated-testing",
]

# Literal rules recorded for each chosen skill (matched case-insensitively).
SKILL_RULES = {
    "rust-wasm": [
        "wasm-bindgen surface",
        "cdylib+rlib",
        "wasm-pack test --node",
        "size budget",
    ],
    "timeseries-analysis": [
        "utc epoch-ms",
        "half-open",
        "gap/duplicate policy",
        "edge cases",
    ],
    "rust-code-quality": [
        "result modelling",
        "no unwrap outside tests",
        "fmt/clippy baseline",
    ],
    "automated-testing": [
        "deterministic tests",
        "happy/edge/failure paths",
    ],
}

NO_MATCH_SEARCHES = ["rust wasm time series", "docker pre-commit"]


def test_all_chosen_skills_are_recorded():
    text = doc()
    for skill in CHOSEN_SKILLS:
        assert skill in text, f"chosen skill not recorded: {skill}"


def test_each_skill_records_its_concrete_rules():
    text = doc()
    for skill, rules in SKILL_RULES.items():
        for rule in rules:
            assert rule in text, f"{skill}: recorded rule missing: {rule!r}"


def test_no_match_searches_are_noted():
    text = doc()
    assert "no match" in text
    for query in NO_MATCH_SEARCHES:
        assert query in text, f"no-match search not recorded: {query!r}"
        assert "0 results" in text, "no-match searches must state the result"


def test_research_procedure_is_recorded():
    text = doc()
    assert "omni-skill-search" in text
    assert 'omni-skill-search "<topic>"' in text
    # Compound queries that fail must be decomposed into single topics.
    assert "decompose" in text
    # Matching skills are loaded before planning/implementing/reviewing.
    assert "before" in text and "planning" in text
    # Outcomes (including no-match searches) are recorded in the doc.
    assert "record the outcome in this file" in text


def test_ci_wording_allows_only_the_pages_workflow():
    # The sole GitHub Actions workflow (.github/workflows/pages.yml)
    # builds/deploys the site; it is not a CI/CD test pipeline. Stale
    # "intentionally no CI workflow" / "no CI by convention" claims
    # contradicted that exception, so they must not return.
    text = " ".join(doc().split())
    assert "no ci/cd test pipeline" in text
    assert ".github/workflows/pages.yml" in text
    for stale in [
        "intentionally no ci workflow",
        "(no ci by repo convention)",
        "local-only pre-commit instead of ci)",
    ]:
        assert stale not in text, f"stale CI claim still present: {stale!r}"


def test_export_surface_is_pointed_at_not_duplicated():
    # The recorded export enumeration went stale after the §10.7–§10.13
    # increments, so the skills doc now points at the canonical list
    # instead of repeating a snapshot.
    text = doc()
    assert "readme.md" in text and "docs/api-reference.md" in text
    for stale in [
        "the current exports in `src/lib.rs`",
        "placeholder `crate_version` plus",
    ]:
        assert stale not in text, f"stale export enumeration still present: {stale!r}"


def test_readme_links_to_the_skills_doc():
    readme = (ROOT / "README.md").read_text()
    assert "docs/project-skills.md" in readme
