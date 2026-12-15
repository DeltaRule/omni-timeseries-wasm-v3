# Python line- and branch-coverage audit — verification gate scripts

Manual, local-only audit of statement *and* branch coverage for
the six non-test Python gate scripts that act as this project's
trust anchor — the original four, the Docker `verify` smoke check
(`verification/smoke_check.py`, the `verify` image's default CMD)
and the measuring script itself
(`verification/python_coverage_audit.py`) — triaged line by line
and branch (arc) by arc. The machine-readable baseline is
`docs/python-coverage-baseline.json` (schema version 2, generated
by the command below); this file is the human record: what was
measured, what the first statement run, the first branch run and
this extension's first run each found, which stubbed tests the
triage added, and what remains manual-only by design (live
external systems, not uncovered lines or branches).

Coverage is **not** a gate: no percentage is enforced by the fast
pre-commit hooks, and there is no CI/CD (owner decision, see the
crate docs). The audit is a manual command in the same spirit as
the Rust audit (`verification/coverage_audit.py` /
`docs/coverage-report.md`), whose pattern this mirrors (the Rust
side now measures lines *and* regions — schema 3 — from its pinned
`llvm-cov` LCOV and JSON exports; it still carries no branch
records, `Branches 0`, because the pinned export does not emit
branch data, and regions are the finer-grained edges it does emit;
the region re-record of `coverage_audit.py` below likewise leaves
this Python measurement unchanged). `--compare` exists so a
developer who re-runs the audit can notice *newly* uncovered lines
or branches relative to the
recorded baseline; it is never wired into a hook.

Why branches as well as statements: 100% statement coverage can
still hide a partial branch — an `if` whose else arm never runs,
a loop that never iterates twice, a short-circuit path never
taken. For gate scripts whose failure arms are the point, that
blind spot is exactly where an untested failure path would hide,
so the branch increment measures every partial branch in the
scripts then measured and triages it the same way the statement
triage below was done (offline stub test, or a documented reason
it cannot occur); this extension applies the same measurement to
the two scripts that increment left out.

## Command

```sh
python3 -m pip install coverage==7.18.0   # once per machine, dev-only (see below)
python3 verification/python_coverage_audit.py --compare docs/python-coverage-baseline.json
```

Regenerate the recorded baseline (after any change that legitimately
moves coverage, in the same change):

```sh
python3 verification/python_coverage_audit.py --json-out docs/python-coverage-baseline.json
```

Artifacts (parallel `.coverage` data files, the generated rcfile
and `sitecustomize.py`, and the coverage.py JSON export) are
written to `target/python-coverage/` (gitignored). coverage.py is
a pinned, dev-only host tool (exact version checked by the audit
script before any measurement, like the pinned cargo-audit/pip-audit
versions in `verification/audit_dependencies.py`), following the
ruff precedent: ruff is pinned in `.pre-commit-config.yaml` for
local development, and coverage.py is likewise deliberately **not**
in `requirements-verification.txt` (the pinned runtime verification
stack) and **not** in the Docker `verify` image (`Dockerfile`).
Install it into the interpreter the verification suite runs under
with the command above; the audit fails loudly on a missing or
differently-versioned tool, with that install command.

Subprocess coverage is enabled for the measurement (a generated
`sitecustomize.py` calling `coverage.process_startup()` plus
`COVERAGE_PROCESS_START` pointing at the generated rcfile), so the
end-to-end stub-tool runs (`wasm-pack`/`node`, `cargo`/`pip-audit`,
`--help` script entries) executed as subprocesses by the pytest
suite are measured too, not only the in-process imports. Branch
measurement is enabled for both shapes: the run passes `--branch`
and the generated rcfile carries `branch = True` (which is also
what subprocess `process_startup()` runs read), so subprocess
arcs are recorded the same way as in-process ones.

## Scope and method

- Measured sources (the six non-test gate scripts, named in
  `PYTHON_SOURCES` in `verification/python_coverage_audit.py`):
  `verification/generate_fixtures.py`,
  `verification/check_release_artefact.py`,
  `verification/audit_dependencies.py`,
  `verification/coverage_audit.py` (the Rust-audit script itself),
  `verification/smoke_check.py` (the Docker `verify` image's
  default CMD — previously only string-asserted in the
  Dockerfile) and `verification/python_coverage_audit.py` (the
  measuring script itself). Test files are never measured
  sources. The measuring script is now a measured source too,
  as is `coverage_audit.py` (the Rust-baseline measuring tool):
  the tool that produces this baseline should not be a
  trust-anchor script with no statement/branch
  floor. There is no recursion problem — the audit measures the
  fresh import of itself inside the measured pytest subprocess —
  and its `__main__` entry is covered by a `--help` subprocess
  run that subprocess coverage records.
- Suite: the six pytest files that import, unit-test or run
  end-to-end (against stubbed tools/network) the six scripts —
  `test_fixture_hash_pins.py`, `test_release_artefact_check.py`,
  `test_dependency_audit.py`, `test_coverage_audit.py`,
  `test_smoke_check.py`, `test_python_coverage_audit.py`
  (223 tests at the current recorded baseline; 195 before this
  extension; 110 at the branch baseline; 105 at the earlier
  statement-only baseline).
  It needs no network, no Rust toolchain and no wasm-pack: every
  external system is stubbed at the transport or subprocess
  boundary, as in the pre-existing stub patterns.
- Statement and branch coverage, exactly as coverage.py reports
  them (`num_statements` / `covered_lines` / `missing_lines` and
  `num_branches` / `covered_branches` / `missing_branches` per
  file). A branch is an arc `[from_line, to_line]` (with
  `to_line == -1` denoting exit, rendered `->exit`); a *partial
  branch* is a branch point with at least one uncovered arc. The
  baseline (schema version 2) records per-file `branches` counts
  and `uncovered_branches` arc lists alongside the schema-1
  statement data, plus the overall branch counts. A coverage.py
  JSON report produced without branch measurement is rejected
  loudly (`meta.branch_coverage` false, or branch counts/arcs
  missing or inconsistent) rather than recorded as zero branches,
  and a schema-1 baseline (no branch keys) records no arcs, so
  every partial branch reads as new against it until the baseline
  is re-recorded.

## Results

Statement coverage (the first increment; counts are unchanged by
the branch increment, which changed no measured source; the last
two rows are this extension to six sources):

| Run | `generate_fixtures.py` | `check_release_artefact.py` | `audit_dependencies.py` | `coverage_audit.py` | `smoke_check.py` | `python_coverage_audit.py` | Overall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| First audit (before triage tests) | 165 / 428 (38.55%) | 125 / 133 (93.98%) | 148 / 159 (93.08%) | 66 / 194 (34.02%) | not measured | not measured | 504 / 914 (55.14%) |
| Recorded baseline (statement increment; `coverage_audit.py` re-recorded for the module split, its malformed-JSON validation, and its region increment) | 428 / 428 (100.0%) | 133 / 133 (100.0%) | 159 / 159 (100.0%) | 362 / 362 (100.0%) | not measured | not measured | 1082 / 1082 (100.0%) |
| First run of this extension (before this increment's triage tests) | 428 / 428 (100.0%) | 133 / 133 (100.0%) | 159 / 159 (100.0%) | 362 / 362 (100.0%) | 0 / 38 (0.0%) | 235 / 260 (90.38%) | 1317 / 1380 (95.43%) |
| Recorded baseline (this extension) | 428 / 428 (100.0%) | 133 / 133 (100.0%) | 159 / 159 (100.0%) | 362 / 362 (100.0%) | 38 / 38 (100.0%) | 260 / 260 (100.0%) | 1380 / 1380 (100.0%) |

Branch coverage (branch arcs covered per file; the last two rows
are this extension):

| Run | `generate_fixtures.py` | `check_release_artefact.py` | `audit_dependencies.py` | `coverage_audit.py` | `smoke_check.py` | `python_coverage_audit.py` | Overall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| First branch audit (before branch triage tests) | 98 / 98 (100.0%) | 44 / 44 (100.0%) | 56 / 60 (93.33%) | 63 / 64 (98.44%) | not measured | not measured | 261 / 266 (98.12%) |
| Recorded baseline (branch increment; `coverage_audit.py` re-recorded again for its malformed-JSON validation and region increment) | 98 / 98 (100.0%) | 44 / 44 (100.0%) | 60 / 60 (100.0%) | 148 / 148 (100.0%) | not measured | not measured | 350 / 350 (100.0%) |
| First run of this extension (before this increment's triage tests) | 98 / 98 (100.0%) | 44 / 44 (100.0%) | 60 / 60 (100.0%) | 148 / 148 (100.0%) | 0 / 14 (0.0%) | 78 / 90 (86.67%) | 428 / 454 (94.27%) |
| Recorded baseline (this extension) | 98 / 98 (100.0%) | 44 / 44 (100.0%) | 60 / 60 (100.0%) | 148 / 148 (100.0%) | 14 / 14 (100.0%) | 90 / 90 (100.0%) | 454 / 454 (100.0%) |

(`smoke_check.py`'s first-extension-run 0 is literal: the old
suite never imported it, so coverage.py did not report the file
at all; 38 statements / 14 arcs are the totals the recorded
baseline now covers.)

No measured source changed in either triage — only tests (and, for
the branch increment, the measuring tool itself, then not a
measured source) were added — so every first-run range and arc
below is on the same revisions the baseline records; counts moved
solely because the new stubbed tests execute. This extension
likewise changed no measured-source logic: `smoke_check.py` is
unchanged, and `python_coverage_audit.py` changed only its
docstring and the `PYTHON_SOURCES`/`PYTEST_SUITE` constants (the
statement/branch totals are unchanged at 260 / 90), so its
first-extension-run numbers are on the recorded revision. (The later module-split
re-record did change `coverage_audit.py` itself — multi-source
audit, schema 2 — and regenerated this baseline at 100% for the
grown file; see its per-file section below.) The malformed-JSON
validation change likewise changed `coverage_audit.py` itself
(wrong-shape cargo message lines and baseline documents/ranges now
fail with `CoverageFailure` instead of a traceback; +20 statements,
+14 branch arcs, every new branch covered by the new malformed-shape
tests in `test_coverage_audit.py`), so the baseline was re-recorded
at 100% for the grown file again. The Rust region increment
likewise changed `coverage_audit.py` itself (schema 3: the
`llvm-cov` JSON export, per-region parsing/summarising/comparison;
362 statements and 148 branch arcs in total, every new branch
covered by the updated stubbed runs in `test_coverage_audit.py`),
so this baseline was re-recorded at 100% for the grown file again.
Two consecutive audit runs
(generate, then `--compare`) produced identical counts
(deterministic offline suite, no network/timing input) for the
statement increment; the branch increment's recorded baseline was
likewise confirmed by a follow-up `--compare` run, as was this
extension's (generate, then `--compare`, identical counts).

### What the first run found

1. **`generate_fixtures.py` — the hash-pin abort path was tested,
   almost everything else was not.** `test_fixture_hash_pins.py`
   already exercised `verify_pinned_csv_hash(es)`, the
   write-nothing mismatch and the `--accept-new-upstream-data`
   opt-in. But the whole Phase-2 pipeline was uncovered (263
   missing statements): every `reference_*` computation (rolling,
   downsample, ACF/PACF, seasonal, lag/rolling features,
   differencing, FFT, selection, all forecast cases), `success_cases`
   / `analytic_cases` / `feature_cases` assembly, all four dataset
   loaders, the four per-dataset constructions in `build_fixtures`,
   and the `csv_bytes is None` rendering fallback in `write_fixture`.
   Those computations are the fixture *truth*: their outputs are
   committed fixtures independently recomputed by
   `test_golden_fixtures.py` and Rust, but a generator regression
   would previously have surfaced only at manual live-network
   regeneration time.
2. **`check_release_artefact.py` — 8 missing statements**, each a
   named failure branch: conflicting SHA-256 values inside one
   document (113), a missing `README.md`/`DOCKER.md` (141),
   `run_command` `OSError` (200-201), the stderr echo and non-zero
   exit raise in `run_checked` (216, 218), an incomplete build
   package in `require_package_files` (235), and the Node example
   exiting 0 without printing its OK marker (309).
3. **`audit_dependencies.py` — 11 missing statements**, again the
   failure branches: version-command `OSError`/non-zero exit
   (114-115, 119-120), a non-object allowlist and a non-string
   `_comment` (187, 195), `_run_checked` `OSError` and its stderr
   echo (252-253, 260), the missing pinned-input guard (270), and
   the missing-`pip-audit` raise (302; the cargo twin was already
   covered end-to-end).
4. **`coverage_audit.py` itself — 128 missing statements.** Its
   pure helpers (LCOV parsing, range compression, non-test cutoff,
   baseline comparison) were pinned by `test_coverage_audit.py`,
   but the entire tool-execution half never ran in the fast suite:
   `rustc_version`, `find_llvm_tools`, `_run_checked`,
   `_test_binary`, all of `run_coverage` (missing lib/cargo,
   instrumented-suite failure, no `.profraw`, merge/export
   failure, empty LCOV), all of `main` (`--json-out`, `--compare`
   success/failure), and the `__main__` entry.

### What the first branch run found

Re-running the same (statement-triaged) suite with branch
measurement enabled found only **5 partial branches** across the
four scripts — every statement covered, but one direction of each
of these never taken:

1. **`audit_dependencies.py` — 4 partial branches.**
   - `257->259`: `_run_checked`'s `if result.stdout:` false arc.
     Every stubbed tool run in the suite printed to stdout, so a
     tool that succeeds (or fails) silently on stdout — echoing
     only stderr — was never exercised through this helper.
   - `330->333`: `audit_dependencies()`'s `if not pip_only:` false
     arc (skip the cargo half). The `--cargo-only` pre-push hook
     shape was covered end-to-end, but the `--pip-only` hook shape
     was never run through `audit_dependencies()`/`main()`, so the
     pip-only entry point had no end-to-end coverage at all.
   - `337->339`: the matching `if not pip_only:` false arc in the
     allowlisted-count tally (cargo entries must not be counted
     in a pip-only run).
   - `382->384`: `main()`'s `if allowlist_path is None:` false arc.
     Every end-to-end run used the default
     `<root>/verification/dependency_audit_allowlist.json`, so an
     explicit `--allowlist` path was never honoured in a test.
2. **`coverage_audit.py` — 1 partial branch.**
   - `114->112`: the `find_llvm_tools()` loop-back arc. The tests
     only ever presented a single `llvm-profdata` candidate *with*
     its `llvm-cov` sibling, so the skip-an-orphan-candidate path
     (a `llvm-profdata` whose directory has no `llvm-cov`) never ran.
3. **`generate_fixtures.py` and `check_release_artefact.py` — no
   partial branches.** Both were already at 100% branch coverage
   (98/98 and 44/44 arcs) under the statement-triaged suite; no
   branch triage test was needed for either file.

Every partial branch above is genuinely reachable offline, so —
following the statement triage — each was covered with a stubbed
test rather than documented away (see the branch-triage additions
under "Triage changes made" below). No measured-source code
changed: all five arcs are taken by new/extended tests at the
existing stub boundaries.

### What this extension's first run found

Re-running the pre-extension suite (195 tests) with the two
unmeasured scripts added as sources found the original four
unchanged at 100%, and:

1. **`smoke_check.py` — never imported at all (0 / 38 statements,
   0 / 14 arcs).** No test imported the Docker `verify` CMD;
   `test_dockerfile.py` only asserted the filename string appears
   in the Dockerfile. Every failure branch was therefore
   untested: a missing package directory, an incomplete package
   (missing `.wasm`, `.js` or `.d.ts`), and a stack package that
   fails to import (including the `__version__`-less `unknown`
   rendering and `main()`'s propagation of both failures).
2. **`python_coverage_audit.py` itself — 235 / 260 statements
   (90.38%), 78 / 90 branch arcs (86.67%); 25 missing statements
   and 12 partial branches.** Its pure helpers were already
   stub-tested, but the whole execution half had not run:
   `_run_checked`'s body (the stubbed tests replaced it),
   `run_coverage`'s existing-workdir clearing, suite
   stdout/stderr echo and suite-failure raise, combine and JSON
   export failures, and the unreadable-JSON-report path;
   `main()`'s `run_coverage`-failure return, relative
   `--workdir` resolution, `--json-out` writing, the
   lines-only `--compare` section (and the no-compare skip arc);
   and the `__main__` entry. Every one of these is reachable
   offline at the existing subprocess stub boundary, so each was
   covered with a stubbed test rather than documented away.

### Triage changes made

All additions are offline and stub at the same boundaries the
existing suites already use (stub executables on `PATH`, stubbed
transports, monkeypatched subprocess/loaders); the measured suite
ran 105 tests after the statement triage, 110 tests at the
recorded branch baseline and runs 223 tests at this extension's
recorded baseline:

- `generate_fixtures.py` (`test_fixture_hash_pins.py`):
  a full offline rebuild with loaders stubbed to the committed
  series now asserting the regenerated CSVs byte-for-byte and the
  JSON manifests (minus `generated_on`) equal to the committed
  fixtures — exercising Phase 2 end-to-end; the two offline
  loaders (`load_sunspots`, `synthetic_series`) run for real
  against the committed series; the two network loaders run
  against transport stubs (`urllib.request.urlopen` serving a
  synthetic NOAA GML text built from the committed Mauna Loa
  series, including comment/blank/out-of-range lines, plus a
  truncated-file failure; statsmodels `get_rdataset` stubbed with
  a DataFrame built from the committed AirPassengers series, plus
  a fractional-time failure); reference edge branches (the
  `require`/`check_series` raises, single-point `largest_gap`,
  `pacf` lag 0, unknown aggregation/selection method, constant
  rolling window slope/autocorr, plural verifier missing pin);
  `write_fixture` without pre-verified bytes; CLI success return
  path; and a `--help` subprocess run for the `__main__` entry.
- `check_release_artefact.py` (`test_release_artefact_check.py`):
  conflicting-SHA record unit test; missing-document test;
  incomplete-package (`require_package_files`) test; direct
  `run_command` `OSError`, `run_checked` stderr-echo and non-zero
  exit tests; and an end-to-end stubbed run whose `node` stub
  exits 0 without the OK marker, failing the gate as designed.
- `audit_dependencies.py` (`test_dependency_audit.py`):
  non-object allowlist and bad-`_comment` tests; version-command
  `OSError`/non-zero-exit tests naming the install hint;
  `_run_checked` stderr-echo/`OSError` tests; and missing-input /
  missing-`pip-audit` (empty `PATH` stub) tests.
- `coverage_audit.py` (`test_coverage_audit.py`): malformed-LCOV
  and missing-test-module branches; `rustc_version` and
  `find_llvm_tools` success/failure/`OSError` paths with
  `subprocess` stubbed; `_run_checked` and `_test_binary`
  parsing/failure paths; `run_coverage` with stubbed
  toolchain/tools covering missing `src/lib.rs`, missing cargo,
  instrumented-test failure, no `.profraw`, merge failure, export
  failure, empty LCOV, and a full success (including clearing a
  pre-existing workdir); `main` failure/success/no-ranges,
  relative `--workdir` resolution, `--json-out` writing,
  `--compare` unreadable/newly-uncovered/clean paths; and a
  `--help` subprocess run.

Branch-triage additions (this increment; still tests only, at the
same stub boundaries):

- `audit_dependencies.py` (`test_dependency_audit.py`):
  an end-to-end stubbed `--pip-only` run (cargo half and its
  allowlist count skipped — arcs `330->333`, `337->339`; the pip
  advisory is still reported and counted), an end-to-end run with
  an explicit `--allowlist` path (arc `382->384`), and a direct
  `_run_checked` run whose stub tool writes only to stderr (arc
  `257->259`: empty stdout is not echoed, stderr still is).
- `coverage_audit.py` (`test_coverage_audit.py`):
  `find_llvm_tools` against a sysroot whose first (sorted)
  `llvm-profdata` candidate has no `llvm-cov` sibling, so the
  search loops to the next candidate (arc `114->112`).
- The measuring tool itself (`verification/python_coverage_audit.py`,
  then not a measured source; `test_python_coverage_audit.py`):
  branch-aware JSON summarising (counts + `uncovered_branches`
  arcs, malformed/statement-only reports rejected, and wrong-shape
  JSON documents -- non-object reports, malformed baseline
  ranges/arcs/entries -- rejected with `PythonCoverageFailure`),
  `render_branches`/`new_uncovered_branches` helpers including
  the `-1`/`exit` arc and schema-1-baseline behaviour, a stubbed
  `run_coverage` pinning `--branch` + `branch = True` in the
  rcfile that `COVERAGE_PROCESS_START` points at, and a stubbed
  `main --compare` failing on a newly uncovered branch against a
  schema-1-style baseline and on a malformed-shape baseline.

Extension-triage additions (this increment; tests only, plus the
docstring/constants in the measuring tool noted above):

- `smoke_check.py` (new `test_smoke_check.py`): the pinned
  `EXPECTED_PACKAGES` list; `check_python_stack` with
  `importlib.import_module` stubbed (per-package versions, a
  `__version__`-less module rendering `unknown`, and an import
  failure propagating); `check_wasm_pkg` missing-directory and
  file-not-a-directory failures, incomplete-package failures
  parametrized over each missing artefact kind (`.wasm`, `.js`,
  `.d.ts`) and the empty directory, and a complete synthetic
  package asserting sorted size/SHA-256 lines for the `.wasm` and
  `.js` files (`.d.ts` presence required, not hashed); `main`
  success (stack + package lines, then `verify smoke check: OK`)
  and propagation of the missing-package and import failures;
  and a `--help` subprocess run for the `__main__` entry.
- `python_coverage_audit.py` itself (`test_python_coverage_audit.py`):
  direct `_run_checked` success (command echoed, result returned)
  and `OSError` failure; zero-total statement/branch percents
  (0.0% / 100.0%) through `summarize_coverage`;
  `run_coverage` with `_run_checked` stubbed per step — measured
  suite failure (stdout/stderr echoed, tail in the failure),
  combine failure, JSON-export failure, unreadable JSON report
  (invalid JSON and missing file), and clearing a pre-existing
  workdir while preserving a prior `PYTHONPATH`; `main`
  `run_coverage`-failure return 1, relative `--workdir`
  resolution, relative and absolute `--json-out` writing, a
  relative `--compare` path failing on newly uncovered *lines*
  only, and a `--help` subprocess run for the `__main__` entry.

## Remaining uncovered lines and branches

None: every measured file is at 100.0% for both statements and
branches in the recorded baseline (1380 / 1380 statements and
454 / 454 branch arcs overall), so there are no uncovered ranges
or partial branches to triage per file — every partial branch the
first branch run and this extension's first run found is covered
by the triage tests above, and none had to be documented away as
unreachable. The per-file
floors pinned statically in
`verification/test_python_coverage_audit.py` (98.0% each for
statements and for branches) exist so a re-recorded baseline that
silently drops a failure-branch test fails the fast suite instead
of quietly recording the loss; they are pins on the *recorded
baseline*, not a hook percentage gate.

### `verification/generate_fixtures.py`

No uncovered statement ranges (428 / 428 statements covered) and
no uncovered branches (98 / 98 branch arcs covered,
`uncovered_branches`: none).

### `verification/check_release_artefact.py`

No uncovered statement ranges (133 / 133 statements covered) and
no uncovered branches (44 / 44 branch arcs covered,
`uncovered_branches`: none).

### `verification/audit_dependencies.py`

No uncovered statement ranges (159 / 159 statements covered) and
no uncovered branches (60 / 60 branch arcs covered,
`uncovered_branches`: none). The five first-run partial arcs in
this file and `coverage_audit.py` (`257->259`, `330->333`,
`337->339`, `382->384`, `114->112`) are covered by the
branch-triage tests above.

### `verification/coverage_audit.py`

No uncovered statement ranges (362 / 362 statements covered) and
no uncovered branches (148 / 148 branch arcs covered,
`uncovered_branches`: none). The statement/branch growth since the
194 / 64 baseline is `coverage_audit.py`'s multi-source (schema 2)
audit added for the Rust module split, plus its malformed-JSON
validation (non-object cargo message lines skipped in
`_test_binary`; wrong-shape baseline documents, `files` objects,
per-source entries and uncovered ranges rejected with
`CoverageFailure` in `expand_ranges`/`new_uncovered_lines` and in
`main --compare`), plus its region increment (schema 3: the second,
JSON `llvm-cov` export, deduplicated per-function region parsing
with malformed-shape rejection, region summarising/rendering, and
`new_uncovered_regions` in `--compare`); the new helpers and their
branches are covered by the updated `test_coverage_audit.py`
stubbed runs (multi-file LCOV and JSON, per-source line/region
summaries, per-source line/region compare, JSON-export failure
paths, and the parametrized malformed-shape cases for both export
formats), keeping the file at 100%.

### `verification/smoke_check.py`

No uncovered statement ranges (38 / 38 statements covered) and
no uncovered branches (14 / 14 branch arcs covered,
`uncovered_branches`: none). The file was previously unmeasured
and unimported by any test; `test_smoke_check.py` now covers the
stack-import success/`unknown`/failure paths, the
missing/incomplete/complete package paths, `main()` success and
failure propagation, and the `__main__` entry (`--help`
subprocess), keeping the file at 100%.

### `verification/python_coverage_audit.py`

No uncovered statement ranges (260 / 260 statements covered) and
no uncovered branches (90 / 90 branch arcs covered,
`uncovered_branches`: none). The measuring script was previously
excluded from its own audit by design (an asymmetry with
`coverage_audit.py`, the Rust-baseline measuring tool, which
this audit has always measured); the extension-triage tests
listed above cover the execution half its first extension run
found missing —
`_run_checked`, every `run_coverage` failure step, and `main`'s
failure/`--json-out`/relative-path/lines-only-compare paths plus
the `__main__` entry — keeping the file at 100%. The script's
only changes in this increment are its docstring and the
`PYTHON_SOURCES`/`PYTEST_SUITE` constants, so the statement and
arc totals are unchanged from the first extension run.

## Manual-only executions (covered at the stub boundary, live by design)

Statement and branch coverage prove every line and branch above
*executes* — against stubs. Running the real external systems
stays manual (or, where a pre-push hook already owns it,
pre-push), by the same design as the rest of the harness: the
offline suite must never depend on them.

| Gate script | Live execution that stays manual | Offline stub boundary that covers its statements and branches |
| --- | --- | --- |
| `generate_fixtures.py` | Live regeneration: Rdatasets fetch via statsmodels and the NOAA GML download (network; the `EXPECTED_CSV_SHA256` abort is the guard) | Loaders stubbed to the committed series; both network transports stubbed with committed-series payloads (success + malformed variants); full rebuild reproduced offline |
| `check_release_artefact.py` | Real `wasm-pack` release builds and Node runs (the pre-push `release-artefact-check` hook) | Stub `wasm-pack`/`node` executables end-to-end, including stale-record, missing-tool, missing-OK-marker and subprocess-failure paths |
| `audit_dependencies.py` | Real `cargo audit` / `pip-audit` against the RustSec/PyPI advisory databases (network; the pre-push hooks) | Stub `cargo`/`pip-audit` end-to-end (clean, vulnerable, version-mismatch, missing-tool paths, `--cargo-only`/`--pip-only` shapes, explicit `--allowlist`) plus direct version/run failure units including an empty-stdout run |
| `coverage_audit.py` | The real instrumented `cargo test --locked` run under `RUSTFLAGS="-C instrument-coverage"` with the toolchain's `llvm-profdata`/`llvm-cov` (both exports of the Rust audit above) | `subprocess`/toolchain steps stubbed per failure path (both exports), plus a stubbed full success and an orphan-`llvm-profdata` sysroot; `--help` run as a real subprocess |
| `smoke_check.py` | The live Docker `verify` run: real imports of the pinned stack and the real built WASM package in the image (the image's default CMD) | `importlib.import_module` stubbed (versions, `unknown`, import failure) and a synthetic complete/incomplete/missing package under `tmp_path`; `--help` run as a real subprocess |
| `python_coverage_audit.py` | The real manual audit run itself: live coverage.py measurement of the suite (the documented command above — recording a baseline stays manual, never a hook) | Helpers, `_run_checked`, every `run_coverage` step and `main` path with the coverage subprocess boundary stubbed per failure path; `--help` run as a real subprocess (whose arcs subprocess coverage records) |

## Re-recording the baseline

Line numbers, branch arcs and counts in
`docs/python-coverage-baseline.json` and the tables above are
specific to the revision that generated them. When a measured
source changes, re-run the audit, triage any newly uncovered
range or partial branch (test, removal, or a documented
manual-only/unreachable reason above — for a genuinely live-only
branch, record the stub boundary that was considered), and commit
the regenerated JSON with the updated report — never by
hand-editing the JSON. The fast pytest checks
(`verification/test_python_coverage_audit.py`) pin the
JSON/report/command consistency statically (including every
recorded `uncovered_branches` arc against its per-file report
section); they do not run coverage themselves.
