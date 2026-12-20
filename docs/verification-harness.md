# Python verification harness and golden fixtures

This document describes the local (explicitly **not** CI/CD) verification
harness that checks every exported Rust function against real Python
library computations on real datasets. It implements the foundation
requirement "verify every function against real Python library code on
real data": as later analytics pillars add exports, their golden cases
are added to the fixtures defined here, in the same change.

Chosen following the `automated-testing` skill (deterministic tests,
no network, fixed seeds, failures that explain themselves, wired into
the existing local commands) and the `timeseries-analysis` skill
(UTC epoch-ms axis, half-open windows, explicit gap policy, finite
outputs); see `docs/project-skills.md`.

## Layout

| Path | Role |
| --- | --- |
| `requirements-verification.txt` | Pinned Python environment (harness only; never a runtime dependency of the crate). Every direct and transitive package is `==`-pinned for CPython 3.13. Direct stack: NumPy, SciPy, pandas, scikit-learn, statsmodels, arch (plus matplotlib/requests/pytest used by the Docker `verify` smoke check). `arch` is the Phillips-Perron golden reference (§10.9), pinned since the PP export shipped, and also the GARCH(1,1)/GJR-GARCH(1,1)/EGARCH(1,1) reference (§10.17); statsmodels provides the ARCH-LM reference (`het_arch`). |
| `verification/generate_fixtures.py` | Local, manual regeneration script. The **only** component that touches the network. Computes every `expected` value from the dataset CSVs it writes: NumPy explicit loops for the contract primitives, SciPy `stats` moments/correlations and FFT, scikit-learn `f_regression`/`mutual_info_regression`, statsmodels `adfuller` where those libraries define the reference statistic, statsmodels `ExponentialSmoothing` (heuristic initialisation) plus NumPy OLS for the prediction cases (contract §10.3), arch `PhillipsPerron` for the Phillips-Perron cases (contract §10.9), statsmodels `het_arch` for ARCH-LM and arch `arch_model` for GARCH(1,1) (contract §10.17). Before writing anything it checks every generated CSV against the independent `EXPECTED_CSV_SHA256` pins in the same file (see *Regenerating fixtures*). |
| `verification/fixtures/<id>.csv` | Dataset on the contract axis: `timestamp_ms,value` rows, period-start UTC epoch ms. |
| `verification/fixtures/<id>.json` | Provenance/licence manifest, CSV SHA-256, tolerances, and golden cases. |
| `src/golden_tests.rs` | Rust tests (`#[cfg(test)]`, native **and** `#[wasm_bindgen_test]`): embed the fixtures with `include_str!` and compare every case against the Rust implementations. |
| `verification/test_golden_fixtures.py` | Pytest integrity checks plus a fully independent recomputation of every case (pandas time-based rolling/`resample`, SciPy `interp1d`/`stats`, statsmodels `acf`/`pacf`/`adfuller`/`seasonal_decompose`, NumPy reductions, arch `PhillipsPerron` for Phillips-Perron). |
| `verification/test_fixture_hash_pins.py` | Offline checks of the `EXPECTED_CSV_SHA256` pins: pin == committed CSV == manifest hash per dataset, a same-shape revision fails regeneration with nothing overwritten, and the explicit `--accept-new-upstream-data` opt-in warns and writes the new data without editing any pin by itself. |
| `docs/parity-report.json` / `docs/parity-report.md` | **Generated** parity report: max abs/rel error per golden operation (exported function) between native Rust actuals and Python fixture `expected` values. Written only by `cargo test --locked generate_parity_report -- --ignored --nocapture` (`src/golden_tests.rs`); do not hand-edit. |
| `verification/test_documentation.py` | Static documentation checks: every export appears in README/`api-reference`/parity report/rustdoc, goals/non-goals (incl. no CI/CD), quickstart, unsupported list, deviation summaries, licences, and parity JSON↔Markdown consistency. |
| `verification/test_licence_metadata.py` | Static licence-metadata checks: `Cargo.toml` licence/repository, `LICENSE` text matching the declared SPDX expression, `NOTICE` dataset attributions copied exactly from the fixture manifests, README/rustdoc licence split, and `LICENSE`/`NOTICE` travelling into `pkg/`/the Docker image. |
| `verification/audit_dependencies.py` | Local, manual/pre-push dependency-vulnerability audit (the `cargo-audit`/`pip-audit` hooks): checks the host tools are the exact pinned versions, then runs cargo-audit over `Cargo.lock` and pip-audit over `requirements-verification.txt`, applying the reviewed allowlist. The only harness component besides fixture regeneration that needs the network (advisory databases). |
| `verification/dependency_audit_allowlist.json` | Reviewed audit allowlist: one `{"id": ..., "reason": ...}` entry per advisory that cannot yet be remediated by a pin bump, per stack (`cargo`/`pip`); empty when both pinned stacks audit clean. |
| `verification/test_dependency_audit.py` | Offline checks of the audit wrapper: pinned tool versions vs README/config/worker image, pre-push hook wiring, allowlist schema, and end-to-end runs against stub `cargo`/`pip-audit` (clean, vulnerability-exit, version-mismatch, and missing-tool paths). |
| `verification/python_coverage_audit.py` | Manual, local-only Python line- and branch-coverage audit of the seven non-test gate scripts (`generate_fixtures.py`, `check_release_artefact.py`, `audit_dependencies.py`, `coverage_audit.py`, `smoke_check.py`, `javascript_coverage_audit.py`, and itself) under the pinned dev-only coverage.py (`--branch`); writes the baseline below. Not a hook, no percentage gate. coverage.py is deliberately not in `requirements-verification.txt` or the Docker `verify` image (ruff precedent). |
| `docs/python-coverage-baseline.json` / `docs/python-coverage-report.md` | Recorded Python-coverage baseline (schema 2, machine-readable: statement + branch counts and uncovered branch arcs) and human triage report for the gate scripts (mirror of `docs/coverage-baseline.json` / `docs/coverage-report.md` for Rust). |
| `verification/test_python_coverage_audit.py` | Fast static pins for the Python audit: baseline/report/command consistency, per-file floors on the recorded baseline, manual-only/dev-only wiring (no hook, no `requirements-verification.txt`, no Docker `verify` image), and the audit wrapper's helpers with `subprocess` stubbed. |
| `verification/javascript_coverage_audit.py` | Manual, local-only JavaScript line- and branch-coverage audit of the two production JS sources (`demo/demo.js` — pure suite, real web package and stub-package harness scenarios unioned — and `verification/check_javascript.mjs`) via Node >= 20 `NODE_V8_COVERAGE` merging (stdlib only, no npm/`package.json`, no network); writes the baseline below. Not a hook, no percentage gate. This measuring script is itself one of the seven Python-audit sources above. |
| `docs/javascript-coverage-baseline.json` / `docs/javascript-coverage-report.md` | Recorded JavaScript-coverage baseline (schema 1, machine-readable: line counts + uncovered ranges, branch counts + uncovered UTF-16 code-unit arcs) and human triage report (mirror of the Python/Rust baselines above). |
| `verification/test_javascript_coverage_audit.py` | Fast static pins for the JavaScript audit: baseline/report/command consistency, per-source floors on the recorded baseline, manual-only wiring (no hook), and the audit wrapper's V8 summarising/helpers with subprocesses stubbed. |
| `verification/timing_audit.py` | Manual, local-only timing-baseline audit of the work-budgeted exports: median-of-5 native release shapes from the ignored `scale_timing_report` test (incl. the over-budget ADF/AR rejects) plus the Node WASM subset from `examples/node_timing.cjs`; writes the baseline below and `--compare`s with generous factor-plus-floor thresholds. Not a hook, no bench service. (A manual measuring tool, not one of the seven hook trust-anchor gate scripts the Python coverage audit measures.) |
| `docs/timing-baseline.json` / `docs/timing-report.md` | Recorded timing baseline (schema 1, machine-readable: per-shape outcome/runs/median) and **generated** human report (mirror of the coverage baselines above, in the parity-report generated style). |
| `verification/test_timing_audit.py` | Fast static pins for the timing audit: baseline/report/command consistency, exact native/Node shape lists incl. the reject outcomes, manual-only wiring (no hook), compare/median/validation logic offline with subprocesses stubbed, and `examples/node_timing.cjs` against a stub package. No wall-clock timing in the fast suite. |
| `examples/node_timing.cjs` | Committed Node script behind the Node WASM column of `docs/api-reference.md` §2.6: `performance.now()` median-of-k timings over the release `--target nodejs` package for the tabulated subset, same deterministic generator as `scale_timing_report`. Syntax-checked by the fast JavaScript hook like every `examples/*.cjs`. |
| `verification/smoke_check.py` | Docker `verify` image's default CMD: imports the pinned verification stack (reporting each package version) and checks the built WASM package in the image is complete (`.wasm`/`.js`/`.d.ts` present, hashed). |
| `verification/test_smoke_check.py` | Offline checks of the smoke check with the import boundary stubbed: stack versions/`unknown`/import failure, missing/incomplete/complete WASM package, `main()` success and failure propagation, `--help` subprocess entry. |
| `LICENSE` / `NOTICE` (repo root) | Crate MIT licence text, and the redistributable dataset attributions (source, citation, and licence per dataset, exact from `verification/fixtures/*.json`); copied into `pkg/` by `demo/build.sh` and the `Dockerfile`. |

Three independent implementations must agree: the generator's explicit
NumPy reference, the pytest recomputation (different library paths:
pandas `rolling`/`resample` semantics and SciPy interpolation), and
Rust. A drift in any one fails loudly with the dataset and case id.
The prediction cases are the documented exception to *exact*
three-way agreement for the optimised smoothers: the generator and
pytest both use statsmodels (heuristic initialisation), Rust uses
its own fixed-initialisation Nelder-Mead optimiser, and agreement is
asserted by metrics/forecast closeness at per-case tolerances
instead (contract §10.3, measured table below).

## Pinned environment (local)

```sh
python3 -m venv .venv-verification          # Python 3.13
.venv-verification/bin/pip install -r requirements-verification.txt
```

`.venv-verification/` is git-ignored. The same file pins the Docker
`verify` target (`DOCKER.md`), which is unchanged by this harness (it
remains the artefact + stack smoke check); bumping a version means
updating the file, rebuilding that target, and re-running
regeneration + tests.

**2026-12-15 stack update (re-verified).** The pinned stack was bumped
to the then-latest direct versions in a CPython 3.13.5 venv and
`pip freeze`d into `requirements-verification.txt`: NumPy
2.2.6 → 2.5.5, pandas 2.3.1 → 3.1.2 (major), SciPy 1.15.3 → 1.18.1,
scikit-learn 1.7.0 → 1.10.0, statsmodels 0.14.5 → 0.15.0, matplotlib
3.10.3 → 3.11.2, requests 2.32.4 → 2.34.2, pytest 8.4.1 → 9.2.0 (33
exact pins including new statsmodels transitives
formulaic/interface-meta/narwhals/wrapt/typing_extensions; pandas 3
drops pytz; wrapt is pinned to latest stable 2.5.2, not the
2.6.0.dev1 prerelease formulaic's `>=1.17.0rc1` specifier otherwise
resolves to — see the file header). Harness changes needed for the
new libraries: pandas 3 preserves the resolution implied by
`unit="ms"` (µs) instead of normalising every `DatetimeIndex` to ns,
so `pandas_series`/`epoch_ms` now pin `.as_unit("ns")` explicitly
(the downsample recomputation's `asi8 // 10**6` was otherwise off by
1000×); statsmodels 0.15 deprecates `adfuller`'s plain-tuple return
in favour of `ADFullerResult` (the default from 0.16), so both call
sites now pass `result_object=True` and read the result attributes
(`statistic`/`pvalue`/`nobs`/`critical_values`) — the pinned 0.15.0
result-object values are identical to the former tuple values, so
no fixture value moved. Fixtures were regenerated on
the new stack: both CSVs are byte-identical (SHA-256 unchanged) and
every golden `expected` value moved by at most 3.2e-12 relative
(ADF statistics/p-values, SciPy skew/kurtosis/Pearson scores, and
NumPy-`lstsq` AR forecasts at last-ulp level); scikit-learn
F/mutual-information scores, ACF/PACF, seasonal decomposition, FFT,
and all statsmodels smoother forecasts are bit-identical, so the
Rust parity conclusions (1e-8 native / 1e-6 WASM, per-case forecast
tolerances) stand unchanged — the regenerated parity report is the
record. A clean `pip install --target` of the new pins (34 packages)
was also verified from scratch.

**Warning policy.** Unexpected warnings are failures, not summary
noise: `pyproject.toml`'s `[tool.pytest.ini_options]` sets
`filterwarnings = ["error", ...]`, so any warning emitted by the
Python suite errors the test that produced it. The only exceptions
are message-specific ignores scoped at the fitting/statistics sites
in both harness files and mirrored (as a union) in the pytest
config: statsmodels' optimiser `ConvergenceWarning`s (`Optimization
failed to converge` from `ExponentialSmoothing` fits, `Maximum
Likelihood optimization failed to converge. Check mle_retvals` from
ARIMA's default statespace MLE, and `Feasible GLS failed to
converge` from ARIMA's GLS estimator), the `EstimationWarning`
SARIMAX emits when it starts from non-stationary/non-invertible
parameters (`Non-... starting ... parameters found`), the KPSS
`InterpolationWarning` for a statistic outside the p-value table,
and the adfuller `FutureWarning` for the plain-tuple return. The
fits are judged by asserting their fitted values/forecast bounds
directly, so an optimiser stop short of strict convergence that
still lands within tolerance is tolerable; any other deprecation,
specification or estimation warning must surface. On the pinned
stack these fits emit no warnings at all (verified for both forecast
series); the scoped ignores cover an optimiser tolerance stop across
BLAS builds. The generator is a standalone script with no pytest
filter, so it carries the same scoped filters at its fit sites and
prints everything else to stderr.

## Dependency vulnerability audit (local only)

Exact pins give reproducibility, not safety: `Cargo.lock` (45 crates)
and the 34-package `requirements-verification.txt` stack age between
deliberate bumps, and a CVE entering through either tree would go
unnoticed without an advisory check. `verification/
audit_dependencies.py` — the local-only project's slow-hook answer
to the automated-testing skill's "wire the suite into the existing
command so regressions fail before merge", adapted to the explicit
no-CI/CD non-goal (the sole GitHub Actions workflow is the
site-test-gated Pages deploy, which never runs this audit; the audit
is a `pre-push` hook plus the documented manual command) —
closes that gap:

```sh
cargo install --locked cargo-audit --version 0.23.0    # once per machine
python3 -m pip install pip-audit==2.10.1                # once per machine
python3 verification/audit_dependencies.py              # both stacks
python3 verification/audit_dependencies.py --cargo-only # cargo-audit hook
python3 verification/audit_dependencies.py --pip-only   # pip-audit hook
cargo audit --file Cargo.lock                           # raw equivalents
pip-audit -r requirements-verification.txt
```

The tools are host-installed (`language: system`, like the cargo/
wasm-pack hooks) and exact-version pinned as constants in the
wrapper: a missing or differently-versioned tool fails the run with
the exact install command above, so "the audit ran with some other
tool version" is impossible to miss. cargo-audit scans `Cargo.lock`
against the RustSec database (warnings also fail: `--deny warnings`);
pip-audit scans every line of `requirements-verification.txt`
against the PyPI vulnerability service. Both fetch advisory data —
this audit, like fixture regeneration, is a network operation,
unlike the offline test suites — and neither is ever run with an
auto-fix flag: pins change deliberately only.

Remediation is the ordinary pin-bump workflow (Rust: exact pin in
`Cargo.toml` + `cargo update -p <crate>`; Python: re-freeze
`requirements-verification.txt`, rebuild the `verify` target,
regenerate fixtures/parity report, re-record artefacts where they
move), re-running the audit until clean. An advisory with no fixed
release goes in `verification/dependency_audit_allowlist.json`
instead — `{"id": "RUSTSEC-YYYY-NNNN"}` for Rust,
`{"id": "GHSA-..."}`/`PYSEC-...` for Python, each with a non-empty
reason — which the wrapper validates strictly, passes to the tools
(`--ignore`/`--ignore-vuln`), and prints with its reason on every
run. Delete the entry when the bump lands.

**First run (2026-12-15).** cargo-audit found three `serde_json`
1.0.149 advisories (RUSTSEC-2026-0649, RUSTSEC-2026-0650,
RUSTSEC-2026-0659; patched in 1.0.157/1.0.156): remediated by
bumping the exact test-only pin to `serde_json = "=1.0.157"`
(lockfile only otherwise; the release artefact does not link
`serde_json`, so its recorded size/SHA-256 is unchanged).
pip-audit found no known vulnerabilities in the 33 pinned packages.
The allowlist is therefore committed empty, and
`verification/test_dependency_audit.py` pins that empty state with
the stub-tool coverage described in the layout table — allowlisting
a future finding is a conscious change to both files.

## Python gate-script coverage (manual, local only)

The seven non-test scripts above are the trust anchor — fixture
hash pins, the release-artefact gate, the dependency audit, the
Rust coverage audit itself, the Docker `verify` smoke check, the
JavaScript coverage audit itself and
this Python audit itself — so their failure branches (hash
mismatch writes nothing, missing/wrong-version audit tool, artefact
size mismatch, missing/incomplete WASM package or stack import
failure, subprocess failure) get the same treatment as the
Rust baseline (line- and region-coverage, schema 3): a manual,
local-only line- and branch-coverage audit, no percentage gate in
the hooks, and no CI/CD (owner non-goal). The
measurement tool is coverage.py, pinned exact in
`verification/python_coverage_audit.py` as a dev-only host tool
(the ruff precedent: pinned for local development, deliberately
**not** in `requirements-verification.txt` and **not** in the Docker
`verify` image):

```sh
python3 -m pip install coverage==7.18.0                # once per machine, dev-only
python3 verification/python_coverage_audit.py --compare docs/python-coverage-baseline.json
python3 verification/python_coverage_audit.py --json-out docs/python-coverage-baseline.json  # re-record after a measured-source change
python3 -m pytest verification/test_python_coverage_audit.py -q
```

The recorded baseline is `docs/python-coverage-baseline.json`
(schema version 2: per-file statement and branch counts plus
`uncovered_branches` arcs, with `[from, to]` branch arcs and
`to == -1` for exit); the human triage (first statement- and
first branch-run findings, the stubbed tests each uncovered line
and partial branch got, and why every remaining uncovered line or
branch is manual-only — e.g. live-network fixture regeneration,
which the offline suite stubs at the transport) is
`docs/python-coverage-report.md`.
`verification/test_python_coverage_audit.py` pins the
baseline/report/command consistency statically in the fast suite.
Subprocess coverage is enabled, with branch measurement on as
well (`--branch` for the measured process and `branch = True` in
the generated rcfile read via `COVERAGE_PROCESS_START`, plus a
generated `sitecustomize.py`), so the stubbed end-to-end
`wasm-pack`/`node` and `cargo`/`pip-audit` runs count — branches
included — not just the in-process imports; the same mechanism
records the `--help` subprocess entries of `smoke_check.py`, of
the JavaScript audit script and of this audit script itself,
all measured sources.

## Python type checking (mypy, local only)

The harness is type-checked with mypy (pinned `1.18.2`) as a **fast**
`pre-commit` hook (stage `pre-commit`, `files:` scoped to
`verification/*.py`), following the Ruff precedent: the version is
pinned by the `mirrors-mypy` hook `rev: v1.18.2` in
`.pre-commit-config.yaml`, settings live in `pyproject.toml`
(`[tool.mypy]`), and the tool is deliberately **not** in
`requirements-verification.txt` and **not** in the Docker `verify`
image. The hook runs in pre-commit's isolated environment (no host
install needed, no wrapper-script version check); there is no CI/CD.
The manual host equivalent, with the pinned version installed into
the verification interpreter, is:

```sh
python3 -m pip install mypy==1.18.2        # once per machine, dev-only
python3 -m mypy verification/
pre-commit run mypy --all-files            # the hook itself
```

Settings (`[tool.mypy]`, pinned exactly by
`verification/test_precommit_config.py`): `python_version = "3.13"`
(the pinned verification interpreter), `check_untyped_defs = true`
(test-helper and stub-factory bodies are checked, not only annotated
definitions), and `ignore_missing_imports = true` — scoped to the
import boundary only, because the pinned scientific stack ships no
usable stubs for parts of itself (pandas/scipy stub packages are
separate pins; statsmodels/scikit-learn carry no `py.typed` marker)
and the hook environment has none of the stack installed. The
harness's own signatures, annotations and bodies are fully checked
in both environments; no stub packages were added to any pin. The
introductory probe found 5 errors in the gate scripts (the
heterogeneous `dataset` dicts and the int/`None` `seed` in
`generate_fixtures.py`), 10 across `verification/` in annotated
code, and 21 with untyped bodies checked; all are fixed at their
boundaries (the dataset dicts are now a `FixtureDataset` TypedDict
with `seed: int | None` — re-recording the Python coverage baseline
in the same change, +19 statements in `generate_fixtures.py`, 0
branches, still 100% — plus per-branch variable renames and
explicit narrowing in the test helpers), with no per-site
suppression comments anywhere in the harness (pinned by test). Fixture regeneration was
proved byte-identical after the fix: regenerating into a scratch
directory diffed empty against both the pre-change scratch
regeneration and the committed fixtures (same-day `generated_on`).

## JavaScript coverage (manual, local only)

The two production JavaScript sources — the demo logic/glue
(`demo/demo.js`, executed both directly by the pure suite and as
the byte-identical `pkg/demo.js` copy by the web harness) and the
fast-stage checker (`verification/check_javascript.mjs`) — get
the mirror-image manual audit: no percentage gate in the hooks
and no CI/CD (owner non-goal). Measurement is Node >= 20 standard
library only (no npm, no `package.json`, no network at test
time): the audit sets `NODE_V8_COVERAGE` and unions the V8
coverage of the pure suite, the web-glue suite (real `--target
web` package plus stub-package scenarios for the too-short and
still-loading branches) and `test_check_javascript.py` (whose
`node` subprocesses inherit the coverage directory, including
the checker's exported-`main` override scenarios for its
version/spawn/discovery guards).

```sh
./demo/build.sh   # once, and after any demo.js change (built web package + byte-identical copy check)
python3 verification/javascript_coverage_audit.py --compare docs/javascript-coverage-baseline.json
python3 verification/javascript_coverage_audit.py --json-out docs/javascript-coverage-baseline.json  # re-record after a measured-source change
python3 -m pytest verification/test_javascript_coverage_audit.py -q
```

The recorded baseline is `docs/javascript-coverage-baseline.json`
(schema version 1: per-file line counts and `uncovered_ranges`,
branch counts and `uncovered_branches` UTF-16 code-unit arcs —
V8 offsets are code units, not UTF-8 bytes; ranges are
identified by offset because processes split/merge them
differently, while a block's start offset is stable); the
human triage (first per-suite reporter measurement, first union
run, the stubbed tests each uncovered line/branch got, and the
code-unit correction that removed the first baseline's two
fabricated uncovered closing-brace lines) is
`docs/javascript-coverage-report.md`.
`verification/test_javascript_coverage_audit.py` pins the
baseline/report/command consistency statically in the fast
suite.

## Timing baseline (manual, local only)

The work-budgeted exports (`src/limits.rs`) are correctness-tested
by the golden fixtures, but a constant-factor regression (per-window
allocation creeping back into rolling/seasonal code, a budget check
bypassed) would pass every fast check — visit budgets bound counts,
not constant factors. The manual timing audit mirrors the coverage
audits: deterministic shapes mirroring the ignored
`scale_timing_report` test (now median-of-`TIMING_AUDIT_REPETITIONS`,
default 5, with one machine-readable `timing_audit_json` line per
shape) for native release, and the Node WASM subset tabulated in
`docs/api-reference.md` §2.6 from the committed
`examples/node_timing.cjs` (`performance.now()`, same generator,
same median rule). The two over-budget reject shapes (ADF `n=1201`
lag 200; AR `n=300` order 100 horizon 1,000,000) are recorded with
their `err` outcome, so a check that silently stops rejecting —
or starts rejecting an in-budget shape — fails the compare.

```sh
wasm-pack build --release --locked --target nodejs --out-dir pkg
python3 verification/timing_audit.py --compare docs/timing-baseline.json
python3 verification/timing_audit.py --json-out docs/timing-baseline.json --md-out docs/timing-report.md  # re-record after a measured-code change
python3 -m pytest verification/test_timing_audit.py -q
```

The recorded baseline is `docs/timing-baseline.json` (schema
version 1: top-level repetitions/thresholds/toolchain versions
plus per-target/per-shape outcome, error, every run in ms, and
the median); `docs/timing-report.md` is **generated** from it by
`render_markdown` (deterministic, no timestamps) — never edit
either by hand alone. `--compare` thresholds are generous by
design: a median must exceed both 2.0× the baseline median *and*
it by more than 25 ms (calibrated against the documented
pre-optimisation regressions: FFT 784 ms @8,000 was 373× the
2.1 ms post-change figure, rolling features 384 ms @4,000 was
2.3× the 168 ms figure), an outcome flip or a missing/new shape
always fails, and improvements never do — a regression signal on
the recording machine, not a flaky gate. The baseline is
machine-specific (its rustc/Node versions are recorded): compare
on the recording machine, and re-record deliberately in the same
change as any intentional performance change, after reviewing
the timing diff. Timing itself stays manual/opt-in: the fast
suite pins only the audit's offline logic (median/validation/
compare with subprocesses stubbed, the Node script against a
stub package, baseline↔report consistency) and measures no
wall-clock time; nothing here is wired into a hook and there is
no CI/CD bench service (owner non-goals).

## Regenerating fixtures

```sh
.venv-verification/bin/python verification/generate_fixtures.py
git diff verification/fixtures/             # review every change
```

Regeneration needs the network (AirPassengers via
statsmodels/Rdatasets, Mauna Loa directly from NOAA GML) and takes a
few seconds. **Test time never uses the network**: Rust embeds the
fixtures at compile time and the pytest suite reads only committed
files; a static check in `test_golden_fixtures.py` fails if network
APIs appear in the Rust golden tests.

Regeneration is deterministic for a given pinned stack except
`dataset.generated_on` (today's date); review the diff before
committing, exactly like a golden-file update anywhere else.
Out-of-range or empty-bucket *success* cases are impossible by
construction: the generator raises instead of writing them.

**Pinned upstream hashes.** The `sha256_csv` recorded in each
fixture JSON is computed from whatever was downloaded, so it is
self-consistent by construction and cannot catch a silent upstream
revision — NOAA publishes revised values for historical months and
the Rdatasets CSVs can change, and a same-shape revision passes the
loaders' shape/range/continuity checks. To close that gap,
`generate_fixtures.py` carries independent expected SHA-256 pins
for the generated CSV bytes in `EXPECTED_CSV_SHA256` (taken from the
currently committed fixtures; `verification/test_fixture_hash_pins.py`
asserts pin == committed CSV == manifest hash offline, so a
hand-edited fixture that bypasses the generator also fails). All
four datasets are loaded, rendered, and checked against their pins
**before any fixture file is overwritten** — a mismatch aborts
regeneration with exit code 1, lists every mismatched dataset with
its expected and actual hashes, and writes nothing at all. The two
network-fetched datasets (`air_passengers`, `mauna_loa_co2`) are the
point of the pins, but `sunspots` and `synthetic_seeded` are pinned
too rather than exempt: sunspots is bundled with the pinned
statsmodels (a stack bump could change the bundled bytes) and the
synthetic series depends on the pinned NumPy RNG stream/draw code,
so there are no exempt datasets. (Git-diff review remains a backstop,
not the safeguard.)

**Accepting new upstream data (explicit opt-in).** If a mismatch is
a genuine, intended upstream revision, re-run with the deliberate
`--accept-new-upstream-data` flag:

```sh
.venv-verification/bin/python verification/generate_fixtures.py --accept-new-upstream-data
```

The run warns loudly on stderr for each new hash and writes the
regenerated fixtures, but never edits a pin by itself. In the *same
change* you must then: (1) update the affected pin(s) in
`EXPECTED_CSV_SHA256` in `verification/generate_fixtures.py` to the
new hash(es) printed by the run; (2) review and commit the
regenerated `verification/fixtures/`; (3) regenerate and commit the
parity report (`cargo test --locked generate_parity_report --
--ignored --nocapture`, committing both `docs/parity-report.json`
and `docs/parity-report.md`); (4) update the CSV SHA-256 line(s) in
`NOTICE` (and any source/citation/licence text that changed — the
licence-metadata tests enforce the exact-copy rule); and
(5) copy a changed AirPassengers CSV to `demo/air_passengers.csv`
(byte-identical to the fixture). Re-running without the flag must
then pass cleanly — that is the check that the pin update landed.

## Fixture format

`<id>.csv` — header `timestamp_ms,value`, one observation per line,
strictly increasing epoch-ms timestamps (period starts; month/year
lengths vary in ms, and the pre-existing epoch-ms exports never
infer a cadence — the §10.4 calendar exports do so only when
explicitly called). Values are
written exactly (integers plain, otherwise shortest round-trip repr).

`<id>.json` — `schema_version: 1` plus:

- `dataset`: `id`, `title`, `description`, `units`, `frequency`,
  `period`, `timestamp_rule`, `seed` (`null` for real data, `42` for
  the synthetic fixture), `source` (`name`/`url`/`citation`),
  `licence`, `retrieved_via`, `generated_by`, `generated_on`,
  `n_observations`, `sha256_csv` (over the exact CSV bytes).
- `tolerances`: `native` and `wasm`, each `{absolute, relative}` —
  always exactly `1e-8` and `1e-6` respectively; both test suites
  assert this so a regeneration cannot silently loosen them.
- `cases`: one object per check, discriminated by `operation`:
  `mean`, `summary` (`count/start_ms/end_ms/mean/min/max`),
  `count_in_window`, `largest_gap_ms`, `count_gaps_over_ms`,
  `rolling_mean`, `downsample` (with `expected_bucket_starts_ms`),
  `upsample_linear` (with `expected_grid_ms`),
  `descriptive_stats` (expected object
  `count/sum/min/max/mean/std/skew/kurtosis_excess`; §10.8 variant
  cases add `ddof`/`bias_corrected`, absent = defaults), `rolling_std`
  (with `window_ms`), `acf`/`pacf` (with `nlags`; §10.8 variant cases
  add `adjusted`/`fft`/`alpha`/`bartlett_confint` resp.
  `method`/`alpha`, absent = defaults, banded cases recording the
  flat `[values, lower, upper]` expected layout), `adf` (with
  `maxlag`/`regression`; expected object
  `statistic/p_value/critical_1pct/critical_5pct/critical_10pct/n_observations`),
  `seasonal_decompose` (with `period`/`model`; expected object
  `seasonal` (full length), `trend`/`resid` (valid slice only), and
  `trend_start_index`), `stl` (with `period` and the optional
  `seasonal`/`trend`/`low_pass`/`robust`/`inner_iter`/`outer_iter`
  overrides, absent = the documented zero sentinels; expected object
  `seasonal`/`trend`/`resid`, each full length), `mstl` (with
  `periods`, optional `seasonal`/`trend`/`low_pass`/`iterate`/
  `inner_iter`/`outer_iter` overrides, and an optional embedded
  `values` series for the synthetic two-period case; expected flat
  `[trend, seasonal_1, ..., seasonal_k, resid]`), `granger` (with
  `max_lag` and the explicitly recorded bivariate columns
  `y_values`/`x_values`; expected flat lag-major
  `[lag, ssr_f, ssr_f_p, ssr_chi2, ssr_chi2_p, lr, lr_p, params_f,
  params_f_p]` per lag), `var_fit` / `var_select_order` /
  `var_forecast` / `var_irf_fevd` (with the case's embedded flat
  row-major `endog_values` matrix, `n_series`, optional
  `exog_values`/`n_exog`, and `order`/`maxlags`/`steps`/`periods`/
  `exog_future` as applicable; expected flat layouts identical to the
  four §10.15 exports), `johansen` (with the embedded flat row-major
  `endog_values` matrix, `n_series`, `k_ar_diff` and `det_order`;
  expected flat layout identical to the §10.18 export), `vecm_fit` /
  `vecm_forecast` (with the embedded flat row-major `endog_values`
  matrix, `n_series`, optional `exog_values`/`n_exog`, `k_ar_diff`,
  `coint_rank`, `deterministic` and `steps`/`exog_future` for the
  forecast; expected flat layouts identical to the §10.19 exports),
  `lag_features`
  (with `max_lag`; expected flat
  past-only matrix), `rolling_features` (with `window_ms`; expected
  flat `n × 7` rows), `differenced` (with `lag`), `dominant_fft`
  (expected object `period/power/bin/frequency`), and
  `feature_selection` (with `method`/`max_lag`; the candidate matrix
  is the past-only lag matrix and the target is the current value;
  expected object `scores`/`ranking`), `multi_feature_selection`
  (with `method`/`target_index` and the stored aligned `series`
  entries; expected object `scores`/`ranking` over original column
  indices), `rfe` (with `max_lag`/`k`; the same past-only lag matrix
  and current-value target; expected object `ranking`/`support` from
  scikit-learn `RFE(LinearRegression(), step=1)`), and
  `calendar_sine` (with `period`/`zone`; expected
  flat `sin(π·f)` values — generator: pandas tz-aware boundaries,
  pytest recomputation: `zoneinfo`/`datetime` local dates), the missing-data operations
  `impute_series` (with `method`), `interpolate_series` (with
  `kind`/`max_gap_ms`), and `upsample_series` (with the grid fields,
  `kind`, `max_gap_ms`, and `expected_grid_ms`) — each recording
  `missing_seed: 1234` and explicit `missing_indices` into the
  fixture series (seeded interior draws plus deterministic
  edge/all-missing sets; NaN itself is never stored in JSON) — and
  the count-window/EWMA operations `rolling_mean_window` /
  `rolling_std_window` / `rolling_features_window` (with
  `kind`/`window`/`min_periods`) and `ewma` / `ewma_std` (with
  `mode`/`parameter`/`adjust`), and the prediction operations
  `forecast_seasonal_naive` / `forecast_ses` / `forecast_holt` /
  `forecast_holt_winters` / `forecast_ar` / `forecast_theta`
  (AirPassengers and CO2
  fixtures only; with `train_n`/`horizon` and `period`/`order`/
  `model`/`deseasonalize` as applicable; expected object
  `forecasts`/`mae`/`rmse`/`mape` over the contract's fitted window,
  plus top-level `test_metrics` scored against the held-out slice),
  `forecast_ets` (AirPassengers, CO2 and sunspots; with
  `train_n`/`horizon`/`period`/`criterion`/`alpha`; expected object
  `forecasts`/`lower`/`upper`/`selected`/`selected_label`/`aic`/
  `aicc`/`bic`/`interval_method`), `forecast_uc` (AirPassengers, CO2
  and sunspots; with `train_n`/`model`/`seasonal_period`/`cycle`/
  `ar_order`/`horizon`/`alpha`; expected object
  `forecasts`/`lower`/`upper`/`log_likelihood`/`aic`/`bic`/
  `parameters`/`parameter_names`), and the §10.14 rolling-origin
  backtests `forecast_backtest` (AirPassengers and CO2; with
  `model`/`mode`/`initial_train`/`step`/`horizon`/`period`/`order`;
  origins from `TimeSeriesSplit` in the documented equivalent
  configuration, expected per-fold `origins`/one-step and h-step
  forecast/error arrays plus pooled `mae`/`rmse`/`mape`),
  and the §10.11 expanded-feature operations `lag_lead_features`
  (with `lags`/`leads`), `calendar_features` (with
  `features`/`zone`; pandas generator fields, `zoneinfo` pytest
  recomputation, plus the DST fixture in `America/New_York`),
  `scale_matrix` (with `method`/`n_features`/`source_max_lag`/
  `fit_rows` training rows; scikit-learn scalers) and
  `one_hot_encode` (with `calendar_features`/`fit_rows`;
  scikit-learn `OneHotEncoder`), `rolling_features_selected` /
  `rolling_features_window_selected` (with `columns`),
  `welch_psd` / `spectrogram` (with `fs`/`window`/`nperseg`/
  `noverlap`/`scaling`/`normalised`; SciPy `signal` at the pinned
  contract §10.11 options), `dominant_windowed_fft` (with
  `window`/`normalised`; explicit rFFT phase/normalised power), and
  `lomb_scargle` (with an explicit angular-frequency grid or
  `frequency_start`/`frequency_end`/`frequency_step`,
  `normalised`, `include_peak`; SciPy `signal.lombscargle` on the
  documented epoch-ms-to-seconds mapping, including the gapped
  AirPassengers `sample_indices` case).
  Error paths carry
  `expect_error` instead of `expected` and must fail with an error
  containing that substring (empty bucket, extrapolation outside the
  observed range, gap exceeding `max_gap_ms`, ACF lag at/over the
  sample size, seasonal period without two complete cycles, invalid
  forecast horizon, AR order leaving no residual degrees of freedom).
  Expected floats are stored at full `repr` precision — never rounded.

Comparison rule everywhere (Rust and pytest):
`|actual - expected| <= absolute + relative * |expected|`, with
`1e-8` for native Rust, `1e-6` for the WASM Rust test, and `1e-9`
for the Python recomputation against the fixture (tighter, because
both sides are float64 Python). Integer-valued results (counts, gaps,
timestamps, bucket/grid starts) are compared exactly. Forecast cases
are the one exception, by design (contract §10.3): seasonal-naive
uses the global rule above; AR cases carry per-case
`forecast_relative_tolerance`/`metric_relative_tolerance` of `1e-6`
(pure relative, for the QR-vs-SVD rounding gap); optimised-smoother
cases carry `0.06`/`0.15`, because Rust's fixed-initialisation
Nelder-Mead optimiser is not statsmodels' L-BFGS-B, and Theta cases
carry `1e-4`/`1e-4` deseasonalised (`1e-3`/`1e-3` without, where the
SES optimum sits on the `alpha = 1` boundary and statsmodels stops at
0.99987), and ETS cases carry forecasts `0.06`, AIC/BIC `0.01` and
interval half-widths `1e-4` (statsmodels exact closed form) or `0.15`
(its seeded simulation), with the selected code/label exact, and
structural (`forecast_uc`) cases carry forecasts `0.06`, interval
half-widths `0.15` and log-likelihood/AIC/BIC `1e-3` relative against
the multi-start exact-diffuse statsmodels reference (its parameter
vector is recorded but not tolerance-checked), and GARCH-family cases
carry `parameter_relative_tolerance` `0.02` (mu/omega/alpha/gamma/beta,
persistence, log-likelihood and AIC/BIC) and
`variance_relative_tolerance` `0.05` (conditional-variance path and
variance forecasts) against arch fitted with `rescale=False` (arch's
default rescaling would report the likelihood and criteria of the
rescaled series), while ARCH-LM cases use the global rule against
statsmodels `het_arch` — those cases
assert metric/forecast closeness to the statsmodels
heuristic-initialisation reference, and pytest additionally bounds
the reference against statsmodels' default estimated-initialisation
fit (train RMSE within 10%, forecasts within 10%) and, for AR,
against `ARIMA(p, 0, 0)` maximum likelihood (train RMSE within 10%,
forecasts within 15%). The statsmodels-derived fixture values
themselves are recomputed in pytest at `1e-6`, since iteratively
optimised fits can drift at that level across BLAS builds.

## Datasets, provenance and licence

| Fixture | Data | Source (as recorded in the JSON) | Licence |
| --- | --- | --- | --- |
| `air_passengers` | 144 monthly totals (thousands of international airline passengers), 1949-01-01..1960-12-01, timestamps at month starts | R `datasets::AirPassengers` via Rdatasets, fetched by statsmodels `get_rdataset`; Box, Jenkins & Reinsel (1976), series G | Rdatasets redistribution of the R data (repository licence GPL-3; Rdatasets records the underlying R data as believed free to redistribute) |
| `mauna_loa_co2` | 468 monthly mean CO2 values (ppm) at Mauna Loa, 1959-01-01..1997-12-01 (pinned range = classic monthly span), timestamps at month starts | NOAA Global Monitoring Laboratory monthly file `co2_mm_mlo.txt` (early data via C. D. Keeling, Scripps) | Free public use with attribution/citation per the NOAA GML data-use notice in the source header. NOAA flags a few source-interpolated months (e.g. 1975-12, 1984-04); those published averages are kept as-is |
| `sunspots` | 309 yearly sunspot numbers, 1700-01-01..2008-01-01, timestamps at 1 January (negative epoch ms before 1970) | National Geophysical Data Center, bundled with statsmodels (`datasets.sunspots`, loaded offline) | Public domain, per the statsmodels dataset metadata |
| `synthetic_seeded` | 23 irregular points, deliberately **not** observed data: exercises irregular spacing and the large-gap paths the regular real series cannot | Generated by `generate_fixtures.py`: `numpy.random.default_rng(42)` — `integers(400, 1601, size=25)` increments, then `normal(50, 10, size=26)` rounded to 4 dp; indices 11–13 dropped for the gap. Draw order is part of the pinned definition and is re-derived by pytest | Generated for this project; no external data |
| `calendar_dst_business_day` | 8 generated America/New_York business-day midnights, 2024-03-07..2024-03-18 across the 2024-03-10 spring-forward, with literal values `[3, 5, 4, 7, 6, 8, 9, 11]` | Generated by `generate_fixtures.py` (`pandas.bdate_range("2024-03-07", periods=8, tz="America/New_York")`, offline; CSV SHA-256 pinned like the other four) | Generated for this project; no external data |

The redistributable attribution copy of this table is the repo-root
`NOTICE` file (source, citation, and licence quoted exactly from each
manifest, with the CSV SHA-256 tying attribution to bundled file);
the crate itself is MIT-licensed (`LICENSE`), which does not licence
these datasets. `verification/test_licence_metadata.py` guards
`Cargo.toml` licence/repository, the `LICENSE` text, the `NOTICE`
attributions, and their `pkg/`/Docker packaging.

Fixed-seed policy: the only stochastic element anywhere is the
synthetic fixture, pinned to seed `42` above. Real-data cases are
deterministic (no sampling), so their `seed` is recorded as `null`.

## Which Python libraries compute what

- Generator (NumPy): explicit searchsorted windows for rolling
  `(t - window, t]`, per-bucket aggregation, `numpy.interp` for
  upsampling, NumPy reductions for summary/counts/gaps.
- Calendar references (generator and pytest): pandas
  `DatetimeIndex.inferred_freq` (labels `MS` for AirPassengers/CO2,
  `YS-JAN` for sunspots, `None` for the synthetic irregular series,
  `B` for the tz-aware DST fixture), `Timestamp`/`tz_localize` for
  ISO parsing (pandas also rejects leap-second `:60`), and
  `bdate_range`/`CustomBusinessDay` for business-day grids.
- Pytest recomputation (independent paths): pandas time-based
  `rolling(window=Timedelta, min_periods=1)` — its closed-right
  semantics match the contract's `(t - window, t]` (verified during
  development) — pandas `resample(closed="left", label="left",
  origin=start)` for downsampling, SciPy `interp1d(kind="linear")`
  for upsampling. The downsample recomputation restricts the series
  to `[start, end)` first, because pandas resampling alone would let
  the final truncated bucket absorb samples at/after `end`.
- Generator (analytics): SciPy `stats.skew`/`kurtosis` (defaults) for
  descriptive moments; direct NumPy formulas for ACF
  (`adjusted=False`), rolling population std, and seasonal
  decomposition (explicit centred-filter convolution); a
  Levinson-Durbin recursion on adjusted autocovariances for PACF;
  statsmodels `adfuller(autolag=None)` for the explicit ADF cases
  and `adfuller(autolag="AIC"/"BIC"/"t-stat")` for the §10.9
  autolag cases (the MacKinnon surfaces are library-defined
  reference data), an independent NumPy least-squares design for
  the ADF `exog` cases (statsmodels 0.15 has no exog mode), and
  statsmodels `kpss` for the KPSS cases, arch `PhillipsPerron`
  (tau and rho) for the Phillips-Perron cases with the resolved lag
  passed explicitly, statsmodels `het_arch` for the ARCH-LM cases,
  arch `arch_model(..., mean="Constant", vol="GARCH", p=1, q=1,
  rescale=False).fit()` for the GARCH(1,1) cases (first differences of
  the AirPassengers and a Sunspots prefix, recorded explicitly in the
  case), the same for `vol="GARCH", p=1, o=1, q=1` (GJR-GARCH) and
  `vol="EGARCH", p=1, o=1, q=1` (EGARCH, whose multi-step forecasts are
  arch's seeded simulation mean), and statsmodels
  `grangercausalitytests` (column pair `[y, x]`, `addconst=True`)
  for the bivariate Granger cases pairing the AirPassengers and CO2
  fixtures, statsmodels `MSTL(periods, windows, iterate, stl_kwargs)`
  `.fit()` for the MSTL cases (single-period AirPassengers and the
  synthetic two-period series under the defaults and explicit
  windows/iterations), and statsmodels `VAR(endog, exog)` `fit`/`select_order`
  (`p >= 1` slice) / `forecast` / `irf`/`fevd` for the §10.15 VAR
  cases on the synthetic fixture's embedded seeded matrix, and
  statsmodels `VECM(endog, exog, k_ar_diff, coint_rank,
  deterministic)` `fit`/`predict` for the §10.19 VECM cases (the
  criteria are derived from its `llf` and the documented reduced-rank
  parameter count), and statsmodels `VARMAX(endog, exog, order=(p, q),
  trend=...)` `fit`/`get_forecast` for the §10.20 VARMAX cases
  (`params`, `bse`, `llf`, `aic`, `bic`, `hqic` and the forecast
  intervals; the generator records the same reference).
- Generator (features): explicit NumPy loops for the past-only lag
  matrix, rolling feature rows (direct centred slope/autocorrelation
  formulas) and lagged differences; `numpy.fft.rfft` raw power for
  the dominant FFT case; SciPy `pearsonr`/`spearmanr` and
  scikit-learn `f_regression`/`mutual_info_regression`
  (`n_neighbors=3`, `random_state=42`) for selection scores over the
  lag matrix vs the current value, with the ranking derived by the
  documented criterion/tie-break rule.
- Pytest recomputation (independent paths, analytics): pandas
  `rolling(...).std(ddof=0)`; SciPy `stats.skew`/`kurtosis`; and
  statsmodels itself — `acf`/`pacf` under each case's §10.8 options
  (base cases: FFT-path/direct `acf(adjusted=False)` and default
  `ywadjusted` PACF against the generator's direct formulas),
  `adfuller` (explicit and §10.9 autolag cases, with the flat
  boundary's `maxlag=0` mapped back to statsmodels' inferred-cap
  `maxlag=None`; `exog` cases via an independent NumPy design),
  `kpss`, arch's `PhillipsPerron` (statistic, Z-alpha cross-check,
  p-value and 1/5/10% critical values, lag resolution), `het_arch`
  for ARCH-LM, arch `arch_model(..., rescale=False)` for the
  GARCH-family parameters, likelihood, criteria, variance path and
  forecasts,
  `grangercausalitytests`,
  and `seasonal_decompose` under the §10.9
  `two_sided`/`extrapolate_trend` options and its own
  DatetimeIndex period inference for the `period=0` cases (whose
  NaN trend/resid edges are sliced to the contract's valid indices
  before comparison), for `stl` an independent pure-Python port
  of the NETLIB STL algorithm (written from the published algorithm,
  using `np.partition` for the robust median where the Rust side
  sorts) rather than statsmodels itself, which is the generator's
  reference, and for `mstl` the same pure-Python STL port driven
  through the MSTL period/iteration loop (again independent of the
  generator's statsmodels `MSTL`).
- Pytest recomputation (independent paths, features): column-sliced
  lag matrices (against the generator's explicit walks), pandas
  `diff` for differencing, pandas rolling aggregates +
  `numpy.polyfit` slopes + per-window statsmodels ACF for rolling
  feature rows, SciPy `rfft` (against the generator's `numpy.fft`)
  for the dominant FFT case, and SciPy/`sklearn` scores recomputed
  through fresh calls for selection. Rust is the third
  implementation: direct formulas, a Householder-QR ADF solve
  with ported MacKinnon tables, a normal CDF via the incomplete
  gamma function, a DFT (direct at/below 1,024 samples, Bluestein
  FFT above), and a Kraskov MI estimator that
  replicates scikit-learn's `random_state=42` MT19937 jitter draws
  (legacy polar Gaussian, row-major then target order) — without
  the jitter the neighbour counts on quantised real series differ
  and MI moves by ~1e-2, far above the 1e-8 golden tolerance.
- Generator (missing data, §10.6): pandas `fillna` fills
  (`ffill`/`bfill`/`fillna(0)`) for imputation; explicit
  observed-sample interpolation for the dense/grid kinds
  (time-weighted linear, time-nearest with ties to the earlier
  sample, previous/next steps, and a dense-solve not-a-knot
  cubic spline in a normalised coordinate). Pytest recomputes
  fills through pandas and the kinds through SciPy `interp1d` /
  `CubicSpline` (default boundary) over the observed samples —
  pandas `interpolate(method="linear")` is positional on
  datetime indexes, a documented deviation from the crate's
  time-weighted form.
- Generator (prediction): explicit last-cycle repeat for
  seasonal-naive; NumPy `lstsq` conditional OLS for AR(p) (recursive
  forecasts); statsmodels
  `ExponentialSmoothing(initialization_method="heuristic").fit(optimized=True)`
  for SES/Holt/Holt-Winters, with train metrics sliced to the Rust
  contract's fitted windows from its `fittedvalues`; statsmodels
  `ThetaModel(period=, deseasonalize=, use_test=False)` for Theta,
  with the metrics reconstructed from the fitted `alpha` and the
  classical seasonal component; statsmodels `ETSModel` with
  `initialization_method="heuristic"` over the documented
  error/trend/seasonal grid, multi-start `fit` per candidate in
  external `(alpha, beta, gamma)` coordinates (the same fixed starts as
  the Rust optimiser), selecting by AIC/AICc/BIC and taking the
  winner's forecasts, exact-or-simulated `pred_int` intervals and
  criteria. All fits use
  the training slice only (`values[:train_n]`); the held-out slice
  contributes only the recorded `test_metrics`.
- Pytest recomputation (independent paths, prediction): explicit
  shift for seasonal-naive; statsmodels `AutoReg(trend="c")` (pinv
  OLS, against the generator's `lstsq`) for AR, plus a loose
  comparison against `ARIMA(p, 0, 0)` maximum likelihood;
  statsmodels `ExponentialSmoothing` heuristic-init fits recomputed
  through fresh calls for the smoothers, plus loose bounds against
  the default estimated-init fit; an independent `ThetaModel` fit
  plus `ExponentialSmoothing` fitted-value reconstruction at the
  fitted `alpha` for Theta; the same ETSModel grid re-fitted with a
  different simulated-interval seed for ETS. Rust is the implementation
  under test: fixed heuristic initial states with a deterministic
  multi-start Nelder-Mead search over smoothing parameters only
  (contract §10.3), the state-space core's bounded optimiser plus ETS
  selection (contract §10.13; the diffuse Kalman filter is the general
  state-space core for the VAR follow-ons), and Householder-QR OLS
  for AR.
- statsmodels is used at generation time for the two dataset loaders
  (`get_rdataset`, bundled `sunspots`).

## Prediction verification results (measured 2026-12-14; statsmodels columns re-measured 2026-12-15 on statsmodels 0.15.0, unchanged at 3 dp)

Strict splits, no leakage (fits see the training slice only; no
scaling is used by any model): AirPassengers train 120 / horizon 24
(1959–1960 held out), CO2 train 444 / horizon 24 (1996–1997 held
out), period 12, AR order 3. Train RMSEs are over each model's
contract fitted window; "estimated" is statsmodels'
`ExponentialSmoothing` default (`initialization_method="estimated"`)
for the smoothers and `ARIMA(3, 0, 0)` MLE for AR; test RMSEs score
the respective forecasts against the held-out slice.

| Series | Model | Rust train RMSE | statsmodels heuristic train RMSE | statsmodels estimated / ARIMA train RMSE | Rust test RMSE | statsmodels estimated / ARIMA test RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| AirPassengers | seasonal-naive | 32.506 | — (exact formula) | — | 76.995 | — |
| AirPassengers | SES | 28.719 | 28.719 | 28.719 | 137.329 | 137.329 |
| AirPassengers | Holt | 28.658 | 28.658 | 28.657 | 113.874 | 115.704 |
| AirPassengers | Holt-Winters additive | 11.189 | 11.948 | 11.559 | 35.535 | 35.762 |
| AirPassengers | Holt-Winters multiplicative | 9.699 | 9.795 | 9.471 | 35.424 | 32.489 |
| AirPassengers | AR(3) OLS | 26.579 | 26.579 (AutoReg) | 26.634 (ARIMA) | 159.717 | 172.420 (ARIMA) |
| CO2 | seasonal-naive | 1.400 | — (exact formula) | — | 2.440 | — |
| CO2 | SES | 1.198 | 1.198 | 1.198 | 3.183 | 3.183 |
| CO2 | Holt | 0.927 | 0.927 | 0.915 | 15.281 | 15.281 |
| CO2 | Holt-Winters additive | 0.307 | 0.305 | 0.289 | 0.377 | 0.447 |
| CO2 | Holt-Winters multiplicative | 0.304 | 0.298 | 0.280 | 0.376 | 0.410 |
| CO2 | AR(3) OLS | 0.734 | 0.734 (AutoReg) | 0.736 (ARIMA) | 3.722 | 4.461 (ARIMA) |

Reading: SES/Holt sit at the same (boundary) optimum as statsmodels
on both series; Holt-Winters train RMSEs are within −6%…+9% of the
estimated-init fit with point forecasts within 3.6% of the
heuristic fit (largest: AirPassengers additive at horizon 24);
AR-OLS train RMSEs are within 0.2% of ARIMA-MLE while 24-step
forecasts differ by up to 7.8% (AirPassengers), the expected
estimator difference, not an implementation error — the OLS values
themselves are pinned exactly against `AutoReg`/`lstsq`. Test
RMSEs are *not* optimised by either side and differ more (e.g.
AirPassengers multiplicative Holt-Winters 35.4 Rust vs 32.5
estimated-init statsmodels): they are reported for honesty, not
asserted beyond the loose pytest bounds.

The Theta cases (not in the table above) match statsmodels
`ThetaModel` at the documented per-case tolerances: the pooled
parity maximum relative error is 7.9e-5 (the `alpha = 1` boundary,
no-deseasonalisation case; the deseasonalised cases stay within
1e-6). Train RMSEs are 9.123 (AirPassengers, deseasonalised) /
28.720 (raw) and 0.310 / 1.198 (CO2); held-out test RMSEs are
71.361 / 122.824 and 0.941 / 2.712 respectively.

The §10.12 forecast-options cases (same strict splits) extend the
table: AR `AIC` selection picks order 8 (the search cap) on both
series with margins of 9.6 (AirPassengers) / 143.8 (CO2) AIC points
over the runner-up, asserted exactly against a recomputed
statsmodels `AutoReg(trend="c")` search in the pytest harness, with
forecasts at the 1e-6 AR tolerance (parity-report max relative
error ~2e-14 pooled); the `BIC` search with detrend+deseasonalise
preprocessing likewise selects 8 on AirPassengers, and the `AIC`
search with `"standard"` scaling still selects 8 there — both
harnesses score the `AutoReg` criterion on the common pre-scale
SSR (`divisor² · SSR_scaled`), since the scaled SSR directly
would select 5 (`"standard"`) or 2 (`"minmax"`) through the
order-varying `nobs` term. Holt-Winters
period searches select the true period 12 on both series (exact
assertions); seasonal-naive BIC search with detrending likewise
selects 12 at 1e-6. Damped Holt/Holt-Winters, log and Box-Cox
(fixed `lambda = 0.5` multiplicative Holt-Winters; estimated
`lambda` SES: AirPassengers `0.084`, CO2 `-3.225`, recorded in the
fixtures and recomputed via SciPy `boxcox_normmax` /
statsmodels `use_boxcox=True`), and the preprocessed SES case all
pass at the documented per-case 6% forecasts / 15% metrics
tolerances against statsmodels heuristic-init fits; the generated
parity report records pooled maxima of ~0.106 relative for
Holt-Winters options (a training metric inside the 15% allowance),
~0.005 for SES options, and ~1e-8/1e-14 for Holt/AR options. These
are the *measured* deviations, not fitted bounds.

## Parity / tolerance report (generated)

`docs/parity-report.json` (full precision) and `docs/parity-report.md`
(rounded table) summarise, per golden operation, the maximum absolute
error and maximum relative error (`|actual - expected| / |expected|`
over non-zero expected values) between the **native Rust** actuals and
the Python fixture `expected` values, plus success/error case counts
and float-comparison counts. Integer-valued results are compared
exactly and record no float comparisons (`max_abs_error = 0` by
construction); `crate_version` has no golden case (exact string,
asserted natively). Forecast rows pool horizon forecasts with the
`mae`/`rmse`/`mape` training metrics; the optimised smoothers are
bounded by their per-case 6%/15% relative tolerances (their pooled
maxima are therefore visibly larger — Holt-Winters `max_rel_error`
≈ 0.10 is a training-metric value inside the 15% metric allowance),
while AR uses its per-case 1e-6 pure-relative rule and everything
else the global 1e-8 native rule.

Regeneration is deterministic (operations sorted, no timestamps):

```sh
cargo test --locked generate_parity_report -- --ignored --nocapture
git diff docs/parity-report.json docs/parity-report.md   # review, then commit both
```

Freshness is enforced without any CI/CD (owner decision, §Layout):
the ordinary `parity_report_matches_golden_fixtures` native test
re-aggregates every golden case and compares against the committed
JSON (counts exact; error magnitudes with a 1e-9 relative allowance
absorbing last-ulp codegen variation, e.g. on the FFT power), so the
local `cargo-test` pre-commit hook fails on a stale report;
`verification/test_documentation.py` additionally checks the
Markdown table against the JSON and that every exported function is
covered. The WASM run (`wasm-pack test --node`, 1e-6) is asserted by
the golden tests themselves and is not re-aggregated into the report.

## Commands (expected runtime, local machine)

| Command | What it proves | Typical time |
| --- | --- | --- |
| `cargo test --locked` | Native golden cases at 1e-8 + provenance record + parity-report freshness + boundary sweep | a few seconds after first build |
| `cargo test --locked generate_parity_report -- --ignored --nocapture` | Regenerate `docs/parity-report.{json,md}` (review the diff; commit both files) | ~1 s after build |
| `python3 -m pytest verification/test_documentation.py -q` | Documentation completeness (exports everywhere, goals/quickstart/unsupported/deviations/licences, parity JSON↔MD) | <1 s |
| `python3 -m pytest verification/test_licence_metadata.py -q` | Licence/repository metadata, `LICENSE`↔SPDX match, exact `NOTICE` dataset attributions, `pkg/`/Docker licence packaging | <1 s |
| `wasm-pack test --node` | WASM golden cases at 1e-6 (fixtures embedded, no network) + boundary sweep over the real exports | ~40 s first compile, seconds after |
| `python3 -m pytest verification/test_golden_fixtures.py -q` | Fixture integrity, provenance, seeded-series pin, independent recomputation (incl. statsmodels smoother/ARIMA fits) | ~4 s |
| `python3 -m pytest verification/test_fixture_hash_pins.py -q` | Pinned CSV hashes: pin == committed CSV == manifest, same-shape revision fails with nothing overwritten, `--accept-new-upstream-data` opt-in path (all offline) | <1 s |
| `python3 -m pytest verification/ -q` | Whole Python suite (includes the above) — the pre-push hook | a few seconds |
| `python3 -m pytest verification/test_release_artefact_check.py -q` | Release-artefact gate logic: record parsing (README/DOCKER agreement), measuring/verification, and the script end-to-end against stub `wasm-pack`/`node` (no toolchain) | <1 s |
| `python3 verification/audit_dependencies.py` | Dependency-vulnerability audit — the pre-push `cargo-audit`/`pip-audit` hooks: pinned cargo-audit 0.23.0 over `Cargo.lock` + pinned pip-audit 2.10.1 over `requirements-verification.txt`, with tool-version checks and the reviewed allowlist (network: advisory databases) | seconds (first cargo-audit run clones the RustSec DB) |
| `python3 -m pytest verification/test_dependency_audit.py -q` | Audit wrapper logic offline: pinned-version/doc agreement, pre-push wiring, allowlist schema, end-to-end against stub `cargo`/`pip-audit` (clean/vulnerable/mismatched/missing paths) | <1 s |
| `python3 verification/python_coverage_audit.py --compare docs/python-coverage-baseline.json` | Python gate-script line- and branch-coverage (manual audit only; pinned dev-only coverage.py `--branch`, not in `requirements-verification.txt`/Docker `verify`; subprocess runs measured via `COVERAGE_PROCESS_START`) | seconds |
| `python3 -m pytest verification/test_python_coverage_audit.py -q` | Python-coverage audit static pins: baseline/report/command consistency, manual-only/dev-only wiring, wrapper helpers with stubbed `subprocess` | <1 s |
| `python3 -m mypy verification/` (pinned `mypy==1.18.2`; also the fast `mypy` pre-commit hook) | Static type check of the whole harness (`[tool.mypy]`: py313, `ignore_missing_imports`, `check_untyped_defs`; dev-only, not in `requirements-verification.txt`/Docker `verify`, no CI/CD) | seconds |
| `./demo/build.sh && python3 verification/javascript_coverage_audit.py --compare docs/javascript-coverage-baseline.json` | JavaScript line/branch coverage of `demo.js` + checker (manual audit only; Node >= 20 stdlib `NODE_V8_COVERAGE` union, built web package required) | seconds |
| `python3 -m pytest verification/test_javascript_coverage_audit.py -q` | JavaScript-coverage audit static pins: baseline/report/command consistency, manual-only wiring, V8 summarising helpers with stubbed subprocesses | <1 s |
| `wasm-pack build --release --locked --target nodejs --out-dir pkg && python3 verification/timing_audit.py --compare docs/timing-baseline.json` | Timing-baseline audit (manual only, never a hook): median-of-5 native release + Node WASM (`examples/node_timing.cjs`) shapes incl. over-budget rejects vs the recorded baseline (2.0× + 25 ms thresholds) | seconds |
| `python3 -m pytest verification/test_timing_audit.py -q` | Timing-audit static pins: baseline/report/shape consistency, manual-only wiring, median/validation/compare logic offline (subprocesses stubbed, Node script vs stub package); no wall-clock timing | <1 s |
| `python3 -m pytest verification/test_smoke_check.py -q` | Docker `verify` smoke check offline: stubbed stack imports (versions/`unknown`/failure), missing/incomplete/complete WASM package, `main()` paths, `--help` entry | <1 s |
| `python3 verification/check_release_artefact.py` | Release gate itself — the pre-push `release-artefact-check` hook: release `--target nodejs` build + `node examples/node_placeholder.cjs`, release `--target web` build + offline demo web-glue harness (`node --test demo/demo.web.test.mjs`) against that scratch build, measured `.wasm` size/SHA-256 vs the record in `README.md`/`DOCKER.md` | seconds after the first release compile |
| `node --test demo/demo.test.mjs` | Browser-demo pure logic (CSV parsing, time split, metrics, export wrappers, SVG chart) against a stub WASM module; no build needed | <1 s |
| `node --test demo/demo.web.test.mjs` | Browser-demo glue (`fetchChecked`/`initBrowser`, wasm init from fetched bytes, SubtleCrypto + fallback, DOM tables, submit/click handlers, error display, fetch-failure startup error) against the real `--target web` package in `pkg/` (after `./demo/build.sh`, or `DEMO_WEB_PKG_DIR`): Node >= 20 stdlib only, minimal DOM parsed from the package `index.html`, fetch stub serving only the bundled CSV/`.wasm` from disk; no browser, no network | <1 s |
| `python3 -m pytest verification/test_browser_demo.py -q` | Browser-demo static wiring (HTML ids ↔ JS, exported API, dataset identity with the AirPassengers fixture, build/Docker packaging) plus the Node core tests above when Node is present | <1 s |
| `.venv-verification/bin/python verification/generate_fixtures.py` | Regenerate fixtures (network; pinned-hash check runs first and aborts with nothing written on a mismatch; review the diff) | a few seconds |
| `.venv-verification/bin/python verification/generate_fixtures.py --accept-new-upstream-data` | Explicit opt-in regeneration accepting new upstream data (warns per new hash; update `EXPECTED_CSV_SHA256`, parity report, and `NOTICE` in the same change) | a few seconds |

The fast `cargo-test` pre-commit hook already runs the native golden
tests, the fast `mypy` hook type-checks the changed harness files
(pinned `mypy==1.18.2`, local only — see *Python type checking*
above), and the fast `node-check-demo-test` hook syntax-checks each
changed JS/CJS/MJS file (`node verification/check_javascript.mjs`,
Node >= 20 standard library only) and runs the demo pure-logic suite
(`node --test demo/demo.test.mjs`) whenever JS files change; the
web-glue harness stays in the pre-push release gate, which builds its
web package. The pre-push `wasm-pack-test`, `release-artefact-check`,
`verification-pytest`, `cargo-audit`, and `pip-audit` hooks run the
WASM, release-artefact, Python, and dependency-audit sides. The fast
cargo hooks carry `--locked`, matching the commands documented above
and in `README.md`. There is intentionally no CI/CD anywhere in this
repository.

Both Rust pipelines above also run the deterministic boundary
sweep (`src/boundary_sweep_tests.rs`, part of `cargo test --locked`
and `wasm-pack test --node`): a fixed-seed xorshift64* generator
plus a systematic adversarial table drive every export with
boundary shapes/parameters (empty/singleton series, duplicate and
unsorted timestamps, NaN/±inf/`-0.0`/`±1e308`/constant values,
lag/period/order/horizon at `0`/`1`/`n-1`/`n`/`u32::MAX`,
window/step/bounds at `i64::MIN`/`i64::MAX`), asserting
documented-shape finite `Ok` outputs or catchable `Err` values —
never a panic — and requiring both outcomes per fallible export.
Native runs the internal `compute_*` layer (exported wrappers
cannot construct `JsValue` errors off-WASM); WASM runs the real
exports. A static guard in `verification/test_wasm_boundary.py`
keeps the sweep wired into both pipelines.

The release-artefact record (size/SHA-256 in `README.md` and
`DOCKER.md`) has the same freshness workflow as the parity report:
when a change legitimately moves the built `.wasm`, update both
documents with the measured values in the same change — the
`release-artefact-check` hook fails (printing the measured values)
while they are stale. Unlike the parity report it is not generated
code; `verification/check_release_artefact.py` parses the record and
compares it against both release builds, and
`verification/test_release_artefact_check.py` pins that logic
against stub toolchains so the fast suite needs no Rust toolchain.

## Adding a dataset or case

1. Add a loader in `generate_fixtures.py` with full provenance
   (source, citation, licence, retrieval method) and a `check_series`
   call; pin any range/seed constants in code, and add the dataset's
   generated-CSV SHA-256 to `EXPECTED_CSV_SHA256` (regeneration
   refuses unpinned datasets). For a network-fetched dataset, record
   it in `NETWORK_FETCHED_DATASET_IDS` too.
2. Pick case parameters from the series itself (count windows inside
   the data, buckets that are non-empty, grids inside the observed
   range) and add the three generic error cases; the generator
   refuses success cases that would violate the contract.
3. Regenerate, review the fixture diff, and extend: the Rust dispatch
   in `src/golden_tests.rs` (only for a new `operation`), the pytest
   recomputation in `verification/test_golden_fixtures.py`, and the
   coverage assertions (`REQUIRED_OPERATIONS`, expected fixture ids).
4. Run all three suites above at their stated tolerances.
