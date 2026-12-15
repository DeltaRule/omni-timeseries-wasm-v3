# Project skills

This file is the canonical record of the agent skills chosen for this
project and how each one applies here. The skills below were found by
searching skills.sh with `omni-skill-search` during planning (the catalog
is local to the agent environment; see "Re-search procedure" below for
how to repeat a search). Load the matching skill before planning,
implementing, or reviewing work in its area, and update this file in the
same change whenever a new skill is adopted — including the searches
that returned no match, so later tickets do not redo dead-end queries.

## Chosen skills at a glance

| Skill | Found by (`omni-skill-search`) | Governs |
| --- | --- | --- |
| `rust-wasm` | `rust wasm` | The `wasm-bindgen` surface, crate types, WASM testing, artefact size |
| `timeseries-analysis` | `timeseries analysis` | The time axis, windowing, gap/duplicate policy, edge cases |
| `rust-code-quality` | `rust code quality` | `Result` modelling, `unwrap` discipline, fmt/clippy baseline |
| `automated-testing` | `automated testing` | Deterministic tests, happy/edge/failure paths |
| `website-design` | `website design` | Accessible, responsive browser demo page wired to the real WASM exports |

## `rust-wasm`

Build, export, and test Rust code compiled to WebAssembly with
`wasm-bindgen`. Applied to this crate as follows:

- **wasm-bindgen surface** — export a small, typed surface with
  `#[wasm_bindgen]` and keep internal types private. Accept flat,
  copyable inputs (`&[f64]`, `Vec<f64>`, `&str`) at the boundary where
  practical and document allocations. The current exports in
  `src/lib.rs` (wrappers in `src/ffi.rs`) are the placeholder `crate_version` plus
  `placeholder_summary` (`&[i64]`, `&[f64]`, `&str`),
  `placeholder_mean` (`Vec<f64>`), and `placeholder_count_in_window`
  (`&[i64]`, scalar `i64` bounds), plus the data-contract primitives
  `largest_gap_ms`, `count_gaps_over_ms`, `rolling_mean_series`,
  `downsample_series`, and `upsample_series_linear` (flat slices,
  scalar `i64` bounds, `&str` aggregation), plus the analytics exports
  `descriptive_stats_series`, `rolling_std_series`,
  `autocorrelation_series`, `partial_autocorrelation_series`,
  `augmented_dickey_fuller_series`, and `seasonal_decompose_series`
  (flat slices, `u32` lag/period counts, `&str` regression/model),
  plus the feature exports `lag_features_series`,
  `differenced_series`, `rolling_features_series`,
  `dominant_fft_series`, and `feature_selection_series` (flat
  slices/`Vec<f64>` matrix, `u32` lags/feature counts, `&str`
  method), plus the prediction exports `seasonal_naive_forecast_series`,
  `simple_exponential_smoothing_forecast_series`, `holt_forecast_series`,
  `holt_winters_forecast_series`, and `ar_forecast_series` (flat
  slices, `u32` period/order/horizon counts, `&str` seasonal model;
  flat `[forecasts, mae, rmse, mape]` output) — all returning
  `Result` at the boundary, with internal types private.
- **cdylib+rlib** — `[lib] crate-type = ["cdylib", "rlib"]` in
  `Cargo.toml`: `wasm-pack` builds the `cdylib` for WebAssembly while
  native unit tests keep working through the `rlib` type.
- **`wasm-pack test --node`** — run the logic under Node
  (`wasm-pack test --node`), plus the native equivalents
  (`cargo test --locked`); the browser glue is exercised against the
  real `--target web` package offline by `demo/demo.web.test.mjs`
  (Node >= 20 stdlib only, minimal DOM — see `demo/web-glue-harness.mjs`),
  wired into the pre-push `release-artefact-check` hook.
- **size budget** — check the release artefact size with
  `wasm-pack build --release --locked --target web` and avoid pulling
  heavy dependencies into the crate (currently only
  `wasm-bindgen = "=0.2.130"`). The recorded size/SHA-256 for
  `time_series_wasm_v3_bg.wasm` and how to re-record them are in
  [`DOCKER.md`](../DOCKER.md) and `README.md` (the canonical record —
  not duplicated here, where it would go stale); the local pre-push
  `release-artefact-check` hook
  (`python3 verification/check_release_artefact.py`) re-measures the
  built release artefacts against that record on every push.
- Keep panics at the boundary: fallible operations return `Result`
  instead of aborting (see also `rust-code-quality` below).

## `timeseries-analysis`

Design correct timeseries aggregation, windowing, resampling, and gap
handling. Applied to the time-series API as follows:

- **UTC epoch-ms axis** — define the time axis explicitly as UTC epoch
  milliseconds (epoch-ms), with an inclusive start and an exclusive end.
- **half-open windows** — implement windowing as half-open intervals
  `[start, end)` and test the boundary windows (a sample exactly at
  `end` belongs to the next window, not this one).
- **gap/duplicate policy** — handle missing samples and duplicate
  timestamps deterministically and document the policy. Aggregation is
  pure per window (count, sum, min, max, mean, plus a documented gap
  rule); resampling must state whether it aggregates (downsample) or
  interpolates (upsample) and must never silently invent data.
- **edge cases** — test with empty input, a single point, all-equal
  timestamps, and large gaps. Keep floating-point outputs finite and
  guard division by zero.
- **calendar/frequency (2026 increment)** — the `src/calendar.rs`
  exports follow the same rules: the axis is explicit (epoch-ms
  plus a named `zone`), frequency inference labels only complete
  patterns and errors otherwise, resampling states aggregate vs
  interpolate with the existing gap rules, ISO/DST edge cases
  (leap second `:60`, spring-forward gap, fall-back overlap) are
  errors rather than guesses, and every output is finite-or-error.
  Verified against pandas `inferred_freq`/`bdate_range` on the real
  fixtures plus the generated DST/business-day fixture.

The API contract (input shape, window rule, gap policy) and these
edge-case tests are documented and asserted in the change that
implements each function. The canonical contract is
[`docs/data-contract.md`](data-contract.md): UTC epoch-ms axis,
half-open `[start, end)` partition windows (trailing rolling windows
anchored `(t - window, t]` as the one documented exception),
reject-on-duplicate/unsorted with distinct errors, gaps reported but
never filled, downsample=aggregate with atomic empty-bucket errors,
upsample=explicit linear interpolation only with a `max_gap_ms` gate
and no extrapolation, finite-or-error outputs with explicit
division-by-zero guards, and a research note tabulating deviations
from pandas/statsmodels conventions.

## `rust-code-quality`

Keep Rust code idiomatic, well-tested, and clean under rustfmt and
clippy. Applied to every Rust change here:

- **Result modelling** — model errors with `Result` and add context at
  the source. Prefer clear ownership and borrowing over clones; do not
  fight the borrow checker with `Rc<RefCell<_>>` unless shared mutation
  is real. Keep public APIs small, document invariants, and avoid
  leaking internal types.
- **no unwrap outside tests** — avoid `unwrap`/`expect` outside tests
  (and startup invariants).
- **fmt/clippy baseline** — run `cargo fmt --all` and
  `cargo clippy --locked --all-targets -- -D warnings`, treating clippy as the
  review baseline; report the fmt/clippy/test commands run and any
  remaining warnings. The local pre-commit hooks in
  `.pre-commit-config.yaml` encode this (`cargo-fmt`,
  `cargo-clippy` with `--locked` and `-D warnings`).
- No silent integer truncation: use checked/saturating arithmetic in
  data paths. Keep modules focused, with many small, clearly named
  functions over deep nesting.

## `automated-testing`

Add fast, deterministic tests and a check that fails loudly on
regressions. Applied here as follows (adapted to this repo's local-only
pre-commit setup — there is no CI/CD test pipeline; the sole GitHub
Actions workflow, `.github/workflows/pages.yml`, only builds and
deploys `site/dist/` to GitHub Pages, see `README.md`):

- **deterministic tests** — test behaviour and contracts, not private
  implementation details. Keep tests deterministic: no wall-clock
  sleeps, no network, no random seeds without a fixed seed. Make
  failures explain themselves by asserting on the meaningful value.
- **happy/edge/failure paths** — cover the happy path, each documented
  edge case, and one failure path for every behaviour change. Prefer a
  few integration tests over many duplicated unit tests when the
  boundary is the contract.
- Wire the suite into the project's existing commands so it runs before
  merge: `cargo test --locked`, the pre-push `wasm-pack test --node`
  and `release-artefact-check` hooks, and
  `python3 -m pytest verification/ -q` for the verification harness.
  List the commands that run new tests and their expected runtime in
  the change that adds them.
- Dependency-vulnerability audits follow the same local pre-push
  pattern (no CI/CD test pipeline by repo convention; the sole
  `pages.yml` workflow only builds/deploys the site): the pinned
  `cargo-audit`/`pip-audit` hooks run
  `verification/audit_dependencies.py` over
  `Cargo.lock`/`requirements-verification.txt` before merge, failing
  loudly on advisories, wrong tool versions, or a malformed
  allowlist, with the fast suite covering the wrapper offline
  against stub tools (`verification/test_dependency_audit.py`).
- The coverage audits follow the same local-only pattern (manual
  commands with recorded baselines and `--compare`, never hooks):
  Rust lines/regions (pinned `llvm-cov`), Python statements/
  branches (pinned dev-only coverage.py), and JavaScript lines/
  branches for `demo/demo.js` + `verification/check_javascript.mjs`
  (Node >= 20 stdlib `NODE_V8_COVERAGE` union; see
  `docs/javascript-coverage-report.md`).

## `website-design`

Design and build clear, accessible, responsive web pages and interactive
demos for a project. Found by `omni-skill-search "website design"` for
the browser-demo ticket and loaded before implementing the page in
`demo/`. Applied to the demo as follows:

- **user goal first** — one bundled real dataset (AirPassengers) and, in
  under a minute, visible analysis, feature-selection, and prediction
  results, plus the caught-error table and the measured artefact size.
- **semantics first** — `header`/`main`/`footer` landmarks, a single
  `h1` then `h2` sections, real `<select>`/`<button>` controls in a
  `<form>`, tables with captions for every result set, and an
  `aria-live` status region; the chart SVG carries `role="img"`, a
  label, and a `<title>`, with the metrics also in a table.
- **responsive, dependency-light** — plain HTML/CSS/JS with system
  fonts, a fluid layout with horizontally scrolling tables and a
  narrow-viewport breakpoint; no framework, CDN, or chart library
  (inline SVG; actual vs forecast differ by dash pattern, not colour
  alone), and strong `:focus-visible` outlines.
- **progressive JavaScript** — with JS disabled/noscript the page still
  explains the demo and points at the README/Node example; the live
  results are wired to the real WASM exports and the sample dataset is
  labelled with its provenance in the page.
- **verification** — the pure demo logic is unit-tested under Node
  (`demo/demo.test.mjs`), the HTML/JS wiring is checked statically
  (`verification/test_browser_demo.py`, including an HTML-id ↔
  `getElementById` cross-check), and the browser glue itself is
  executed against the real `--target web` package offline by
  `demo/demo.web.test.mjs` (Node >= 20 stdlib only, minimal DOM parsed
  from the package `index.html`, fetch stubbed to the bundled
  CSV/`.wasm`; no browser engine, so layout/painting stay manual).
  The built page was also exercised end-to-end over a local HTTP
  server during development. A keyboard pass uses native
  Tab/Enter/Space on the real controls.

The GitHub Pages-ready site in `site/` (Vite + React + shadcn/ui +
Recharts; see `site/README.md`) reuses the same skill, adapted to a
framework stack instead of the demo's dependency-free page: semantic
landmarks and a single `h1` in the React shell, a labelled
drag-and-drop/file-picker control for dropped CSVs (plus a
value-column selector for multi-column drops), score cards plus
tables behind the analyse-tab charts (ACF/PACF, seasonal and
downsampled included; multi-series charts differ by dash pattern
per series index as well as colour, never colour alone), and an
`aria-live` status line.
`website-design`'s "dependency-light unless the project already has a
framework" proviso is the parenthetical: the ticket explicitly
requires Vite + shadcn building blocks, so the site pins its npm
dependencies in `site/package-lock.json` while `demo/` keeps its
no-npm constraint. Verification is the Vitest suite
(`site/src/lib/*.test.ts`, including `real-wasm.test.ts` which runs
the real pipeline/showcase against the built WASM package over the
bundled fixtures and is skipped only when that package is absent),
the Node-stdlib WASM-coverage checker and prepare-data tests
(`site/scripts/*.test.mjs`, run by `site/build.sh` since Vitest only
covers `site/src/**`), the static
Python gate (`verification/test_github_pages_site.py`), and the
pre-commit `site-wasm-coverage`/`site-build` hooks, plus a manual
serve-and-open pass over `site/dist/` (see `site/README.md`).

`omni-skill-search "ui design review"` also returns `ui-design-review`,
but it was **not** adopted for this change: that skill reviews rendered
UI from screenshots, and the demo ticket only calls for it "if a visual
review is requested" — none was requested here, so no screenshot review
was performed; `website-design` governed the build instead.

## Searches that returned no match

Compound queries can return no match even when a skill exists for each
part of the topic separately. Recorded no-match searches from planning
(0 results), and the fallback that worked instead:

| Search | Result | Fallback |
| --- | --- | --- |
| `rust wasm time series` | no match (0 results) | Split the topic: `rust wasm` → `rust-wasm`, `timeseries analysis` → `timeseries-analysis` |
| `docker pre-commit` | no match (0 results) | There is no dedicated Docker skill; `pre-commit` alone returns `automated-testing` (tagged `pre-commit`), and the Docker image is documented in [`DOCKER.md`](../DOCKER.md) |
| `docker` | no match (0 results) | Re-checked when recording this file; rely on `DOCKER.md` and the pinned `Dockerfile` instead |

A no-match result is not evidence that a topic needs no care — it means
no catalogued skill covers it, so the ticket text plus the closest
single-topic skills above govern the work.

## Re-search procedure for future topics

Before planning work on a genuinely new topic, and whenever this file
does not name a skill for the area:

1. Search the catalog from the shell:
   `omni-skill-search "<topic>"` (add `--json` for machine-readable
   output, `--limit N` to widen the result list).
2. If a compound query returns no match, decompose it into single-topic
   queries and retry each part (e.g. `rust wasm time series` failed,
   but `rust wasm` and `timeseries analysis` each succeeded), and try
   synonyms or tag words from the catalog descriptions.
3. Load every matching skill that applies (the `skill` tool by skill
   id) *before* planning, implementing, or reviewing, and follow its
   checklist. Where a checklist item conflicts with an established repo
   convention (for example, this repo's local-only pre-commit instead
   of a CI/CD test pipeline — the sole `pages.yml` workflow is a
   hosting deploy, not a test pipeline), follow the repo convention
   and note the adaptation below.
4. Record the outcome in this file in the same change: the query used,
   the chosen skill id, why it applies, the concrete rules taken from
   it, and any no-match searches. Keep superseded entries visible or
   summarise what replaced them — do not silently delete the record of
   a dead-end search.
5. Re-run the search rather than trusting this file blindly: the
   catalog changes over time, so a topic with no match today may have
   a skill later.
