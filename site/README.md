# GitHub Pages-ready site (`site/`)

A Vite + React + TypeScript showcase for every export of
`time-series-wasm-v3`, built with shadcn/ui building blocks
(`src/components/ui/`, configured by `components.json`) and Recharts
graphs (`src/components/Charts.tsx`). It is separate from the
dependency-free `demo/` page: the demo proves the raw exports with no
framework at all, while this site is the full showcase.

**Hosted on GitHub Pages by `.github/workflows/pages.yml`** (added
at the owner's request so the page can be hosted). That workflow is
the repository's *only* GitHub Actions workflow and it is a hosting
deploy, not a general CI/test pipeline: the full Rust/Python checks
still run locally via pre-commit (see the root README), but the
deploy *is* gated by the site tests `build.sh` runs — on every push
to `main` (or a
manual `workflow_dispatch` from the Actions tab) it installs the
pinned Rust toolchain (1.100.1 + `wasm32-unknown-unknown`),
`wasm-pack` 0.15.1 and Node 20, runs `./site/build.sh`, uploads
`site/dist/` with `actions/upload-pages-artifact` and deploys it
with `actions/deploy-pages`. One-time setup: repository
**Settings → Pages → Source: GitHub Actions**. What the workflow
publishes is the self-contained static site at **`site/dist/`**
(Vite bundle, the `wasm-pack --target web` package under `wasm/`,
the existing fixture datasets under `data/`, a `.nojekyll` marker,
and the licence files) with a relative asset base (`base: "./"` in
`vite.config.ts`), so it works from a GitHub Pages repository
sub-path (`owner.github.io/repo/`) as well as from a domain root —
and can equally be served by any static host.

## Build and serve

```sh
./site/build.sh                                     # wasm-pack + prepare data + coverage check + tests + Vite build -> site/dist/
python3 -m http.server 8000 --directory site/dist   # serve the hostable directory
# open http://localhost:8000/
```

`site/build.sh` runs, in order: `wasm-pack build --release --locked
--target web` into `site/public/wasm/`, `node
site/scripts/prepare-data.mjs` (clears stale generated files, then
copies every existing `verification/fixtures/*.csv` plus the site's
multi-column weather example into `site/public/data/` with a generated
`datasets.json` manifest, and copies the root `LICENSE`/`NOTICE` and
`docs/api-reference.md`/`docs/parity-report.md` into `site/public/` so the
offline docs can open them), `node site/scripts/generate-icons.mjs`
(the PWA icon set, generated as build output), `node
site/scripts/check-wasm-coverage.mjs`, `node
site/scripts/check-manual-forecast-models.mjs`, the Node-stdlib script
tests (`node --test site/scripts/check-wasm-coverage.test.mjs
site/scripts/check-manual-forecast-models.test.mjs
site/scripts/prepare-data.test.mjs site/scripts/pwa-sw.test.mjs
site/scripts/pwa-plugin.test.mjs site/scripts/check-dist-pwa.test.mjs
site/scripts/generate-icons.test.mjs` — Vitest only covers
`site/src/**`), `npm ci` on every build (pinned by
`site/package-lock.json`; unconditional, so a stale `node_modules/`
from an older lockfile can never satisfy a build), `npm run lint`
(`node --check` over the plain-JS build assets), the real-WASM smoke
suite (`src/lib/real-wasm.test.ts`: pipeline + showcase against the
just built package over every bundled fixture), the site unit tests
(`npm test`, Vitest), the browser E2E suite (`npm run test:e2e`,
Playwright against the dev-only `workflow-e2e.html` harness), the
TypeScript type-check, the Vite production
build into `site/dist/`, and finally `node
site/scripts/check-dist-pwa.mjs site/dist` (the offline/PWA end-to-end
check: every shipped asset is precached and really served with the
network down).

For development, after one `./site/build.sh` (which builds the WASM
package the page loads from `public/wasm/`):

```sh
npm --prefix site run dev        # prepare-data + icons hooks run first, then Vite dev server
npm --prefix site test           # Vitest unit tests (CSV parser, pipeline, showcase, runtime)
npm --prefix site run test:e2e   # Playwright E2E (Workflow tab; run `npx playwright install chromium` once)
npm --prefix site run typecheck  # tsc --noEmit
npm --prefix site run lint       # node --check over the plain-JS build assets
npm --prefix site run check:pwa  # offline/PWA check of an existing site/dist/
node site/scripts/check-wasm-coverage.mjs   # every WASM export showcased + called?
node site/scripts/check-manual-forecast-models.mjs  # every forecast model pickable (site + demo)?
node --test site/scripts/check-wasm-coverage.test.mjs
node --test site/scripts/check-manual-forecast-models.test.mjs
node --test site/scripts/pwa-sw.test.mjs site/scripts/pwa-plugin.test.mjs site/scripts/check-dist-pwa.test.mjs
```

`site/dist/`, `site/node_modules/`, `site/public/wasm/` and the copied
datasets are gitignored build output; regenerate them with
`./site/build.sh`.

## What the page does

- **Drop in a CSV.** Drag & drop (or pick) any CSV with a timestamp
  header (`timestamp_ms`, `date`, `time`, …; epoch-ms, epoch-seconds
  with an explicit `_s`/`_seconds` header such as `timestamp_seconds`
  or `unix_seconds` — header spellings are normalised, so
  `timestampSeconds`, `timestamp-seconds` and `epoch_time_s` classify
  the same way, and fractional seconds convert to the nearest
  millisecond — or ISO date/date-time text parsed through the
  WASM `iso_timestamp_to_epoch_ms` export; a file dropped while the
  module is still loading waits for it, so ISO results never depend
  on load timing or host timezone) plus one or more numeric
  value columns. With several numeric columns the “Value column to
  analyse” selector picks which one is feature-selected and
  predicted (default: the first); the rest feed the multi-series
  showcase runners. Rows may be unsorted, duplicated or contain missing
  markers (`NA`, empty cells): the pipeline sorts/de-duplicates
  explicitly through `sort_series`/`deduplicate_series` and fills
  missing samples through `interpolate_series`/`impute_series`,
  reporting exactly what it did.
- **Auto mode (default) — one CSV, everything automatic.** Upload a
  single CSV and the page runs the whole pipeline in a fixed order,
  shown as a five-step stepper (**upload → NaN removal & cleaning →
  analyse → feature selection → prediction**; `src/lib/auto-pipeline.ts`
  executes the stages in exactly that order, and
  `runAutoPipelineFromParsed` refuses to feature-select or predict
  until cleaning has produced a finite series). Feature selection
  tries every auto method (Pearson, Spearman, F-regression, plus
  mutual information on series of ≤ 1,837 samples — the
  `AUTO_MUTUAL_INFO_MAX_SAMPLES` value in
  `src/lib/auto-pipeline.ts`, derived from the WASM mutual-info
  pair-visit budget at the full 12-lag width, so 1,838+ samples
  are not attempted in auto mode) and reports the
  consensus winner by mean rank; prediction fits **every** forecast
  model in `FORECAST_MODEL_KEYS` on the 80% training slice, scores each on the *whole*
  held-out tail (to the last observed sample, no step cap), refits
  each on all samples for a future segment drawn beyond the end of
  the series, and auto-selects the best by held-out RMSE among models that have
  one (training RMSEs are never ranked against held-out ones; a
  training-only pick is labelled as such, and a held-out winner's
  score is labelled a *selection* score in the UI, since the winner
  was chosen on that slice). A prediction stage that still produces
  a winner while some models failed is marked **Partial** (needs
  attention), never Done: the stepper names every failed model with
  its stable `[CODE]` and the prediction card lists each full error
  message. Flat paths are diagnosed per model instead of left silent
  (SES's final level is constant by definition; a flat ARIMA on
  non-constant input is flagged as a degenerate fit, not excused as
  by-design; a constant input explains any model's flat path). For
  simple exponential smoothing the
  chart also draws the one-step fitted (smoothed-level) path over the
  training slice: SES multi-step forecasts are a constant final level
  by definition, so that flat tail is correct SES behaviour rather
  than a broken forecast (the same flatness note is shown on its
  showcase card). ARIMA is never the degenerate ARIMA(0,1,1): a
  *detected* seasonal period uses the airline form (0,1,1)(0,1,1,s) and
  no detected period (the fallback 2 is plumbing only) uses
  ARIMA(1,1,1), so its multi-step path varies with the data. Manual
  mode keeps the method/model selectors for users who want to pick.
- **Multivariate auto path (external + internal features).** On a
  multi-column CSV, auto mode additionally ranks the other CSV columns
  and the calendar/date sines against the chosen target
  (`multi_series_feature_selection_series`), auto-selects the most
  relevant ones (|score| threshold, capped count; a manual override list
  is supported by `src/lib/multivariate.ts`), and trains every
  exogenous method (AR with exog, ARIMAX, direct multi-step AR and
  VARX with a BIC-selected order) with both the external features and
  the models' own internal AR/MA/seasonal terms. Future external values
  are **required**: without a pasted/uploaded future-rows CSV (timestamp
  + the selected columns, named exactly as in the upload) the exogenous
  models are blocked with the reason shown, never silently dropped;
  date-derived features for the future timestamps are generated
  automatically. Cleaning counts are retained on the result, every
  method is overlaid on one graph with held-out metrics and per-model
  diagnostics, and the existing univariate models are untouched.
- **Analyse, feature-select, predict, score.** Descriptive stats and
  the ADF test (largest lag valid for the sample size, up to 4, with
  a smaller labelled lag when that design is singular),
  rolling mean, ACF/PACF (chart and data table), seasonal
  decomposition (chart and data table; period from the
  dominant FFT bin of the *detrended* series — linear, then quadratic,
  cubic and log retries when a trend bin still wins — so
  trend-dominated series report their true season; on sub-daily axes the
  daily cadence (24 observations for hourly data) is re-scored against
  the FFT answer by a phase-mean BIC, so slow synoptic drift cannot
  masquerade as a multi-day "season"; constant and
  exact-trend series report *no* detected period instead of an
  invented one, with the minimal fallback period labelled wherever an
  export requires one), down/upsampling
  (upsampled charts are labelled with their grid dates) and the
  inferred-grid
  resample; past-only lag
  features ranked by `feature_selection_series` (Pearson/Spearman/
  F/MI selector); multiple-entries feature selection
  (`multi_series_feature_selection_series` plus the
  `calendar_sine_series` day/week/month/year date candidates,
  toggleable — every other CSV column ranked against the selected
  main column, with constant candidates named as excluded, a
  per-period date-candidate table that keeps day/week/month/year
  visible whether each ranked or was excluded, and a
  best-correlate-per-column table); and a forecast model selector (every
  forecast model in `FORECAST_MODEL_KEYS`) fitted on an 80% time split only, scored with held-out
  MAE/RMSE/MAPE/sMAPE next to the WASM training metrics. MAPE renders as
  “—” with an explanation when a zero actual makes it undefined, and
  sMAPE is shown as the zero-safe alternative; the rolling-origin
  backtest likewise reports MAE/RMSE and marks MAPE unavailable (`NaN`)
  instead of failing the whole run on zero-crossing data. Every number is
  computed in the browser by the WASM module; one section failing
  (e.g. `IRREGULAR_FREQUENCY` on an irregular axis) shows its caught
  `[CODE]` error instead of breaking the page.
- **Showcase all 91 WASM functions.** The *All WASM functions* tab
  runs one live runner per export (`src/lib/showcase.ts`) against the
  current dataset and renders its result, chart and/or table. A
  function that cannot run on this dataset is still executed and
  shows its caught `[CODE]` error card: unsupported on this input
  never means hidden or disabled. Bivariate runners (VAR/VECM/
  Johansen/Granger) pair the loaded column with the first usable extra
  numeric CSV column (skipping constant or affine copies of the loaded
  series), and fall back to a non-degenerate companion otherwise, so a
  valid multi-column file never hits a singular design from an exact
  lag copy. Every forecast-model card graphs the
  observed/training history, the forecast trajectory (labelled with its
  horizon and the loaded column's units) and the prediction-interval
  bounds when the export returns them; a forecast that is constant by
  construction says so in its summary instead of silently drawing a
  flat line.
- **Custom inputs and per-function timing.** Every card times its
  function (wall clock around the runner, shown as a badge; the tab
  header sums them) and every export that takes arguments renders
  them as typed controls (number/text/boolean/select) inside its
  card's *Inputs* box. Values start at the defaults the page always
  used and are merged per function: changing one re-runs that
  function immediately, stale keys are ignored, and both per-card
  and global resets restore the defaults.
- **Existing datasets.** The dataset selector offers the five
  verified fixtures (AirPassengers, Mauna Loa CO₂, sunspots, the
  seeded synthetic series, the generated DST business-day series)
  copied from `verification/fixtures/` at build time — never
  duplicated by hand — plus the site's multi-column hourly weather
  example (temperature, humidity, wind; Open-Meteo, CC BY 4.0) so the
  exogenous/multivariate path can be tried end-to-end. Their sources
  and licences are in the root `NOTICE`.
- **In-app help, offline docs and guided tutorials.** The Help & docs
  card is always available and needs no external documentation: a
  searchable docs browser (`src/lib/docs.ts` + `src/components/DocsBrowser.tsx`)
  covers every UI option, concept, formula, citation and every WASM export
  (per-export entries are generated from the live showcase registry, so a new
  export cannot ship undocumented; per-export inputs, output shape and notes
  are inlined from the bundled `docs/api-reference.md`, which is also shipped
  in `dist/` for the full detail); an example dataset gallery
  (`src/lib/examples.ts`) describes the bundled examples by category with
  one-click load; and four guided tutorials (`src/lib/tutorials.ts`:
  Auto, Manual/exog, custom chain builder, configuration/sharing) walk through
  the flows with doc links and one-click actions (including opening advanced
  settings and loading a multi-column example). Every major control carries
  an accessible `InfoTip` (a real button with `aria-describedby` and a
  `role="tooltip"` popover) linking to its doc entry, advanced settings are
  progressively disclosed, and the docs search supports arrow keys, Enter and
  Escape with a live result count. Everything is bundled in the JS build, so
  docs search and navigation work offline on GitHub Pages.
- **"What ran" run trace.** Always visible (also when the worker failed or
  was cancelled), it records the inputs you supplied, each of the five
  pipeline steps with its status and output, every analysis export with
  ok/error, the auto pipeline's stages, feature methods, forecast candidates
  and multivariate models, the multiple-entries ranking, the worker job
  status and every showcase function with its wall-clock duration
  (`src/lib/run-trace.ts`, `src/components/RunTracePanel.tsx`). It is derived
  from the same state the page renders, so it can never claim a step ran that
  the stepper shows as skipped or not started.
- **Graphs.** Recharts throughout: the series/rolling/forecast chart,
  ACF/PACF and feature-score bars, seasonal and resampling charts,
  and a chart on most showcase cards.

## Offline PWA, worker compute and large files

- **Installable, offline PWA.** `index.html` links the web manifest
  (`public/manifest.webmanifest`) and the build emits `sw.js` from
  `site/pwa/service-worker.js` via `scripts/pwa-plugin.mjs`. The worker
  precaches the complete build output (hashed JS/CSS chunks, the WASM
  glue + binary, datasets, icons, manifest, licence files) and serves it
  cache-first afterwards; navigations are network-first with the cached
  `index.html` as the offline fallback. `src/pwa/register.ts` registers
  it in production only, with sub-path-safe URLs and the update flow
  (new version installs beside the old cache, asks it to skip waiting,
  reloads once on `controllerchange`).
- **Versioned caches that update cleanly.** The cache name embeds a
  SHA-256 content hash of every precached file, computed by the plugin.
  An unchanged build keeps its cache (deterministic), a changed build
  gets a new one, and activate deletes every older version.
- **Worker compute with progress and cancellation.**
  `src/lib/runtime/` hosts a small Worker pool (`pool.ts`), its message
  protocol (`protocol.ts`), the operation registry (`operations.ts`) and
  the two jobs the page runs off the main thread: the analysis
  (`analysis-job.ts`: cleaning, auto mode, the analysis bundle,
  multi-entry feature selection) and the 91-function showcase
  (`showcase-job.ts`). Progress crosses `postMessage` at stage / method /
  model / function boundaries; cancelling a running task terminates that
  worker (a synchronous WASM call cannot be interrupted) and respawns a
  fresh one, so the UI never freezes. Without `Worker` support the same
  queue runs inline (unit tests, exotic embeds).
- **Adaptive budgets and large-file guidance.** `src/lib/large-file.ts`
  turns the real pipeline constants into plain-language guidance: browser
  memory estimate, chart downsampling (`900` plotted points, all samples
  still analysed), the auto mutual-info sample ceiling, the shrunk manual
  lag width and the 1,000,000-row CSV cap. Very large files are told how
  to split, and the parser's row-limit error names the actual count.
- **Determinism.** The analysis job's result contains no wall-clock
  timing; the unit and real-WASM tests pin repeated runs to identical
  results, and the PWA version is stable across identical builds. The
  function showcase does report each card's wall-clock duration, but that
  is display-only: every computed value it returns is deterministic.
- **Tests.** `src/lib/runtime/*.test.ts` cover the protocol, pool
  queueing/cancellation/respawn/inline fallback and the jobs'
  progress/cancellation/cloneability; `scripts/pwa-sw.test.mjs` runs the
  real service-worker source in a sandbox for offline loading and clean
  updates; `scripts/check-dist-pwa.test.mjs` pins the post-build checker.

## Pre-commit gates for the site

Three local hooks in the root `.pre-commit-config.yaml` (stage
`pre-commit`, `files:`-filtered to site/WASM changes):

- `site-wasm-coverage` — fast and dependency-free (Node >= 20 stdlib):
  `node site/scripts/check-wasm-coverage.mjs` parses the exports from
  `src/ffi.rs` and fails the commit if any export loses its showcase
  entry or its actual call site under `site/src/`.
- `site-manual-forecast-models` — fast and dependency-free (Node >= 20
  stdlib): `node site/scripts/check-manual-forecast-models.mjs` parses
  the forecast/model exports from `src/ffi.rs` (honouring `js_name`)
  and fails the commit unless each applicable one is selectable in
  manual pick mode in both pickers (`FORECAST_MODEL_KEYS` +
  `FORECAST_MODEL_EXPORTS` + the `runForecastModel` dispatch in
  `site/src/lib/pipeline.ts`, and `FORECAST_MODELS` in `demo/demo.js`
  plus the `#prediction-model` options in `demo/index.html`), and
  unless each key's own `runForecastModel` switch case dispatches the
  export its manifest entry maps it to (helper calls such as the AR
  fallback are resolved; a call elsewhere in the file does not count)
  and each `FORECAST_MODELS` entry calls the export its key maps to (a
  swapped runner fails even when the union of calls is complete).
  Only genuinely non-model exports (the backtest helper, the
  `*_forecast_options_series` variants and multivariate VAR) are
  allowlisted, each with a documented reason in the script; the
  script's own tests prove a newly added un-wired export fails and a
  key switched to the wrong export fails.
- `site-build` — `sh site/build.sh`: auto-builds the GitHub
  Pages-ready `site/dist/` (WASM package, dataset preparation,
  coverage checks, Vitest suite, Playwright E2E suite, type-check,
  Vite build) whenever the site or the WASM surface changes. Every build reinstalls the pinned
  npm dependencies with `npm ci` from the lockfile.
