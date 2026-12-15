# GitHub Pages-ready site (`site/`)

A Vite + React + TypeScript showcase for every export of
`time-series-wasm-v3`, built with shadcn/ui building blocks
(`src/components/ui/`, configured by `components.json`) and Recharts
graphs (`src/components/Charts.tsx`). It is separate from the
dependency-free `demo/` page: the demo proves the raw exports with no
framework at all, while this site is the full showcase.

**GitHub Pages is not set up here, deliberately.** Nothing in this
repository enables Pages or adds a hosting workflow (the project has
no hosted CI/CD by owner decision — see the root README). What this
directory provides is the *ready-to-host directory*: the build output
at **`site/dist/`**, a self-contained static site (Vite bundle, the
`wasm-pack --target web` package under `wasm/`, the existing fixture
datasets under `data/`, a `.nojekyll` marker, and the licence files)
with a relative asset base (`base: "./"` in `vite.config.ts`), so it
works from a GitHub Pages repository sub-path
(`owner.github.io/repo/`) as well as from a domain root. When the
owner chooses to host it, publishing `site/dist/` — with a
`deploy-pages` Actions upload or any static host — is the only step
left.

## Build and serve

```sh
./site/build.sh                                     # wasm-pack + prepare data + coverage check + tests + Vite build -> site/dist/
python3 -m http.server 8000 --directory site/dist   # serve the hostable directory
# open http://localhost:8000/
```

`site/build.sh` runs, in order: `wasm-pack build --release --locked
--target web` into `site/public/wasm/`, `node
site/scripts/prepare-data.mjs` (clears stale generated files, then
copies every existing `verification/fixtures/*.csv` into
`site/public/data/` with a generated `datasets.json` manifest, plus
the root `LICENSE`/`NOTICE`), `node
site/scripts/check-wasm-coverage.mjs`, the Node-stdlib script tests
(`node --test site/scripts/check-wasm-coverage.test.mjs
site/scripts/prepare-data.test.mjs` — Vitest only covers `site/src/**`),
`npm ci` on every build (pinned by `site/package-lock.json`;
unconditional, so a stale `node_modules/` from an older lockfile can
never satisfy a build), the real-WASM smoke suite
(`src/lib/real-wasm.test.ts`: pipeline + showcase against the just
built package over every bundled fixture), the site unit tests
(`npm test`, Vitest), the TypeScript type-check, and the Vite
production build into `site/dist/`.

For development, after one `./site/build.sh` (which builds the WASM
package the page loads from `public/wasm/`):

```sh
npm --prefix site run dev        # prepare-data hook runs first, then Vite dev server
npm --prefix site test           # Vitest unit tests (CSV parser, pipeline, showcase)
npm --prefix site run typecheck  # tsc --noEmit
node site/scripts/check-wasm-coverage.mjs   # every WASM export showcased + called?
node --test site/scripts/check-wasm-coverage.test.mjs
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
- **Analyse, feature-select, predict, score.** Descriptive stats and
  the ADF test (largest lag valid for the sample size, up to 4, with
  a smaller labelled lag when that design is singular),
  rolling mean, ACF/PACF (chart and data table), seasonal
  decomposition (chart and data table; period from the
  dominant FFT bin of the *detrended* series — linear, then quadratic,
  cubic and log retries when a trend bin still wins — so
  trend-dominated series report their true season; constant and
  exact-trend series report *no* detected period instead of an
  invented one, with the minimal fallback period labelled wherever an
  export requires one), down/upsampling
  (upsampled charts are labelled with their grid dates) and the
  inferred-grid
  resample; past-only lag
  features ranked by `feature_selection_series` (Pearson/Spearman/
  F/MI selector); and a forecast model selector (all six forecast
  variants) fitted on an 80% time split only, scored with held-out
  MAE/RMSE/MAPE next to the WASM training metrics. Every number is
  computed in the browser by the WASM module; one section failing
  (e.g. `IRREGULAR_FREQUENCY` on an irregular axis) shows its caught
  `[CODE]` error instead of breaking the page.
- **Showcase all 41 WASM functions.** The *All WASM functions* tab
  runs one live runner per export (`src/lib/showcase.ts`) against the
  current dataset and renders its result, chart and/or table.
- **Existing datasets.** The dataset selector offers the five
  verified fixtures (AirPassengers, Mauna Loa CO₂, sunspots, the
  seeded synthetic series, the generated DST business-day series)
  copied from `verification/fixtures/` at build time — never
  duplicated by hand. Their licences are in the root `NOTICE`.
- **Graphs.** Recharts throughout: the series/rolling/forecast chart,
  ACF/PACF and feature-score bars, seasonal and resampling charts,
  and a chart on most showcase cards.

## Pre-commit gates for the site

Two local hooks in the root `.pre-commit-config.yaml` (stage
`pre-commit`, `files:`-filtered to site/WASM changes):

- `site-wasm-coverage` — fast and dependency-free (Node >= 20 stdlib):
  `node site/scripts/check-wasm-coverage.mjs` parses the exports from
  `src/ffi.rs` and fails the commit if any export loses its showcase
  entry or its actual call site under `site/src/`.
- `site-build` — `sh site/build.sh`: auto-builds the GitHub
  Pages-ready `site/dist/` (WASM package, dataset preparation,
  coverage check, Vitest suite, type-check, Vite build) whenever the
  site or the WASM surface changes. Every build reinstalls the pinned
  npm dependencies with `npm ci` from the lockfile.
