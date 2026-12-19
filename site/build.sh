#!/bin/sh
# Build the GitHub Pages-ready site in site/dist/.
#
#   ./site/build.sh
#   python3 -m http.server 8000 --directory site/dist
#   # then open http://localhost:8000/
#
# Steps: compile the WASM web package into site/public/wasm/, copy the
# existing fixture datasets into site/public/data/ (clearing stale
# generated files first), verify every WASM export is called from the
# site (site/scripts/check-wasm-coverage.mjs) and run that checker's
# and prepare-data's Node-stdlib tests
# (node --test site/scripts/*.test.mjs — Vitest only covers site/src/),
# reinstall the pinned npm dependencies from the lockfile (npm ci —
# unconditionally, on every build, so a node_modules/ left over from an
# older package-lock.json can never silently satisfy a later build),
# run the real-WASM smoke test (pipeline + showcase against the just
# built package over every bundled fixture), run the site unit tests,
# type-check, and build with Vite into site/dist/.
# site/dist/ is the self-contained hostable directory: the sole
# GitHub Actions workflow (.github/workflows/pages.yml) runs this
# script and deploys site/dist/ to GitHub Pages on pushes to main
# (see site/README.md) — so the script tests/type-check above gate
# that deploy: `set -eu` stops the build (and the deploy) on any
# failure; dist/, node_modules/,
# public/wasm/ and the copied datasets are all gitignored build output.
set -eu

cd "$(dirname "$0")/.."

wasm-pack build --release --locked --target web --out-dir site/public/wasm

node site/scripts/prepare-data.mjs
node site/scripts/check-wasm-coverage.mjs
node site/scripts/check-manual-forecast-models.mjs
# The gates' own tests are Node-stdlib only and NOT picked up by
# Vitest (which only includes site/src/**): run them explicitly so
# scanner/parser regressions fail the build (and the pre-commit
# site-build hook) instead of passing silently.
node --test site/scripts/check-wasm-coverage.test.mjs site/scripts/check-manual-forecast-models.test.mjs site/scripts/prepare-data.test.mjs

# Always reinstall from the lockfile: `npm ci` deletes any existing
# node_modules/ first, so dependencies can never go stale relative to
# site/package-lock.json (the previous "install only if missing"
# guard let a lockfile change pass the pre-commit build against the
# old dependency tree).
npm --prefix site ci

# Real-WASM smoke test: the pipeline/showcase suites above use
# hand-written stubs, so run the one suite that executes the real
# pipeline against the package wasm-pack just built (over every
# bundled fixture) before the full stub-based run. Run it from
# site/ (like `npm test` does): invoking Vitest from the repo root
# makes its worker teardown try to signal the wrong process group.
(cd site && ./node_modules/.bin/vitest run src/lib/real-wasm.test.ts)

npm --prefix site test
npm --prefix site run build

ls -lh site/dist
printf '%s\n' "--- dist/wasm ---"
ls -lh site/dist/wasm
sha256sum site/dist/wasm/*.wasm
