#!/bin/sh
# Build the GitHub Pages-ready site in site/dist/.
#
#   ./site/build.sh
#   python3 -m http.server 8000 --directory site/dist
#   # then open http://localhost:8000/
#
# Steps: compile the WASM web package into site/public/wasm/, copy the
# existing fixture datasets into site/public/data/ (clearing stale
# generated files first), generate the PWA icon set, verify every WASM
# export is called from the site
# (site/scripts/check-wasm-coverage.mjs) and run the Node-stdlib script
# tests (node --test site/scripts/*.test.mjs — Vitest only covers
# site/src/), reinstall the pinned npm dependencies from the lockfile
# (npm ci — unconditionally, on every build, so a node_modules/ left over
# from an older package-lock.json can never silently satisfy a later
# build), lint the plain-JS build assets, run the real-WASM smoke test
# (pipeline + showcase against the just built package over every bundled
# fixture), run the site unit tests and the browser E2E suite (Playwright,
# Workflow tab), type-check, build with Vite into
# site/dist/, and finally verify the built directory offline as a PWA
# (site/scripts/check-dist-pwa.mjs: every asset precached and served with
# the network down).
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
node site/scripts/generate-icons.mjs
node site/scripts/check-wasm-coverage.mjs
node site/scripts/check-manual-forecast-models.mjs
# The gates' own tests are Node-stdlib only and NOT picked up by
# Vitest (which only includes site/src/**): run them explicitly so
# scanner/parser regressions fail the build (and the pre-commit
# site-build hook) instead of passing silently.
node --test site/scripts/check-wasm-coverage.test.mjs site/scripts/check-manual-forecast-models.test.mjs site/scripts/prepare-data.test.mjs site/scripts/pwa-sw.test.mjs site/scripts/pwa-plugin.test.mjs site/scripts/check-dist-pwa.test.mjs site/scripts/generate-icons.test.mjs

# Always reinstall from the lockfile: `npm ci` deletes any existing
# node_modules/ first, so dependencies can never go stale relative to
# site/package-lock.json (the previous "install only if missing"
# guard let a lockfile change pass the pre-commit build against the
# old dependency tree).
npm --prefix site ci

# Static check of the plain-JS build assets (the TS surface is covered
# by the type-check inside `npm run build` below).
npm --prefix site run lint

# Real-WASM smoke test: the pipeline/showcase suites above use
# hand-written stubs, so run the one suite that executes the real
# pipeline against the package wasm-pack just built (over every
# bundled fixture) before the full stub-based run. Run it from
# site/ (like `npm test` does): invoking Vitest from the repo root
# makes its worker teardown try to signal the wrong process group.
(cd site && ./node_modules/.bin/vitest run src/lib/real-wasm.test.ts)

npm --prefix site test

# Browser E2E for the Workflow tab (palette, connections, shortcuts,
# pan/zoom, accessibility fallback and 100+ node responsiveness). The
# Chromium build is pinned through Playwright; CI additionally installs the
# OS libraries (the runner has sudo), while a local machine may need
# `npx playwright install-deps chromium` once.
if [ "${CI:-}" = "true" ]; then
  (cd site && ./node_modules/.bin/playwright install --with-deps chromium)
else
  (cd site && ./node_modules/.bin/playwright install chromium)
fi
npm --prefix site run test:e2e

npm --prefix site run build

# E2E/offline check of the built directory: the generated service worker
# must precache every shipped asset and actually serve the app with the
# network down, and index.html/manifest must only reference precached files.
node site/scripts/check-dist-pwa.mjs site/dist

ls -lh site/dist
printf '%s\n' "--- dist/wasm ---"
ls -lh site/dist/wasm
sha256sum site/dist/wasm/*.wasm
