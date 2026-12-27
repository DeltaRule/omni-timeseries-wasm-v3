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
# export is called from the site (site/scripts/check-wasm-coverage.mjs),
# reinstall the pinned npm dependencies from the lockfile (npm ci —
# unconditionally, on every build, so a node_modules/ left over from an
# older package-lock.json can never silently satisfy a later build),
# lint the plain-JS build assets, type-check and build with Vite into
# site/dist/, and finally verify the built directory offline as a PWA
# (site/scripts/check-dist-pwa.mjs: every asset precached and served with
# the network down).
# site/dist/ is the self-contained hostable directory: the sole
# GitHub Actions workflow (.github/workflows/pages.yml) runs this
# script and deploys site/dist/ to GitHub Pages on pushes to main
# (see site/README.md). `set -eu` stops the build (and the deploy) on
# any failure; dist/, node_modules/, public/wasm/ and the copied datasets
# are all gitignored build output.
#
# Automated tests (Vitest/Playwright/node --test smoke suites) are kept in
# the source tree but are intentionally not run by this build or by CI/CD
# gates.
set -eu

cd "$(dirname "$0")/.."

wasm-pack build --release --locked --target web --out-dir site/public/wasm

node site/scripts/prepare-data.mjs
node site/scripts/generate-icons.mjs
node site/scripts/check-wasm-coverage.mjs
node site/scripts/check-manual-forecast-models.mjs

# Always reinstall from the lockfile: `npm ci` deletes any existing
# node_modules/ first, so dependencies can never go stale relative to
# site/package-lock.json (the previous "install only if missing"
# guard let a lockfile change pass the pre-commit build against the
# old dependency tree).
npm --prefix site ci

# Static check of the plain-JS build assets (the TS surface is covered
# by the type-check inside `npm run build` below).
npm --prefix site run lint

# Type-check and build the Vite production bundle into site/dist/.
# Automated test suites (node --test, Vitest, Playwright) are intentionally
# not run here or in CI/CD gates.
npm --prefix site run build

# E2E/offline check of the built directory: the generated service worker
# must precache every shipped asset and actually serve the app with the
# network down, and index.html/manifest must only reference precached files.
node site/scripts/check-dist-pwa.mjs site/dist

ls -lh site/dist
printf '%s\n' "--- dist/wasm ---"
ls -lh site/dist/wasm
sha256sum site/dist/wasm/*.wasm
