#!/bin/sh
# Build the GitHub Pages-ready site in site/dist/.
#
#   ./site/build.sh
#   python3 -m http.server 8000 --directory site/dist
#   # then open http://localhost:8000/
#
# Steps: compile the WASM web package into site/public/wasm/, copy the
# existing fixture datasets into site/public/data/, verify every WASM
# export is called from the site (site/scripts/check-wasm-coverage.mjs),
# install the pinned npm dependencies on first run (npm ci), run the
# site unit tests, type-check, and build with Vite into site/dist/.
# site/dist/ is the self-contained directory that could be hosted as a
# GitHub Pages site — this script does NOT enable GitHub Pages and
# adds no Pages workflow (see site/README.md); dist/, node_modules/,
# public/wasm/ and the copied datasets are all gitignored build output.
set -eu

cd "$(dirname "$0")/.."

wasm-pack build --release --locked --target web --out-dir site/public/wasm

node site/scripts/prepare-data.mjs
node site/scripts/check-wasm-coverage.mjs

if [ ! -d site/node_modules ]; then
  npm --prefix site ci
fi

npm --prefix site test
npm --prefix site run build

ls -lh site/dist
printf '%s\n' "--- dist/wasm ---"
ls -lh site/dist/wasm
sha256sum site/dist/wasm/*.wasm
