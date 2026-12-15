#!/bin/sh
# Build the browser demo: compile the WASM web package into pkg/, then copy
# the static demo page next to it so the whole pkg/ directory can be served
# as-is (the page fetches ./time_series_wasm_v3_bg.wasm and
# ./air_passengers.csv relative to itself). The repository-root LICENSE
# (crate MIT licence) and NOTICE (bundled-dataset attributions) are copied
# in too, so the redistributed pkg/ carries its licence terms with it.
#
#   ./demo/build.sh
#   python3 -m http.server 8000 --directory pkg
#   # then open http://localhost:8000/
#
# pkg/ is gitignored build output; re-run this script after changing
# demo/ or src/. The .wasm bytes are unchanged by the copy step.
set -eu

cd "$(dirname "$0")/.."

wasm-pack build --release --locked --target web --out-dir pkg

cp demo/index.html demo/styles.css demo/demo.js demo/air_passengers.csv pkg/
cp LICENSE NOTICE pkg/

ls -lh pkg
sha256sum pkg/*.wasm
