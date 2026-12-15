/// <reference types="vite/client" />

// The wasm-pack web glue is a public-dir asset copied into
// site/public/wasm by site/build.sh (gitignored build output), so its
// generated types are not always present at type-check time. Declare
// the loader shape Vite serves at runtime instead.
declare module "*/wasm/time_series_wasm_v3.js" {
  const init: (args: { module_or_path: ArrayBuffer }) => Promise<unknown>;
  export default init;
}
