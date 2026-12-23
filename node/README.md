# omni-timeseries-workflow

Deterministic time-series workflow engine for the browser and Node.js,
with the `omni-timeseries-workflow` CLI. The deterministic foundation
(strict JSON, workflow schema, dataset contract, CSV/TSV adapters and
series keys) is the repository's shared Rust core in `src/workflow`,
compiled to WebAssembly by `wasm-core/` and loaded by both runtimes.
Node execution goes through a `worker_threads` adapter, while the
browser uses the inline adapter (the `Engine` has no pluggable backend
interface). Only the transport differs, so identical workflow JSON and
fixtures produce byte-identical outputs.

The package tests cover five parity layers:

* **foundation WASM parity** (`test/foundation-parity.test.js`): runs
  the actual compiled `src/workflow` WASM and compares canonical JSON,
  dataset JSON, series ordering, CSV/TSV/JSON bytes and malformed-input
  rejection against the JavaScript facade. The embedded artifact's
  SHA-256 is pinned in `src/wasm/core-bytes.js`.
* **browser-globals realm parity**: `scripts/browser-host-runner.mjs`
  executes the browser entry point (including the same WASM foundation)
  in an isolated JS realm that only has web-platform globals
  (`TextEncoder`, `TextDecoder`, `WebAssembly`, `atob`,
  `structuredClone`, timers, `AbortController`) and no `process`,
  `Buffer`, `require` or filesystem access; it also asserts that the
  Node-only `worker_threads` backend is rejected there. Its canonical
  outputs are compared byte-for-byte with the Node `worker_threads` run.
* **real browser parity** (optional): `scripts/browser-playwright-runner.mjs`
  serves the package over a local HTTP origin and runs the same fixture in
  Chromium through Playwright. It is skipped unless the `playwright`
  devDependency and its Chromium binary are installed
  (`npx playwright install chromium`); the realm test above always runs.
* **transport parity**: the same shared core with the inline backend
  versus the Node `worker_threads` adapter, including CSV/TSV/JSON
  serialisation of every port.
* **foundation golden vectors**: the Rust foundation's committed golden
  workflow JSON, pretty JSON and strict-parser accept/reject vectors are
  replayed against this package, plus pinned SHA-256 and cache-key
  vectors.

The browser-globals realm is not a browser process: it runs the same WASM
foundation with browser-provided globals only. The real Chromium test is
the browser-process check when a browser is available; `site/` does not
expose the workflow engine.

## Install

```sh
cd node
npm install          # no runtime dependencies
npm test             # node --test
npm run typecheck    # checks .d.ts against runtime exports, then runs tsc (requires npm install)
npm link             # makes the omni-timeseries-workflow CLI available
```

Node.js 22+ is the supported runtime (`engines` in package.json); the
suite and typecheck pass on Node 22.

## CLI

```text
omni-timeseries-workflow run --workflow <file> [--input name=path ...] [--out <dir>] [--port <id>] [--format csv|tsv|json|all] [--settings <file>] [--json]
omni-timeseries-workflow watch --workflow <file> [--input ...] [--out <dir>] [--debounce <ms>]
omni-timeseries-workflow validate --workflow <file> [--json]
omni-timeseries-workflow nodes list [--category <name>] [--search <text>] [--json]
```

* `--input name=path` may be repeated; `path` can be `-` to read from
  stdin. `--workflow -` and `--settings -` also read stdin.
* `--format` defaults to `auto`: tabular port types are written as CSV,
  everything else as JSON. `all` writes CSV, TSV and JSON.
* Output layout is `<out>/<nodeId>/<portId>.csv|tsv|json`. With
  `--port node:port` (or a unique port name) it is
  `<out>/<portId>.<ext>`. `--out` defaults to `omni-out`. Path segments are
  percent-encoded where a platform would reject them: `%` itself,
  `< > : " / \ | ? *`, control characters, trailing dots/spaces, and
  Windows device names (`CON`, `NUL`, `COM1`, ...); `.` and `..` become
  `%2E`/`%2E%2E`. Every resolved path is checked to stay inside `--out`.
* `watch` validates the workflow before installing watchers, so a
  missing or invalid file exits with its documented code instead of
  waiting forever; a later broken intermediate edit is reported and
  watching continues.
* `--json` emits one JSON log object per line on stdout; without it,
  human-readable progress goes to stderr.
* Exit codes: `0` success, `1` validation/schema error, `2` runtime
  execution error, `3` I/O or environment error.

Every error carries one of the documented codes:
`CLI_USAGE_ERROR`, `WORKFLOW_INVALID`, `INPUT_NOT_FOUND`,
`INPUT_PARSE_ERROR`, `OUTPUT_WRITE_ERROR`, `NODE_EXECUTION_FAILED`,
`WORKER_FAILED`, `CUSTOM_NODE_INVALID`.

## Programmatic API

```js
import {
  createEngine,
  runWorkflow,
  validateWorkflow,
  migrateWorkflow,
  listNodes,
  getNodeManifest,
  registerNode,
} from 'omni-timeseries-workflow';

const engine = createEngine({ max_workers: 2, backend: 'worker_threads' });
const result = await engine.run(workflow, { raw0: csvText });
```

* `createEngine(settings?)` returns an `Engine` with `run()`,
  `clearSession()` and `log()`.
* `runWorkflow(workflow, inputs, settings?)` is the one-shot form.
* `validateWorkflow(value)` never throws; it returns
  `{ valid, errors, workflow? }`.
* `migrateWorkflow(value)` parses v1 or migrates legacy v0 documents,
  rejecting unknown fields instead of dropping them.
* `listNodes({ category, search })` and `getNodeManifest(id, version?)`
  expose the registry.
* `registerNode(manifest, executor)` adds a custom node. Custom
  executors always run in-process because a closure cannot cross a
  worker boundary; built-in compute nodes use the worker adapter.

Inputs are `string`, `Buffer`/`Uint8Array`, or the foundation dataset
payload `{ dataset, series: [{ metadata: { key, ... }, timestamps_ms,
values }] }` (the legacy `{ metadata, series: [{ key, timestamps_ms,
values }] }` form is normalised too). `null` samples are absent, `"NaN"`
is a present NaN, and i64 timestamps outside the safe range stay bigint.

## Workflow documents

`WorkflowV1` uses the canonical JSON field names from the Rust
foundation (`schema_version`, `id`, `name`, `seed`, `created_at_ms`,
`nodes`, `edges`, `outputs`, `raw_input`, `metadata`). Nodes carry
`{ id, kind, params, position }`, edges `{ id, from: {node, port}, to:
{node, port} }`. Canonical serialization is exposed as
`workflowToJson`/`workflowToJsonText`/`workflowToJsonPretty`.

Built-in node kinds include `input.timeseries`, `input.dataset`,
`input.raw`, `transform.difference`, `transform.rolling_mean`,
`transform.sort`, `model.ar`, `forecast.ar`, `evaluate.mae`,
`metrics.summary`, the `convert.*` adapters and the `output.*` sinks.
Run `omni-timeseries-workflow nodes list` for the full catalogue.

## Determinism

Ids are content-derived FNV-1a 64 hashes with length-prefixed parts.
Seeds are u64 values and stay exact: values up to
`Number.MAX_SAFE_INTEGER` are plain numbers, larger ones are carried as
`bigint` (the strict JSON parser returns a bigint for an exact integer
literal). `EngineSettings.seed` is the master seed, exactly like the
shared Rust engine: each node gets
`deriveSeed(settings.seed, [node.id, node.kind, String(typeVersion)])`,
and seed derivation masks to 64 bits. The workflow document's recorded
`seed` field is preserved but does not override the engine settings.
Cache keys follow the documented formula
`sha256(engineVersion:nodeType@version:canonicalParams:sortedUpstreamRefs)`.
Entries are scoped to the node that produced them and cloned on adoption,
so two nodes that compute the same key can never receive each other's
output. Canonical JSON sorts object keys by Unicode scalar value, so
browser and Node outputs compare byte-for-byte.

`max_workers` bounds concurrently executing nodes (and the
`worker_threads` pool size); `work_budget` caps abstract work units per
node (`1` per node plus one per 1000 input samples, plus anything a custom
executor charges through `context.chargeWork`). `worker_timeout_ms`
(default 60000) bounds one worker job: a job that runs longer fails as
`WORKER_FAILED`; `0` disables the timeout. An `AbortSignal` in the
engine settings cancels running nodes, terminating worker threads and
rejecting the in-flight execution. `RunResult.outputs` and
`outputVersions` are rebuilt in deterministic topological order (ports in
manifest order, undeclared ports sorted), so the result does not depend on
which concurrent node happened to finish first.

## Known divergences

Recorded so parity claims stay honest:

* **Number spelling for bare JavaScript numbers.** The shared core keeps
  integers and floats apart (`1` versus `1.0`). `parseJsonText` records
  the spelling of float children on their containing object/array (and
  `canonicalJson` honours typed payload fields such as `Float64` table
  columns), so documents parsed from JSON text canonicalise byte-for-byte
  with the Rust writer. A bare JS number has no source spelling: a
  caller writing `canonicalJson(1.0)` gets `1` because JavaScript cannot
  distinguish it from `1`.
* **Engine scheduling and node executors are JavaScript.** The shared
  Rust core owns the deterministic foundation (JSON, schema, dataset,
  adapters, keys); the reactive scheduler, worker transport and the
  curated node executors live in this package. Browser and Node runs use
  the same code for them.
* **Browser harness.** A browser binary is not part of this repository or
  of the default test run. The always-on browser side is the same WASM
  foundation plus engine in a browser-globals realm (no Node globals);
  the real Chromium parity test runs when Playwright and its browser are
  installed. `site/` does not expose the workflow engine.
* **Registry scope.** `listNodes()`/`getNodeManifest()` expose the curated
  semantic catalogue (18 manifests) plus nodes registered at runtime with
  `registerNode()`. The Rust foundation also generates `RawWasm` manifests
  from the `src/ffi.rs` exports, but this package does not mirror or execute
  them: a workflow that uses a raw WASM node kind validates against the Rust
  foundation yet is `UNKNOWN_NODE_TYPE` here.

## Rebuilding the shared WASM core

`src/wasm/core-bytes.js` is generated from `wasm-core/` and committed so
the package works without a Rust toolchain. After changing
`wasm-core/src/lib.rs` (or `src/workflow`), rebuild it with:

```sh
cd node
node scripts/build-wasm-core.mjs          # rebuild + write
node scripts/build-wasm-core.mjs --check  # fail if the committed bytes are stale
```

The crate includes `src/workflow` directly by path, so it is always the
same foundation code the main crate tests.
