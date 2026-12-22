# omni-timeseries-workflow

Deterministic time-series workflow engine for the browser and Node.js,
with the `omni-timeseries-workflow` CLI. The shared core is
platform-neutral; Node execution goes through a `worker_threads`
adapter, while the browser uses the inline adapter (or its own Web
Worker adapter). Only the transport differs, so identical workflow JSON
and fixtures produce byte-identical outputs after canonical
normalisation.

The package tests cover three parity layers:

* **browser-host parity**: `test/browser-host-runner.mjs` executes the
  browser entry point in an isolated JS realm that only has web-platform
  globals (`TextEncoder`, `TextDecoder`, `structuredClone`, timers) and
  no `process`, `Buffer`, `require` or filesystem access; it also asserts
  that the Node-only `worker_threads` backend is rejected there. Its
  canonical outputs are compared byte-for-byte with the Node
  `worker_threads` run.
* **transport parity**: the same shared core with the inline backend
  versus the Node `worker_threads` adapter, including CSV/TSV/JSON
  serialisation of every port.
* **foundation golden vectors**: the Rust foundation's committed golden
  workflow JSON, pretty JSON and strict-parser accept/reject vectors are
  replayed against this package, plus pinned SHA-256 and cache-key
  vectors.

A real browser binary is not part of this repository and `site/` does
not expose the workflow engine, so the browser-host realm is the
browser-side harness here; the foundation golden vectors cover the
shared schema/JSON contract. This is recorded as an explicit deviation
in "Known divergences" below.

## Install

```sh
cd node
npm install          # no runtime dependencies
npm test             # node --test
npm run typecheck    # always checks the .d.ts against runtime exports; full tsc when installed
npm link             # makes the omni-timeseries-workflow CLI available
```

Node.js 22+ is the supported runtime (`engines` in package.json).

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
  `<out>/<portId>.<ext>`. `--out` defaults to `omni-out`. A node id or
  port name that is exactly `.` or `..` is written as `%2E`/`%2E%2E`,
  and every resolved path is checked to stay inside `--out`.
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

Inputs are `string`, `Buffer`/`Uint8Array`, or a dataset payload such as
`{ metadata, series: [{ key, timestamps_ms, values }] }`.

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
Workflow seeds are u64 values and stay exact: values up to
`Number.MAX_SAFE_INTEGER` are plain numbers, larger ones are carried as
`bigint` (the strict JSON parser returns a bigint for an exact integer
literal), each node gets the documented derived seed
`deriveSeed(workflow.seed, [node.id, node.kind, String(typeVersion)])`,
and seed derivation masks to 64 bits. Cache keys follow the documented
formula
`sha256(engineVersion:nodeType@version:canonicalParams:sortedUpstreamRefs)`.
Canonical JSON sorts object keys by Unicode scalar value, so browser and
Node outputs compare byte-for-byte.

## Known divergences

These are deliberate scope limits of the JavaScript port, recorded so
parity claims stay honest:

* **Number spelling.** JavaScript numbers are binary64 and do not
  remember whether a JSON literal was written as an integer or a float
  (`1` versus `1.0`), and JS uses different exponent thresholds than the
  Rust writer. The canonical writer normalises `e+21` to `e21` and keeps
  `-0` as `-0.0`, but cache keys for parameters containing such floats
  can differ from the Rust foundation. Browser and Node runs of this
  package still agree byte-for-byte because they share the writer.
* **Dataset payload.** The JS payload is the simplified
  `{ metadata, series: [{ key, timestamps_ms, values }] }` shape:
  metadata is an open object rather than the foundation's closed
  `DatasetMetadata` schema, per-series metadata/validity buffers are not
  modelled, null samples are represented as gaps (NaN is rejected), and
  series must be strictly time-ordered at normalisation. The foundation
  preserves unsorted input and gates order-dependent operations later;
  this package validates at the boundary instead.
* **Browser harness.** As described above, the browser side is the same
  shared JS core in a browser-globals realm, not a browser binary or the
  Rust/WASM workflow engine (the repository has no workflow engine on the
  WASM surface). Foundation golden vectors supplement it.
