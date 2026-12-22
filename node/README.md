# omni-timeseries-workflow

Deterministic time-series workflow engine for the browser and Node.js,
with the `omni-timeseries-workflow` CLI. The shared core is
platform-neutral; Node execution goes through a `worker_threads`
adapter, while the browser uses the inline adapter (or its own Web
Worker adapter). Only the transport differs, so identical workflow JSON
and fixtures produce byte-identical outputs after canonical
normalisation.

The package tests call this **transport parity**: the "browser" side is
the shared core's inline backend, compared against Node's
`worker_threads` transport. Real browser/WASM execution is covered by
the Rust web build's harness in `site/`.

## Install

```sh
cd node
npm install          # no runtime dependencies
npm test             # node --test
npm run typecheck    # tsc when installed, JS syntax checks otherwise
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
  `<out>/<portId>.<ext>`. `--out` defaults to `omni-out`.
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

Ids are content-derived FNV-1a 64 hashes with length-prefixed parts;
seeds derive from the workflow seed and a label path; cache keys follow
the documented formula
`sha256(engineVersion:nodeType@version:canonicalParams:sortedUpstreamRefs)`.
Canonical JSON sorts object keys by Unicode scalar value, so browser and
Node outputs compare byte-for-byte.
