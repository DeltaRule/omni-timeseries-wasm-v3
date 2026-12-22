# Workflow foundation: schema, ports, registry, dataset and codec

This document is the normative reference for the workflow foundation in
`src/workflow/`. It is the stable base the browser and Node engines
build on: workflow documents, node manifests, strict port types, the
multi-series dataset model, and the columnar transport codec.

Everything here is deterministic. The same input always produces the
same bytes, the same ids, and the same errors, independent of hash-map
iteration order, process, or platform.

## 1. Module map

| Module | Responsibility |
| --- | --- |
| `workflow::json` | Strict JSON parser and canonical writer (no `serde`). |
| `workflow::port` | Port types and the explicit compatibility matrix. |
| `workflow::id` | Id/port syntax, content-derived ids, seed derivation. |
| `workflow::registry` | Node manifests and the node registry. |
| `workflow::schema` | Workflow JSON v1, graph validation, migrations. |
| `workflow::dataset` | Series/dataset model, metadata, wide/long, preview. |
| `workflow::codec` | Columnar binary codec and transferable buffers. |
| `workflow::adapters` | CSV/TSV/JSON dataset I/O. |
| `workflow::error` | One error type with stable machine-readable codes. |

The crate's only runtime dependency remains `wasm-bindgen`; the JSON
layer is implemented here rather than pulling in `serde_json`.

## 2. Determinism conventions

* **Ids** are content-derived: `stable_id(prefix, parts)` hashes the
  length-prefixed UTF-8 parts with FNV-1a 64 and renders
  `"{prefix}_{hash:016x}"` (lowercase hex). Length prefixes mean
  `["ab","c"]` and `["a","bc"]` hash differently. Node/edge ids are
  1-128 ASCII bytes of `[A-Za-z0-9_.:-]`; port names are 1-64 bytes of
  `[A-Za-z0-9_.-]` (no colon, so `node:port` is unambiguous).
* **Seeds** are explicit `u64`s recorded in the workflow (`0` by
  default). `Seed::derive(parts)` produces child seeds from the parent
  and a label path. No node reads ambient entropy.
* **Timestamps** are `i64` UTC epoch milliseconds, matching the crate's
  data contract, and serialize as JSON integers.
* **JSON** is canonical: object keys sorted by Unicode scalar order,
  minimal escaping (`"`, `\`, `\n`, `\r`, `\t`, `\b`, `\f`, other controls
  as lowercase `\u00xx`), integers kept integral, floats in shortest
  round-trip form, `\n` line endings. Pretty output is two-space
  indented and ends with one newline. NaN and infinity are rejected.
  Integer literals outside `i64`/`u64` are an error rather than a
  silently rounded `f64`, and float-to-integer accessors range-check
  before casting instead of saturating.
* **Metadata** is a closed schema: every defined field survives every
  conversion, and an unknown field is an error rather than a silent
  drop.

## 3. Workflow JSON schema v1

```json
{
  "schema_version": 1,
  "id": "wf_example",
  "name": "example",
  "seed": 42,
  "created_at_ms": 1700000000000,
  "nodes": [
    {"id": "n_input", "kind": "input.timeseries", "params": {}, "position": null},
    {"id": "n_diff", "kind": "transform.difference", "params": {"order": 1}, "position": null},
    {"id": "n_out", "kind": "output.table", "params": {}, "position": null}
  ],
  "edges": [
    {"id": "e0",
     "from": {"node": "n_input", "port": "series"},
     "to": {"node": "n_diff", "port": "series"}},
    {"id": "e1",
     "from": {"node": "n_diff", "port": "series"},
     "to": {"node": "n_out", "port": "table"}}
  ],
  "outputs": [{"name": "result", "node": "n_diff", "port": "series"}],
  "raw_input": {
    "id": "raw0",
    "name": "sales.csv",
    "media_type": "text/csv",
    "path": "inputs/sales.csv",
    "sha256": null
  },
  "metadata": {"author": "engine"}
}
```

Fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | integer | Must be `1` (or be migratable to it). |
| `id` | string | Stable workflow id (id syntax above). |
| `name` | string | Non-empty human name. |
| `seed` | unsigned integer | Master seed; default `0` during migration. |
| `created_at_ms` | integer | Creation time, UTC epoch ms. |
| `nodes` | array | Node instances: `id`, registry `kind`, `params` object, optional `position` (`{"x":..,"y":..}` finite numbers or `null`). |
| `edges` | array | Directed connections: unique `id`, `from` output port, `to` input port. |
| `outputs` | array | Named workflow outputs bound to one node output port. |
| `raw_input` | object or `null` | Reference to the original input: `id`, `name`, `media_type` (must contain `/`), optional `path`, optional lowercase-hex `sha256` (exactly 64 chars). |
| `metadata` | object | Free-form string-to-string document metadata. |

Every key is written, `null` included, and objects are sorted, so
`Workflow::to_json_text()` is a canonical byte sequence.
`Workflow::from_json_text()` accepts canonical or hand-written v1 JSON.
Canonical JSON round-trips exactly:
`to_json_text(from_json_text(text)) == text`, and
`from_json_text(to_json_text(w)) == w`.

Unknown fields are rejected at every level (root, node, edge, endpoint,
output, raw input, metadata). Adding a field therefore requires a schema
version bump, never a silent interpretation.

### 3.1 Versions and migration

`SCHEMA_VERSION` is `1`.

* Version `1` parses directly.
* Version `0` is the documented legacy prototype and is upgraded by the
  registered `0 -> 1` migration.
* A missing version, a non-integer version, a negative version, or a
  version newer than this build fails with
  `UNSUPPORTED_SCHEMA_VERSION` and an actionable message (for example,
  "upgrade the application instead of guessing at unknown fields").
* An older version with no registered migration fails with
  `UNSUPPORTED_MIGRATION`; there is never a partial or best-effort
  upgrade.
* Migration chains are searched breadth-first over the registered
  steps, so a step that leads to a dead end cannot hide a longer path to
  the requested version; ties are broken by ascending destination
  version. The same version may have several outgoing steps, but an
  exact duplicate `(from, to)` step is rejected.

Legacy v0 used `type` on nodes, flat
`from_node`/`from_port`/`to_node`/`to_port` on edges, `input` instead of
`raw_input`, and omitted `seed`, `created_at_ms`, `outputs`, `metadata`
and `position`. The `0 -> 1` migration renames and fills exactly those
fields. Anything it does not recognise survives into v1 parsing, which
rejects it: a migration cannot drop data by construction. Conflicting
legacy fields (both `type` and `kind`, both `input` and `raw_input`,
mixed flat/nested edge endpoints) are explicit errors.

### 3.2 Graph validation

Structural parsing checks JSON shape and identifier syntax.
`Workflow::validate(&registry)` additionally checks:

* node ids and edge ids are unique;
* every node `kind` exists in the registry and its `params` satisfy the
  manifest parameter schema (defaults applied, unknown and missing
  required parameters rejected);
* every edge endpoint names an existing node and an existing port of
  the right direction;
* the output port type is accepted by the input port type (section 4);
* the same connection is not declared twice;
* every configured output names an existing output port, and output
  names are unique;
* the graph is acyclic (a cycle is reported as an ordered path).

`Workflow::validate_connection(from, to, registry)` is the same check
for one edit-time connection, and `Workflow::with_edge` applies it plus
the duplicate check before returning the updated workflow.
`Workflow::topological_order()` is the deterministic run order (Kahn's
algorithm, smallest node id first). It also rejects an edge whose source
or target node does not exist (`DANGLING_EDGE`) instead of silently
ignoring it and returning a complete-looking order.

## 4. Port types and compatibility

The port types are `Table`, `Dataset`, `TimeSeriesSet`, `Number`,
`String`, `JSON`, `Forecast`, `Metrics`, `Boolean`, and `Error`.

There is no `Any` type and no implicit numeric or string coercion.
Compatibility is the directed relation `input.accepts(output)`:

| Input type | Accepts |
| --- | --- |
| `Table` | `Table`, `TimeSeriesSet`, `Dataset`, `Forecast` |
| `JSON` | `JSON`, `Metrics` |
| `Dataset` | `Dataset` |
| `TimeSeriesSet` | `TimeSeriesSet` |
| `Number` | `Number` |
| `String` | `String` |
| `Forecast` | `Forecast` |
| `Metrics` | `Metrics` |
| `Boolean` | `Boolean` |
| `Error` | `Error` |

The non-identity entries are representational widenings: the source
value already *is* a valid value of the target type (a time series, a
dataset, and a forecast all carry tabular rows; a metrics record is a
JSON document). `Error` is exact-match only: it is the structured
failure payload emitted by a node's optional `error` output port (see
`docs/workflow-engine.md`). Everything else must match exactly; a
conversion is an explicit node (`convert.dataset_to_table`, ...), which
is what keeps the edit-time error honest:

```
PORT_TYPE_MISMATCH: cannot connect n_raw:output (Number) to
n_diff:series (TimeSeriesSet): incompatible port types; insert an
explicit conversion node
```

## 5. Node manifests and registry

`NodeRegistry::standard()` is the single source of truth for node types.
Each `NodeManifest` carries:

| Field | Meaning |
| --- | --- |
| `name` | Unique type name (`input.timeseries`, or the export name for raw nodes). |
| `category` | `Input`, `Clean`, `Transform`, `Feature`, `Model`, `Forecast`, `Evaluation`, `Output`, `RawWasm`, `Meta`. |
| `description` | Human description. |
| `inputs` / `outputs` | `PortSpec { name, ty, optional, description }`; names are unique within a direction (an input and an output may share a name, e.g. `series` -> `series`). |
| `params` | `ParamSpec { name, ty, required, default, description }` with `Number`, `Integer`, `String`, `Boolean`, `JSON` or `Enum(options)`. |
| `work_budget` | `Unbounded`, `CrateLimits { notes }`, or `Explicit { operation, limit }`. |
| `cancellation` | `Supported { check_interval }` or `Unsupported { reason }`. |
| `docs_link` | Repository-relative documentation path. |
| `source` | `Curated` or `RawWasm { export }`. |

### 5.1 Curated semantic nodes

Curated nodes have stable dotted names and are declared in
`src/workflow/registry.rs`: inputs (`input.timeseries`,
`input.dataset`, `input.raw`), transforms (`transform.difference`,
`transform.rolling_mean`, `transform.sort`), a model/forecast pair
(`model.ar`, `forecast.ar`), evaluation (`evaluate.mae`,
`metrics.summary`), explicit conversions, outputs (`output.table`,
`output.dataset`, `output.download`), and meta nodes.

### 5.2 Raw WASM export nodes

Raw nodes are **generated**, never hand-maintained: `build.rs` scans the
`#[wasm_bindgen]` exports in `src/ffi.rs`, maps each Rust parameter and
return type to a port type, takes the first paragraph of the export's doc
comment (joined into one line, skipping any intervening attributes,
including multi-line ones), and writes `RAW_NODE_SPECS` into
`OUT_DIR/raw_nodes.rs`. `cargo:rerun-if-changed=src/ffi.rs` keeps it
fresh, and a unit test asserts the generated node count equals the
export count, that every generated node has a matching export, and that
no description was lost.

Type mapping:

| Rust type | Port type |
| --- | --- |
| `&[i64]`, `Vec<i64>`, `&[f64]`, `Vec<f64>` | `TimeSeriesSet` |
| `&[u32]`, `Vec<u32>`, `&[bool]`, `Vec<bool>` | `Table` |
| `&str`, `String` | `String` |
| `bool` | `Boolean` |
| `i32`, `i64`, `u32`, `u64`, `usize`, `f64` | `Number` |
| `JsValue` | `JSON` |

`Option<T>` becomes an optional port; `Result<T, JsValue>` maps to
`T`'s port, and a unit return has no output port. An unmapped type is a
build error rather than a guess. Raw nodes have no params (their
arguments are input ports), a crate-limits work budget, and
`CancellationSupport::Unsupported` because a synchronous WASM call runs
to completion: bound the input instead of relying on mid-flight
cancellation.

## 6. Dataset model

A `Dataset` is:

```text
Dataset {
  metadata: DatasetMetadata,   // timezone, frequency, source, labels
  series:   [Series],          // sorted by composite key
}

Series {
  metadata:     SeriesMetadata, // key, unit, timezone, frequency,
                                // source_column, labels
  timestamps_ms: [i64],
  values:        [f64],
  validity:      [bool],
}
```

Invariants: `timestamps_ms`, `values` and `validity` have equal length;
values are finite or NaN; series keys are non-empty and unique; series
are stored in ascending composite-key order. Rows inside a series keep
their input order exactly.

### 6.1 Null versus NaN

`validity[i] == false` is **null** (the sample is absent).
`validity[i] == true` with a NaN value is **NaN** (a present
explicitly-not-a-number observation). The two never collapse:
`Option<f64>` is `None` for null and `Some(NaN)` for NaN, and equality is
bitwise for floats so NaN payloads and `-0.0` round-trip exactly.
Infinity is not representable.

### 6.2 Composite series keys

A `SeriesKey` is an ordered list of `(label, value)` pairs, sorted by
label. Its canonical text form is `label=value|label2=value2`, with
`%`, `|`, `=` (and any byte outside `[A-Za-z0-9_.~-]`) percent-encoded
as uppercase `%XX`. A bare id with no `=` is shorthand for
`series=<id>`. Parsing the canonical form always reproduces the same
key; duplicate label names are an error.

### 6.3 Ordering edge cases

Empty series, single-point series, duplicate timestamps, unsorted input,
irregular gaps, missing values, constant series, and all-null series are
all representable without loss. This layer preserves what it is given:
`Series::order_issue()` reports the first unsorted/duplicate index and
`Series::require_strict_order()` is the explicit gate order-dependent
operations use. Sorting and deduplication are separate, explicit steps.

### 6.4 Wide and long layouts

Both layouts are `ColumnarTable`s (section 7) whose JSON metadata block
carries the dataset and per-series metadata.

**Wide** (`Dataset::to_wide` / `Dataset::from_wide`): a `timestamp`
`Int64` column plus one `Float64` column per series.

* The shared time axis is `UnionSorted` (default), `FirstSeries`, or
  `Intersection`.
* Duplicate `(series, timestamp)` samples collapse only under an
  explicit policy: `Error` (default), `First`, `Last`, `Mean`, `Sum`,
  `Min`, `Max`. Aggregates skip nulls and propagate NaN; a non-finite
  aggregate is an error.
* On the way back, `NullCells::Skip` (default) drops null cells (dense
  padding is not data) while `NullCells::Keep` emits them as explicit
  null samples. A wide matrix cannot distinguish a gap from an explicit
  null, so the policy is explicit rather than guessed.

**Long** (`Dataset::to_long` / `Dataset::from_long`): `timestamp`,
`series_id` (canonical key text), `value`. Every sample becomes one row,
nulls included, in series-key then row order. Converting back regroups by
`series_id` and preserves row order, duplicates included; a series with
metadata but no rows becomes an empty series rather than disappearing.
Any other column is an error, so long I/O cannot silently drop a field.

Metadata collisions are explicit: `DatasetMetadata::merge` keeps equal
values and reports `METADATA_COLLISION` for differing ones. Metadata for
a series that does not exist in a wide table is an error.

### 6.4.1 Metadata JSON block

```json
{
  "dataset": {"timezone": "UTC", "frequency": "1h", "source": null, "labels": {}},
  "series": {
    "series=a": {
      "key": [["series", "a"]],
      "unit": "ms", "timezone": null, "frequency": null,
      "source_column": "a", "labels": {"region": "eu"}
    }
  }
}
```

Every field is always written; unknown fields are rejected.

### 6.5 Preview sampling

`Dataset::preview(&PreviewOptions)` defaults to **2000 points per
series** (`DEFAULT_PREVIEW_POINTS`), configurable via `max_points`, with
optional `max_series` and `include_metadata`.

* A series at or below the budget is copied unchanged.
* A longer series keeps exactly `max_points` samples, evenly spaced and
  including the first and last sample (for `max_points == 1`, the first
  sample). Indices are strictly increasing.
* Null/NaN distinctions are preserved at the sampled indices.
* `sampled` records that something was dropped and `omitted_series`
  records series beyond the cap; a preview never silently looks
  complete.
* `max_points == 0`, `max_series == 0`, more than
  `MAX_PREVIEW_SERIES` (10,000) or `MAX_PREVIEW_POINTS` (1,000,000)
  materialised points are errors, not truncations.

### 6.6 Columnar bridge

`Dataset::to_columns` / `Dataset::from_columns` is the representation the
binary codec transports. The table metadata block holds the dataset and
per-series metadata (the same closed schema as wide/long), and the rows
are flattened by partition into three equally long columns:

| Column | Type | Meaning |
| --- | --- | --- |
| `timestamp` | `Int64` | UTC epoch milliseconds; never null. |
| `series_index` | `Int64` | Index into the series list recorded in metadata (sorted by canonical key). |
| `value` | `Float64` | `null` for a missing sample; a present `NaN` stays `NaN`. |

Flattening by partition (rather than one timestamp/value pair per
series) is what lets a valid dataset with series of *different lengths*
and empty series cross the worker/WASM boundary: a `ColumnarTable` has
one shared row count. Rows stay grouped by series and keep their order
inside each series; reconstruction appends each row to its partition, so
duplicates, gaps, and unsorted input survive exactly.

## 7. Columnar table and binary codec

`ColumnarTable { metadata: JSON, columns: [Column], row_count }` holds
named, equally long columns. `ColumnData` is `I64`, `F64`, `Bool`, or
`Utf8`, each a vector of `Option` values (`None` = null).

### 7.1 Payload layout

Little-endian:

```text
magic         8 bytes   b"OMNICOL1"
version       u16       1
flags         u16       0 (reserved; unknown flags are rejected)
metadata_len  u32
metadata      metadata_len bytes of canonical JSON
column_count  u32
row_count     u64
per column:
  name_len    u16
  name        name_len bytes of UTF-8
  type_tag    u8        1=Int64 2=Float64 3=Boolean 4=Utf8
  valid_len   u32       0 = no nulls, else ceil(row_count/8)
  validity    valid_len bytes, bit i (LSB first) = row i is present
  data_len    u64
  data        data_len bytes
checksum      u32       FNV-1a 32 over every preceding byte
```

Per-type data: `Int64`/`Float64` are 8-byte little-endian values (null
slots are placeholders); `Boolean` is a bit-packed bitmap; `Utf8` is
`(row_count + 1)` little-endian `u32` offsets followed by the
concatenated UTF-8 bytes. Null is decided by validity alone: the decoder
returns `None` regardless of placeholder bytes. The decoder validates
the magic, version, flags, metadata JSON, column type tags, validity
length, exact data lengths, UTF-8 offsets (start 0, monotonic, end at the
text length), row count consistency, the checksum, and rejects trailing
bytes.

### 7.2 Transferable buffers

`encode_table` returns an `EncodedTable` split into independent
buffers: header/metadata, one buffer per column, and the checksum.
Concatenating them reproduces the payload exactly. Each buffer maps to
its own `ArrayBuffer`, so a worker boundary transfers rather than
copies:

```js
// Browser Web Worker
worker.postMessage({ buffers }, buffers.map((b) => b.buffer));

// Node worker_threads
worker.postMessage({ buffers }, buffers.map((b) => b.buffer));
```

`EncodedTable::from_buffers` accepts the buffers on the other side and
`decode()` validates the reassembled payload. `encode_table_bytes` is
the single-buffer convenience form.

### 7.3 Golden and property tests

The codec's golden test pins the complete hex payload of a small table,
so field order, endianness, bitmap convention, and checksum cannot drift
without a failure. A deterministic property test generates 64 tables
across all four column types (nulls, NaN, `-0.0`, empty and non-ASCII
strings) and asserts exact encode/decode equality.

## 8. CSV/TSV/JSON adapters

`adapters` converts `ColumnarTable`s (and therefore datasets) to and
from delimited text and JSON.

* Delimiter is `,` (`CSV`) or tab (`TSV`).
* A leading UTF-8 BOM is ignored, whether it precedes the metadata
  preamble or the header.
* An unquoted empty field is null; `""` is the empty string; `NaN` is a
  present NaN; other floats must be finite. The writer refuses an
  infinite float (`CSV_ERROR`) instead of emitting `inf`, which no
  reader could parse back.
* Quoting is RFC 4180: fields containing the delimiter, a quote, or a
  newline are wrapped in double quotes with embedded quotes doubled.
  A first field starting with `#` is quoted by the writer.
* Metadata travels as `# omni-metadata: <canonical JSON>` and is
  restored on read. Only literal `null` metadata is omitted, so an empty
  object round-trips as `{}`. Other `#` lines at record boundaries are
  ignored. Records use `\n`; `\r\n` is accepted.
* A blank line after the header of a one-column table is a null row (the
  writer emits exactly that for a trailing null), so round-trips do not
  lose the last null.
* Type inference on read prefers integers, then floats, then booleans,
  then strings. Dataset adapters instead use the layout's explicit
  types: a header with `series_id` selects long format (exactly
  `timestamp`, `series_id`, `value`); otherwise `timestamp` plus
  `Float64` value columns is wide format.
* The JSON adapter is the dataset's canonical JSON form: `null` is null,
  the string `"NaN"` is NaN, and every other value is a finite number.
  Compact and pretty forms both round-trip.

## 9. Error codes

Every `WorkflowError` variant has one stable code, never reused. Groups:

| Group | Codes |
| --- | --- |
| JSON | `JSON_SYNTAX`, `JSON_DEPTH_EXCEEDED`, `JSON_NON_FINITE_NUMBER`, `JSON_TYPE` |
| Schema | `UNSUPPORTED_SCHEMA_VERSION`, `INVALID_SCHEMA`, `UNSUPPORTED_MIGRATION` |
| Graph | `DUPLICATE_NODE_ID`, `DUPLICATE_EDGE_ID`, `UNKNOWN_NODE_TYPE`, `UNKNOWN_PORT`, `DANGLING_EDGE`, `PORT_TYPE_MISMATCH`, `DUPLICATE_EDGE`, `CYCLE_DETECTED` |
| Params | `UNKNOWN_PARAM`, `MISSING_PARAM`, `INVALID_PARAM`, `DUPLICATE_PARAM` |
| Registry | `DUPLICATE_NODE_MANIFEST`, `INVALID_NODE_MANIFEST` |
| Dataset | `INVALID_SERIES_KEY`, `DUPLICATE_SERIES_KEY`, `METADATA_COLLISION`, `DUPLICATE_COLUMN`, `MISSING_COLUMN`, `COLUMN_TYPE_MISMATCH`, `COLUMN_LENGTH_MISMATCH`, `ROW_COUNT_MISMATCH`, `NON_FINITE_VALUE`, `UNSORTED_TIMESTAMPS`, `DUPLICATE_TIMESTAMP`, `DUPLICATE_SAMPLE`, `INVALID_TABLE`, `NULL_BITMAP_LENGTH_MISMATCH` |
| Preview | `INVALID_PREVIEW_LIMIT`, `INVALID_PREVIEW_SERIES_LIMIT`, `TOO_MANY_PREVIEW_POINTS`, `TOO_MANY_PREVIEW_SERIES` |
| Codec | `CODEC_MAGIC_MISMATCH`, `CODEC_VERSION_UNSUPPORTED`, `CODEC_UNSUPPORTED_FLAGS`, `CODEC_TRUNCATED`, `CODEC_INVALID_COLUMN_TYPE`, `CODEC_INVALID_METADATA`, `CODEC_INVALID_UTF8`, `CODEC_LENGTH_MISMATCH`, `CODEC_LENGTH_OVERFLOW`, `CODEC_CHECKSUM_MISMATCH`, `CODEC_TRAILING_BYTES`, `CODEC_BUFFER_COUNT_MISMATCH` |
| Adapters/ids | `CSV_ERROR`, `INVALID_ID`, `INVALID_PORT_NAME`, `EMPTY_COLUMN_NAME` |

## 10. Verification

The workflow foundation is covered by 89 native unit/contract tests:

* JSON: strict parsing, escape/surrogate handling, depth cap, canonical
  key order, pretty golden, integer/float spelling, non-finite and
  out-of-range number rejection, saturation-free accessors.
* Ports: the complete 10x10 compatibility matrix, no implicit coercion,
  tabular classification.
* Ids: deterministic and length-prefixed hashing, syntax/length limits,
  seed derivation.
* Registry: curated + generated nodes, generated count equals WASM
  exports, signature-derived ports/optionality, preserved descriptions,
  parameter defaults and rejection, duplicate/malformed manifests.
* Schema: canonical golden JSON round-trip, unknown-field rejection,
  version diagnostics, v0 migration without dropping fields, non-greedy
  migration routing, graph errors, edit-time connections, port
  compatibility, deterministic topological order and dangling-edge
  rejection.
* Dataset: key canonicalisation, stable ordering, wide/long round-trips,
  duplicate policies, time-axis rules, null vs NaN, closed metadata
  schema, metadata collisions, empty/single-point/unequal series, the
  partition columnar bridge, preview sampling and caps.
* Codec: all column types, empty/zero-row tables, buffer split, golden
  payload, 64-case deterministic property round-trip, corruption and
  structural errors.
* Adapters: CSV/TSV round-trips with quoting and metadata, empty-object
  metadata, BOM handling, infinity rejection, inference, wide/long
  dataset I/O, JSON text, CRLF and error paths.

Run the gates with:

```sh
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings   # plus the named subset
cargo test --locked
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps
```
