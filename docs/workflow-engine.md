# Graph engine: reactive scheduling, worker pool, cancellation, cache and logs

This document is the normative reference for `src/workflow/engine/`. It
builds on the workflow foundation (schema, registry, strict ports,
dataset and columnar codec) and adds the runtime that reacts to data and
configuration changes without a global Run action.

## 1. Module map

| Module | Responsibility |
| --- | --- |
| `engine::settings` | `EngineSettings` and its documented defaults. |
| `engine::state` | Node execution states and the edge colour truth table. |
| `engine::error` | Stable engine error codes and `EngineError`. |
| `engine::sha256` | Dependency-free SHA-256 for cache keys. |
| `engine::cache` | Monotonic output versions, the cache-key formula, the session cache. |
| `engine::logs` | Per-node ring-buffer logs. |
| `engine::worker` | Worker protocol, transferable buffers, worker pool, budgets. |
| `engine::scheduler` | Reactive DAG scheduling, dirty propagation, jobs, state machine. |

The engine adds no runtime dependency: the crate still depends only on
`wasm-bindgen`.

## 2. Determinism

* Time is an explicit `now_ms` argument (`tick`, `set_param`, `pump`,
  `complete_job`, ...), monotonically clamped by the engine. Tests use a
  logical clock; production passes the wall clock once per event.
* Scheduler evaluation order is `(dependency level, node id)`, where a
  node's level is the longest path from a root. This is a valid
  topological order and breaks ties by id, so dispatch is reproducible.
* Node seeds are derived from the workflow seed and the label path
  `[node id, node type, type version]`; no node reads ambient entropy.
* Cache keys are SHA-256 over canonical JSON and sorted input-port
  fragments, so hash-map iteration order cannot leak in.
* Logs and job ids are emitted in deterministic order (`job_000001`,
  `job_000002`, ...).

## 3. Settings

`EngineSettings` defaults are:

| Field | Default |
| --- | --- |
| `timezone` | `UTC` |
| `seed` | `42` |
| `max_workers` | `2` |
| `debounce_ms` | `300` |
| `preview_max_points` | `2000` |
| `work_budget` | `null` |
| `theme` | `system` |
| `reduce_motion` | `false` |

`validate()` rejects an empty timezone, zero workers, a zero preview
budget, and a zero work budget when one is set.

## 4. Node states and edge colours

Node execution states are exactly:

```
unconfigured | ready | queued | running | success | error | blocked | stale
```

* `unconfigured`: a required input is not connected or configuration is
  otherwise unusable.
* `ready`: inputs are available and the node may be scheduled.
* `queued`: waiting in the pool, in a debounce window, or held by Pause.
* `running`: a worker is executing the node.
* `success`: the last run finished successfully.
* `error`: the last run failed.
* `blocked`: an upstream node failed or is blocked.
* `stale`: a previous success whose upstream inputs changed.

Edge visual states are exactly `grey | red | blue | amber | green`,
resolved with priority **red > blue > amber > green > grey**:

| Colour | Condition |
| --- | --- |
| `grey` | Edge unconnected, or an endpoint is unconfigured. |
| `red` | Type-incompatible connection, cycle detected, or upstream node `error`/`blocked`. |
| `blue` | Source or target is `queued` or `running`. |
| `amber` | Source is `success` but its output is stale, or the target is waiting on a stale/queued upstream. |
| `green` | Source finished successfully with fresh output. |

Green is the user's explicit rule: it means the source actually
finished successfully with fresh output, never merely that a connection
is type-compatible. Compatibility errors are red. `EdgeConditions` and
`edge_visual_state` implement the table; `GraphEngine::edge_state` feeds
it from live runtime state.

## 5. Hybrid reactive scheduler

`GraphEngine::new` validates the workflow and evaluates immediately:
there is no separate Run action.

* **Cheap nodes** (`NodePolicy { auto_run: Auto }`) dispatch as soon as
  their inputs are available.
* **Heavy nodes** (`auto_run: Debounced`) wait `debounce_ms`. Repeated
  changes coalesce latest-wins: the pending key is replaced, the
  deadline restarts, and only the latest invocation is dispatched. When
  the debounce fires, the session cache is consulted again, so a heavy
  node adopts an already-computed output instead of rerunning it.
* The default policy follows the manifest work budget: `Unbounded`
  nodes are cheap, `CrateLimits`/`Explicit` nodes are debounced. Callers
  can override any node through `EngineOptions::policies`.
* **Live/Pause** (`EngineMode`) is global. Pause prevents new jobs while
  running jobs finish; nodes that would run become `queued` (amber), and
  jobs already queued in the worker pool are held instead of started.
  Resume dispatches them, including debounces whose deadline passed
  while paused.
* **Cancel** (`cancel_node`) cancels a pending debounce or in-flight job,
  terminates/respawns the worker, and suppresses automatic restarts
  until the node is forced or its inputs change.
  **Force rerun** (`force_rerun`) cancels current work, bypasses the
  cache once, and queues a fresh run.
* At most one in-flight job per node; the pool enforces it.
* A node whose upstream failed is `blocked`; unrelated branches keep
  running.

### 5.1 Dirty propagation

Changing a parameter (`set_param`, validated against the manifest)
cancels the node's pending/in-flight work and performs a downstream BFS:
every descendant becomes `stale` (or `ready` when it was
`error`/`blocked`, or when a cancelled `queued` job left it with no
outputs), its error is cleared, pending debounces are superseded, and
in-flight descendant jobs are cancelled. The next evaluation recomputes
exactly the affected subgraph; unaffected nodes keep their outputs and
run counts.

### 5.2 Branch isolation and the `error` port

A failed node enters `error` and a BFS blocks its descendants on every
outgoing edge *except* an edge from the `error` output port. The
`Error` port type is exact-match only (no implicit conversion), and only
an output port named `error` *and* typed `Error` is the failure channel:
a same-named port of another type is an ordinary output. A node that
declares an optional `error` output gets an `ErrorPayload`
(`{code, message, details}`) there with its own output version. A handler
branch connected to that port can therefore run while the normal branch
is blocked.

## 6. Cache

Output versions are monotonic per node/port/session (`v1`, `v2`, ...).
The cache key is exactly:

```
sha256(`${engineVersion}:${node.type}@${node.typeVersion}:${canonicalJson(params)}:${inputPorts.map(p => p.upstreamNodeId + ':' + p.upstreamPortId + ':' + p.upstreamOutputVersionId).sort().join(',')}`)
```

`canonicalJson` is the foundation's canonical writer (sorted keys,
shortest round-trip numbers, no non-finite values). Input-port fragments
are sorted before joining, so edge declaration order cannot change a
key. `outputVersionId` is the `v<n>` form.

The cache is **session-only and in memory**. A reload constructs a new
`SessionCache` and `VersionStore`, so no output is ever reused across a
reload. A lookup of an entry whose stored key disagrees with the map key
is a `CACHE_INVALID` error, never a silent hit; the corrupt entry is
removed and its byte accounting released. Cache hits adopt the stored
outputs and their versions only while those are still ahead of the
adopting node's own counter (which keeps downstream keys stable);
otherwise the next version is minted, so `outputVersionId` never goes
backwards. A failed run invalidates the entry for its cache key.

## 7. Worker pool

### 7.1 Protocol

`WorkerMessage` is exactly:

```ts
type WorkerMessage =
  { type:'run'; jobId:string; nodeId:string; nodeType:string; typeVersion:number; params:Record<string,unknown>; inputs:Record<string,unknown>; settings:EngineSettings; seed:number }
  | { type:'cancel'; jobId:string }
  | { type:'progress'; jobId:string; percent:number; message?:string }
  | { type:'log'; jobId:string; level:'debug'|'info'|'warn'|'error'; message:string; timestamp:string }
  | { type:'result'; jobId:string; outputs:Record<string,unknown>; durationMs:number; warnings:NodeWarning[]; outputVersionId:string }
  | { type:'error'; jobId:string; code:string; message:string; details?:Record<string,unknown> };
```

In Rust the variants are `Run`, `Cancel`, `Progress`, `Log`, `Result`
and `Error` with the same fields (snake_case field names).

### 7.2 Transferable buffers

`WorkerJob::transfer` carries every `ArrayBuffer` backing the columnar
codec buffers (`EncodedTable::buffers`), one `Vec<u8>` per buffer.
`encoded_transfer_buffers` converts an encoded table into that list.
Host adapters forward the list as the `postMessage` transfer list:

```js
worker.postMessage({ buffers }, buffers.map((b) => b.buffer));
```

The buffers are owned byte vectors, **never `SharedArrayBuffer`**: the
deployment is static GitHub Pages, which is not cross-origin isolated.
After posting, the pool drops its copies, so a dataset is not retained
twice.

### 7.3 Pool behaviour

* At most `max_workers` workers, spawned lazily and addressed
  deterministically.
* FIFO dispatch; at most one in-flight job per node.
* **Global Pause** holds jobs already queued in the pool (running jobs
  finish); **Resume** starts them again.
* **Cancellation** terminates the worker and immediately respawns a
  replacement. Nothing relies on an in-process abort.
* **Memory recycling**: after `recycle_after_jobs` completed jobs a
  worker is terminated and respawned (`0` disables recycling).
* **Work budgets** are abstract units charged to a running job
  (`charge_work`). Exceeding the effective budget (the lower of the
  node's explicit limit and the global setting) cancels the job with
  `BUDGET_EXCEEDED`.
* A worker `error` with code `WORKER_CRASHED`, a dead worker, or a
  protocol violation triggers terminate/respawn; an ordinary node error
  releases the worker without respawning. A post-terminal message from
  a job the worker already finished (for example a trailing log line)
  is late, not a violation: it is discarded instead of failing the
  worker's next job.
* Counters record spawns, terminations, respawns, recycles, dispatched/
  completed/failed/cancelled jobs, transferred bytes and peak running.

Hosts implement `WorkerBackend` (`spawn`, `terminate`, `post`,
`try_recv`, `is_alive`) around a Web Worker or `worker_threads`; tests
use `ScriptedBackend`.

## 8. Logs and timings

Each node has a ring buffer capped at **200 lines or 32 KiB**, whichever
binds first. Lines carry a UTC epoch-millisecond timestamp and a level
(`debug | info | warn | error`); the oldest lines are evicted and
counted, and an over-long newest message is truncated on a UTF-8
boundary rather than dropped.

Per-node timings record queue time, start time, finish time, worker
duration, queue delay, and bytes handed to the worker transfer list.
They describe one run: dispatching a job resets them, and a failed run
reports zero duration and transfer bytes rather than the previous
success's numbers. Warnings from worker results are logged with their
codes.

## 9. Error codes

Exactly:

`CYCLE_DETECTED`, `NODE_FAILED`, `WORKER_CRASHED`, `WORKER_CANCELLED`,
`BUDGET_EXCEEDED`, `CACHE_INVALID`, `PORT_INCOMPATIBLE`,
`UPSTREAM_BLOCKED`, `PAUSED`.

`EngineError` renders `[CODE] message` and optionally carries structured
details. Workflow validation errors map onto them: cycles become
`CYCLE_DETECTED`, port mismatches `PORT_INCOMPATIBLE`, and other
configuration errors `NODE_FAILED`.

## 10. Verification

The engine is covered by native unit tests for:

* DAG validation and cycle/port/fan-in rejection;
* the exact edge-colour truth table and its priority;
* node-state round-trips;
* debounce latest-wins coalescing;
* Pause/Resume, including jobs already queued in the worker pool;
* per-node cancel and force rerun, including late events not
  clobbering a newer job;
* dirty propagation and descendant-only recomputation, including
  reviving a queued descendant whose job was cancelled;
* session cache reuse, corruption rejection with byte accounting,
  explicit invalidation, failure invalidation, version monotonicity
  across cache adoption, and reload clearing;
* a deterministic property test comparing incremental against full
  recomputation on generated DAGs;
* deterministic dispatch order and seed derivation;
* branch isolation and the `error` output port;
* log ring-buffer caps and timings;
* worker transfer-list reassembly, budget enforcement, cancellation
  respawn, crash respawn, memory recycling, FIFO queueing, and
  progress/log events.

Run:

```sh
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings   # plus the named subset
cargo test --locked
```
