//! Foundation for the node-based time-series workflow engine.
//!
//! This module is the stable base the browser and Node engines build
//! on. It is intentionally dependency-free (the crate's only runtime
//! dependency stays `wasm-bindgen`) and is organised as:
//!
//! * [`json`]: strict JSON parser plus deterministic canonical writer;
//! * [`port`]: strict port types and the explicit compatibility matrix;
//! * [`id`]: deterministic ids, id/port syntax, and seed derivation;
//! * [`registry`]: node manifests (curated semantic nodes) and the
//!   registry, including raw WASM export nodes generated from
//!   `src/ffi.rs` by `build.rs`;
//! * [`schema`]: workflow JSON v1, canonical serialization, graph
//!   validation, and migration hooks;
//! * [`dataset`]: typed partitioned multi-series datasets, metadata,
//!   wide/long conversion, preview sampling, and the columnar table;
//! * [`codec`]: the columnar binary transport format and transferable
//!   buffer split;
//! * [`adapters`]: CSV/TSV/JSON I/O for datasets;
//! * [`engine`]: the graph runtime: hybrid reactive scheduling, worker
//!   pool, cancellation, edge states, session cache, and per-node logs.
//!
//! # Determinism conventions
//!
//! * **Ids** are content-derived: `stable_id(prefix, parts)` hashes
//!   length-prefixed UTF-8 parts with FNV-1a 64 and renders lowercase
//!   hex. Ids use `[A-Za-z0-9_.:-]`, port names `[A-Za-z0-9_.-]`.
//! * **Seeds** are explicit `u64`s recorded in the workflow (default
//!   0); child seeds are derived from the parent and a label path, so
//!   no node reads ambient entropy.
//! * **Timestamps** are `i64` UTC epoch milliseconds, the same axis as
//!   the crate's data contract.
//! * **JSON** is canonical: object keys sorted by Unicode scalar order,
//!   minimal string escaping, integer-vs-float preserved, shortest
//!   round-trip float spelling, `\n` line endings, and a trailing
//!   newline for pretty output. NaN/infinity are rejected.
//! * **Metadata** is a closed schema: every defined field survives every
//!   conversion, and an unknown field is an error rather than a silent
//!   drop.
#![allow(
    dead_code,
    reason = "the workflow foundation is consumed by later engine tickets and by its own unit tests; landing the types before their callers is deliberate"
)]

pub(crate) mod adapters;
pub(crate) mod codec;
pub(crate) mod dataset;
pub(crate) mod engine;
pub(crate) mod error;
pub(crate) mod id;
pub(crate) mod json;
pub(crate) mod port;
pub(crate) mod registry;
pub(crate) mod schema;
