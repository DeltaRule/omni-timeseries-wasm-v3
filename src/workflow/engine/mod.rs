//! Graph engine core: hybrid reactive scheduling, worker pool,
//! cancellation, edge states, session cache and per-node logs.
//!
//! The engine builds on the workflow foundation in [`super`] and is
//! deliberately dependency-free and deterministic:
//!
//! * time is an explicit `now_ms` argument threaded through every
//!   operation, so tests drive a logical clock instead of sleeping;
//! * ids, seeds, cache keys and scheduling order are pure functions of
//!   the workflow document and the engine settings;
//! * the worker pool talks to a [`worker::WorkerBackend`] adapter
//!   (Web Worker in the browser, `worker_threads` in Node, a scripted
//!   backend in tests) and cancels by terminating and respawning the
//!   worker, never by relying on an in-process abort.
//!
//! Module map:
//!
//! | Module | Responsibility |
//! | --- | --- |
//! | [`settings`] | Engine settings and their documented defaults. |
//! | [`state`] | Node execution states and the edge colour truth table. |
//! | [`error`] | The engine's stable machine-readable error codes. |
//! | [`sha256`] | Dependency-free SHA-256 for versioned cache keys. |
//! | [`cache`] | Output versions, cache-key formula, session cache. |
//! | [`logs`] | Per-node ring-buffer logs. |
//! | [`worker`] | Worker protocol, transferable buffers, pool, budgets. |
//! | [`scheduler`] | Reactive DAG scheduling, dirty propagation, jobs. |

pub(crate) mod cache;
pub(crate) mod error;
pub(crate) mod logs;
pub(crate) mod scheduler;
pub(crate) mod settings;
pub(crate) mod sha256;
pub(crate) mod state;
pub(crate) mod worker;

#[cfg(test)]
mod tests;
