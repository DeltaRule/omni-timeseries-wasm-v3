//! Worker protocol, transferable buffers, the worker pool, and work
//! budgets.
//!
//! The pool owns at most `max_workers` workers through a
//! [`WorkerBackend`] adapter: a Web Worker in the browser,
//! `worker_threads` in Node, or the scripted backend in tests. The Rust
//! core never assumes a particular host and never relies on an
//! in-process abort: cancellation means *terminate the worker and
//! respawn it*, which is the only portable way to stop synchronous WASM.
//!
//! ## Messages
//!
//! [`WorkerMessage`] is exactly the documented protocol:
//!
//! ```text
//! run      { jobId, nodeId, nodeType, typeVersion, params, inputs, settings, seed }
//! cancel   { jobId }
//! progress { jobId, percent, message? }
//! log      { jobId, level, message, timestamp }
//! result   { jobId, outputs, durationMs, warnings, outputVersionId }
//! error    { jobId, code, message, details? }
//! ```
//!
//! ## Transferable buffers
//!
//! [`WorkerJob::transfer`] carries every `ArrayBuffer` backing the
//! columnar codec buffers ([`super::super::codec::EncodedTable`]). They
//! are owned `Vec<u8>`s, never `SharedArrayBuffer`: the deployment is
//! static GitHub Pages, which is not cross-origin isolated. A host
//! adapter forwards them as the `postMessage` transfer list; the pool
//! drops its copies as soon as the message is posted, so a large dataset
//! is not retained twice.

use std::collections::{BTreeMap, VecDeque};

use crate::workflow::json::JsonValue;

use super::error::{EngineError, EngineErrorCode};
use super::logs::LogLevel;
use super::settings::EngineSettings;

/// Opaque deterministic job identifier.
pub(crate) type JobId = String;

/// A non-fatal warning attached to a worker result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NodeWarning {
    /// Stable warning code.
    pub(crate) code: String,
    /// Human-readable explanation.
    pub(crate) message: String,
}

/// The structured payload emitted on a node's `error` output port.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ErrorPayload {
    /// Stable error code.
    pub(crate) code: String,
    /// Human-readable explanation.
    pub(crate) message: String,
    /// Extra structured context.
    pub(crate) details: BTreeMap<String, JsonValue>,
}

impl ErrorPayload {
    /// Canonical JSON form emitted on the `error` port.
    pub(crate) fn to_json(&self) -> JsonValue {
        JsonValue::object([
            ("code", JsonValue::String(self.code.clone())),
            ("message", JsonValue::String(self.message.clone())),
            ("details", JsonValue::Object(self.details.clone())),
        ])
    }
}

/// One protocol message, in either direction.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum WorkerMessage {
    /// Host -> worker: execute one node.
    Run {
        /// Job id.
        job_id: JobId,
        /// Node instance id.
        node_id: String,
        /// Registry node type.
        node_type: String,
        /// Node type version.
        type_version: u32,
        /// Effective parameters.
        params: BTreeMap<String, JsonValue>,
        /// Input values by input port.
        inputs: BTreeMap<String, JsonValue>,
        /// Engine settings for the run.
        settings: EngineSettings,
        /// Deterministic seed for this node.
        seed: u64,
    },
    /// Host -> worker: stop the job (the pool terminates instead).
    Cancel {
        /// Job id.
        job_id: JobId,
    },
    /// Worker -> host: progress in `[0, 100]`.
    Progress {
        /// Job id.
        job_id: JobId,
        /// Completion percentage.
        percent: f64,
        /// Optional human message.
        message: Option<String>,
    },
    /// Worker -> host: one log line.
    Log {
        /// Job id.
        job_id: JobId,
        /// Severity.
        level: LogLevel,
        /// Text.
        message: String,
        /// Timestamp supplied by the worker.
        timestamp: String,
    },
    /// Worker -> host: successful output.
    Result {
        /// Job id.
        job_id: JobId,
        /// Output values by port.
        outputs: BTreeMap<String, JsonValue>,
        /// Wall-clock duration measured by the worker.
        duration_ms: u64,
        /// Non-fatal warnings.
        warnings: Vec<NodeWarning>,
        /// Version id the worker assigned to its output.
        output_version_id: String,
    },
    /// Worker -> host: failure.
    Error {
        /// Job id.
        job_id: JobId,
        /// Stable error code.
        code: String,
        /// Human-readable explanation.
        message: String,
        /// Optional structured context.
        details: Option<BTreeMap<String, JsonValue>>,
    },
}

impl WorkerMessage {
    /// The job this message belongs to.
    pub(crate) fn job_id(&self) -> &str {
        match self {
            Self::Run { job_id, .. }
            | Self::Cancel { job_id }
            | Self::Progress { job_id, .. }
            | Self::Log { job_id, .. }
            | Self::Result { job_id, .. }
            | Self::Error { job_id, .. } => job_id,
        }
    }

    /// Canonical wire name (`run`, `cancel`, `progress`, `log`,
    /// `result`, `error`).
    pub(crate) const fn kind(&self) -> &'static str {
        match self {
            Self::Run { .. } => "run",
            Self::Cancel { .. } => "cancel",
            Self::Progress { .. } => "progress",
            Self::Log { .. } => "log",
            Self::Result { .. } => "result",
            Self::Error { .. } => "error",
        }
    }
}

/// A fully prepared job handed to the pool.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WorkerJob {
    /// Deterministic job id.
    pub(crate) job_id: JobId,
    /// Node instance id.
    pub(crate) node_id: String,
    /// Registry node type.
    pub(crate) node_type: String,
    /// Node type version.
    pub(crate) type_version: u32,
    /// Effective parameters.
    pub(crate) params: BTreeMap<String, JsonValue>,
    /// Input values by input port.
    pub(crate) inputs: BTreeMap<String, JsonValue>,
    /// Engine settings.
    pub(crate) settings: EngineSettings,
    /// Deterministic node seed.
    pub(crate) seed: u64,
    /// Transferable binary buffers (every codec buffer). Owned
    /// `Vec<u8>`s only: no `SharedArrayBuffer`.
    pub(crate) transfer: Vec<Vec<u8>>,
    /// Effective work budget in abstract work units.
    pub(crate) budget: Option<u64>,
}

impl WorkerJob {
    /// The `run` message for this job.
    pub(crate) fn run_message(&self) -> WorkerMessage {
        WorkerMessage::Run {
            job_id: self.job_id.clone(),
            node_id: self.node_id.clone(),
            node_type: self.node_type.clone(),
            type_version: self.type_version,
            params: self.params.clone(),
            inputs: self.inputs.clone(),
            settings: self.settings.clone(),
            seed: self.seed,
        }
    }

    /// Total bytes in the transfer list.
    pub(crate) fn transfer_bytes(&self) -> usize {
        self.transfer.iter().map(Vec::len).sum()
    }

    /// The transfer list itself: one entry per binary buffer.
    pub(crate) fn transfer_list(&self) -> Vec<&[u8]> {
        self.transfer.iter().map(Vec::as_slice).collect()
    }
}

/// Host adapter around real workers.
pub(crate) trait WorkerBackend {
    /// Opaque worker handle (a JS Worker id in production).
    type Handle: Clone + PartialEq + std::fmt::Debug;

    /// Start one worker.
    fn spawn(&mut self) -> Self::Handle;
    /// Terminate one worker. Its in-flight job cannot continue.
    fn terminate(&mut self, handle: &Self::Handle);
    /// Post one message with its transfer list.
    fn post(
        &mut self,
        handle: &Self::Handle,
        message: WorkerMessage,
        transfer: Vec<Vec<u8>>,
    ) -> Result<(), EngineError>;
    /// Non-blocking receive of one message from one worker.
    fn try_recv(&mut self, handle: &Self::Handle) -> Option<WorkerMessage>;
    /// Whether the worker is still alive.
    fn is_alive(&self, handle: &Self::Handle) -> bool;
}

/// Pool tuning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WorkerPoolConfig {
    /// Maximum concurrently running workers.
    pub(crate) max_workers: usize,
    /// Global work budget applied to jobs without their own.
    pub(crate) work_budget: Option<u64>,
    /// Terminate and respawn a worker after this many jobs; `0`
    /// disables recycling.
    pub(crate) recycle_after_jobs: u32,
}

impl Default for WorkerPoolConfig {
    fn default() -> Self {
        Self {
            max_workers: 2,
            work_budget: None,
            recycle_after_jobs: 8,
        }
    }
}

/// Observable counters for diagnostics and tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PoolStats {
    /// Workers ever spawned.
    pub(crate) spawned: u64,
    /// Workers ever terminated.
    pub(crate) terminated: u64,
    /// Replacement workers spawned after a terminate.
    pub(crate) respawned: u64,
    /// Workers recycled after their job quota.
    pub(crate) recycled: u64,
    /// Jobs posted to a worker.
    pub(crate) dispatched: u64,
    /// Jobs that returned a result.
    pub(crate) completed: u64,
    /// Jobs that failed (error, crash, budget).
    pub(crate) failed: u64,
    /// Jobs cancelled by the host.
    pub(crate) cancelled: u64,
    /// Total bytes handed to transfer lists.
    pub(crate) transfer_bytes: u64,
    /// High-water mark of concurrently running jobs.
    pub(crate) peak_running: usize,
}

/// Status of a submitted job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JobStatus {
    /// Waiting for a free worker.
    Queued,
    /// Posted to a worker.
    Running,
}

/// Pool-to-engine event.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PoolEvent {
    /// The job was posted to a worker.
    Started {
        /// Job id.
        job_id: JobId,
        /// Node id.
        node_id: String,
        /// Worker generation (increments on respawn).
        worker_generation: u64,
    },
    /// The worker reported progress.
    Progress {
        /// Job id.
        job_id: JobId,
        /// Node id.
        node_id: String,
        /// Completion percentage.
        percent: f64,
        /// Optional message.
        message: Option<String>,
    },
    /// The worker logged a line.
    Log {
        /// Job id.
        job_id: JobId,
        /// Node id.
        node_id: String,
        /// Severity.
        level: LogLevel,
        /// Text.
        message: String,
        /// Worker-supplied timestamp.
        timestamp: String,
    },
    /// The worker returned a result.
    Completed {
        /// Job id.
        job_id: JobId,
        /// Node id.
        node_id: String,
        /// Outputs by port.
        outputs: BTreeMap<String, JsonValue>,
        /// Worker-measured duration.
        duration_ms: u64,
        /// Non-fatal warnings.
        warnings: Vec<NodeWarning>,
        /// Worker-assigned output version id.
        output_version_id: String,
    },
    /// The job failed.
    Failed {
        /// Job id.
        job_id: JobId,
        /// Node id.
        node_id: String,
        /// Failure.
        error: EngineError,
    },
    /// The job was cancelled by the host.
    Cancelled {
        /// Job id.
        job_id: JobId,
        /// Node id.
        node_id: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PoolJobState {
    Queued,
    Running,
    Done,
}

struct PoolJob {
    node_id: String,
    pending: Option<WorkerJob>,
    budget: Option<u64>,
    work_used: u64,
    transfer_bytes: usize,
    state: PoolJobState,
}

/// How many finished job ids a slot remembers. Messages from a finished
/// job can arrive after the worker was handed the next one, and they are
/// late, not protocol violations. The history is bounded because the
/// default pool recycles a worker after eight jobs; it is cleared on
/// respawn.
const RETIRED_JOB_HISTORY: usize = 8;

struct WorkerSlot<H> {
    handle: H,
    generation: u64,
    job: Option<JobId>,
    jobs_handled: u32,
    /// Jobs this worker already finished, oldest first.
    retired: VecDeque<JobId>,
}

/// Bounded worker pool with deterministic FIFO dispatch.
pub(crate) struct WorkerPool<B: WorkerBackend> {
    backend: B,
    config: WorkerPoolConfig,
    slots: Vec<WorkerSlot<B::Handle>>,
    queue: VecDeque<JobId>,
    jobs: BTreeMap<JobId, PoolJob>,
    active_by_node: BTreeMap<String, JobId>,
    events: Vec<PoolEvent>,
    stats: PoolStats,
    next_generation: u64,
    /// Global Pause: when set, queued jobs are not started.
    paused: bool,
}

impl<B: WorkerBackend> WorkerPool<B> {
    /// Construct an empty pool (workers spawn on demand).
    pub(crate) fn new(backend: B, config: WorkerPoolConfig) -> Result<Self, EngineError> {
        if config.max_workers == 0 {
            return Err(EngineError::new(
                EngineErrorCode::NodeFailed,
                "worker pool needs at least one worker",
            ));
        }
        Ok(Self {
            backend,
            config,
            slots: Vec::new(),
            queue: VecDeque::new(),
            jobs: BTreeMap::new(),
            active_by_node: BTreeMap::new(),
            events: Vec::new(),
            stats: PoolStats::default(),
            next_generation: 0,
            paused: false,
        })
    }

    /// Backend access (host adapters and tests).
    pub(crate) const fn backend(&self) -> &B {
        &self.backend
    }

    /// Mutable backend access (tests inject worker messages here).
    pub(crate) const fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    /// Pool tuning.
    pub(crate) const fn config(&self) -> &WorkerPoolConfig {
        &self.config
    }

    /// Counters.
    pub(crate) const fn stats(&self) -> PoolStats {
        self.stats
    }

    /// Jobs currently running.
    pub(crate) fn running_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.job.is_some()).count()
    }

    /// Jobs waiting for a worker.
    pub(crate) fn queued_count(&self) -> usize {
        self.queue.len()
    }

    /// Whether the pool is paused.
    pub(crate) const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Pause or resume starting queued jobs. Running jobs are untouched;
    /// queued ones stay queued until resumed.
    pub(crate) fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        if !paused {
            self.try_start();
        }
    }

    /// Whether `node_id` has an in-flight (queued or running) job.
    pub(crate) fn active_job_for(&self, node_id: &str) -> Option<&JobId> {
        self.active_by_node.get(node_id)
    }

    /// Submit a job. At most one in-flight job per node is allowed.
    pub(crate) fn submit(&mut self, job: WorkerJob) -> Result<JobStatus, EngineError> {
        let job_id = job.job_id.clone();
        let node_id = job.node_id.clone();
        if self.jobs.contains_key(&job_id) {
            return Err(EngineError::new(
                EngineErrorCode::NodeFailed,
                format!("duplicate job id {job_id}"),
            ));
        }
        if let Some(existing) = self.active_by_node.get(&node_id) {
            return Err(EngineError::new(
                EngineErrorCode::NodeFailed,
                format!("node {node_id} already has in-flight job {existing}"),
            ));
        }
        let budget = job.budget.or(self.config.work_budget);
        self.jobs.insert(
            job_id.clone(),
            PoolJob {
                node_id: node_id.clone(),
                pending: Some(job),
                budget,
                work_used: 0,
                transfer_bytes: 0,
                state: PoolJobState::Queued,
            },
        );
        self.active_by_node.insert(node_id, job_id.clone());
        self.queue.push_back(job_id.clone());
        self.try_start();
        // `try_start` may have consumed and failed the job (for example a
        // worker that died between submission and posting). Report that
        // honestly instead of claiming the job is merely queued.
        match self.jobs.get(&job_id).map(|job| job.state) {
            Some(PoolJobState::Running) => Ok(JobStatus::Running),
            Some(PoolJobState::Queued | PoolJobState::Done) => Ok(JobStatus::Queued),
            None => Err(worker_crash("worker failed to accept the job")),
        }
    }

    fn spawn_slot(&mut self) -> usize {
        let handle = self.backend.spawn();
        self.next_generation = self.next_generation.saturating_add(1);
        self.slots.push(WorkerSlot {
            handle,
            generation: self.next_generation,
            job: None,
            jobs_handled: 0,
            retired: VecDeque::new(),
        });
        self.stats.spawned = self.stats.spawned.saturating_add(1);
        self.slots.len() - 1
    }

    fn idle_slot(&mut self) -> Option<usize> {
        if let Some(index) = self.slots.iter().position(|slot| slot.job.is_none()) {
            let handle = self.slots[index].handle.clone();
            if !self.backend.is_alive(&handle) {
                // A worker that died while idle must be replaced before
                // it is handed the next job; otherwise the post fails and
                // the job is lost even though `submit` looked successful.
                self.respawn_slot(index);
            }
            return Some(index);
        }
        if self.slots.len() < self.config.max_workers {
            return Some(self.spawn_slot());
        }
        None
    }

    fn try_start(&mut self) {
        if self.paused {
            // Global Pause: jobs already queued in the pool must not
            // start; they wait for Resume.
            return;
        }
        while !self.queue.is_empty() {
            let Some(slot_index) = self.idle_slot() else {
                break;
            };
            let Some(job_id) = self.queue.pop_front() else {
                break;
            };
            let Some(pending) = self
                .jobs
                .get_mut(&job_id)
                .and_then(|job| job.pending.take())
            else {
                continue;
            };
            let transfer_bytes = pending.transfer_bytes();
            let message = pending.run_message();
            let transfer = pending.transfer;
            let handle = self.slots[slot_index].handle.clone();
            match self.backend.post(&handle, message, transfer) {
                Ok(()) => {
                    if let Some(job) = self.jobs.get_mut(&job_id) {
                        job.state = PoolJobState::Running;
                        job.transfer_bytes = transfer_bytes;
                    }
                    self.slots[slot_index].job = Some(job_id.clone());
                    self.stats.dispatched = self.stats.dispatched.saturating_add(1);
                    self.stats.transfer_bytes = self
                        .stats
                        .transfer_bytes
                        .saturating_add(u64::try_from(transfer_bytes).unwrap_or(u64::MAX));
                    self.stats.peak_running = self.stats.peak_running.max(self.running_count());
                    let generation = self.slots[slot_index].generation;
                    let node_id = self
                        .jobs
                        .get(&job_id)
                        .map_or_else(String::new, |job| job.node_id.clone());
                    self.events.push(PoolEvent::Started {
                        job_id,
                        node_id,
                        worker_generation: generation,
                    });
                }
                Err(error) => {
                    self.crash_slot(slot_index);
                    self.finish_failure(&job_id, worker_crash(&error.message));
                }
            }
        }
    }

    /// Terminate a slot's worker and immediately respawn a replacement,
    /// preserving pool capacity.
    fn crash_slot(&mut self, slot_index: usize) {
        let handle = self.slots[slot_index].handle.clone();
        self.backend.terminate(&handle);
        self.stats.terminated = self.stats.terminated.saturating_add(1);
        self.respawn_slot(slot_index);
    }

    /// Replace one slot's worker with a fresh one, preserving capacity.
    fn respawn_slot(&mut self, slot_index: usize) {
        let new_handle = self.backend.spawn();
        self.stats.spawned = self.stats.spawned.saturating_add(1);
        self.stats.respawned = self.stats.respawned.saturating_add(1);
        self.next_generation = self.next_generation.saturating_add(1);
        self.slots[slot_index] = WorkerSlot {
            handle: new_handle,
            generation: self.next_generation,
            job: None,
            jobs_handled: 0,
            retired: VecDeque::new(),
        };
    }

    fn finish_failure(&mut self, job_id: &str, error: EngineError) {
        let Some(job) = self.jobs.remove(job_id) else {
            return;
        };
        self.active_by_node.remove(&job.node_id);
        self.stats.failed = self.stats.failed.saturating_add(1);
        self.events.push(PoolEvent::Failed {
            job_id: job_id.to_owned(),
            node_id: job.node_id,
            error,
        });
    }

    fn finish_success(
        &mut self,
        job_id: &str,
        outputs: BTreeMap<String, JsonValue>,
        duration_ms: u64,
        warnings: Vec<NodeWarning>,
        output_version_id: String,
    ) {
        let Some(job) = self.jobs.remove(job_id) else {
            return;
        };
        self.active_by_node.remove(&job.node_id);
        self.stats.completed = self.stats.completed.saturating_add(1);
        self.events.push(PoolEvent::Completed {
            job_id: job_id.to_owned(),
            node_id: job.node_id,
            outputs,
            duration_ms,
            warnings,
            output_version_id,
        });
    }

    fn handle_message(&mut self, slot_index: usize, job_id: &str, message: WorkerMessage) {
        match message {
            WorkerMessage::Result {
                outputs,
                duration_ms,
                warnings,
                output_version_id,
                ..
            } => {
                self.release_slot(slot_index);
                self.finish_success(job_id, outputs, duration_ms, warnings, output_version_id);
            }
            WorkerMessage::Error {
                code,
                message,
                details,
                ..
            } => {
                let code = EngineErrorCode::from_name(&code).unwrap_or(EngineErrorCode::NodeFailed);
                if code == EngineErrorCode::WorkerCrashed {
                    self.crash_slot(slot_index);
                } else {
                    self.release_slot(slot_index);
                }
                let mut error = EngineError::new(code, message);
                if let Some(details) = details {
                    error.details = details;
                }
                self.finish_failure(job_id, error);
            }
            WorkerMessage::Progress {
                percent, message, ..
            } => {
                let node_id = self
                    .jobs
                    .get(job_id)
                    .map_or_else(String::new, |job| job.node_id.clone());
                self.events.push(PoolEvent::Progress {
                    job_id: job_id.to_owned(),
                    node_id,
                    percent,
                    message,
                });
            }
            WorkerMessage::Log {
                level,
                message,
                timestamp,
                ..
            } => {
                let node_id = self
                    .jobs
                    .get(job_id)
                    .map_or_else(String::new, |job| job.node_id.clone());
                self.events.push(PoolEvent::Log {
                    job_id: job_id.to_owned(),
                    node_id,
                    level,
                    message,
                    timestamp,
                });
            }
            WorkerMessage::Run { .. } | WorkerMessage::Cancel { .. } => {
                self.crash_slot(slot_index);
                self.finish_failure(
                    job_id,
                    EngineError::new(
                        EngineErrorCode::WorkerCrashed,
                        "worker sent a host-to-worker message",
                    ),
                );
            }
        }
    }

    fn release_slot(&mut self, slot_index: usize) {
        if let Some(slot) = self.slots.get_mut(slot_index) {
            if let Some(job_id) = slot.job.take() {
                slot.retired.push_back(job_id);
                while slot.retired.len() > RETIRED_JOB_HISTORY {
                    slot.retired.pop_front();
                }
            }
            slot.jobs_handled = slot.jobs_handled.saturating_add(1);
        }
        if self.config.recycle_after_jobs > 0
            && self.slots[slot_index].jobs_handled >= self.config.recycle_after_jobs
        {
            self.crash_slot(slot_index);
            self.stats.recycled = self.stats.recycled.saturating_add(1);
        }
    }

    /// Drain worker messages, translate them into events, and start
    /// queued jobs as capacity frees up.
    pub(crate) fn poll(&mut self) {
        let mut incoming = Vec::new();
        for (index, slot) in self.slots.iter().enumerate() {
            let Some(job_id) = slot.job.clone() else {
                continue;
            };
            let handle = slot.handle.clone();
            if !self.backend.is_alive(&handle) {
                incoming.push((
                    index,
                    job_id.clone(),
                    WorkerMessage::Error {
                        job_id,
                        code: EngineErrorCode::WorkerCrashed.name().to_owned(),
                        message: "worker died while a job was running".to_owned(),
                        details: None,
                    },
                ));
                continue;
            }
            while let Some(message) = self.backend.try_recv(&handle) {
                incoming.push((index, job_id.clone(), message));
            }
        }
        for (index, job_id, message) in incoming {
            let slot_still_owns_job =
                self.slots.get(index).and_then(|slot| slot.job.as_deref()) == Some(job_id.as_str());
            if !slot_still_owns_job {
                continue;
            }
            if message.job_id() != job_id {
                let reported = message.job_id().to_owned();
                if self
                    .slots
                    .get(index)
                    .is_some_and(|slot| slot.retired.contains(&reported))
                {
                    // A post-terminal message from a job this worker
                    // already finished (for example a trailing log or
                    // progress line) is late, not a protocol violation:
                    // discard it instead of failing the next job.
                    continue;
                }
                // A worker may only report on the job it was given. A
                // message for any other job is a protocol violation:
                // terminate and respawn the worker, and fail the job it
                // was really running so nothing waits forever.
                self.crash_slot(index);
                self.finish_failure(
                    &job_id,
                    EngineError::new(
                        EngineErrorCode::WorkerCrashed,
                        format!("worker sent a message for job {reported} while running {job_id}"),
                    ),
                );
                continue;
            }
            self.handle_message(index, &job_id, message);
        }
        self.try_start();
    }

    /// Cancel one job: terminate and respawn a running worker, or drop a
    /// queued job.
    pub(crate) fn cancel(&mut self, job_id: &str) -> bool {
        self.cancel_inner(job_id, None)
    }

    fn cancel_inner(&mut self, job_id: &str, error: Option<EngineError>) -> bool {
        let Some(job) = self.jobs.get(job_id) else {
            return false;
        };
        let node_id = job.node_id.clone();
        match job.state {
            PoolJobState::Queued => {
                self.queue.retain(|queued| queued != job_id);
                self.jobs.remove(job_id);
                self.active_by_node.remove(&node_id);
            }
            PoolJobState::Running => {
                let slot_index = self
                    .slots
                    .iter()
                    .position(|slot| slot.job.as_deref() == Some(job_id));
                if let Some(index) = slot_index {
                    self.crash_slot(index);
                }
                self.jobs.remove(job_id);
                self.active_by_node.remove(&node_id);
            }
            PoolJobState::Done => return false,
        }
        self.stats.cancelled = self.stats.cancelled.saturating_add(1);
        match error {
            Some(error) => {
                self.stats.failed = self.stats.failed.saturating_add(1);
                self.events.push(PoolEvent::Failed {
                    job_id: job_id.to_owned(),
                    node_id,
                    error,
                });
            }
            None => self.events.push(PoolEvent::Cancelled {
                job_id: job_id.to_owned(),
                node_id,
            }),
        }
        self.try_start();
        true
    }

    /// Charge abstract work units to a running job, enforcing its
    /// budget. Returns the budget error after cancelling the job.
    pub(crate) fn charge_work(&mut self, job_id: &str, units: u64) -> Result<(), EngineError> {
        let Some(job) = self.jobs.get_mut(job_id) else {
            return Err(EngineError::new(
                EngineErrorCode::NodeFailed,
                format!("cannot charge work to unknown job {job_id}"),
            ));
        };
        if job.state != PoolJobState::Running {
            return Err(EngineError::new(
                EngineErrorCode::NodeFailed,
                format!("job {job_id} is not running"),
            ));
        }
        job.work_used = job.work_used.saturating_add(units);
        if let Some(limit) = job.budget {
            if job.work_used > limit {
                let error = EngineError::with_detail(
                    EngineErrorCode::BudgetExceeded,
                    format!(
                        "node exceeded its work budget: {} units used, limit {limit}",
                        job.work_used
                    ),
                    "work_units",
                    JsonValue::from(i64::try_from(job.work_used).unwrap_or(i64::MAX)),
                );
                self.cancel_inner(job_id, Some(error.clone()));
                return Err(error);
            }
        }
        Ok(())
    }

    /// Work units charged so far for a job.
    pub(crate) fn work_used(&self, job_id: &str) -> Option<u64> {
        self.jobs.get(job_id).map(|job| job.work_used)
    }

    /// Host-side completion used by in-process backends and tests.
    pub(crate) fn force_complete(
        &mut self,
        job_id: &str,
        outputs: BTreeMap<String, JsonValue>,
        duration_ms: u64,
    ) {
        if let Some(index) = self
            .slots
            .iter()
            .position(|slot| slot.job.as_deref() == Some(job_id))
        {
            self.release_slot(index);
        } else {
            self.queue.retain(|queued| queued != job_id);
        }
        self.finish_success(job_id, outputs, duration_ms, Vec::new(), String::new());
        self.try_start();
    }

    /// Host-side failure used by in-process backends and tests.
    pub(crate) fn force_fail(&mut self, job_id: &str, error: EngineError) {
        if let Some(index) = self
            .slots
            .iter()
            .position(|slot| slot.job.as_deref() == Some(job_id))
        {
            self.crash_slot(index);
        } else {
            self.queue.retain(|queued| queued != job_id);
        }
        self.finish_failure(job_id, error);
        self.try_start();
    }

    /// Take all accumulated events.
    pub(crate) fn drain_events(&mut self) -> Vec<PoolEvent> {
        std::mem::take(&mut self.events)
    }

    /// Terminate every worker.
    pub(crate) fn shutdown(&mut self) {
        for slot in &mut self.slots {
            self.backend.terminate(&slot.handle);
            self.stats.terminated = self.stats.terminated.saturating_add(1);
        }
        self.slots.clear();
        self.queue.clear();
        self.jobs.clear();
        self.active_by_node.clear();
    }
}

fn worker_crash(message: &str) -> EngineError {
    EngineError::new(
        EngineErrorCode::WorkerCrashed,
        format!("worker failed to accept the job: {message}"),
    )
}

/// A transfer list holding every binary buffer of an encoded table.
pub(crate) fn encoded_transfer_buffers(
    encoded: crate::workflow::codec::EncodedTable,
) -> Vec<Vec<u8>> {
    encoded.into_buffers()
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::collections::{BTreeMap, VecDeque};

    use super::{EngineError, WorkerBackend, WorkerMessage};

    /// One message posted through the scripted backend.
    #[derive(Debug, Clone, PartialEq)]
    pub(crate) struct Posted {
        pub(crate) handle: usize,
        pub(crate) message: WorkerMessage,
        pub(crate) transfer: Vec<Vec<u8>>,
    }

    /// Deterministic in-memory worker backend: workers are integer
    /// handles, posted messages are recorded, and tests push the
    /// worker-to-host replies they want [`super::WorkerPool::poll`] to see.
    #[derive(Debug, Default)]
    pub(crate) struct ScriptedBackend {
        next_handle: usize,
        alive: BTreeMap<usize, bool>,
        inbox: BTreeMap<usize, VecDeque<WorkerMessage>>,
        posts: Vec<Posted>,
        spawns: usize,
        terminates: usize,
        post_failures: usize,
    }

    impl ScriptedBackend {
        pub(crate) fn new() -> Self {
            Self::default()
        }

        pub(crate) fn posts(&self) -> &[Posted] {
            &self.posts
        }

        pub(crate) fn spawns(&self) -> usize {
            self.spawns
        }

        pub(crate) fn terminates(&self) -> usize {
            self.terminates
        }

        pub(crate) fn last_handle(&self) -> Option<usize> {
            self.posts.last().map(|posted| posted.handle)
        }

        pub(crate) fn push(&mut self, handle: usize, message: WorkerMessage) {
            self.inbox.entry(handle).or_default().push_back(message);
        }

        pub(crate) fn is_alive_handle(&self, handle: usize) -> bool {
            self.alive.get(&handle).copied().unwrap_or(false)
        }

        /// Make the next `post` fail, as if the worker died between the
        /// liveness check and the message.
        pub(crate) fn fail_next_post(&mut self) {
            self.post_failures += 1;
        }
    }

    impl WorkerBackend for ScriptedBackend {
        type Handle = usize;

        fn spawn(&mut self) -> Self::Handle {
            let handle = self.next_handle;
            self.next_handle += 1;
            self.alive.insert(handle, true);
            self.spawns += 1;
            handle
        }

        fn terminate(&mut self, handle: &Self::Handle) {
            self.alive.insert(*handle, false);
            self.inbox.remove(handle);
            self.terminates += 1;
        }

        fn post(
            &mut self,
            handle: &Self::Handle,
            message: WorkerMessage,
            transfer: Vec<Vec<u8>>,
        ) -> Result<(), EngineError> {
            if self.post_failures > 0 {
                self.post_failures -= 1;
                return Err(EngineError::new(
                    super::EngineErrorCode::WorkerCrashed,
                    "simulated post failure",
                ));
            }
            if !self.alive.get(handle).copied().unwrap_or(false) {
                return Err(EngineError::new(
                    super::EngineErrorCode::WorkerCrashed,
                    "posted to a dead worker",
                ));
            }
            self.posts.push(Posted {
                handle: *handle,
                message,
                transfer,
            });
            Ok(())
        }

        fn try_recv(&mut self, handle: &Self::Handle) -> Option<WorkerMessage> {
            self.inbox.get_mut(handle).and_then(VecDeque::pop_front)
        }

        fn is_alive(&self, handle: &Self::Handle) -> bool {
            self.alive.get(handle).copied().unwrap_or(false)
        }
    }
}
