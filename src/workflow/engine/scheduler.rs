//! Hybrid reactive DAG scheduler.
//!
//! The scheduler is data-driven: it never needs a global Run action.
//! After every change it evaluates the graph in deterministic
//! `(dependency level, node id)` order:
//!
//! * a node whose required inputs are missing is `unconfigured`;
//! * a node with a failed/blocked upstream is `blocked`;
//! * a node with fresh upstream outputs is `ready`;
//! * a cheap node (`policy.auto_run = auto`) dispatches immediately;
//! * a heavy node (`policy.auto_run = debounced`) waits
//!   `settings.debounce_ms`, coalescing repeated changes latest-wins;
//! * a cached output is adopted without running.
//!
//! Global [`EngineMode::Paused`] prevents new jobs (queued nodes stay
//! amber), while running jobs finish. Per-node [`GraphEngine::cancel_node`]
//! terminates the worker and suppresses automatic restarts;
//! [`GraphEngine::force_rerun`] cancels and queues a fresh run.
//!
//! Dirty propagation is a downstream BFS: descendants become `stale`
//! (or `ready` when their previous state was `error`/`blocked`), pending
//! debounces are superseded, and in-flight jobs are cancelled. Error
//! isolation is a separate BFS: only descendants on non-`error` edges are
//! blocked, so unrelated branches keep running and an `error` output port
//! can carry the failure into an explicit handler branch.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::workflow::error::WorkflowError;
use crate::workflow::id::Seed;
use crate::workflow::json::JsonValue;
use crate::workflow::port::PortType;
use crate::workflow::registry::{NodeManifest, NodeRegistry, PortSpec, WorkBudget};
use crate::workflow::schema::{PortRef, Workflow};

use super::cache::{
    cache_key, CacheEntry, InputPortRef, OutputVersion, SessionCache, VersionStore,
};
use super::error::{EngineError, EngineErrorCode};
use super::logs::{LogLevel, NodeLogs};
use super::settings::EngineSettings;
use super::state::{edge_visual_state, EdgeConditions, EdgeVisualState, NodeExecutionState};
use super::worker::{
    ErrorPayload, JobId, JobStatus, NodeWarning, PoolEvent, WorkerBackend, WorkerJob, WorkerPool,
    WorkerPoolConfig,
};

/// Version of the engine's cache-key namespace.
pub(crate) const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Default version of a node type when the caller does not pin one.
pub(crate) const DEFAULT_NODE_TYPE_VERSION: u32 = 1;

/// Whether a node runs immediately or behind a debounce.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum AutoRun {
    /// Cheap node: run as soon as its inputs are ready.
    #[default]
    Auto,
    /// Heavy node: wait `debounce_ms`, coalescing latest-wins.
    Debounced,
}

impl AutoRun {
    /// Canonical wire name.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Debounced => "debounced",
        }
    }
}

/// Per-node scheduling policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct NodePolicy {
    /// Run policy.
    pub(crate) auto_run: AutoRun,
}

impl NodePolicy {
    /// Cheap, run immediately.
    pub(crate) const fn auto() -> Self {
        Self {
            auto_run: AutoRun::Auto,
        }
    }

    /// Heavy, run after the debounce window.
    pub(crate) const fn debounced() -> Self {
        Self {
            auto_run: AutoRun::Debounced,
        }
    }
}

/// Global Live/Pause switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum EngineMode {
    /// New jobs may start.
    #[default]
    Live,
    /// No new jobs; running jobs finish and queued nodes stay amber.
    Paused,
}

impl EngineMode {
    /// Canonical wire name.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Paused => "paused",
        }
    }
}

/// Timing and transfer diagnostics for one node's last run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct NodeTimings {
    /// When the job entered the pool queue.
    pub(crate) queued_at_ms: Option<i64>,
    /// When a worker started it.
    pub(crate) started_at_ms: Option<i64>,
    /// When it finished.
    pub(crate) finished_at_ms: Option<i64>,
    /// Worker-reported execution duration.
    pub(crate) duration_ms: u64,
    /// Start delay caused by queueing.
    pub(crate) queue_delay_ms: u64,
    /// Bytes handed to the worker transfer list.
    pub(crate) worker_transfer_bytes: usize,
}

/// Runtime state of one node instance.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NodeRuntime {
    /// Node instance id.
    pub(crate) node_id: String,
    /// Registry node type.
    pub(crate) kind: String,
    /// Node type version.
    pub(crate) type_version: u32,
    /// Longest-path dependency level (0 = root).
    pub(crate) level: usize,
    /// Scheduling policy.
    pub(crate) policy: NodePolicy,
    /// Current execution state.
    pub(crate) state: NodeExecutionState,
    /// The last success is outdated because an upstream input changed.
    pub(crate) stale: bool,
    /// The user cancelled this node; automatic restarts are suppressed.
    pub(crate) suspended: bool,
    /// One-shot cache bypass set by force rerun.
    pub(crate) force_rerun: bool,
    /// Job waiting in the pool.
    pub(crate) queued_job: Option<JobId>,
    /// Job posted to a worker.
    pub(crate) running_job: Option<JobId>,
    /// Debounce deadline.
    pub(crate) pending_deadline_ms: Option<i64>,
    /// Cache key captured when the debounce was scheduled.
    pub(crate) pending_key: Option<String>,
    /// Last failure.
    pub(crate) error: Option<EngineError>,
    /// Last successful outputs.
    pub(crate) outputs: BTreeMap<String, JsonValue>,
    /// Last successful output versions.
    pub(crate) output_versions: BTreeMap<String, OutputVersion>,
    /// Upstream versions consumed by the last success.
    pub(crate) input_snapshot: Vec<InputPortRef>,
    /// Effective (defaults applied) parameters.
    pub(crate) effective_params: BTreeMap<String, JsonValue>,
    /// Timing diagnostics.
    pub(crate) timings: NodeTimings,
    /// Jobs actually executed for this node.
    pub(crate) run_count: u64,
    /// Times an existing output was adopted from the session cache.
    pub(crate) cache_hits: u64,
}

impl NodeRuntime {
    /// Whether this node holds a live job reference.
    pub(crate) const fn has_job(&self) -> bool {
        self.queued_job.is_some() || self.running_job.is_some()
    }
}

/// One edge plus validation metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EngineEdge {
    /// Edge id.
    pub(crate) id: String,
    /// Source output port.
    pub(crate) from: PortRef,
    /// Target input port.
    pub(crate) to: PortRef,
    /// Whether the port types are compatible.
    pub(crate) type_compatible: bool,
}

/// Engine configuration beyond [`EngineSettings`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct EngineOptions {
    /// Per-node policy overrides; unset nodes derive a default from
    /// their manifest work budget (unbounded = auto, bounded =
    /// debounced).
    pub(crate) policies: BTreeMap<String, NodePolicy>,
    /// Per-node type versions (default 1).
    pub(crate) type_versions: BTreeMap<String, u32>,
    /// Worker pool tuning.
    pub(crate) pool: WorkerPoolConfig,
}

/// One dispatched job's immutable record.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct JobRecord {
    /// Job id.
    pub(crate) job_id: JobId,
    /// Node id.
    pub(crate) node_id: String,
    /// Versioned cache key.
    pub(crate) cache_key: String,
    /// Deterministic node seed.
    pub(crate) seed: u64,
    /// Upstream versions consumed.
    pub(crate) input_ports: Vec<InputPortRef>,
    /// Submission time.
    pub(crate) submitted_ms: i64,
    /// Effective work budget.
    pub(crate) budget: Option<u64>,
    /// Bytes in the worker transfer list.
    pub(crate) transfer_bytes: usize,
}

/// The graph engine: workflow + runtime state + worker pool + cache +
/// logs.
pub(crate) struct GraphEngine<B: WorkerBackend> {
    workflow: Workflow,
    registry: NodeRegistry,
    settings: EngineSettings,
    pool: WorkerPool<B>,
    cache: SessionCache,
    versions: VersionStore,
    logs: BTreeMap<String, NodeLogs>,
    nodes: BTreeMap<String, NodeRuntime>,
    edges: Vec<EngineEdge>,
    order: Vec<String>,
    mode: EngineMode,
    now_ms: i64,
    next_job: u64,
    jobs: BTreeMap<JobId, JobRecord>,
    dispatch_trace: Vec<String>,
}

impl<B: WorkerBackend> GraphEngine<B> {
    /// Validate the workflow and build the engine.
    #[allow(
        clippy::too_many_lines,
        reason = "construction validates the graph, computes levels/order, builds node runtimes and starts the pool in one deterministic sequence"
    )]
    pub(crate) fn new(
        workflow: Workflow,
        registry: NodeRegistry,
        settings: EngineSettings,
        options: &EngineOptions,
        backend: B,
        now_ms: i64,
    ) -> Result<Self, EngineError> {
        settings.validate()?;
        workflow.validate(&registry).map_err(map_workflow_error)?;
        let topo = workflow.topological_order().map_err(map_workflow_error)?;
        Self::reject_multi_source_inputs(&workflow)?;

        let mut edges = Vec::with_capacity(workflow.edges.len());
        for edge in &workflow.edges {
            let type_compatible = {
                let from_node = workflow.nodes.iter().find(|node| node.id == edge.from.node);
                let to_node = workflow.nodes.iter().find(|node| node.id == edge.to.node);
                match (from_node, to_node) {
                    (Some(from_node), Some(to_node)) => {
                        let from_manifest = registry.get(&from_node.kind);
                        let to_manifest = registry.get(&to_node.kind);
                        match (from_manifest, to_manifest) {
                            (Some(from_manifest), Some(to_manifest)) => {
                                match (
                                    from_manifest.output(&edge.from.port),
                                    to_manifest.input(&edge.to.port),
                                ) {
                                    (Some(from_port), Some(to_port)) => {
                                        to_port.ty.accepts(from_port.ty)
                                    }
                                    _ => false,
                                }
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                }
            };
            edges.push(EngineEdge {
                id: edge.id.to_string(),
                from: edge.from.clone(),
                to: edge.to.clone(),
                type_compatible,
            });
        }

        let mut levels: BTreeMap<String, usize> = BTreeMap::new();
        for node_id in &topo {
            let mut level = 0;
            for edge in &edges {
                if edge.to.node == *node_id {
                    if let Some(upstream) = levels.get(edge.from.node.as_str()) {
                        level = level.max(upstream + 1);
                    }
                }
            }
            levels.insert(node_id.to_string(), level);
        }
        let mut order: Vec<String> = topo.iter().map(ToString::to_string).collect();
        order.sort_by(|left, right| {
            let left_key = (levels.get(left).copied().unwrap_or(0), left);
            let right_key = (levels.get(right).copied().unwrap_or(0), right);
            left_key.cmp(&right_key)
        });

        let mut nodes = BTreeMap::new();
        for node in &workflow.nodes {
            let node_id = node.id.to_string();
            let manifest = registry.get(&node.kind).ok_or_else(|| {
                EngineError::new(
                    EngineErrorCode::NodeFailed,
                    format!("unknown node type {}", node.kind),
                )
            })?;
            let effective_params = manifest
                .effective_params(&node_id, &node.params)
                .map_err(map_workflow_error)?;
            let policy = options
                .policies
                .get(&node_id)
                .copied()
                .unwrap_or_else(|| default_policy(manifest));
            let type_version = options
                .type_versions
                .get(&node_id)
                .copied()
                .unwrap_or(DEFAULT_NODE_TYPE_VERSION);
            let unconfigured = manifest
                .inputs
                .iter()
                .any(|port| !port.optional && !has_incoming_edge(&edges, &node_id, &port.name));
            nodes.insert(
                node_id.clone(),
                NodeRuntime {
                    node_id,
                    kind: node.kind.clone(),
                    type_version,
                    level: levels.get(node.id.as_str()).copied().unwrap_or(0),
                    policy,
                    state: if unconfigured {
                        NodeExecutionState::Unconfigured
                    } else {
                        NodeExecutionState::Ready
                    },
                    stale: false,
                    suspended: false,
                    force_rerun: false,
                    queued_job: None,
                    running_job: None,
                    pending_deadline_ms: None,
                    pending_key: None,
                    error: None,
                    outputs: BTreeMap::new(),
                    output_versions: BTreeMap::new(),
                    input_snapshot: Vec::new(),
                    effective_params,
                    timings: NodeTimings::default(),
                    run_count: 0,
                    cache_hits: 0,
                },
            );
        }

        let mut pool_config = options.pool.clone();
        pool_config.max_workers = settings.max_workers;
        if pool_config.work_budget.is_none() {
            pool_config.work_budget = settings.work_budget;
        }
        let pool = WorkerPool::new(backend, pool_config)?;

        let mut engine = Self {
            workflow,
            registry,
            settings,
            pool,
            cache: SessionCache::new(),
            versions: VersionStore::new(),
            logs: nodes
                .keys()
                .map(|id| (id.clone(), NodeLogs::new()))
                .collect(),
            nodes,
            edges,
            order,
            mode: EngineMode::Live,
            now_ms,
            next_job: 0,
            jobs: BTreeMap::new(),
            dispatch_trace: Vec::new(),
        };
        // There is no global Run action: a freshly built engine reacts
        // to the graph immediately.
        engine.evaluate(now_ms);
        Ok(engine)
    }

    fn reject_multi_source_inputs(workflow: &Workflow) -> Result<(), EngineError> {
        let mut seen: BTreeSet<(String, String)> = BTreeSet::new();
        for edge in &workflow.edges {
            let key = (edge.to.node.to_string(), edge.to.port.clone());
            if !seen.insert(key.clone()) {
                return Err(EngineError::new(
                    EngineErrorCode::PortIncompatible,
                    format!(
                        "input port {}:{} has more than one incoming connection",
                        key.0, key.1
                    ),
                ));
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Accessors
    // ------------------------------------------------------------------

    /// Engine settings.
    pub(crate) const fn settings(&self) -> &EngineSettings {
        &self.settings
    }

    /// Current global mode.
    pub(crate) const fn mode(&self) -> EngineMode {
        self.mode
    }

    /// Current logical time.
    pub(crate) const fn now_ms(&self) -> i64 {
        self.now_ms
    }

    /// Session cache.
    pub(crate) const fn cache(&self) -> &SessionCache {
        &self.cache
    }

    /// Output version counters.
    pub(crate) const fn versions(&self) -> &VersionStore {
        &self.versions
    }

    /// Worker pool.
    pub(crate) const fn pool(&self) -> &WorkerPool<B> {
        &self.pool
    }

    /// Mutable worker pool (host adapters and tests).
    pub(crate) const fn pool_mut(&mut self) -> &mut WorkerPool<B> {
        &mut self.pool
    }

    /// Deterministic evaluation order: `(level, node id)`.
    pub(crate) fn order(&self) -> &[String] {
        &self.order
    }

    /// Runtime of one node.
    pub(crate) fn node(&self, node_id: &str) -> Option<&NodeRuntime> {
        self.nodes.get(node_id)
    }

    /// All node runtimes in id order.
    pub(crate) const fn nodes(&self) -> &BTreeMap<String, NodeRuntime> {
        &self.nodes
    }

    /// Edges.
    pub(crate) fn edges(&self) -> &[EngineEdge] {
        &self.edges
    }

    /// Logs of one node.
    pub(crate) fn logs(&self, node_id: &str) -> Option<&NodeLogs> {
        self.logs.get(node_id)
    }

    /// Jobs currently tracked.
    pub(crate) const fn jobs(&self) -> &BTreeMap<JobId, JobRecord> {
        &self.jobs
    }

    /// Node ids in the order they were dispatched, for determinism
    /// assertions.
    pub(crate) fn dispatch_trace(&self) -> &[String] {
        &self.dispatch_trace
    }

    /// Execution state of one node.
    pub(crate) fn node_state(&self, node_id: &str) -> Option<NodeExecutionState> {
        self.nodes.get(node_id).map(|node| node.state)
    }

    /// Output version of one node/port.
    pub(crate) fn output_version(&self, node_id: &str, port_id: &str) -> Option<OutputVersion> {
        self.nodes
            .get(node_id)
            .and_then(|node| node.output_versions.get(port_id).copied())
    }

    /// Output value of one node/port.
    pub(crate) fn output_value(&self, node_id: &str, port_id: &str) -> Option<&JsonValue> {
        self.nodes
            .get(node_id)
            .and_then(|node| node.outputs.get(port_id))
    }

    /// Configured workflow outputs: name -> (node, port, value, version).
    pub(crate) fn workflow_outputs(
        &self,
    ) -> BTreeMap<String, (String, String, JsonValue, OutputVersion)> {
        let mut outputs = BTreeMap::new();
        for output in &self.workflow.outputs {
            let node_id = output.source.node.to_string();
            let port = output.source.port.clone();
            let Some(runtime) = self.nodes.get(&node_id) else {
                continue;
            };
            let Some(value) = runtime.outputs.get(&port) else {
                continue;
            };
            let Some(version) = runtime.output_versions.get(&port) else {
                continue;
            };
            outputs.insert(
                output.name.clone(),
                (node_id.clone(), port, value.clone(), *version),
            );
        }
        outputs
    }

    // ------------------------------------------------------------------
    // Reactive entry points
    // ------------------------------------------------------------------

    /// Advance logical time and fire due debounces, then re-evaluate.
    pub(crate) fn tick(&mut self, now_ms: i64) {
        self.now_ms = self.now_ms.max(now_ms);
        let due: Vec<String> = self
            .order
            .iter()
            .filter(|node_id| {
                self.nodes.get(*node_id).is_some_and(|node| {
                    node.pending_deadline_ms
                        .is_some_and(|deadline| deadline <= self.now_ms)
                })
            })
            .cloned()
            .collect();
        for node_id in due {
            if self.mode == EngineMode::Paused {
                continue;
            }
            let key = self
                .nodes
                .get_mut(&node_id)
                .and_then(|node| node.pending_key.take());
            if let Some(node) = self.nodes.get_mut(&node_id) {
                node.pending_deadline_ms = None;
            }
            let Some(key) = key else {
                continue;
            };
            let input_ports = match self.input_ports_for(&node_id) {
                Ok(ports) => ports,
                Err(error) => {
                    self.fail_node(&node_id, error, self.now_ms);
                    continue;
                }
            };
            match self.compute_cache_key(&node_id, &input_ports) {
                Ok(current) if current == key => {
                    // The debounce fired: adopt a cached output if one
                    // exists (expensive nodes are exactly the ones this
                    // matters for), otherwise run immediately. Never
                    // re-enter the debounce here.
                    if !self.try_adopt_cache(&node_id, &current, &input_ports) {
                        self.dispatch(&node_id, current, input_ports, self.now_ms);
                    }
                }
                Ok(current) => self.schedule_debounce(&node_id, current, self.now_ms),
                Err(error) => self.fail_node(&node_id, error, self.now_ms),
            }
        }
        self.evaluate(self.now_ms);
    }

    /// Enter Pause: no new jobs start; queued nodes stay amber.
    pub(crate) fn pause(&mut self) {
        self.mode = EngineMode::Paused;
        self.pool.set_paused(true);
        self.evaluate(self.now_ms);
    }

    /// Resume: process the nodes that became dirty while paused.
    pub(crate) fn resume(&mut self) {
        self.mode = EngineMode::Live;
        self.pool.set_paused(false);
        for node in self.nodes.values_mut() {
            if node.state == NodeExecutionState::Queued
                && !node.has_job()
                && node.pending_deadline_ms.is_none()
            {
                node.state = NodeExecutionState::Ready;
            }
        }
        let now = self.now_ms;
        self.tick(now);
        // Apply the `started` events of jobs the pool had kept queued
        // while paused.
        self.pump(now);
    }

    /// Set one node parameter, validate it, and recompute the node plus
    /// every downstream descendant. Returns whether the value changed.
    pub(crate) fn set_param(
        &mut self,
        node_id: &str,
        name: &str,
        value: JsonValue,
        now_ms: i64,
    ) -> Result<bool, EngineError> {
        self.now_ms = self.now_ms.max(now_ms);
        let Some(index) = self
            .workflow
            .nodes
            .iter()
            .position(|node| node.id.as_str() == node_id)
        else {
            return Err(EngineError::new(
                EngineErrorCode::NodeFailed,
                format!("unknown node {node_id}"),
            ));
        };
        let kind = self.workflow.nodes[index].kind.clone();
        if self.workflow.nodes[index].params.get(name) == Some(&value) {
            return Ok(false);
        }
        let old = self.workflow.nodes[index]
            .params
            .insert(name.to_owned(), value);
        let manifest = self.registry.get(&kind).ok_or_else(|| {
            EngineError::new(
                EngineErrorCode::NodeFailed,
                format!("unknown node type {kind}"),
            )
        })?;
        let effective = match manifest.effective_params(node_id, &self.workflow.nodes[index].params)
        {
            Ok(params) => params,
            Err(error) => {
                let node = &mut self.workflow.nodes[index];
                match old {
                    Some(previous) => {
                        node.params.insert(name.to_owned(), previous);
                    }
                    None => {
                        node.params.remove(name);
                    }
                }
                return Err(map_workflow_error(error));
            }
        };
        if let Some(node) = self.nodes.get_mut(node_id) {
            node.effective_params = effective;
        }
        self.cancel_job_of(node_id);
        self.cancel_pending(node_id);
        if let Some(node) = self.nodes.get_mut(node_id) {
            node.suspended = false;
            node.error = None;
            node.stale = true;
            node.state = if node.outputs.is_empty() {
                NodeExecutionState::Ready
            } else {
                NodeExecutionState::Stale
            };
        }
        self.log(
            node_id,
            LogLevel::Info,
            &format!("parameter {name:?} changed; node and descendants dirty"),
        );
        self.mark_descendants_dirty(node_id);
        self.evaluate(self.now_ms);
        Ok(true)
    }

    /// Cancel the node's pending/running work and suppress automatic
    /// restarts until it is forced or its inputs change.
    pub(crate) fn cancel_node(&mut self, node_id: &str, now_ms: i64) -> bool {
        self.now_ms = self.now_ms.max(now_ms);
        let had_pending = self.cancel_pending(node_id);
        let had_job = self.cancel_job_of(node_id);
        let Some(node) = self.nodes.get_mut(node_id) else {
            return false;
        };
        if !had_pending && !had_job && !node.has_job() {
            return false;
        }
        node.suspended = true;
        node.stale = true;
        node.state = if node.outputs.is_empty() {
            NodeExecutionState::Ready
        } else {
            NodeExecutionState::Stale
        };
        self.log(node_id, LogLevel::Warn, "cancelled by user");
        self.evaluate(self.now_ms);
        true
    }

    /// Cancel any current work and queue a fresh run that bypasses the
    /// cache once.
    pub(crate) fn force_rerun(&mut self, node_id: &str, now_ms: i64) {
        self.now_ms = self.now_ms.max(now_ms);
        self.cancel_pending(node_id);
        self.cancel_job_of(node_id);
        if let Some(node) = self.nodes.get_mut(node_id) {
            node.suspended = false;
            node.force_rerun = true;
            node.error = None;
            node.stale = true;
            node.state = NodeExecutionState::Ready;
        }
        self.log(node_id, LogLevel::Info, "forced rerun");
        self.mark_descendants_dirty(node_id);
        self.evaluate(self.now_ms);
    }

    /// Apply host-side completion directly (in-process backend and
    /// tests).
    pub(crate) fn complete_job(
        &mut self,
        job_id: &str,
        outputs: BTreeMap<String, JsonValue>,
        duration_ms: u64,
        now_ms: i64,
    ) {
        self.now_ms = self.now_ms.max(now_ms);
        self.pool.force_complete(job_id, outputs, duration_ms);
        self.pump(self.now_ms);
    }

    /// Apply host-side failure directly (in-process backend and tests).
    pub(crate) fn fail_job(&mut self, job_id: &str, error: EngineError, now_ms: i64) {
        self.now_ms = self.now_ms.max(now_ms);
        self.pool.force_fail(job_id, error);
        self.pump(self.now_ms);
    }

    /// Charge work units to a running job, enforcing its budget. On
    /// overflow the worker is terminated/respawned and the node fails
    /// with `BUDGET_EXCEEDED`.
    pub(crate) fn charge_work(&mut self, job_id: &str, units: u64) -> Result<(), EngineError> {
        let result = self.pool.charge_work(job_id, units);
        self.pump(self.now_ms);
        result
    }

    /// Drain worker events and re-evaluate.
    pub(crate) fn pump(&mut self, now_ms: i64) {
        self.now_ms = self.now_ms.max(now_ms);
        self.pool.poll();
        let events = self.pool.drain_events();
        for event in events {
            self.apply_pool_event(event);
        }
        self.evaluate(self.now_ms);
    }

    // ------------------------------------------------------------------
    // Scheduling
    // ------------------------------------------------------------------

    fn evaluate(&mut self, now_ms: i64) {
        self.now_ms = self.now_ms.max(now_ms);
        for node_id in self.order.clone() {
            self.refresh_node(&node_id);
        }
        for node_id in self.order.clone() {
            self.schedule_node(&node_id);
        }
    }

    fn refresh_node(&mut self, node_id: &str) {
        let Some(node) = self.nodes.get(node_id) else {
            return;
        };
        if node.has_job() || node.pending_deadline_ms.is_some() {
            return;
        }
        if node.suspended {
            return;
        }
        let missing = self.required_inputs_missing(node_id);
        let waiting = !self.all_inputs_available(node_id);
        let upstream_failed = self.upstream_failed(node_id);
        let fresh = self.is_fresh(node_id);
        let live = self.mode == EngineMode::Live;
        let Some(node) = self.nodes.get_mut(node_id) else {
            return;
        };
        if missing {
            node.state = NodeExecutionState::Unconfigured;
            return;
        }
        if upstream_failed && waiting {
            if node.state != NodeExecutionState::Error {
                node.state = NodeExecutionState::Blocked;
            }
            return;
        }
        match node.state {
            NodeExecutionState::Success if !fresh => {
                node.state = NodeExecutionState::Stale;
                node.stale = true;
            }
            NodeExecutionState::Stale if fresh => {
                node.state = NodeExecutionState::Ready;
                node.stale = false;
            }
            NodeExecutionState::Queued if live => {
                // With no pool job and no pending debounce, a queued
                // state is a leftover (for example after dirty
                // propagation cancelled the job); revive it.
                node.state = if node.outputs.is_empty() {
                    NodeExecutionState::Ready
                } else {
                    NodeExecutionState::Stale
                };
                node.stale = !node.outputs.is_empty();
            }
            NodeExecutionState::Blocked if !waiting => {
                node.state = NodeExecutionState::Ready;
                node.error = None;
            }
            NodeExecutionState::Unconfigured if !missing => {
                node.state = NodeExecutionState::Ready;
            }
            _ => {}
        }
        if !waiting
            && !node.has_job()
            && !node.suspended
            && matches!(
                node.state,
                NodeExecutionState::Ready | NodeExecutionState::Unconfigured
            )
        {
            node.state = NodeExecutionState::Ready;
        }
    }

    fn schedule_node(&mut self, node_id: &str) {
        let Some(node) = self.nodes.get(node_id) else {
            return;
        };
        if !matches!(
            node.state,
            NodeExecutionState::Ready | NodeExecutionState::Stale
        ) || node.suspended
            || node.has_job()
            || node.pending_deadline_ms.is_some()
        {
            return;
        }
        if !self.all_inputs_available(node_id) {
            return;
        }
        if self.mode == EngineMode::Paused {
            if let Some(node) = self.nodes.get_mut(node_id) {
                node.state = NodeExecutionState::Queued;
            }
            self.log(
                node_id,
                LogLevel::Debug,
                "paused: node queued, no job started",
            );
            return;
        }
        let input_ports = match self.input_ports_for(node_id) {
            Ok(ports) => ports,
            Err(error) => {
                self.fail_node(node_id, error, self.now_ms);
                return;
            }
        };
        let key = match self.compute_cache_key(node_id, &input_ports) {
            Ok(key) => key,
            Err(error) => {
                self.fail_node(node_id, error, self.now_ms);
                return;
            }
        };
        if self.try_adopt_cache(node_id, &key, &input_ports) {
            return;
        }
        let policy = self
            .nodes
            .get(node_id)
            .map_or(NodePolicy::auto(), |node| node.policy);
        match policy.auto_run {
            AutoRun::Auto => self.dispatch(node_id, key, input_ports, self.now_ms),
            AutoRun::Debounced => self.schedule_debounce(node_id, key, self.now_ms),
        }
    }

    /// Adopt a cached output for `key` when one exists, honouring the
    /// one-shot force-rerun bypass. Returns whether the node was settled
    /// (adopted or failed); `false` means the caller must run it.
    fn try_adopt_cache(&mut self, node_id: &str, key: &str, input_ports: &[InputPortRef]) -> bool {
        let force = self.nodes.get(node_id).is_some_and(|node| node.force_rerun);
        if force {
            return false;
        }
        match self.cache.lookup(key) {
            Ok(Some(entry)) => {
                let entry = entry.clone();
                self.adopt_cache(node_id, entry, input_ports.to_vec());
                true
            }
            Ok(None) => false,
            Err(error) => {
                self.fail_node(node_id, error, self.now_ms);
                true
            }
        }
    }

    fn schedule_debounce(&mut self, node_id: &str, key: String, now_ms: i64) {
        let debounce_ms = self.settings.debounce_ms;
        let Some(node) = self.nodes.get_mut(node_id) else {
            return;
        };
        if node.pending_key.as_deref() == Some(key.as_str()) && node.pending_deadline_ms.is_some() {
            return;
        }
        let superseded = node.pending_key.is_some();
        node.pending_key = Some(key);
        node.pending_deadline_ms =
            Some(now_ms.saturating_add(i64::try_from(debounce_ms).unwrap_or(i64::MAX)));
        node.state = NodeExecutionState::Queued;
        if superseded {
            self.log(
                node_id,
                LogLevel::Debug,
                "superseded pending debounced run (latest wins)",
            );
        } else {
            self.log(
                node_id,
                LogLevel::Debug,
                &format!("debounced {debounce_ms} ms"),
            );
        }
    }

    #[allow(
        clippy::too_many_lines,
        reason = "dispatching one job is one linear sequence: build inputs, key, seed, budget, submit, record timings"
    )]
    fn dispatch(
        &mut self,
        node_id: &str,
        key: String,
        input_ports: Vec<InputPortRef>,
        now_ms: i64,
    ) {
        let Some(node) = self.nodes.get(node_id) else {
            return;
        };
        let kind = node.kind.clone();
        let type_version = node.type_version;
        let params = node.effective_params.clone();
        let Some(manifest) = self.registry.get(&kind) else {
            let error = EngineError::new(
                EngineErrorCode::NodeFailed,
                format!("unknown node type {kind}"),
            );
            self.fail_node(node_id, error, now_ms);
            return;
        };
        let budget = resolve_budget(manifest, &self.settings);
        let inputs = match self.inputs_for(node_id) {
            Ok(inputs) => inputs,
            Err(error) => {
                self.fail_node(node_id, error, now_ms);
                return;
            }
        };
        let seed = Seed::new(self.settings.seed)
            .derive(&[node_id, kind.as_str(), &type_version.to_string()])
            .get();
        self.next_job = self.next_job.saturating_add(1);
        let job_id = format!("job_{:06}", self.next_job);
        let job = WorkerJob {
            job_id: job_id.clone(),
            node_id: node_id.to_owned(),
            node_type: kind,
            type_version,
            params,
            inputs,
            settings: self.settings.clone(),
            seed,
            transfer: Vec::new(),
            budget,
        };
        let transfer_bytes = job.transfer_bytes();
        match self.pool.submit(job) {
            Ok(status) => {
                self.jobs.insert(
                    job_id.clone(),
                    JobRecord {
                        job_id: job_id.clone(),
                        node_id: node_id.to_owned(),
                        cache_key: key,
                        seed,
                        input_ports,
                        submitted_ms: now_ms,
                        budget,
                        transfer_bytes,
                    },
                );
                if let Some(node) = self.nodes.get_mut(node_id) {
                    // Timings describe one run: reset every per-run field
                    // so a second run never reports the previous run's
                    // duration, finish time, queue delay or transfer size.
                    node.timings = NodeTimings {
                        queued_at_ms: Some(now_ms),
                        ..NodeTimings::default()
                    };
                    match status {
                        JobStatus::Queued => node.queued_job = Some(job_id.clone()),
                        JobStatus::Running => node.running_job = Some(job_id.clone()),
                    }
                    node.state = match status {
                        JobStatus::Queued => NodeExecutionState::Queued,
                        JobStatus::Running => NodeExecutionState::Running,
                    };
                    node.force_rerun = false;
                }
                self.dispatch_trace.push(node_id.to_owned());
                self.log(
                    node_id,
                    LogLevel::Info,
                    &format!("dispatched {job_id} (seed {seed})"),
                );
            }
            Err(error) => self.fail_node(node_id, error, now_ms),
        }
    }

    fn adopt_cache(&mut self, node_id: &str, entry: CacheEntry, input_snapshot: Vec<InputPortRef>) {
        // The entry's versions belong to whichever node produced it.
        // Adopt one only while it is still ahead of this node's own
        // counter (which keeps downstream keys stable); otherwise mint
        // the next version so `outputVersionId` never goes backwards.
        let output_versions: BTreeMap<String, OutputVersion> = entry
            .outputs
            .keys()
            .map(|port| {
                let current = self.versions.peek(node_id, port);
                let version = match entry.output_versions.get(port) {
                    Some(stored) if current.is_none_or(|current| *stored > current) => {
                        self.versions.observe(node_id, port, *stored)
                    }
                    _ => self.versions.next(node_id, port),
                };
                (port.clone(), version)
            })
            .collect();
        let Some(node) = self.nodes.get_mut(node_id) else {
            return;
        };
        node.outputs = entry.outputs;
        node.output_versions = output_versions;
        node.input_snapshot = input_snapshot;
        node.state = NodeExecutionState::Success;
        node.stale = false;
        node.error = None;
        node.force_rerun = false;
        node.cache_hits = node.cache_hits.saturating_add(1);
        self.log(
            node_id,
            LogLevel::Info,
            &format!("cache hit for {}", entry.cache_key),
        );
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one exhaustive translation of every pool event, including the ownership guards that keep late events from clobbering a newer job"
    )]
    fn apply_pool_event(&mut self, event: PoolEvent) {
        match event {
            PoolEvent::Started {
                job_id, node_id, ..
            } => {
                if !self.node_owns_job(&node_id, &job_id) {
                    self.log(
                        &node_id,
                        LogLevel::Debug,
                        &format!("late start for {job_id} ignored"),
                    );
                    return;
                }
                let submitted = self.jobs.get(&job_id).map(|job| job.submitted_ms);
                if let Some(node) = self.nodes.get_mut(&node_id) {
                    node.queued_job = None;
                    node.running_job = Some(job_id.clone());
                    node.state = NodeExecutionState::Running;
                    node.timings.started_at_ms = Some(self.now_ms);
                    if let Some(submitted) = submitted {
                        node.timings.queue_delay_ms =
                            u64::try_from(self.now_ms.saturating_sub(submitted)).unwrap_or(0);
                    }
                }
                self.log(
                    &node_id,
                    LogLevel::Info,
                    &format!("worker started {job_id}"),
                );
            }
            PoolEvent::Progress {
                node_id,
                percent,
                message,
                ..
            } => {
                let suffix = message.map_or(String::new(), |text| format!(" ({text})"));
                self.log(
                    &node_id,
                    LogLevel::Debug,
                    &format!("progress {percent:.1}%{suffix}"),
                );
            }
            PoolEvent::Log {
                node_id,
                level,
                message,
                timestamp,
                ..
            } => {
                let timestamp_ms = timestamp.parse::<i64>().unwrap_or(self.now_ms);
                if let Some(logs) = self.logs.get_mut(&node_id) {
                    logs.push(timestamp_ms, level, &message);
                }
            }
            PoolEvent::Completed {
                job_id,
                node_id,
                outputs,
                duration_ms,
                warnings,
                output_version_id,
            } => {
                if !self.node_owns_job(&node_id, &job_id) {
                    self.jobs.remove(&job_id);
                    self.log(
                        &node_id,
                        LogLevel::Debug,
                        &format!("late result for {job_id} ignored"),
                    );
                    return;
                }
                self.complete_success(
                    &job_id,
                    &node_id,
                    outputs,
                    duration_ms,
                    &warnings,
                    &output_version_id,
                );
            }
            PoolEvent::Failed {
                job_id,
                node_id,
                error,
            } => {
                if !self.node_owns_job(&node_id, &job_id) {
                    self.jobs.remove(&job_id);
                    self.log(
                        &node_id,
                        LogLevel::Debug,
                        &format!("late failure for {job_id} ignored"),
                    );
                    return;
                }
                if let Some(record) = self.jobs.get(&job_id) {
                    self.cache.invalidate(&record.cache_key);
                }
                self.jobs.remove(&job_id);
                self.fail_node(&node_id, error, self.now_ms);
            }
            PoolEvent::Cancelled { job_id, node_id } => {
                self.jobs.remove(&job_id);
                if self.node_owns_job(&node_id, &job_id) {
                    if let Some(node) = self.nodes.get_mut(&node_id) {
                        node.queued_job = None;
                        node.running_job = None;
                        node.stale = true;
                        node.state = if node.outputs.is_empty() {
                            NodeExecutionState::Ready
                        } else {
                            NodeExecutionState::Stale
                        };
                    }
                }
                self.log(&node_id, LogLevel::Warn, &format!("cancelled {job_id}"));
            }
        }
    }

    fn node_owns_job(&self, node_id: &str, job_id: &str) -> bool {
        self.nodes.get(node_id).is_some_and(|node| {
            node.queued_job.as_deref() == Some(job_id)
                || node.running_job.as_deref() == Some(job_id)
        })
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one linear success path: validate outputs, assign versions, cache, update state and timings"
    )]
    fn complete_success(
        &mut self,
        job_id: &str,
        node_id: &str,
        outputs: BTreeMap<String, JsonValue>,
        duration_ms: u64,
        warnings: &[NodeWarning],
        worker_version_id: &str,
    ) {
        let Some(record) = self.jobs.remove(job_id) else {
            return;
        };
        let kind = self
            .nodes
            .get(node_id)
            .map_or_else(String::new, |node| node.kind.clone());
        let Some(manifest) = self.registry.get(&kind) else {
            let error = EngineError::new(
                EngineErrorCode::NodeFailed,
                format!("unknown node type {kind}"),
            );
            self.fail_node(node_id, error, self.now_ms);
            return;
        };
        let missing: Vec<String> = manifest
            .outputs
            .iter()
            .filter(|port| !port.optional && !is_error_output(port))
            .filter(|port| !outputs.contains_key(&port.name))
            .map(|port| port.name.clone())
            .collect();
        if !missing.is_empty() {
            let error = EngineError::new(
                EngineErrorCode::NodeFailed,
                format!(
                    "worker result is missing output ports: {}",
                    missing.join(", ")
                ),
            );
            self.fail_node(node_id, error, self.now_ms);
            return;
        }
        let unknown: Vec<String> = outputs
            .keys()
            .filter(|port| manifest.output(port).is_none())
            .cloned()
            .collect();
        if !unknown.is_empty() {
            let error = EngineError::new(
                EngineErrorCode::NodeFailed,
                format!(
                    "worker result has undeclared output ports: {}",
                    unknown.join(", ")
                ),
            );
            self.fail_node(node_id, error, self.now_ms);
            return;
        }
        let mut output_versions = BTreeMap::new();
        for port in outputs.keys() {
            output_versions.insert(port.clone(), self.versions.next(node_id, port));
        }
        let entry = match CacheEntry::new(
            record.cache_key.clone(),
            node_id.to_owned(),
            outputs.clone(),
            output_versions.clone(),
        ) {
            Ok(entry) => entry,
            Err(error) => {
                self.fail_node(node_id, error, self.now_ms);
                return;
            }
        };
        self.cache.insert(entry);
        let mut warning_text = Vec::new();
        for warning in warnings {
            warning_text.push(format!("{}: {}", warning.code, warning.message));
        }
        if let Some(node) = self.nodes.get_mut(node_id) {
            node.outputs = outputs;
            node.output_versions = output_versions;
            node.input_snapshot = record.input_ports;
            node.state = NodeExecutionState::Success;
            node.stale = false;
            node.error = None;
            node.force_rerun = false;
            node.queued_job = None;
            node.running_job = None;
            node.run_count = node.run_count.saturating_add(1);
            node.timings.finished_at_ms = Some(self.now_ms);
            node.timings.duration_ms = duration_ms;
            node.timings.worker_transfer_bytes = record.transfer_bytes;
        }
        let version_note = if worker_version_id.is_empty() {
            String::new()
        } else {
            format!(" (worker version {worker_version_id})")
        };
        self.log(
            node_id,
            LogLevel::Info,
            &format!("success in {duration_ms} ms{version_note}"),
        );
        for warning in warning_text {
            self.log(node_id, LogLevel::Warn, &warning);
        }
    }

    fn fail_node(&mut self, node_id: &str, error: EngineError, now_ms: i64) {
        let error_port = self.error_output_port(node_id).is_some();
        let payload = error_port.then(|| ErrorPayload {
            code: error.code.name().to_owned(),
            message: error.message.clone(),
            details: error.details.clone(),
        });
        let rendered = error.render();
        if let Some(node) = self.nodes.get_mut(node_id) {
            node.state = NodeExecutionState::Error;
            node.error = Some(error);
            node.queued_job = None;
            node.running_job = None;
            node.pending_deadline_ms = None;
            node.pending_key = None;
            node.timings.finished_at_ms = Some(now_ms);
            // A failed run produced no duration or transfer measurement;
            // never keep the previous success's numbers.
            node.timings.duration_ms = 0;
            node.timings.worker_transfer_bytes = 0;
        }
        if let Some(payload) = payload {
            let version = self.versions.next(node_id, "error");
            if let Some(node) = self.nodes.get_mut(node_id) {
                node.outputs.insert("error".to_owned(), payload.to_json());
                node.output_versions.insert("error".to_owned(), version);
            }
        }
        self.log(node_id, LogLevel::Error, &format!("failed: {rendered}"));
        self.block_descendants(node_id);
    }

    fn block_descendants(&mut self, start: &str) {
        let mut queue: VecDeque<String> = VecDeque::new();
        let mut visited: BTreeSet<String> = BTreeSet::new();
        // An `error` edge is an explicit handler branch: the failure
        // payload is available there, so that branch keeps its own
        // chance to run. Every other outgoing edge blocks.
        for edge in &self.edges {
            if edge.from.node.as_str() == start && !self.edge_is_error_channel(edge) {
                queue.push_back(edge.to.node.to_string());
            }
        }
        while let Some(node_id) = queue.pop_front() {
            if !visited.insert(node_id.clone()) {
                continue;
            }
            let has_own_error = self
                .nodes
                .get(&node_id)
                .is_some_and(|node| node.state == NodeExecutionState::Error);
            if has_own_error {
                continue;
            }
            self.cancel_pending(&node_id);
            self.cancel_job_of(&node_id);
            if let Some(node) = self.nodes.get_mut(&node_id) {
                node.state = NodeExecutionState::Blocked;
                node.error = Some(EngineError::new(
                    EngineErrorCode::UpstreamBlocked,
                    format!("blocked by upstream node {start}"),
                ));
                node.stale = true;
            }
            self.log(
                &node_id,
                LogLevel::Warn,
                &format!("blocked by upstream failure in {start}"),
            );
            for edge in &self.edges {
                if edge.from.node.as_str() == node_id {
                    queue.push_back(edge.to.node.to_string());
                }
            }
        }
    }

    fn mark_descendants_dirty(&mut self, start: &str) {
        let mut queue: VecDeque<String> = VecDeque::new();
        let mut visited: BTreeSet<String> = BTreeSet::new();
        for edge in &self.edges {
            if edge.from.node.as_str() == start {
                queue.push_back(edge.to.node.to_string());
            }
        }
        while let Some(node_id) = queue.pop_front() {
            if !visited.insert(node_id.clone()) {
                continue;
            }
            self.cancel_pending(&node_id);
            self.cancel_job_of(&node_id);
            if let Some(node) = self.nodes.get_mut(&node_id) {
                node.stale = true;
                node.error = None;
                // A user cancel suppresses automatic restarts only
                // until the node's inputs change; an upstream change
                // is exactly that, so the descendant may run again.
                node.suspended = false;
                node.state = match node.state {
                    NodeExecutionState::Success
                    | NodeExecutionState::Running
                    | NodeExecutionState::Queued => {
                        // Cancelling a queued job must not leave the
                        // node stuck in `queued` with nothing in flight.
                        if node.outputs.is_empty() {
                            NodeExecutionState::Ready
                        } else {
                            NodeExecutionState::Stale
                        }
                    }
                    NodeExecutionState::Error | NodeExecutionState::Blocked => {
                        NodeExecutionState::Ready
                    }
                    other => other,
                };
            }
            self.log(&node_id, LogLevel::Debug, "marked dirty by upstream change");
            for edge in &self.edges {
                if edge.from.node.as_str() == node_id {
                    queue.push_back(edge.to.node.to_string());
                }
            }
        }
    }

    fn cancel_pending(&mut self, node_id: &str) -> bool {
        let Some(node) = self.nodes.get_mut(node_id) else {
            return false;
        };
        let had = node.pending_deadline_ms.is_some() || node.pending_key.is_some();
        node.pending_deadline_ms = None;
        node.pending_key = None;
        if had {
            self.log(node_id, LogLevel::Debug, "pending debounce cancelled");
        }
        had
    }

    fn cancel_job_of(&mut self, node_id: &str) -> bool {
        let job_id = self
            .nodes
            .get(node_id)
            .and_then(|node| node.running_job.clone().or_else(|| node.queued_job.clone()));
        let Some(job_id) = job_id else {
            return false;
        };
        // The pool may already have finished the job while its event is
        // still pending; `cancel` then reports false. The node's job
        // references are cleared either way, otherwise the pending event
        // could never settle the node and it would stay stuck in
        // `running` with a job that no longer exists.
        self.jobs.remove(&job_id);
        let cancelled = self.pool.cancel(&job_id);
        if let Some(node) = self.nodes.get_mut(node_id) {
            if node.queued_job.as_deref() == Some(job_id.as_str()) {
                node.queued_job = None;
            }
            if node.running_job.as_deref() == Some(job_id.as_str()) {
                node.running_job = None;
            }
        }
        if !cancelled {
            self.log(
                node_id,
                LogLevel::Debug,
                &format!("{job_id} already finished in the pool; dropped its reference"),
            );
        }
        true
    }

    // ------------------------------------------------------------------
    // Derived graph facts
    // ------------------------------------------------------------------

    fn manifest(&self, node_id: &str) -> Option<&NodeManifest> {
        let kind = self.nodes.get(node_id)?.kind.as_str();
        self.registry.get(kind)
    }

    /// The node's optional `error` output port, if it declares one.
    /// Matching is by name *and* type: a port merely named `error`
    /// with another type is an ordinary output.
    fn error_output_port(&self, node_id: &str) -> Option<&PortSpec> {
        self.manifest(node_id)?
            .outputs
            .iter()
            .find(|port| is_error_output(port))
    }

    /// Whether this edge leaves a node through its `error` output port,
    /// the explicit handler channel that carries the failure payload.
    fn edge_is_error_channel(&self, edge: &EngineEdge) -> bool {
        self.manifest(edge.from.node.as_str())
            .and_then(|manifest| manifest.output(&edge.from.port))
            .as_ref()
            .is_some_and(is_error_output)
    }

    fn required_inputs_missing(&self, node_id: &str) -> bool {
        let Some(manifest) = self.manifest(node_id) else {
            return true;
        };
        manifest
            .inputs
            .iter()
            .any(|port| !port.optional && !has_incoming_edge(&self.edges, node_id, &port.name))
    }

    fn upstream_failed(&self, node_id: &str) -> bool {
        self.edges
            .iter()
            .filter(|edge| edge.to.node.as_str() == node_id)
            .any(|edge| {
                self.nodes.get(edge.from.node.as_str()).is_some_and(|node| {
                    // An errored or blocked upstream is failed for
                    // every ordinary port, even when it still holds
                    // outputs from an earlier success. Only the
                    // explicit `error` channel with a payload counts
                    // as a usable upstream value.
                    matches!(
                        node.state,
                        NodeExecutionState::Error | NodeExecutionState::Blocked
                    ) && !(self.edge_is_error_channel(edge)
                        && node.outputs.contains_key(&edge.from.port))
                })
            })
    }

    fn all_inputs_available(&self, node_id: &str) -> bool {
        self.edges
            .iter()
            .filter(|edge| edge.to.node.as_str() == node_id)
            .all(|edge| {
                self.nodes.get(edge.from.node.as_str()).is_some_and(|node| {
                    node.outputs.contains_key(&edge.from.port)
                        && (node.state == NodeExecutionState::Success
                            || self.edge_is_error_channel(edge))
                })
            })
    }

    /// Whether every incoming edge has a usable upstream value: a
    /// successful source, or an `error` port carrying its payload.
    fn upstream_inputs_settled(&self, node_id: &str) -> bool {
        self.edges
            .iter()
            .filter(|edge| edge.to.node.as_str() == node_id)
            .all(|edge| {
                self.nodes.get(edge.from.node.as_str()).is_some_and(|node| {
                    node.state == NodeExecutionState::Success
                        || (self.edge_is_error_channel(edge)
                            && node.outputs.contains_key(&edge.from.port))
                })
            })
    }

    fn is_fresh(&self, node_id: &str) -> bool {
        let Some(node) = self.nodes.get(node_id) else {
            return false;
        };
        if node.state != NodeExecutionState::Success || !self.upstream_inputs_settled(node_id) {
            return false;
        }
        match self.input_ports_for(node_id) {
            Ok(current) => current == node.input_snapshot,
            Err(_) => false,
        }
    }

    fn input_ports_for(&self, node_id: &str) -> Result<Vec<InputPortRef>, EngineError> {
        let mut ports = Vec::new();
        for edge in self
            .edges
            .iter()
            .filter(|edge| edge.to.node.as_str() == node_id)
        {
            let upstream = self.nodes.get(edge.from.node.as_str()).ok_or_else(|| {
                EngineError::new(
                    EngineErrorCode::UpstreamBlocked,
                    format!("upstream node {} is missing", edge.from.node),
                )
            })?;
            let version = upstream
                .output_versions
                .get(&edge.from.port)
                .copied()
                .ok_or_else(|| {
                    EngineError::new(
                        EngineErrorCode::UpstreamBlocked,
                        format!(
                            "upstream output {}:{} has no version",
                            edge.from.node, edge.from.port
                        ),
                    )
                })?;
            ports.push(InputPortRef::new(
                edge.from.node.to_string(),
                edge.from.port.clone(),
                version,
            ));
        }
        ports.sort();
        Ok(ports)
    }

    fn inputs_for(&self, node_id: &str) -> Result<BTreeMap<String, JsonValue>, EngineError> {
        let mut inputs = BTreeMap::new();
        for edge in self
            .edges
            .iter()
            .filter(|edge| edge.to.node.as_str() == node_id)
        {
            let upstream = self.nodes.get(edge.from.node.as_str()).ok_or_else(|| {
                EngineError::new(
                    EngineErrorCode::UpstreamBlocked,
                    format!("upstream node {} is missing", edge.from.node),
                )
            })?;
            let value = upstream.outputs.get(&edge.from.port).ok_or_else(|| {
                EngineError::new(
                    EngineErrorCode::UpstreamBlocked,
                    format!(
                        "upstream output {}:{} is not available",
                        edge.from.node, edge.from.port
                    ),
                )
            })?;
            inputs.insert(edge.to.port.clone(), value.clone());
        }
        Ok(inputs)
    }

    fn compute_cache_key(
        &self,
        node_id: &str,
        input_ports: &[InputPortRef],
    ) -> Result<String, EngineError> {
        let node = self.nodes.get(node_id).ok_or_else(|| {
            EngineError::new(
                EngineErrorCode::NodeFailed,
                format!("unknown node {node_id}"),
            )
        })?;
        cache_key(
            ENGINE_VERSION,
            &node.kind,
            node.type_version,
            &node.effective_params,
            input_ports,
        )
    }

    // ------------------------------------------------------------------
    // Edge states
    // ------------------------------------------------------------------

    /// Exact visual state of one edge.
    pub(crate) fn edge_state(&self, edge_id: &str) -> Option<EdgeVisualState> {
        let edge = self.edges.iter().find(|edge| edge.id == edge_id)?;
        Some(edge_visual_state(self.edge_conditions(edge)))
    }

    /// Visual states of every edge.
    pub(crate) fn edge_states(&self) -> BTreeMap<String, EdgeVisualState> {
        self.edges
            .iter()
            .map(|edge| {
                (
                    edge.id.clone(),
                    edge_visual_state(self.edge_conditions(edge)),
                )
            })
            .collect()
    }

    fn edge_conditions(&self, edge: &EngineEdge) -> EdgeConditions {
        let source = self
            .nodes
            .get(edge.from.node.as_str())
            .map_or(NodeExecutionState::Unconfigured, |node| node.state);
        let target = self
            .nodes
            .get(edge.to.node.as_str())
            .map_or(NodeExecutionState::Unconfigured, |node| node.state);
        let source_output_stale = self
            .nodes
            .get(edge.from.node.as_str())
            .is_some_and(|node| node.stale || node.state == NodeExecutionState::Stale);
        let target_waiting_on_upstream = matches!(
            target,
            NodeExecutionState::Ready
                | NodeExecutionState::Queued
                | NodeExecutionState::Unconfigured
        ) && matches!(
            source,
            NodeExecutionState::Stale | NodeExecutionState::Queued
        );
        EdgeConditions {
            connected: true,
            endpoints_configured: source != NodeExecutionState::Unconfigured
                && target != NodeExecutionState::Unconfigured,
            type_compatible: edge.type_compatible,
            cycle: false,
            source,
            target,
            source_output_stale,
            target_waiting_on_upstream,
        }
    }

    // ------------------------------------------------------------------
    // Logging
    // ------------------------------------------------------------------

    fn log(&mut self, node_id: &str, level: LogLevel, message: &str) {
        if let Some(logs) = self.logs.get_mut(node_id) {
            logs.push(self.now_ms, level, message);
        }
    }
}

const fn default_policy(manifest: &NodeManifest) -> NodePolicy {
    match manifest.work_budget {
        WorkBudget::Unbounded => NodePolicy::auto(),
        WorkBudget::CrateLimits { .. } | WorkBudget::Explicit { .. } => NodePolicy::debounced(),
    }
}

const fn resolve_budget(manifest: &NodeManifest, settings: &EngineSettings) -> Option<u64> {
    let node_budget = match &manifest.work_budget {
        WorkBudget::Unbounded | WorkBudget::CrateLimits { .. } => None,
        WorkBudget::Explicit { limit, .. } => Some(*limit),
    };
    match (node_budget, settings.work_budget) {
        (Some(left), Some(right)) => Some(if left < right { left } else { right }),
        (Some(value), None) | (None, Some(value)) => Some(value),
        (None, None) => None,
    }
}

fn has_incoming_edge(edges: &[EngineEdge], node_id: &str, port: &str) -> bool {
    edges
        .iter()
        .any(|edge| edge.to.node.as_str() == node_id && edge.to.port == port)
}

/// The optional failure channel is the output port named `error` *and*
/// typed [`PortType::Error`]; a same-named port of another type is an
/// ordinary output.
fn is_error_output(port: &PortSpec) -> bool {
    port.name == "error" && port.ty == PortType::Error
}

fn map_workflow_error(error: WorkflowError) -> EngineError {
    match error {
        WorkflowError::CycleDetected { path } => EngineError::new(
            EngineErrorCode::CycleDetected,
            format!("cycle detected: {}", path.join(" -> ")),
        ),
        WorkflowError::PortTypeMismatch {
            from_ref,
            from_type,
            to_ref,
            to_type,
        } => EngineError::new(
            EngineErrorCode::PortIncompatible,
            format!("cannot connect {from_ref} ({from_type}) to {to_ref} ({to_type})"),
        ),
        other => EngineError::new(EngineErrorCode::NodeFailed, other.to_string()),
    }
}
