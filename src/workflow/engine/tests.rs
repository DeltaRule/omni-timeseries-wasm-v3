//! Engine integration tests: scheduling, dirty propagation, cache
//! reuse, debounce coalescing, cancellation, branch isolation, edge
//! states, worker pool behaviour, and deterministic ordering.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::workflow::codec::{encode_table, EncodedTable};
use crate::workflow::dataset::{Column, ColumnData, ColumnarTable};
use crate::workflow::id::{EdgeId, NodeId};
use crate::workflow::json::JsonValue;
use crate::workflow::port::PortType;
use crate::workflow::registry::{
    CancellationSupport, NodeCategory, NodeManifest, NodeRegistry, NodeSource, ParamSpec,
    ParamType, PortSpec, WorkBudget,
};
use crate::workflow::schema::{PortRef, Workflow, WorkflowEdge, WorkflowNode};

use super::cache::{
    cache_key, CacheEntry, InputPortRef, OutputVersion, SessionCache, VersionStore,
};
use super::error::{EngineError, EngineErrorCode};
use super::logs::{LogLevel, NodeLogs, MAX_LOG_BYTES, MAX_LOG_LINES};
use super::scheduler::{EngineMode, EngineOptions, GraphEngine, NodePolicy};
use super::settings::EngineSettings;
use super::state::{edge_visual_state, EdgeConditions, EdgeVisualState, NodeExecutionState};
use super::worker::test_support::ScriptedBackend;
use super::worker::{
    encoded_transfer_buffers, JobStatus, NodeWarning, PoolEvent, WorkerBackend, WorkerJob,
    WorkerMessage, WorkerPool, WorkerPoolConfig,
};

// ----------------------------------------------------------------------
// Fixtures
// ----------------------------------------------------------------------

fn registry() -> NodeRegistry {
    NodeRegistry::standard().expect("standard registry")
}

fn add_node(workflow: &mut Workflow, id: &str, kind: &str, params: &[(&str, JsonValue)]) {
    let mut node = WorkflowNode::new(NodeId::new(id).expect("node id"), kind);
    for (name, value) in params {
        node.params.insert((*name).to_owned(), value.clone());
    }
    workflow.nodes.push(node);
}

fn connect(
    workflow: &mut Workflow,
    edge: &str,
    from: &str,
    from_port: &str,
    to: &str,
    to_port: &str,
) {
    workflow.edges.push(WorkflowEdge::new(
        EdgeId::new(edge).expect("edge id"),
        PortRef::new(NodeId::new(from).expect("node"), from_port).expect("port"),
        PortRef::new(NodeId::new(to).expect("node"), to_port).expect("port"),
    ));
}

fn port_spec(name: &str, ty: PortType, optional: bool) -> PortSpec {
    PortSpec {
        name: name.to_owned(),
        ty,
        optional,
        description: "test port".to_owned(),
    }
}

fn param_spec(name: &str, ty: ParamType, default: Option<JsonValue>) -> ParamSpec {
    ParamSpec {
        name: name.to_owned(),
        ty,
        required: false,
        default,
        description: "test parameter".to_owned(),
    }
}

fn test_manifest(
    name: &str,
    inputs: Vec<PortSpec>,
    outputs: Vec<PortSpec>,
    params: Vec<ParamSpec>,
    budget: WorkBudget,
) -> NodeManifest {
    NodeManifest {
        name: name.to_owned(),
        category: NodeCategory::Transform,
        description: format!("test node {name}"),
        inputs,
        outputs,
        params,
        work_budget: budget,
        cancellation: CancellationSupport::Unsupported {
            reason: "test node".to_owned(),
        },
        docs_link: "docs/workflow-engine.md".to_owned(),
        source: NodeSource::Curated,
        dynamic_inputs: Vec::new(),
        dynamic_outputs: Vec::new(),
    }
}

fn test_registry() -> NodeRegistry {
    NodeRegistry::new(vec![
        test_manifest(
            "test.source",
            Vec::new(),
            vec![port_spec("out", PortType::Number, false)],
            vec![param_spec(
                "value",
                ParamType::Integer,
                Some(JsonValue::from(0_i64)),
            )],
            WorkBudget::Unbounded,
        ),
        test_manifest(
            "test.add",
            vec![port_spec("in", PortType::Number, false)],
            vec![port_spec("out", PortType::Number, false)],
            vec![param_spec(
                "delta",
                ParamType::Integer,
                Some(JsonValue::from(1_i64)),
            )],
            WorkBudget::Unbounded,
        ),
        test_manifest(
            "test.scale",
            vec![port_spec("in", PortType::Number, false)],
            vec![port_spec("out", PortType::Number, false)],
            vec![param_spec(
                "factor",
                ParamType::Integer,
                Some(JsonValue::from(2_i64)),
            )],
            WorkBudget::Unbounded,
        ),
        test_manifest(
            "test.fallible",
            Vec::new(),
            vec![
                port_spec("out", PortType::Number, false),
                port_spec("error", PortType::Error, true),
            ],
            vec![param_spec(
                "fail",
                ParamType::Boolean,
                Some(JsonValue::Bool(false)),
            )],
            WorkBudget::Unbounded,
        ),
        test_manifest(
            "test.handler",
            vec![port_spec("in", PortType::Error, false)],
            vec![port_spec("out", PortType::Number, false)],
            Vec::new(),
            WorkBudget::Unbounded,
        ),
        // A port merely *named* `error`: it is an ordinary required
        // Number output, never the failure channel.
        test_manifest(
            "test.fake_error",
            Vec::new(),
            vec![
                port_spec("out", PortType::Number, false),
                port_spec("error", PortType::Number, false),
            ],
            Vec::new(),
            WorkBudget::Unbounded,
        ),
    ])
    .expect("test registry")
}

fn number(value: Option<&JsonValue>) -> i64 {
    value.and_then(JsonValue::as_i64).unwrap_or(0)
}

fn compute_output(
    kind: &str,
    inputs: &BTreeMap<String, JsonValue>,
    params: &BTreeMap<String, JsonValue>,
) -> BTreeMap<String, JsonValue> {
    let mut outputs = BTreeMap::new();
    match kind {
        "test.source" => {
            outputs.insert(
                "out".to_owned(),
                params
                    .get("value")
                    .cloned()
                    .unwrap_or(JsonValue::from(0_i64)),
            );
        }
        "test.add" => {
            let base = number(inputs.get("in"));
            let delta = number(params.get("delta"));
            outputs.insert("out".to_owned(), JsonValue::from(base + delta));
        }
        "test.scale" => {
            let base = number(inputs.get("in"));
            let factor = number(params.get("factor"));
            outputs.insert("out".to_owned(), JsonValue::from(base * factor));
        }
        "test.handler" => {
            outputs.insert("out".to_owned(), JsonValue::from(1_i64));
        }
        _ => {}
    }
    outputs
}

/// Complete every in-flight job (deterministically, by job id) with the
/// output the test node computes from its inputs and params.
fn drive(engine: &mut GraphEngine<ScriptedBackend>) {
    loop {
        let pending: Vec<(String, String)> = engine
            .jobs()
            .iter()
            .map(|(job_id, record)| (job_id.clone(), record.node_id.clone()))
            .collect();
        if pending.is_empty() {
            return;
        }
        for (job_id, node_id) in pending {
            if !engine.jobs().contains_key(&job_id) {
                continue;
            }
            let Some(runtime) = engine.node(&node_id) else {
                continue;
            };
            let kind = runtime.kind.clone();
            let params = runtime.effective_params.clone();
            let mut inputs = BTreeMap::new();
            for edge in engine
                .edges()
                .iter()
                .filter(|edge| edge.to.node.as_str() == node_id)
            {
                if let Some(value) = engine.output_value(edge.from.node.as_str(), &edge.from.port) {
                    inputs.insert(edge.to.port.clone(), value.clone());
                }
            }
            let outputs = compute_output(&kind, &inputs, &params);
            let now = engine.now_ms() + 1;
            engine.complete_job(&job_id, outputs, 1, now);
        }
    }
}

fn output_snapshot(
    engine: &GraphEngine<ScriptedBackend>,
) -> BTreeMap<String, BTreeMap<String, JsonValue>> {
    engine
        .nodes()
        .iter()
        .map(|(node_id, runtime)| (node_id.clone(), runtime.outputs.clone()))
        .collect()
}

fn run_counts(engine: &GraphEngine<ScriptedBackend>) -> BTreeMap<String, u64> {
    engine
        .nodes()
        .iter()
        .map(|(node_id, runtime)| (node_id.clone(), runtime.run_count))
        .collect()
}

fn descendants(engine: &GraphEngine<ScriptedBackend>, start: &str) -> BTreeSet<String> {
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    queue.push_back(start.to_owned());
    while let Some(node) = queue.pop_front() {
        for edge in engine
            .edges()
            .iter()
            .filter(|edge| edge.from.node.as_str() == node)
        {
            let target = edge.to.node.to_string();
            if visited.insert(target.clone()) {
                queue.push_back(target);
            }
        }
    }
    visited
}

/// Small deterministic pseudo-random generator for property cases.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            usize::try_from(self.next() % u64::try_from(bound).unwrap_or(1)).unwrap_or(0)
        }
    }
}

fn random_workflow(seed: u64, count: usize) -> (Workflow, String, String, JsonValue) {
    let mut rng = Lcg(seed);
    let mut workflow = Workflow::new("wf_property", "property");
    let mut kinds: Vec<String> = Vec::new();
    for index in 0..count {
        let id = format!("n{index}");
        let kind = if index == 0 {
            "test.source"
        } else {
            match rng.below(10) {
                0..=5 => "test.add",
                6..=8 => "test.scale",
                _ => "test.source",
            }
        };
        let mut params = Vec::new();
        match kind {
            "test.source" => params.push(("value", JsonValue::from(rng.below(9) as i64 + 1))),
            "test.add" => params.push(("delta", JsonValue::from(rng.below(5) as i64 + 1))),
            "test.scale" => params.push(("factor", JsonValue::from(rng.below(4) as i64 + 2))),
            _ => {}
        }
        add_node(&mut workflow, &id, kind, &params);
        if kind != "test.source" {
            let upstream = rng.below(index);
            connect(
                &mut workflow,
                &format!("e{index}"),
                &format!("n{upstream}"),
                "out",
                &id,
                "in",
            );
        }
        kinds.push(kind.to_owned());
    }
    let target = rng.below(count);
    let (param, value) = match kinds[target].as_str() {
        "test.add" => ("delta", JsonValue::from(rng.below(5) as i64 + 10)),
        "test.scale" => ("factor", JsonValue::from(rng.below(4) as i64 + 10)),
        _ => ("value", JsonValue::from(rng.below(9) as i64 + 10)),
    };
    (workflow, format!("n{target}"), param.to_owned(), value)
}

// ----------------------------------------------------------------------
// Graph validation
// ----------------------------------------------------------------------

#[test]
fn engine_rejects_cycles_with_a_clear_error() {
    let mut workflow = Workflow::new("wf_cycle", "cycle");
    add_node(&mut workflow, "a", "transform.difference", &[]);
    add_node(&mut workflow, "b", "transform.difference", &[]);
    connect(&mut workflow, "e0", "a", "series", "b", "series");
    connect(&mut workflow, "e1", "b", "series", "a", "series");
    let error = match GraphEngine::new(
        workflow,
        registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    ) {
        Ok(_) => panic!("cycle must be rejected"),
        Err(error) => error,
    };
    assert_eq!(error.code, EngineErrorCode::CycleDetected);
    assert!(error.message.contains("cycle detected"));
    assert!(error.message.contains("a"));
}

#[test]
fn engine_rejects_incompatible_ports() {
    let mut workflow = Workflow::new("wf_ports", "ports");
    add_node(
        &mut workflow,
        "raw",
        "meta.constant",
        &[("value", JsonValue::from(1_i64))],
    );
    add_node(&mut workflow, "diff", "transform.difference", &[]);
    connect(&mut workflow, "e0", "raw", "value", "diff", "series");
    let error = match GraphEngine::new(
        workflow,
        registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    ) {
        Ok(_) => panic!("incompatible ports must be rejected"),
        Err(error) => error,
    };
    assert_eq!(error.code, EngineErrorCode::PortIncompatible);
    assert!(error.message.contains("JSON"));
    assert!(error.message.contains("TimeSeriesSet"));
}

#[test]
fn engine_rejects_two_sources_for_one_input() {
    let mut workflow = Workflow::new("wf_multi", "multi");
    add_node(&mut workflow, "a", "input.timeseries", &[]);
    add_node(&mut workflow, "b", "input.timeseries", &[]);
    add_node(&mut workflow, "diff", "transform.difference", &[]);
    connect(&mut workflow, "e0", "a", "series", "diff", "series");
    connect(&mut workflow, "e1", "b", "series", "diff", "series");
    let error = match GraphEngine::new(
        workflow,
        registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    ) {
        Ok(_) => panic!("fan-in to one port must be rejected"),
        Err(error) => error,
    };
    assert_eq!(error.code, EngineErrorCode::PortIncompatible);
    assert!(error.message.contains("more than one incoming"));
}

// ----------------------------------------------------------------------
// State machine
// ----------------------------------------------------------------------

#[test]
fn engine_settings_defaults_are_exact() {
    let settings = EngineSettings::default();
    assert_eq!(settings.timezone, "UTC");
    assert_eq!(settings.seed, 42);
    assert_eq!(settings.max_workers, 2);
    assert_eq!(settings.debounce_ms, 300);
    assert_eq!(settings.preview_max_points, 2000);
    assert_eq!(settings.work_budget, None);
    assert_eq!(settings.theme, super::settings::Theme::System);
    assert!(!settings.reduce_motion);
    settings.validate().expect("defaults are valid");
}

#[test]
fn engine_error_codes_round_trip_exactly() {
    let names = [
        "CYCLE_DETECTED",
        "NODE_FAILED",
        "WORKER_CRASHED",
        "WORKER_CANCELLED",
        "BUDGET_EXCEEDED",
        "CACHE_INVALID",
        "PORT_INCOMPATIBLE",
        "UPSTREAM_BLOCKED",
        "PAUSED",
    ];
    for (code, name) in EngineErrorCode::ALL.into_iter().zip(names) {
        assert_eq!(code.name(), name);
        assert_eq!(EngineErrorCode::from_name(name), Some(code));
    }
    assert_eq!(EngineErrorCode::from_name("BOOM"), None);
    let error = EngineError::new(EngineErrorCode::NodeFailed, "boom");
    assert_eq!(error.to_string(), "[NODE_FAILED] boom");
}

#[test]
fn worker_protocol_messages_report_their_job_and_kind() {
    let settings = EngineSettings::default();
    let messages = [
        (
            WorkerMessage::Run {
                job_id: "job_1".to_owned(),
                node_id: "n1".to_owned(),
                node_type: "test.source".to_owned(),
                type_version: 1,
                params: BTreeMap::new(),
                inputs: BTreeMap::new(),
                settings,
                seed: 1,
            },
            "run",
        ),
        (
            WorkerMessage::Cancel {
                job_id: "job_1".to_owned(),
            },
            "cancel",
        ),
        (
            WorkerMessage::Progress {
                job_id: "job_1".to_owned(),
                percent: 10.0,
                message: None,
            },
            "progress",
        ),
        (
            WorkerMessage::Log {
                job_id: "job_1".to_owned(),
                level: LogLevel::Info,
                message: "hello".to_owned(),
                timestamp: "0".to_owned(),
            },
            "log",
        ),
        (
            WorkerMessage::Result {
                job_id: "job_1".to_owned(),
                outputs: BTreeMap::new(),
                duration_ms: 1,
                warnings: Vec::new(),
                output_version_id: "v1".to_owned(),
            },
            "result",
        ),
        (
            WorkerMessage::Error {
                job_id: "job_1".to_owned(),
                code: "NODE_FAILED".to_owned(),
                message: "boom".to_owned(),
                details: None,
            },
            "error",
        ),
    ];
    for (message, kind) in messages {
        assert_eq!(message.job_id(), "job_1");
        assert_eq!(message.kind(), kind);
    }
}

#[test]
fn edge_truth_table_has_exact_priority() {
    use EdgeVisualState::{Amber, Blue, Green, Grey, Red};
    use NodeExecutionState::{
        Blocked, Error, Queued, Ready, Running, Stale, Success, Unconfigured,
    };

    let state = |source, target| edge_visual_state(EdgeConditions::new(source, target));

    // Grey: unconnected or unconfigured endpoint.
    assert_eq!(
        edge_visual_state(EdgeConditions {
            connected: false,
            endpoints_configured: true,
            type_compatible: true,
            cycle: false,
            source: Success,
            target: Ready,
            source_output_stale: false,
            target_waiting_on_upstream: false,
        }),
        Grey
    );
    assert_eq!(state(Success, Unconfigured), Grey);
    // Red: incompatible, cycle, or upstream error/blocked.
    for source in [Error, Blocked] {
        assert_eq!(state(source, Ready), Red);
        assert_eq!(state(source, Queued), Red, "red beats blue");
    }
    assert_eq!(
        edge_visual_state(EdgeConditions {
            connected: true,
            endpoints_configured: true,
            type_compatible: false,
            cycle: false,
            source: Success,
            target: Ready,
            source_output_stale: false,
            target_waiting_on_upstream: false,
        }),
        Red
    );
    assert_eq!(
        edge_visual_state(EdgeConditions {
            connected: true,
            endpoints_configured: true,
            type_compatible: true,
            cycle: true,
            source: Success,
            target: Ready,
            source_output_stale: false,
            target_waiting_on_upstream: false,
        }),
        Red
    );
    // Blue: either endpoint queued/running.
    for (source, target) in [
        (Queued, Ready),
        (Ready, Queued),
        (Running, Ready),
        (Ready, Running),
    ] {
        assert_eq!(state(source, target), Blue);
    }
    // Amber: stale success, or target waiting on upstream.
    let mut stale = EdgeConditions::new(Success, Ready);
    stale.source_output_stale = true;
    assert_eq!(edge_visual_state(stale), Amber);
    let mut waiting = EdgeConditions::new(Stale, Ready);
    waiting.target_waiting_on_upstream = true;
    assert_eq!(edge_visual_state(waiting), Amber);
    // Green: only successful fresh source.
    assert_eq!(state(Success, Ready), Green);
    // Grey fallback.
    assert_eq!(state(Ready, Ready), Grey);
    assert_eq!(state(Stale, Stale), Grey);
}

#[test]
fn node_states_round_trip_exactly() {
    let names = [
        "unconfigured",
        "ready",
        "queued",
        "running",
        "success",
        "error",
        "blocked",
        "stale",
    ];
    for (state, name) in NodeExecutionState::ALL.into_iter().zip(names) {
        assert_eq!(state.name(), name);
        assert_eq!(NodeExecutionState::from_name(name), Some(state));
    }
    assert_eq!(NodeExecutionState::from_name("done"), None);
}

#[test]
fn engine_edge_colours_follow_the_truth_table() {
    let mut workflow = Workflow::new("wf_colours", "colours");
    add_node(&mut workflow, "input", "input.timeseries", &[]);
    add_node(&mut workflow, "sink", "output.table", &[]);
    connect(&mut workflow, "e0", "input", "series", "sink", "table");
    let mut engine = GraphEngine::new(
        workflow,
        registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    // Source running -> blue.
    assert_eq!(engine.edge_state("e0"), Some(EdgeVisualState::Blue));
    let job = engine.jobs().keys().next().cloned().expect("job");
    engine.complete_job(
        &job,
        BTreeMap::from([("series".to_owned(), JsonValue::from(1_i64))]),
        1,
        1,
    );
    // Source success, target running -> blue.
    assert_eq!(engine.edge_state("e0"), Some(EdgeVisualState::Blue));
    let sink_job = engine.jobs().keys().next().cloned().expect("sink job");
    engine.complete_job(&sink_job, BTreeMap::new(), 1, 2);
    // Source success with fresh output -> green.
    assert_eq!(engine.edge_state("e0"), Some(EdgeVisualState::Green));
}

// ----------------------------------------------------------------------
// Scheduling
// ----------------------------------------------------------------------

#[test]
fn debounce_coalesces_latest_wins() {
    let mut workflow = Workflow::new("wf_debounce", "debounce");
    add_node(&mut workflow, "input", "input.timeseries", &[]);
    add_node(
        &mut workflow,
        "heavy",
        "transform.rolling_mean",
        &[("window_ms", JsonValue::from(1_000_i64))],
    );
    connect(&mut workflow, "e0", "input", "series", "heavy", "series");

    let mut options = EngineOptions::default();
    options
        .policies
        .insert("heavy".to_owned(), NodePolicy::debounced());
    options
        .policies
        .insert("input".to_owned(), NodePolicy::auto());
    let mut engine = GraphEngine::new(
        workflow,
        registry(),
        EngineSettings::default(),
        &options,
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");

    assert_eq!(
        engine.node_state("input"),
        Some(NodeExecutionState::Running)
    );
    let input_job = engine.jobs().keys().next().cloned().expect("input job");
    engine.complete_job(
        &input_job,
        BTreeMap::from([("series".to_owned(), JsonValue::from(1_i64))]),
        5,
        10,
    );
    assert_eq!(engine.node_state("heavy"), Some(NodeExecutionState::Queued));
    assert!(engine.jobs().is_empty());

    // A parameter change restarts the debounce (latest wins).
    engine
        .set_param("heavy", "window_ms", JsonValue::from(2_000_i64), 20)
        .expect("valid param");
    engine.tick(310);
    assert_eq!(
        engine.node_state("heavy"),
        Some(NodeExecutionState::Queued),
        "the old deadline must not fire"
    );
    engine.tick(320);
    assert_eq!(
        engine.node_state("heavy"),
        Some(NodeExecutionState::Running)
    );
    assert_eq!(engine.nodes()["heavy"].run_count, 0);
    assert_eq!(
        engine.dispatch_trace().last().map(String::as_str),
        Some("heavy")
    );
    assert_eq!(engine.jobs().len(), 1);

    // The dispatched message carries the latest params, not the old
    // ones: exactly one run happened.
    let runs: Vec<&WorkerMessage> = engine
        .pool()
        .backend()
        .posts()
        .iter()
        .map(|posted| &posted.message)
        .filter(|message| matches!(message, WorkerMessage::Run { .. }))
        .collect();
    assert_eq!(runs.len(), 2, "one input run and one heavy run");
    let WorkerMessage::Run { params, .. } = runs[1] else {
        panic!("expected a run message");
    };
    assert_eq!(params.get("window_ms"), Some(&JsonValue::from(2_000_i64)));
}

#[test]
fn debounced_node_adopts_a_cached_output_instead_of_rerunning() {
    let mut workflow = Workflow::new("wf_debounce_cache", "debounce cache");
    add_node(
        &mut workflow,
        "source",
        "test.source",
        &[("value", JsonValue::from(1_i64))],
    );
    // Two identical consumers share a cache key: the auto one fills the
    // cache, the debounced one must adopt that entry when it fires.
    for id in ["a_auto", "b_heavy"] {
        add_node(
            &mut workflow,
            id,
            "test.add",
            &[("delta", JsonValue::from(1_i64))],
        );
        connect(&mut workflow, &format!("e_{id}"), "source", "out", id, "in");
    }
    let mut options = EngineOptions::default();
    options
        .policies
        .insert("a_auto".to_owned(), NodePolicy::auto());
    options
        .policies
        .insert("b_heavy".to_owned(), NodePolicy::debounced());
    let mut engine = GraphEngine::new(
        workflow,
        test_registry(),
        EngineSettings::default(),
        &options,
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");

    let source_job = engine.jobs().keys().next().cloned().expect("source job");
    engine.complete_job(
        &source_job,
        BTreeMap::from([("out".to_owned(), JsonValue::from(1_i64))]),
        1,
        5,
    );
    let auto_job = engine.jobs().keys().next().cloned().expect("auto job");
    engine.complete_job(
        &auto_job,
        BTreeMap::from([("out".to_owned(), JsonValue::from(2_i64))]),
        1,
        6,
    );
    assert_eq!(
        engine.node_state("b_heavy"),
        Some(NodeExecutionState::Queued)
    );

    engine.tick(305);
    let heavy = engine.node("b_heavy").expect("runtime");
    assert_eq!(heavy.state, NodeExecutionState::Success);
    assert_eq!(heavy.cache_hits, 1);
    assert_eq!(
        heavy.run_count, 0,
        "the debounce must adopt the cached output instead of rerunning"
    );
    assert_eq!(heavy.outputs.get("out"), Some(&JsonValue::from(2_i64)));
    assert!(engine.jobs().is_empty());
}

#[test]
fn pause_prevents_new_jobs_and_resume_processes_them() {
    let mut workflow = Workflow::new("wf_pause", "pause");
    add_node(&mut workflow, "input", "input.timeseries", &[]);
    add_node(&mut workflow, "sink", "output.table", &[]);
    connect(&mut workflow, "e0", "input", "series", "sink", "table");
    let mut engine = GraphEngine::new(
        workflow,
        registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let input_job = engine.jobs().keys().next().cloned().expect("input job");
    engine.pause();
    assert_eq!(engine.mode(), EngineMode::Paused);
    engine.complete_job(
        &input_job,
        BTreeMap::from([("series".to_owned(), JsonValue::Bool(true))]),
        1,
        1,
    );
    assert_eq!(engine.node_state("sink"), Some(NodeExecutionState::Queued));
    assert!(engine.jobs().is_empty(), "pause prevents new jobs");
    engine.resume();
    assert_eq!(engine.mode(), EngineMode::Live);
    assert_eq!(engine.node_state("sink"), Some(NodeExecutionState::Running));
    assert_eq!(engine.jobs().len(), 1);
}

#[test]
fn cancel_suspends_and_force_rerun_restarts() {
    let mut workflow = Workflow::new("wf_cancel", "cancel");
    add_node(&mut workflow, "input", "input.timeseries", &[]);
    let mut engine = GraphEngine::new(
        workflow,
        registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let first_job = engine.jobs().keys().next().cloned().expect("job");
    assert!(engine.cancel_node("input", 5));
    assert!(engine.jobs().is_empty());
    assert!(engine.node("input").expect("runtime").suspended);
    assert!(engine.pool().backend().terminates() >= 1);
    assert!(engine.pool().backend().spawns() >= 2);
    engine.force_rerun("input", 6);
    assert!(!engine.node("input").expect("runtime").suspended);
    assert_eq!(engine.jobs().len(), 1);
    let second_job = engine.jobs().keys().next().cloned().expect("job");
    assert_ne!(first_job, second_job);
    // The late cancellation event of the first job must not clobber the
    // second one.
    engine.pump(7);
    assert_eq!(
        engine.node_state("input"),
        Some(NodeExecutionState::Running)
    );
    assert!(engine.node("input").expect("runtime").running_job.is_some());
}

#[test]
fn cancelling_an_already_finished_pool_job_does_not_strand_the_node() {
    let mut workflow = Workflow::new("wf_stale_cancel", "stale cancel");
    add_node(&mut workflow, "input", "input.timeseries", &[]);
    let mut engine = GraphEngine::new(
        workflow,
        registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let job = engine.jobs().keys().next().cloned().expect("job");
    // The pool finishes the job, but the engine has not applied its
    // event yet: `pool.cancel` can no longer cancel it.
    engine.pool_mut().force_complete(
        &job,
        BTreeMap::from([("series".to_owned(), JsonValue::from(1_i64))]),
        1,
    );
    assert!(engine.cancel_node("input", 2));
    let node = engine.node("input").expect("runtime");
    assert!(
        node.running_job.is_none() && node.queued_job.is_none(),
        "job references must be cleared even when the pool no longer owns the job"
    );

    engine.pump(3);
    assert!(engine.node("input").expect("runtime").running_job.is_none());
    engine.force_rerun("input", 4);
    assert_eq!(engine.jobs().len(), 1, "a fresh job can be dispatched");
    assert!(engine.node("input").expect("runtime").running_job.is_some());
}

#[test]
fn cancel_is_cleared_when_upstream_inputs_change() {
    let mut workflow = Workflow::new("wf_cancel_upstream", "cancel upstream");
    add_node(
        &mut workflow,
        "a",
        "test.source",
        &[("value", JsonValue::from(1_i64))],
    );
    add_node(
        &mut workflow,
        "b",
        "test.add",
        &[("delta", JsonValue::from(1_i64))],
    );
    connect(&mut workflow, "e0", "a", "out", "b", "in");
    let settings = EngineSettings {
        max_workers: 1,
        ..EngineSettings::default()
    };
    let mut engine = GraphEngine::new(
        workflow,
        test_registry(),
        settings,
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let a_job = engine.jobs().keys().next().cloned().expect("a job");
    engine.complete_job(
        &a_job,
        BTreeMap::from([("out".to_owned(), JsonValue::from(1_i64))]),
        1,
        1,
    );
    assert_eq!(engine.node_state("b"), Some(NodeExecutionState::Running));
    assert!(engine.cancel_node("b", 2));
    assert!(engine.node("b").expect("runtime").suspended);

    engine
        .set_param("a", "value", JsonValue::from(2_i64), 3)
        .expect("valid param");
    assert!(
        !engine.node("b").expect("runtime").suspended,
        "an upstream change lifts the user cancel"
    );
    drive(&mut engine);
    assert_eq!(engine.node_state("b"), Some(NodeExecutionState::Success));
    assert_eq!(run_counts(&engine)["b"], 1);
}

#[test]
fn engine_enforces_work_budget_and_fails_the_node() {
    let mut workflow = Workflow::new("wf_budget", "budget");
    add_node(&mut workflow, "input", "input.timeseries", &[]);
    let settings = EngineSettings {
        work_budget: Some(5),
        ..EngineSettings::default()
    };
    let mut engine = GraphEngine::new(
        workflow,
        registry(),
        settings,
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let job = engine.jobs().keys().next().cloned().expect("job");
    engine.charge_work(&job, 3).expect("within budget");
    let error = engine.charge_work(&job, 3).expect_err("over budget");
    assert_eq!(error.code, EngineErrorCode::BudgetExceeded);
    assert_eq!(engine.node_state("input"), Some(NodeExecutionState::Error));
    assert!(engine.pool().backend().terminates() >= 1);
}

#[test]
fn dirty_propagation_recomputes_descendants_only() {
    let mut workflow = Workflow::new("wf_dirty", "dirty");
    add_node(
        &mut workflow,
        "source",
        "test.source",
        &[("value", JsonValue::from(1_i64))],
    );
    add_node(
        &mut workflow,
        "middle",
        "test.add",
        &[("delta", JsonValue::from(2_i64))],
    );
    add_node(
        &mut workflow,
        "leaf",
        "test.scale",
        &[("factor", JsonValue::from(3_i64))],
    );
    connect(&mut workflow, "e0", "source", "out", "middle", "in");
    connect(&mut workflow, "e1", "middle", "out", "leaf", "in");
    let mut engine = GraphEngine::new(
        workflow,
        test_registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    drive(&mut engine);
    assert_eq!(
        engine.output_value("leaf", "out"),
        Some(&JsonValue::from(9_i64))
    );
    assert_eq!(run_counts(&engine)["middle"], 1);

    engine
        .set_param("source", "value", JsonValue::from(5_i64), 100)
        .expect("valid param");
    drive(&mut engine);
    assert_eq!(
        engine.output_value("leaf", "out"),
        Some(&JsonValue::from(21_i64))
    );
    assert_eq!(run_counts(&engine)["source"], 2);
    assert_eq!(run_counts(&engine)["middle"], 2);
    assert_eq!(run_counts(&engine)["leaf"], 2);

    // Dirty BFS reaches every descendant and no ancestor.
    let touched = descendants(&engine, "source");
    assert!(touched.contains("middle"));
    assert!(touched.contains("leaf"));
}

#[test]
fn dirty_propagation_revives_a_queued_descendant() {
    // One worker: after the source succeeds, `b` runs and `c` waits in
    // the pool queue. Changing the source dirties both; `c`'s queued job
    // is cancelled, so it must not stay stranded in `queued`.
    let mut workflow = Workflow::new("wf_queued_dirty", "queued dirty");
    add_node(
        &mut workflow,
        "source",
        "test.source",
        &[("value", JsonValue::from(1_i64))],
    );
    add_node(
        &mut workflow,
        "b",
        "test.add",
        &[("delta", JsonValue::from(1_i64))],
    );
    add_node(
        &mut workflow,
        "c",
        "test.add",
        &[("delta", JsonValue::from(2_i64))],
    );
    connect(&mut workflow, "e0", "source", "out", "b", "in");
    connect(&mut workflow, "e1", "source", "out", "c", "in");
    let settings = EngineSettings {
        max_workers: 1,
        ..EngineSettings::default()
    };
    let mut engine = GraphEngine::new(
        workflow,
        test_registry(),
        settings,
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let source_job = engine.jobs().keys().next().cloned().expect("source job");
    engine.complete_job(
        &source_job,
        BTreeMap::from([("out".to_owned(), JsonValue::from(1_i64))]),
        1,
        5,
    );
    assert_eq!(engine.node_state("c"), Some(NodeExecutionState::Queued));
    assert!(engine.node("c").expect("runtime").queued_job.is_some());

    engine
        .set_param("source", "value", JsonValue::from(2_i64), 10)
        .expect("valid param");
    let queued = engine.node("c").expect("runtime");
    assert!(
        !(queued.state == NodeExecutionState::Queued
            && !queued.has_job()
            && queued.pending_deadline_ms.is_none()),
        "a queued descendant with no job must not stay stuck"
    );
    assert_eq!(engine.node_state("c"), Some(NodeExecutionState::Ready));

    drive(&mut engine);
    assert_eq!(
        engine.output_value("c", "out"),
        Some(&JsonValue::from(4_i64)),
        "c must run again with the new upstream value"
    );
}

#[test]
fn session_cache_reuses_outputs_and_reload_clears_them() {
    let mut workflow = Workflow::new("wf_cache", "cache");
    add_node(
        &mut workflow,
        "source",
        "test.source",
        &[("value", JsonValue::from(2_i64))],
    );
    add_node(
        &mut workflow,
        "leaf",
        "test.add",
        &[("delta", JsonValue::from(3_i64))],
    );
    connect(&mut workflow, "e0", "source", "out", "leaf", "in");
    let settings = EngineSettings::default();
    let mut engine = GraphEngine::new(
        workflow.clone(),
        test_registry(),
        settings.clone(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    drive(&mut engine);
    let source_runs = run_counts(&engine)["source"];
    let leaf_runs = run_counts(&engine)["leaf"];

    // Revert to the original parameter value: the old cache key is hit
    // and nothing reruns. Adoption re-mints versions, so they must move
    // forward rather than jump back to the stored ones.
    engine
        .set_param("source", "value", JsonValue::from(7_i64), 10)
        .expect("valid");
    drive(&mut engine);
    let source_version_after_run = engine.output_version("source", "out").expect("version");
    assert_eq!(run_counts(&engine)["leaf"], leaf_runs + 1);
    engine
        .set_param("source", "value", JsonValue::from(2_i64), 20)
        .expect("valid");
    drive(&mut engine);
    assert_eq!(run_counts(&engine)["source"], source_runs + 1);
    // The adopted version cannot go back to the stored one, so the
    // downstream key changes and the leaf recomputes once more.
    assert_eq!(run_counts(&engine)["leaf"], leaf_runs + 2);
    let adopted = engine.output_version("source", "out").expect("version");
    assert!(
        adopted > source_version_after_run,
        "cache adoption must not rewind an output version: {adopted} <= {source_version_after_run}"
    );
    assert_eq!(engine.versions().peek("source", "out"), Some(adopted));
    assert!(engine.node("source").expect("runtime").cache_hits >= 1);

    // A reload is a fresh session: no cache entries and a rerun.
    let mut reloaded = GraphEngine::new(
        workflow,
        test_registry(),
        settings,
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    assert_eq!(reloaded.cache().len(), 0);
    drive(&mut reloaded);
    assert_eq!(run_counts(&reloaded)["source"], 1);
    assert_eq!(reloaded.cache().hits(), 0);
}

#[test]
fn cache_adoption_keeps_output_versions_monotonic() {
    // `a` and `b` are identical consumers, so they share a cache key.
    // Adoption must mint versions from the adopting node's own counters,
    // never reuse the producing node's (possibly older) versions.
    let mut workflow = Workflow::new("wf_adopt", "adopt");
    add_node(
        &mut workflow,
        "source",
        "test.source",
        &[("value", JsonValue::from(1_i64))],
    );
    for id in ["a", "b"] {
        add_node(
            &mut workflow,
            id,
            "test.add",
            &[("delta", JsonValue::from(1_i64))],
        );
        connect(&mut workflow, &format!("e_{id}"), "source", "out", id, "in");
    }
    let mut engine = GraphEngine::new(
        workflow,
        test_registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    drive(&mut engine);
    let a_before = engine.output_version("a", "out").expect("a version");
    let b_before = engine.output_version("b", "out").expect("b version");

    // Rerun both consumers so their per-node counters advance.
    engine
        .set_param("source", "value", JsonValue::from(9_i64), 10)
        .expect("valid param");
    drive(&mut engine);
    let a_after = engine.output_version("a", "out").expect("a version");
    let b_after = engine.output_version("b", "out").expect("b version");
    assert!(a_after > a_before);
    assert!(b_after > b_before);

    // Revert: the original entries are adopted. Every node's versions
    // must keep increasing instead of jumping back to the stored ones.
    engine
        .set_param("source", "value", JsonValue::from(1_i64), 20)
        .expect("valid param");
    drive(&mut engine);
    let a_adopted = engine.output_version("a", "out").expect("a version");
    let b_adopted = engine.output_version("b", "out").expect("b version");
    assert!(
        a_adopted > a_after,
        "a adopted a stale version: {a_adopted} <= {a_after}"
    );
    assert!(
        b_adopted > b_after,
        "b adopted a stale version: {b_adopted} <= {b_after}"
    );
    assert_eq!(engine.versions().peek("a", "out"), Some(a_adopted));
    assert_eq!(engine.versions().peek("b", "out"), Some(b_adopted));
}

#[test]
fn cache_invalidation_releases_entries_and_bytes() {
    let mut cache = SessionCache::new();
    let entry_a = CacheEntry::new(
        "ka".to_owned(),
        "a".to_owned(),
        BTreeMap::from([("out".to_owned(), JsonValue::from(1_i64))]),
        BTreeMap::from([("out".to_owned(), OutputVersion::new(1))]),
    )
    .expect("entry");
    let size_a = entry_a.size_bytes;
    cache.insert(entry_a);
    cache.insert(
        CacheEntry::new(
            "kb".to_owned(),
            "b".to_owned(),
            BTreeMap::from([("out".to_owned(), JsonValue::from(2_i64))]),
            BTreeMap::from([("out".to_owned(), OutputVersion::new(1))]),
        )
        .expect("entry"),
    );
    let total = cache.total_bytes();
    assert_eq!(cache.len(), 2);
    let removed = cache.invalidate("ka").expect("entry");
    assert_eq!(removed.size_bytes, size_a);
    assert_eq!(cache.total_bytes(), total - size_a);
    cache.invalidate_node("b");
    assert_eq!(cache.len(), 0);
    assert_eq!(cache.total_bytes(), 0);
    assert!(cache.invalidate("ka").is_none());
}

#[test]
fn failed_job_invalidates_its_cache_entry() {
    let mut workflow = Workflow::new("wf_invalidate", "invalidate");
    add_node(
        &mut workflow,
        "source",
        "test.source",
        &[("value", JsonValue::from(1_i64))],
    );
    let mut engine = GraphEngine::new(
        workflow,
        test_registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let job = engine.jobs().keys().next().cloned().expect("job");
    engine.complete_job(
        &job,
        BTreeMap::from([("out".to_owned(), JsonValue::from(1_i64))]),
        1,
        1,
    );
    assert_eq!(engine.cache().len(), 1);
    engine.force_rerun("source", 2);
    let job = engine.jobs().keys().next().cloned().expect("job");
    engine.fail_job(
        &job,
        EngineError::new(EngineErrorCode::NodeFailed, "boom"),
        3,
    );
    assert_eq!(
        engine.cache().len(),
        0,
        "a failed run must invalidate the entry it was producing"
    );
    assert_eq!(engine.cache().total_bytes(), 0);
}

#[test]
fn full_and_incremental_recomputation_agree() {
    let registry = test_registry();
    for case in 0..16_u64 {
        let (workflow, target, param, value) = random_workflow(0x5eed + case, 5);
        let settings = EngineSettings {
            seed: case,
            debounce_ms: 0,
            ..EngineSettings::default()
        };
        let mut engine = GraphEngine::new(
            workflow.clone(),
            registry.clone(),
            settings.clone(),
            &EngineOptions::default(),
            ScriptedBackend::new(),
            0,
        )
        .expect("valid random graph");
        drive(&mut engine);
        let runs_before = run_counts(&engine);
        let affected = descendants(&engine, &target);

        engine
            .set_param(&target, &param, value.clone(), 100)
            .expect("generated param is valid");
        drive(&mut engine);
        let incremental = output_snapshot(&engine);

        let mut modified = workflow;
        let node = modified
            .nodes
            .iter_mut()
            .find(|node| node.id.as_str() == target)
            .expect("target node");
        node.params.insert(param, value);
        let mut fresh = GraphEngine::new(
            modified,
            registry.clone(),
            settings,
            &EngineOptions::default(),
            ScriptedBackend::new(),
            0,
        )
        .expect("valid modified graph");
        drive(&mut fresh);
        assert_eq!(
            incremental,
            output_snapshot(&fresh),
            "case {case}: incremental outputs must equal a full recomputation"
        );

        let runs_after = run_counts(&engine);
        for (node_id, before) in runs_before {
            if node_id != target && !affected.contains(&node_id) {
                assert_eq!(
                    runs_after[&node_id], before,
                    "case {case}: unaffected node {node_id} must not rerun"
                );
            }
        }
    }
}

#[test]
fn scheduling_is_deterministic_by_level_then_id() {
    let build = || {
        let mut workflow = Workflow::new("wf_order", "order");
        add_node(&mut workflow, "zeta", "test.source", &[]);
        add_node(&mut workflow, "alpha", "test.source", &[]);
        add_node(&mut workflow, "m_child", "test.add", &[]);
        add_node(&mut workflow, "b_child", "test.add", &[]);
        connect(&mut workflow, "e0", "zeta", "out", "m_child", "in");
        connect(&mut workflow, "e1", "alpha", "out", "b_child", "in");
        workflow
    };
    let mut first = GraphEngine::new(
        build(),
        test_registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let mut second = GraphEngine::new(
        build(),
        test_registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    // Roots dispatch in id order within level 0.
    assert_eq!(
        first.dispatch_trace(),
        &["alpha".to_owned(), "zeta".to_owned()]
    );
    drive(&mut first);
    drive(&mut second);
    assert_eq!(first.dispatch_trace(), second.dispatch_trace());
    assert_eq!(
        first.order(),
        &[
            "alpha".to_owned(),
            "zeta".to_owned(),
            "b_child".to_owned(),
            "m_child".to_owned()
        ]
    );
}

#[test]
fn node_seeds_are_deterministic_and_isolated() {
    let build = || {
        let mut workflow = Workflow::new("wf_seed", "seed");
        add_node(&mut workflow, "a", "input.timeseries", &[]);
        add_node(&mut workflow, "b", "input.timeseries", &[]);
        workflow
    };
    let mut first = GraphEngine::new(
        build(),
        registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let mut second = GraphEngine::new(
        build(),
        registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let first_seeds: BTreeMap<String, u64> = first
        .jobs()
        .values()
        .map(|job| (job.node_id.clone(), job.seed))
        .collect();
    let second_seeds: BTreeMap<String, u64> = second
        .jobs()
        .values()
        .map(|job| (job.node_id.clone(), job.seed))
        .collect();
    assert_eq!(first_seeds, second_seeds);
    assert_ne!(first_seeds["a"], first_seeds["b"]);
    let _ = (&mut first, &mut second);
}

// ----------------------------------------------------------------------
// Branch isolation and the error port
// ----------------------------------------------------------------------

#[test]
fn error_isolation_blocks_only_the_failed_branch() {
    let mut workflow = Workflow::new("wf_branch", "branch");
    add_node(&mut workflow, "a", "input.timeseries", &[]);
    add_node(&mut workflow, "b", "input.timeseries", &[]);
    add_node(&mut workflow, "a_child", "output.table", &[]);
    connect(&mut workflow, "e0", "a", "series", "a_child", "table");
    let mut engine = GraphEngine::new(
        workflow,
        registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let jobs: BTreeMap<String, String> = engine
        .jobs()
        .iter()
        .map(|(job, record)| (record.node_id.clone(), job.clone()))
        .collect();
    engine.fail_job(
        &jobs["a"],
        EngineError::new(EngineErrorCode::NodeFailed, "boom"),
        5,
    );
    engine.complete_job(
        &jobs["b"],
        BTreeMap::from([("series".to_owned(), JsonValue::Bool(true))]),
        5,
        6,
    );
    assert_eq!(engine.node_state("a"), Some(NodeExecutionState::Error));
    assert_eq!(
        engine.node_state("a_child"),
        Some(NodeExecutionState::Blocked)
    );
    assert_eq!(engine.node_state("b"), Some(NodeExecutionState::Success));
    assert_eq!(engine.edge_state("e0"), Some(EdgeVisualState::Red));
}

#[test]
fn blocked_descendants_stay_blocked_while_upstream_is_in_error() {
    // A previously successful upstream keeps its outputs when a rerun
    // fails. Those old outputs must not make the failure look healthy.
    let mut workflow = Workflow::new("wf_error_retained", "retained error");
    add_node(
        &mut workflow,
        "a",
        "test.source",
        &[("value", JsonValue::from(1_i64))],
    );
    add_node(
        &mut workflow,
        "b",
        "test.add",
        &[("delta", JsonValue::from(1_i64))],
    );
    add_node(
        &mut workflow,
        "c",
        "test.add",
        &[("delta", JsonValue::from(1_i64))],
    );
    connect(&mut workflow, "e0", "a", "out", "b", "in");
    connect(&mut workflow, "e1", "b", "out", "c", "in");
    let mut engine = GraphEngine::new(
        workflow,
        test_registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    drive(&mut engine);
    assert_eq!(engine.node_state("c"), Some(NodeExecutionState::Success));

    engine.force_rerun("a", 100);
    let job = engine.jobs().keys().next().cloned().expect("a job");
    engine.fail_job(
        &job,
        EngineError::new(EngineErrorCode::NodeFailed, "boom"),
        101,
    );
    assert_eq!(engine.node_state("a"), Some(NodeExecutionState::Error));
    assert_eq!(engine.node_state("b"), Some(NodeExecutionState::Blocked));
    assert_eq!(engine.node_state("c"), Some(NodeExecutionState::Blocked));

    engine
        .set_param("b", "delta", JsonValue::from(5_i64), 102)
        .expect("valid param");
    assert_eq!(engine.node_state("a"), Some(NodeExecutionState::Error));
    assert_eq!(
        engine.node_state("b"),
        Some(NodeExecutionState::Blocked),
        "b must stay blocked while a is in error, despite a's retained outputs"
    );
    assert_eq!(
        engine.node_state("c"),
        Some(NodeExecutionState::Blocked),
        "c must not be revived through a blocked upstream"
    );
}

#[test]
fn error_output_port_routes_a_handler_branch() {
    let mut workflow = Workflow::new("wf_error_port", "error port");
    add_node(&mut workflow, "fallible", "test.fallible", &[]);
    add_node(&mut workflow, "normal_child", "test.add", &[]);
    add_node(&mut workflow, "handler", "test.handler", &[]);
    connect(&mut workflow, "e0", "fallible", "out", "normal_child", "in");
    connect(&mut workflow, "e1", "fallible", "error", "handler", "in");
    let mut engine = GraphEngine::new(
        workflow,
        test_registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let job = engine.jobs().keys().next().cloned().expect("fallible job");
    engine.fail_job(
        &job,
        EngineError::new(EngineErrorCode::NodeFailed, "boom"),
        1,
    );
    // The normal branch is blocked; the error handler received the
    // payload and runs.
    assert_eq!(
        engine.node_state("normal_child"),
        Some(NodeExecutionState::Blocked)
    );
    assert_eq!(
        engine.node_state("handler"),
        Some(NodeExecutionState::Running)
    );
    assert!(engine.output_value("fallible", "error").is_some());
    assert!(engine.output_version("fallible", "error").is_some());
    let handler_job = engine
        .jobs()
        .iter()
        .find(|(_, record)| record.node_id == "handler")
        .map(|(job, _)| job.clone())
        .expect("handler job");
    engine.complete_job(
        &handler_job,
        BTreeMap::from([("out".to_owned(), JsonValue::from(1_i64))]),
        1,
        2,
    );
    assert_eq!(
        engine.node_state("handler"),
        Some(NodeExecutionState::Success)
    );
}

#[test]
fn only_a_typed_error_port_is_the_failure_channel() {
    let build = || {
        let mut workflow = Workflow::new("wf_typed_error", "typed error");
        add_node(&mut workflow, "node", "test.fake_error", &[]);
        add_node(&mut workflow, "child", "test.add", &[]);
        connect(&mut workflow, "e0", "node", "out", "child", "in");
        workflow
    };
    // Failure: a Number port named `error` must not receive an
    // ErrorPayload, and its normal descendants are blocked.
    let mut engine = GraphEngine::new(
        build(),
        test_registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let job = engine.jobs().keys().next().cloned().expect("job");
    engine.fail_job(
        &job,
        EngineError::new(EngineErrorCode::NodeFailed, "boom"),
        1,
    );
    assert_eq!(engine.node_state("node"), Some(NodeExecutionState::Error));
    assert!(
        engine.output_value("node", "error").is_none(),
        "a port named error with another type is an ordinary output"
    );
    assert_eq!(
        engine.node_state("child"),
        Some(NodeExecutionState::Blocked)
    );

    // Success: the same port is an ordinary required output, so a
    // result without it is rejected.
    let mut engine = GraphEngine::new(
        build(),
        test_registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let job = engine.jobs().keys().next().cloned().expect("job");
    engine.complete_job(
        &job,
        BTreeMap::from([("out".to_owned(), JsonValue::from(1_i64))]),
        1,
        1,
    );
    assert_eq!(engine.node_state("node"), Some(NodeExecutionState::Error));
    assert!(engine
        .node("node")
        .expect("runtime")
        .error
        .as_ref()
        .is_some_and(|error| error.message.contains("missing output ports")));
}

// ----------------------------------------------------------------------
// Cache, logs, and versions
// ----------------------------------------------------------------------

#[test]
fn cache_key_formula_is_pinned() {
    let params = BTreeMap::from([
        ("order".to_owned(), JsonValue::from(2_i64)),
        ("window".to_owned(), JsonValue::from(10_i64)),
    ]);
    let ports = vec![
        InputPortRef::new("b", "out", OutputVersion::new(3)),
        InputPortRef::new("a", "series", OutputVersion::new(1)),
    ];
    let key = cache_key("0.1.0", "transform.difference", 1, &params, &ports).expect("key");
    // The exact shared contract, pinned to the literal digest of
    // `0.1.0:transform.difference@1:{"order":2,"window":10}:a:series:v1,b:out:v3`.
    // Any change to separators, ordering, or params encoding breaks this.
    assert_eq!(
        key,
        "035147007ff1f1c128d6679567af96707307283594c7cd6ea804a1b2e8549ab8"
    );
    assert_eq!(key.len(), 64);
    assert!(key
        .bytes()
        .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()));
    // Same inputs in a different order produce the same key.
    let reordered = vec![ports[1].clone(), ports[0].clone()];
    assert_eq!(
        cache_key("0.1.0", "transform.difference", 1, &params, &reordered).expect("key"),
        key
    );
    // Version, type, params, and port versions all participate.
    assert_ne!(
        cache_key("0.1.0", "transform.difference", 2, &params, &ports).expect("key"),
        key
    );
    assert_ne!(
        cache_key("0.1.1", "transform.difference", 1, &params, &ports).expect("key"),
        key
    );
    let mut changed = params.clone();
    changed.insert("order".to_owned(), JsonValue::from(3_i64));
    assert_ne!(
        cache_key("0.1.0", "transform.difference", 1, &changed, &ports).expect("key"),
        key
    );
    let mut changed_port = ports.clone();
    changed_port[0] = InputPortRef::new("b", "out", OutputVersion::new(4));
    assert_ne!(
        cache_key("0.1.0", "transform.difference", 1, &params, &changed_port).expect("key"),
        key
    );
}

#[test]
fn version_store_is_monotonic_per_node_and_port() {
    let mut versions = VersionStore::new();
    let first = versions.next("n1", "out");
    let second = versions.next("n1", "out");
    assert_eq!(first.to_string(), "v1");
    assert_eq!(second.to_string(), "v2");
    assert_eq!(versions.next("n1", "other"), OutputVersion::new(1));
    assert_eq!(versions.next("n2", "out"), OutputVersion::new(1));
    assert_eq!(versions.peek("n1", "out"), Some(second));
    // Observing an adopted version moves the counter forward, never
    // backwards.
    assert_eq!(
        versions.observe("n1", "out", OutputVersion::new(5)),
        OutputVersion::new(5)
    );
    assert_eq!(versions.next("n1", "out"), OutputVersion::new(6));
    assert_eq!(
        versions.observe("n1", "out", OutputVersion::new(2)),
        OutputVersion::new(6)
    );
    assert_eq!(versions.next("n1", "out"), OutputVersion::new(7));
}

#[test]
fn session_cache_reports_corruption_instead_of_a_silent_hit() {
    let mut cache = SessionCache::new();
    let entry = CacheEntry::new(
        "key".to_owned(),
        "node".to_owned(),
        BTreeMap::from([("out".to_owned(), JsonValue::from(1_i64))]),
        BTreeMap::from([("out".to_owned(), OutputVersion::new(1))]),
    )
    .expect("entry");
    cache.insert(entry);
    assert!(cache.lookup("key").expect("hit").is_some());
    assert!(cache.total_bytes() > 0);
    // Corrupt the stored key: lookup must reject, not return the entry.
    if let Some(entry) = cache.stored_entry_mut("key") {
        entry.cache_key = "other".to_owned();
    }
    let error = cache.lookup("key").expect_err("corrupt entry");
    assert_eq!(error.code, EngineErrorCode::CacheInvalid);
    assert_eq!(cache.len(), 0);
    assert_eq!(
        cache.total_bytes(),
        0,
        "removing a corrupt entry must release its byte accounting"
    );
}

#[test]
fn logs_are_ring_buffered_by_lines_and_bytes() {
    let mut logs = NodeLogs::new();
    for index in 0..250_i64 {
        logs.push(index, LogLevel::Info, &format!("line {index}"));
    }
    assert_eq!(logs.len(), MAX_LOG_LINES);
    assert_eq!(logs.dropped(), 50);
    assert_eq!(logs.lines().front().map(|line| line.timestamp_ms), Some(50));
    assert_eq!(logs.lines().back().map(|line| line.timestamp_ms), Some(249));
    assert!(logs.bytes() <= MAX_LOG_BYTES);

    let mut huge = NodeLogs::new();
    huge.push(1, LogLevel::Warn, &"x".repeat(MAX_LOG_BYTES * 2));
    assert!(huge.bytes() <= MAX_LOG_BYTES);
    assert!(huge.lines().front().expect("line").message.ends_with("..."));
    assert_eq!(huge.lines().front().expect("line").level, LogLevel::Warn);

    let mut enumerated = NodeLogs::new();
    for level in LogLevel::ALL {
        enumerated.push(1, level, level.name());
    }
    assert_eq!(
        enumerated
            .lines()
            .iter()
            .map(|line| line.level)
            .collect::<Vec<_>>(),
        LogLevel::ALL.to_vec()
    );
}

#[test]
fn engine_logs_lifecycle_with_levels_and_timings() {
    let mut workflow = Workflow::new("wf_logs", "logs");
    add_node(&mut workflow, "input", "input.timeseries", &[]);
    let mut engine = GraphEngine::new(
        workflow,
        registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let job = engine.jobs().keys().next().cloned().expect("job");
    engine.complete_job(
        &job,
        BTreeMap::from([("series".to_owned(), JsonValue::from(1_i64))]),
        7,
        9,
    );
    let logs = engine.logs("input").expect("logs");
    assert!(logs.lines().iter().any(|line| line.level == LogLevel::Info));
    let runtime = engine.node("input").expect("runtime");
    assert_eq!(runtime.timings.duration_ms, 7);
    assert_eq!(runtime.timings.finished_at_ms, Some(9));
    assert!(runtime.timings.queued_at_ms.is_some());
}

#[test]
fn timings_are_reset_for_each_run_and_on_failure() {
    let mut workflow = Workflow::new("wf_timings", "timings");
    add_node(&mut workflow, "source", "test.source", &[]);
    let mut engine = GraphEngine::new(
        workflow,
        test_registry(),
        EngineSettings::default(),
        &EngineOptions::default(),
        ScriptedBackend::new(),
        0,
    )
    .expect("valid graph");
    let job = engine.jobs().keys().next().cloned().expect("job");
    engine.complete_job(
        &job,
        BTreeMap::from([("out".to_owned(), JsonValue::from(1_i64))]),
        111,
        10,
    );
    assert_eq!(
        engine.node("source").expect("runtime").timings.duration_ms,
        111
    );

    // A second run starts from clean timings, not from the first run's.
    engine.force_rerun("source", 20);
    let timings = &engine.node("source").expect("runtime").timings;
    assert_eq!(timings.queued_at_ms, Some(20));
    assert_eq!(timings.duration_ms, 0);
    assert_eq!(timings.finished_at_ms, None);
    assert_eq!(timings.started_at_ms, None);
    assert_eq!(timings.queue_delay_ms, 0);
    assert_eq!(timings.worker_transfer_bytes, 0);

    let job = engine.jobs().keys().next().cloned().expect("job");
    engine.fail_job(
        &job,
        EngineError::new(EngineErrorCode::NodeFailed, "boom"),
        30,
    );
    let timings = &engine.node("source").expect("runtime").timings;
    assert_eq!(timings.finished_at_ms, Some(30));
    assert_eq!(
        timings.duration_ms, 0,
        "a failed run must not report the previous success's duration"
    );
    assert_eq!(
        timings.worker_transfer_bytes, 0,
        "a failed run must not report the previous success's transfer bytes"
    );
}

// ----------------------------------------------------------------------
// Worker pool
// ----------------------------------------------------------------------

fn sample_job(job_id: &str, node_id: &str, budget: Option<u64>) -> WorkerJob {
    WorkerJob {
        job_id: job_id.to_owned(),
        node_id: node_id.to_owned(),
        node_type: "test.source".to_owned(),
        type_version: 1,
        params: BTreeMap::new(),
        inputs: BTreeMap::new(),
        settings: EngineSettings::default(),
        seed: 1,
        transfer: Vec::new(),
        budget,
    }
}

fn pool_config(max_workers: usize) -> WorkerPoolConfig {
    WorkerPoolConfig {
        max_workers,
        work_budget: None,
        recycle_after_jobs: 0,
    }
}

#[test]
fn worker_transfer_list_carries_every_codec_buffer() {
    let table = ColumnarTable::new(
        JsonValue::Object(BTreeMap::new()),
        vec![
            Column::new("value", ColumnData::I64(vec![Some(1), None, Some(3)])).expect("column"),
            Column::new(
                "label",
                ColumnData::Utf8(vec![Some("a".to_owned()), None, Some("c".to_owned())]),
            )
            .expect("column"),
        ],
    )
    .expect("table");
    let encoded = encode_table(&table).expect("encode");
    let payload = encoded.to_bytes();
    let buffers = encoded_transfer_buffers(encoded);
    let mut job = sample_job("job_1", "n1", None);
    job.transfer = buffers.clone();
    assert_eq!(job.transfer_bytes(), payload.len());
    assert_eq!(job.transfer_list().len(), buffers.len());
    // Reassembly on the worker side decodes to the original table.
    let received = EncodedTable::from_buffers(job.transfer.clone());
    assert_eq!(received.decode().expect("decode"), table);

    // The pool posts the buffers as the transfer list and drops its
    // own copies afterwards.
    let mut pool = WorkerPool::new(ScriptedBackend::new(), pool_config(1)).expect("pool");
    assert_eq!(pool.submit(job).expect("submit"), JobStatus::Running);
    let posted = pool.backend().posts().last().expect("posted");
    assert_eq!(posted.transfer, buffers);
    assert_eq!(
        posted.transfer.iter().map(Vec::len).sum::<usize>(),
        payload.len()
    );
    assert_eq!(
        pool.stats().transfer_bytes,
        u64::try_from(payload.len()).expect("fits")
    );
}

#[test]
fn worker_budget_cancels_and_respawns() {
    let mut pool = WorkerPool::new(ScriptedBackend::new(), pool_config(1)).expect("pool");
    assert_eq!(
        pool.submit(sample_job("job_1", "n1", Some(10)))
            .expect("submit"),
        JobStatus::Running
    );
    pool.charge_work("job_1", 4).expect("within budget");
    assert_eq!(pool.work_used("job_1"), Some(4));
    let error = pool.charge_work("job_1", 7).expect_err("over budget");
    assert_eq!(error.code, EngineErrorCode::BudgetExceeded);
    assert_eq!(pool.backend().terminates(), 1);
    assert_eq!(pool.backend().spawns(), 2);
    let events = pool.drain_events();
    assert!(events.iter().any(|event| matches!(
        event,
        PoolEvent::Failed { error, .. } if error.code == EngineErrorCode::BudgetExceeded
    )));
}

#[test]
fn worker_cancel_terminates_and_respawns_then_reuses_capacity() {
    let mut pool = WorkerPool::new(ScriptedBackend::new(), pool_config(1)).expect("pool");
    pool.submit(sample_job("job_1", "n1", None))
        .expect("submit");
    assert!(pool.cancel("job_1"));
    assert_eq!(pool.backend().terminates(), 1);
    assert_eq!(pool.backend().spawns(), 2);
    let events = pool.drain_events();
    assert!(events
        .iter()
        .any(|event| matches!(event, PoolEvent::Cancelled { .. })));
    // The replacement worker accepts the next job.
    assert_eq!(
        pool.submit(sample_job("job_2", "n2", None))
            .expect("submit"),
        JobStatus::Running
    );
    assert_eq!(pool.running_count(), 1);
}

#[test]
fn worker_memory_is_recycled_after_its_job_quota() {
    let config = WorkerPoolConfig {
        max_workers: 1,
        work_budget: None,
        recycle_after_jobs: 1,
    };
    let mut pool = WorkerPool::new(ScriptedBackend::new(), config).expect("pool");
    pool.submit(sample_job("job_1", "n1", None))
        .expect("submit");
    let handle = pool.backend().last_handle().expect("handle");
    pool.backend_mut().push(
        handle,
        WorkerMessage::Result {
            job_id: "job_1".to_owned(),
            outputs: BTreeMap::new(),
            duration_ms: 2,
            warnings: vec![NodeWarning {
                code: "W".to_owned(),
                message: "w".to_owned(),
            }],
            output_version_id: "v1".to_owned(),
        },
    );
    pool.poll();
    assert_eq!(pool.stats().recycled, 1);
    assert_eq!(pool.backend().terminates(), 1);
    assert_eq!(pool.backend().spawns(), 2);
    let events = pool.drain_events();
    assert!(events.iter().any(|event| matches!(
        event,
        PoolEvent::Completed { warnings, .. } if warnings.len() == 1
    )));
}

#[test]
fn worker_respawns_after_a_crash_but_not_after_a_node_error() {
    // Crash: terminate + respawn.
    let mut pool = WorkerPool::new(ScriptedBackend::new(), pool_config(1)).expect("pool");
    pool.submit(sample_job("job_1", "n1", None))
        .expect("submit");
    let handle = pool.backend().last_handle().expect("handle");
    pool.backend_mut().push(
        handle,
        WorkerMessage::Error {
            job_id: "job_1".to_owned(),
            code: "WORKER_CRASHED".to_owned(),
            message: "worker died".to_owned(),
            details: None,
        },
    );
    pool.poll();
    assert_eq!(pool.backend().terminates(), 1);
    assert_eq!(pool.backend().spawns(), 2);

    // Node error: the worker stays alive.
    let mut pool = WorkerPool::new(ScriptedBackend::new(), pool_config(1)).expect("pool");
    pool.submit(sample_job("job_2", "n2", None))
        .expect("submit");
    let handle = pool.backend().last_handle().expect("handle");
    pool.backend_mut().push(
        handle,
        WorkerMessage::Error {
            job_id: "job_2".to_owned(),
            code: "NODE_FAILED".to_owned(),
            message: "boom".to_owned(),
            details: None,
        },
    );
    pool.poll();
    assert_eq!(pool.backend().terminates(), 0);
    assert_eq!(pool.backend().spawns(), 1);
    assert_eq!(pool.stats().failed, 1);
}

#[test]
fn worker_queue_is_fifo_and_one_job_per_node() {
    let mut pool = WorkerPool::new(ScriptedBackend::new(), pool_config(1)).expect("pool");
    pool.submit(sample_job("job_1", "n1", None))
        .expect("submit");
    let error = pool
        .submit(sample_job("job_1b", "n1", None))
        .expect_err("one in-flight job per node");
    assert_eq!(error.code, EngineErrorCode::NodeFailed);
    assert_eq!(
        pool.submit(sample_job("job_2", "n2", None))
            .expect("submit"),
        JobStatus::Queued
    );
    assert_eq!(pool.queued_count(), 1);
    let handle = pool.backend().last_handle().expect("handle");
    pool.backend_mut().push(
        handle,
        WorkerMessage::Result {
            job_id: "job_1".to_owned(),
            outputs: BTreeMap::new(),
            duration_ms: 1,
            warnings: Vec::new(),
            output_version_id: String::new(),
        },
    );
    pool.poll();
    assert_eq!(pool.running_count(), 1);
    assert!(pool.active_job_for("n2").is_some());
    assert_eq!(pool.stats().completed, 1);
}

#[test]
fn pause_stops_pool_queued_jobs_until_resume() {
    let mut pool = WorkerPool::new(ScriptedBackend::new(), pool_config(1)).expect("pool");
    assert_eq!(
        pool.submit(sample_job("job_1", "n1", None))
            .expect("submit"),
        JobStatus::Running
    );
    assert_eq!(
        pool.submit(sample_job("job_2", "n2", None))
            .expect("submit"),
        JobStatus::Queued
    );
    pool.set_paused(true);
    assert!(pool.is_paused());
    // Finishing the running job frees the only slot, but Pause must keep
    // the already-queued job from starting.
    let handle = pool.backend().last_handle().expect("handle");
    pool.backend_mut().push(
        handle,
        WorkerMessage::Result {
            job_id: "job_1".to_owned(),
            outputs: BTreeMap::new(),
            duration_ms: 1,
            warnings: Vec::new(),
            output_version_id: String::new(),
        },
    );
    pool.poll();
    assert_eq!(pool.running_count(), 0, "pause must hold queued jobs");
    assert_eq!(pool.queued_count(), 1);
    assert_eq!(pool.stats().completed, 1);

    pool.set_paused(false);
    assert_eq!(pool.running_count(), 1, "resume starts the held job");
    assert_eq!(pool.queued_count(), 0);
    let events = pool.drain_events();
    assert!(events.iter().any(|event| matches!(
        event,
        PoolEvent::Started { job_id, .. } if job_id == "job_2"
    )));
}

#[test]
fn worker_progress_and_logs_become_events() {
    let mut pool = WorkerPool::new(ScriptedBackend::new(), pool_config(1)).expect("pool");
    pool.submit(sample_job("job_1", "n1", None))
        .expect("submit");
    let handle = pool.backend().last_handle().expect("handle");
    pool.backend_mut().push(
        handle,
        WorkerMessage::Progress {
            job_id: "job_1".to_owned(),
            percent: 50.0,
            message: Some("half".to_owned()),
        },
    );
    pool.backend_mut().push(
        handle,
        WorkerMessage::Log {
            job_id: "job_1".to_owned(),
            level: LogLevel::Warn,
            message: "careful".to_owned(),
            timestamp: "123".to_owned(),
        },
    );
    pool.poll();
    let events = pool.drain_events();
    assert!(events.iter().any(|event| matches!(
        event,
        PoolEvent::Progress { percent, .. } if *percent == 50.0
    )));
    assert!(events.iter().any(|event| matches!(
        event,
        PoolEvent::Log { level: LogLevel::Warn, message, .. } if message == "careful"
    )));
}

#[test]
fn worker_rejects_messages_for_another_job() {
    let mut pool = WorkerPool::new(ScriptedBackend::new(), pool_config(1)).expect("pool");
    pool.submit(sample_job("job_1", "n1", None))
        .expect("submit");
    let handle = pool.backend().last_handle().expect("handle");
    pool.backend_mut().push(
        handle,
        WorkerMessage::Result {
            job_id: "job_other".to_owned(),
            outputs: BTreeMap::new(),
            duration_ms: 1,
            warnings: Vec::new(),
            output_version_id: String::new(),
        },
    );
    pool.poll();
    assert_eq!(
        pool.stats().completed,
        0,
        "a foreign result must not complete job_1"
    );
    assert_eq!(pool.stats().failed, 1);
    assert_eq!(pool.backend().terminates(), 1);
    assert_eq!(pool.backend().spawns(), 2);
    let events = pool.drain_events();
    assert!(events.iter().any(|event| matches!(
        event,
        PoolEvent::Failed { job_id, error, .. }
            if job_id == "job_1" && error.code == EngineErrorCode::WorkerCrashed
    )));
    assert!(!events
        .iter()
        .any(|event| matches!(event, PoolEvent::Completed { .. })));
}

#[test]
fn worker_respawns_a_dead_idle_slot_before_the_next_job() {
    let mut pool = WorkerPool::new(ScriptedBackend::new(), pool_config(1)).expect("pool");
    pool.submit(sample_job("job_1", "n1", None))
        .expect("submit");
    let handle = pool.backend().last_handle().expect("handle");
    pool.backend_mut().push(
        handle,
        WorkerMessage::Result {
            job_id: "job_1".to_owned(),
            outputs: BTreeMap::new(),
            duration_ms: 1,
            warnings: Vec::new(),
            output_version_id: String::new(),
        },
    );
    pool.poll();
    assert_eq!(pool.running_count(), 0);
    // The worker dies while idle.
    pool.backend_mut().terminate(&handle);
    assert!(!pool.backend().is_alive_handle(handle));
    assert_eq!(
        pool.submit(sample_job("job_2", "n2", None))
            .expect("submit"),
        JobStatus::Running,
        "the dead idle slot must be respawned, not reused"
    );
    assert_eq!(pool.running_count(), 1);
    assert_eq!(pool.stats().failed, 0);
}

#[test]
fn worker_submit_reports_a_post_failure() {
    let mut pool = WorkerPool::new(ScriptedBackend::new(), pool_config(1)).expect("pool");
    pool.backend_mut().fail_next_post();
    let error = pool
        .submit(sample_job("job_1", "n1", None))
        .expect_err("a job that could not be posted is not queued");
    assert_eq!(error.code, EngineErrorCode::WorkerCrashed);
    assert_eq!(pool.running_count(), 0);
    assert_eq!(pool.queued_count(), 0);
    assert_eq!(pool.stats().failed, 1);
    let events = pool.drain_events();
    assert!(events
        .iter()
        .any(|event| matches!(event, PoolEvent::Failed { .. })));
}

#[test]
fn worker_discards_a_late_message_from_a_finished_job() {
    let mut pool = WorkerPool::new(ScriptedBackend::new(), pool_config(1)).expect("pool");
    pool.submit(sample_job("job_1", "n1", None))
        .expect("submit");
    let handle = pool.backend().last_handle().expect("handle");
    pool.backend_mut().push(
        handle,
        WorkerMessage::Result {
            job_id: "job_1".to_owned(),
            outputs: BTreeMap::new(),
            duration_ms: 1,
            warnings: Vec::new(),
            output_version_id: String::new(),
        },
    );
    pool.poll();
    assert_eq!(pool.stats().completed, 1);

    // A post-terminal log for the finished job arrives while the worker
    // is idle and is still in its inbox when the next job is handed over.
    pool.backend_mut().push(
        handle,
        WorkerMessage::Log {
            job_id: "job_1".to_owned(),
            level: LogLevel::Info,
            message: "late".to_owned(),
            timestamp: "2".to_owned(),
        },
    );
    assert_eq!(
        pool.submit(sample_job("job_2", "n2", None))
            .expect("submit"),
        JobStatus::Running
    );
    pool.poll();
    assert_eq!(
        pool.stats().failed,
        0,
        "a late message from a finished job must not fail the next job"
    );
    assert_eq!(
        pool.backend().terminates(),
        0,
        "a healthy worker must not be terminated"
    );
    assert!(pool.active_job_for("n2").is_some());
    assert_eq!(pool.running_count(), 1);
}
