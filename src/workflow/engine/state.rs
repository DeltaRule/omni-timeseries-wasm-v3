//! Node execution states and the edge colour truth table.
//!
//! Node states are exactly
//! `unconfigured | ready | queued | running | success | error | blocked | stale`.
//!
//! Edge colours are exactly `grey | red | blue | amber | green`, resolved
//! with the documented priority `red > blue > amber > green > grey`:
//!
//! * `grey`: unconnected edge or unconfigured endpoint;
//! * `red`: type-incompatible connection, cycle, or an upstream node in
//!   `error`/`blocked`;
//! * `blue`: source or target is `queued` or `running`;
//! * `amber`: source succeeded but its output is stale, or the target
//!   is waiting on a stale/queued upstream;
//! * `green`: the source finished successfully with fresh output. Green
//!   is only ever the source's successful completion, never merely a
//!   compatible connection.

/// Per-node execution state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum NodeExecutionState {
    /// Missing configuration (for example an unconnected required input).
    Unconfigured,
    /// Inputs are available and the node may be scheduled.
    Ready,
    /// A job is waiting (pool queue, debounce window, or global pause).
    Queued,
    /// A worker is executing the node.
    Running,
    /// The last run finished successfully.
    Success,
    /// The last run failed.
    Error,
    /// An upstream dependency failed or is blocked.
    Blocked,
    /// A previous success whose upstream inputs changed.
    Stale,
}

impl NodeExecutionState {
    /// Every state, in declaration order.
    pub(crate) const ALL: [Self; 8] = [
        Self::Unconfigured,
        Self::Ready,
        Self::Queued,
        Self::Running,
        Self::Success,
        Self::Error,
        Self::Blocked,
        Self::Stale,
    ];

    /// Canonical wire name.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Unconfigured => "unconfigured",
            Self::Ready => "ready",
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Success => "success",
            Self::Error => "error",
            Self::Blocked => "blocked",
            Self::Stale => "stale",
        }
    }

    /// Parse a canonical wire name.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|state| state.name() == name)
    }

    /// Whether the state means a job is currently active.
    pub(crate) const fn is_active(self) -> bool {
        matches!(self, Self::Queued | Self::Running)
    }

    /// Whether the state is terminal for one run.
    pub(crate) const fn is_terminal(self) -> bool {
        matches!(self, Self::Success | Self::Error | Self::Blocked)
    }
}

/// Visual state of one edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum EdgeVisualState {
    /// Unconnected or unconfigured endpoint.
    Grey,
    /// Incompatible types, cycle, or upstream error/blocked.
    Red,
    /// Source or target queued/running.
    Blue,
    /// Stale source output, or target waiting on stale/queued upstream.
    Amber,
    /// Source finished successfully with fresh output.
    Green,
}

impl EdgeVisualState {
    /// Every colour, in priority order (highest first).
    pub(crate) const ALL: [Self; 5] = [Self::Red, Self::Blue, Self::Amber, Self::Green, Self::Grey];

    /// Canonical wire name.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Grey => "grey",
            Self::Red => "red",
            Self::Blue => "blue",
            Self::Amber => "amber",
            Self::Green => "green",
        }
    }

    /// Parse a canonical wire name.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|state| state.name() == name)
    }
}

/// Everything the truth table needs to know about one edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EdgeConditions {
    /// An actual connection exists between the two endpoints.
    pub(crate) connected: bool,
    /// Both endpoint nodes have a usable configuration.
    pub(crate) endpoints_configured: bool,
    /// The source port type is accepted by the target port type.
    pub(crate) type_compatible: bool,
    /// The edge participates in a detected cycle.
    pub(crate) cycle: bool,
    /// Upstream node state.
    pub(crate) source: NodeExecutionState,
    /// Downstream node state.
    pub(crate) target: NodeExecutionState,
    /// The source is `success` but its output is stale.
    pub(crate) source_output_stale: bool,
    /// The target is waiting for a stale/queued upstream.
    pub(crate) target_waiting_on_upstream: bool,
}

impl EdgeConditions {
    /// A connected, configured, compatible, idle edge between two
    /// states.
    pub(crate) const fn new(source: NodeExecutionState, target: NodeExecutionState) -> Self {
        Self {
            connected: true,
            endpoints_configured: true,
            type_compatible: true,
            cycle: false,
            source,
            target,
            source_output_stale: false,
            target_waiting_on_upstream: false,
        }
    }
}

/// Resolve the exact edge colour truth table.
///
/// Priority is `red > blue > amber > green > grey`. Grey is the
/// fallback for an unconnected edge or an unconfigured endpoint;
/// red/blue/amber/green only describe a real connection.
pub(crate) fn edge_visual_state(conditions: EdgeConditions) -> EdgeVisualState {
    let red = conditions.cycle
        || (conditions.connected && !conditions.type_compatible)
        || matches!(
            conditions.source,
            NodeExecutionState::Error | NodeExecutionState::Blocked
        );
    if red {
        return EdgeVisualState::Red;
    }
    if !conditions.connected
        || !conditions.endpoints_configured
        || conditions.source == NodeExecutionState::Unconfigured
        || conditions.target == NodeExecutionState::Unconfigured
    {
        return EdgeVisualState::Grey;
    }
    if matches!(
        conditions.source,
        NodeExecutionState::Queued | NodeExecutionState::Running
    ) || matches!(
        conditions.target,
        NodeExecutionState::Queued | NodeExecutionState::Running
    ) {
        return EdgeVisualState::Blue;
    }
    if (conditions.source == NodeExecutionState::Success && conditions.source_output_stale)
        || conditions.target_waiting_on_upstream
    {
        return EdgeVisualState::Amber;
    }
    if conditions.source == NodeExecutionState::Success && !conditions.source_output_stale {
        return EdgeVisualState::Green;
    }
    EdgeVisualState::Grey
}
