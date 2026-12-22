//! Stable machine-readable engine error codes.
//!
//! Like [`crate::workflow::error::WorkflowError`] the codes are a
//! compatibility surface: one code per meaning, never reused or
//! renamed. The engine renders `[CODE] message` so a UI can show the
//! message while a test or log can match the code.

use std::collections::BTreeMap;
use std::fmt;

use crate::workflow::json::JsonValue;

/// Exact engine error codes from the engine contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum EngineErrorCode {
    /// The graph is not acyclic.
    CycleDetected,
    /// A node's execution failed.
    NodeFailed,
    /// A worker crashed, died, or violated the protocol.
    WorkerCrashed,
    /// A job was cancelled (by the user or by supersession).
    WorkerCancelled,
    /// A node exceeded its work budget.
    BudgetExceeded,
    /// A cache entry is malformed or was produced for a different key.
    CacheInvalid,
    /// An edge connects incompatible port types.
    PortIncompatible,
    /// A node cannot run because an upstream node failed or is blocked.
    UpstreamBlocked,
    /// The engine is paused, so no new job may start.
    Paused,
}

impl EngineErrorCode {
    /// Every code, in declaration order.
    pub(crate) const ALL: [Self; 9] = [
        Self::CycleDetected,
        Self::NodeFailed,
        Self::WorkerCrashed,
        Self::WorkerCancelled,
        Self::BudgetExceeded,
        Self::CacheInvalid,
        Self::PortIncompatible,
        Self::UpstreamBlocked,
        Self::Paused,
    ];

    /// Stable wire name.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::CycleDetected => "CYCLE_DETECTED",
            Self::NodeFailed => "NODE_FAILED",
            Self::WorkerCrashed => "WORKER_CRASHED",
            Self::WorkerCancelled => "WORKER_CANCELLED",
            Self::BudgetExceeded => "BUDGET_EXCEEDED",
            Self::CacheInvalid => "CACHE_INVALID",
            Self::PortIncompatible => "PORT_INCOMPATIBLE",
            Self::UpstreamBlocked => "UPSTREAM_BLOCKED",
            Self::Paused => "PAUSED",
        }
    }

    /// Parse a stable wire name.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|code| code.name() == name)
    }
}

impl fmt::Display for EngineErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One engine error: a stable code, a human message, and optional
/// structured details (node id, job id, worker generation, ...).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EngineError {
    /// Machine-readable code.
    pub(crate) code: EngineErrorCode,
    /// Human-readable explanation.
    pub(crate) message: String,
    /// Extra structured context for diagnostics.
    pub(crate) details: BTreeMap<String, JsonValue>,
}

impl EngineError {
    /// Construct without details.
    pub(crate) fn new(code: EngineErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            details: BTreeMap::new(),
        }
    }

    /// Construct with one detail entry.
    pub(crate) fn with_detail(
        code: EngineErrorCode,
        message: impl Into<String>,
        key: impl Into<String>,
        value: JsonValue,
    ) -> Self {
        let mut error = Self::new(code, message);
        error.details.insert(key.into(), value);
        error
    }

    /// Add a detail entry.
    pub(crate) fn detail(mut self, key: impl Into<String>, value: JsonValue) -> Self {
        self.details.insert(key.into(), value);
        self
    }

    /// Stable `[CODE] message` rendering.
    pub(crate) fn render(&self) -> String {
        format!("[{}] {}", self.code.name(), self.message)
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code.name(), self.message)
    }
}

impl std::error::Error for EngineError {}
