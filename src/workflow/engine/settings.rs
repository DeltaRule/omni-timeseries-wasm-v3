//! Engine settings and their documented defaults.
//!
//! The defaults are part of the engine contract: timezone `UTC`, seed
//! `42`, two workers, a 300 ms debounce, 2000 preview points, no global
//! work budget, the system theme, and motion enabled. A caller overrides
//! only what it needs; [`EngineSettings::validate`] rejects values that
//! would make the engine nondeterministic or unable to run (zero
//! workers, an empty timezone, a zero preview budget).

use super::error::{EngineError, EngineErrorCode};

/// UI theme preference carried with the settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum Theme {
    /// Follow the operating system.
    #[default]
    System,
    /// Force the light theme.
    Light,
    /// Force the dark theme.
    Dark,
}

impl Theme {
    /// Canonical wire name.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Light => "light",
            Self::Dark => "dark",
        }
    }

    /// Parse a canonical wire name.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        [Self::System, Self::Light, Self::Dark]
            .into_iter()
            .find(|theme| theme.name() == name)
    }
}

/// Everything that influences a run but is not part of the workflow
/// document itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EngineSettings {
    /// IANA timezone name used for calendar-facing UI text.
    pub(crate) timezone: String,
    /// Master seed; node seeds are derived from it, never random.
    pub(crate) seed: u64,
    /// Upper bound on concurrently running workers.
    pub(crate) max_workers: usize,
    /// Debounce window for heavy nodes, in milliseconds.
    pub(crate) debounce_ms: u64,
    /// Maximum preview points per series.
    pub(crate) preview_max_points: usize,
    /// Optional global work budget; a node's own budget may be lower.
    pub(crate) work_budget: Option<u64>,
    /// Theme preference.
    pub(crate) theme: Theme,
    /// Honour the user's reduced-motion preference.
    pub(crate) reduce_motion: bool,
}

impl Default for EngineSettings {
    fn default() -> Self {
        Self {
            timezone: "UTC".to_owned(),
            seed: 42,
            max_workers: 2,
            debounce_ms: 300,
            preview_max_points: 2000,
            work_budget: None,
            theme: Theme::System,
            reduce_motion: false,
        }
    }
}

impl EngineSettings {
    /// Reject settings the engine cannot honour.
    pub(crate) fn validate(&self) -> Result<(), EngineError> {
        if self.timezone.trim().is_empty() {
            return Err(EngineError::new(
                EngineErrorCode::NodeFailed,
                "engine settings: timezone must not be empty",
            ));
        }
        if self.max_workers == 0 {
            return Err(EngineError::new(
                EngineErrorCode::NodeFailed,
                "engine settings: max_workers must be at least 1",
            ));
        }
        if self.preview_max_points == 0 {
            return Err(EngineError::new(
                EngineErrorCode::NodeFailed,
                "engine settings: preview_max_points must be at least 1",
            ));
        }
        if self.work_budget == Some(0) {
            return Err(EngineError::new(
                EngineErrorCode::NodeFailed,
                "engine settings: work_budget must be positive when set",
            ));
        }
        Ok(())
    }
}
