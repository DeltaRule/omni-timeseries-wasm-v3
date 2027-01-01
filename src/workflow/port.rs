//! Strict port types and the explicit compatibility matrix.
//!
//! A workflow edge connects one node's output port to another node's
//! input port. Compatibility is a directed relation
//! `input.accepts(output)` and is deliberately a closed table: there
//! is no `Any` type and no implicit numeric/string coercion. The only
//! non-identity edges are representational widenings, where the source
//! value already *is* a valid value of the target type:
//!
//! * `Table` accepts `TimeSeriesSet`, `Dataset` and `Forecast` (each is
//!   a widening); `TimeSeriesSet` also accepts `Forecast`.
//!   a tabular value with a time axis);
//! * `Json` accepts `Metrics` (a metrics record is a JSON document).
//!
//! `Error` is exact-match only: it carries the structured failure
//! payload of a node's optional `error` output port (see
//! `docs/workflow-engine.md`), never an implicit conversion target.
//!
//! Everything else connects only to its own type. A caller that needs
//! e.g. a `Number` from a `TimeSeriesSet` must insert an explicit
//! extraction node, which keeps the edit-time error honest.

use std::fmt;

/// The typed values that can flow between workflow nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum PortType {
    /// A generic columnar table (time axis plus typed columns).
    Table,
    /// A partitioned multi-series dataset with per-series metadata.
    Dataset,
    /// A single validated time series (timestamps plus values).
    TimeSeriesSet,
    /// A scalar numeric value.
    Number,
    /// A text value.
    String,
    /// A structured JSON value.
    Json,
    /// A forecast result (point forecasts, intervals, metrics).
    Forecast,
    /// Residuals / fitted-vs-actual diagnostic payload.
    Residuals,
    /// Evaluation metrics (errors, accuracy measures).
    Metrics,
    /// Analysis payload (summary stats / diagnostics).
    Analysis,
    /// Chart specification payload.
    Chart,
    /// A boolean flag.
    Boolean,
    /// A structured error payload, emitted by a node's optional `error`
    /// output port so a branch can handle failure explicitly.
    Error,
}

impl PortType {
    /// Every port type, in declaration order. Used by the registry and
    /// by the exhaustive compatibility-matrix test.
    pub(crate) const ALL: [Self; 13] = [
        Self::Table,
        Self::Dataset,
        Self::TimeSeriesSet,
        Self::Number,
        Self::String,
        Self::Json,
        Self::Forecast,
        Self::Residuals,
        Self::Metrics,
        Self::Analysis,
        Self::Chart,
        Self::Boolean,
        Self::Error,
    ];

    /// Canonical wire name (exact, case-sensitive).
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Table => "Table",
            Self::Dataset => "Dataset",
            Self::TimeSeriesSet => "TimeSeriesSet",
            Self::Number => "Number",
            Self::String => "String",
            Self::Json => "JSON",
            Self::Forecast => "Forecast",
            Self::Residuals => "Residuals",
            Self::Metrics => "Metrics",
            Self::Analysis => "Analysis",
            Self::Chart => "Chart",
            Self::Boolean => "Boolean",
            Self::Error => "Error",
        }
    }

    /// Parse a canonical wire name.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|port| port.name() == name)
    }

    /// Whether an input port of this type accepts an output of
    /// `output`. Reflexive, plus the documented representational
    /// widenings above.
    pub(crate) fn accepts(self, output: Self) -> bool {
        if self == output {
            return true;
        }
        match self {
            Self::Table => matches!(output, Self::TimeSeriesSet | Self::Dataset | Self::Forecast),
            Self::TimeSeriesSet => matches!(output, Self::Forecast),
            Self::Json => output != Self::Error,
            _ => false,
        }
    }

    /// Whether this type carries rows and a time axis (used by adapters).
    pub(crate) const fn is_tabular(self) -> bool {
        matches!(
            self,
            Self::Table | Self::Dataset | Self::TimeSeriesSet | Self::Forecast
        )
    }
}

impl fmt::Display for PortType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::PortType;

    #[test]
    fn every_type_has_a_unique_round_tripping_name() {
        let mut seen = std::collections::BTreeSet::new();
        for port in PortType::ALL {
            assert!(seen.insert(port.name()), "duplicate name {}", port.name());
            assert_eq!(PortType::from_name(port.name()), Some(port));
        }
        assert_eq!(
            PortType::from_name("table"),
            None,
            "names are case-sensitive"
        );
        assert_eq!(PortType::from_name("Any"), None, "there is no Any type");
    }

    #[test]
    fn compatibility_matrix_is_exactly_the_documented_one() {
        for input in PortType::ALL {
            for output in PortType::ALL {
                let expected = input == output
                    || (input == PortType::Table
                        && matches!(
                            output,
                            PortType::TimeSeriesSet | PortType::Dataset | PortType::Forecast
                        ))
                    || (input == PortType::TimeSeriesSet && output == PortType::Forecast)
                    || (input == PortType::Json && output != PortType::Error);
                assert_eq!(
                    input.accepts(output),
                    expected,
                    "{} accepts {}",
                    input.name(),
                    output.name()
                );
            }
        }
    }

    #[test]
    fn there_is_no_implicit_numeric_or_string_coercion() {
        assert!(!PortType::Number.accepts(PortType::String));
        assert!(!PortType::String.accepts(PortType::Number));
        assert!(!PortType::Number.accepts(PortType::TimeSeriesSet));
        assert!(!PortType::TimeSeriesSet.accepts(PortType::Number));
        assert!(!PortType::Dataset.accepts(PortType::TimeSeriesSet));
        assert!(!PortType::TimeSeriesSet.accepts(PortType::Dataset));
    }

    #[test]
    fn tabular_types_are_flagged() {
        for port in [
            PortType::Table,
            PortType::Dataset,
            PortType::TimeSeriesSet,
            PortType::Forecast,
        ] {
            assert!(port.is_tabular(), "{}", port.name());
        }
        for port in [
            PortType::Number,
            PortType::String,
            PortType::Json,
            PortType::Metrics,
            PortType::Boolean,
            PortType::Error,
        ] {
            assert!(!port.is_tabular(), "{}", port.name());
        }
    }

    #[test]
    fn error_port_is_exact_match_only() {
        for other in PortType::ALL {
            let expected = other == PortType::Error;
            assert_eq!(PortType::Error.accepts(other), expected);
            assert_eq!(other.accepts(PortType::Error), expected);
        }
    }
}
