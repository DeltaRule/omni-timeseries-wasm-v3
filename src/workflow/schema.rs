//! Workflow JSON schema v1: deterministic serialization, strict
//! parsing, graph validation, and migration hooks.
//!
//! # Shape
//!
//! ```json
//! {
//!   "schema_version": 1,
//!   "id": "wf_example",
//!   "name": "example",
//!   "seed": 0,
//!   "created_at_ms": 0,
//!   "nodes": [
//!     {"id": "n0", "kind": "input.timeseries", "params": {}, "position": null}
//!   ],
//!   "edges": [
//!     {"id": "e0",
//!      "from": {"node": "n0", "port": "series"},
//!      "to": {"node": "n1", "port": "series"}}
//!   ],
//!   "outputs": [{"name": "result", "node": "n1", "port": "forecast"}],
//!   "raw_input": {
//!     "id": "raw0", "name": "sales.csv", "media_type": "text/csv",
//!     "path": "inputs/sales.csv", "sha256": null
//!   },
//!   "metadata": {}
//! }
//! ```
//!
//! Every key is written, `null` included, and objects are sorted by key,
//! so [`Workflow::to_json_text`] is a canonical byte sequence: the same
//! workflow always serializes identically, and canonical JSON
//! round-trips exactly (`to_json_text(from_json_text(text)) == text`).
//!
//! # Versions and migration
//!
//! [`SCHEMA_VERSION`] is the version this build writes. Parsing accepts
//! that version directly, or runs registered [`Migration`]s from an
//! older explicit version. Missing, non-positive, and newer versions
//! fail with [`WorkflowError::UnsupportedSchemaVersion`] and an
//! actionable message: a workflow is never partially guessed at or
//! silently upgraded. Unknown fields are errors at every level, so a
//! migration or a future schema can never lose data by accident.
//!
//! # Validation
//!
//! Parsing checks JSON shape and identifier syntax. [`Workflow::validate`]
//! additionally checks the graph against a [`NodeRegistry`]: known node
//! kinds, parameter schemas, edge endpoints and port types (the strict
//! compatibility matrix), duplicate edges, output-port references, and
//! acyclicity. [`Workflow::validate_connection`] is the same check for a
//! single edit-time connection, and [`Workflow::topological_order`] is
//! the deterministic run-time order.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::error::WorkflowError;
use super::id::{validate_id, validate_port_name, EdgeId, NodeId, Seed};
use super::json::{parse_json, to_json_pretty, to_json_string, JsonValue};
use super::registry::NodeRegistry;

/// Workflow schema version written by this build.
pub(crate) const SCHEMA_VERSION: u32 = 1;

/// Safety cap on nodes in one workflow.
pub(crate) const MAX_WORKFLOW_NODES: usize = 10_000;
/// Safety cap on edges in one workflow.
pub(crate) const MAX_WORKFLOW_EDGES: usize = 100_000;

fn invalid(path: impl Into<String>, message: impl Into<String>) -> WorkflowError {
    WorkflowError::InvalidSchema {
        path: path.into(),
        message: message.into(),
    }
}

fn require_object<'a>(
    value: &'a JsonValue,
    path: &str,
) -> Result<&'a BTreeMap<String, JsonValue>, WorkflowError> {
    value
        .as_object()
        .ok_or_else(|| invalid(path, format!("expected object, found {}", value.kind())))
}

fn object_mut<'a>(
    value: &'a mut JsonValue,
    path: &str,
) -> Result<&'a mut BTreeMap<String, JsonValue>, WorkflowError> {
    match value {
        JsonValue::Object(map) => Ok(map),
        other => Err(invalid(
            path,
            format!("expected object, found {}", other.kind()),
        )),
    }
}

fn required_string(
    map: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<String, WorkflowError> {
    let value = map
        .get(key)
        .ok_or_else(|| invalid(format!("{path}.{key}"), "missing required field"))?;
    match value {
        JsonValue::String(text) => Ok(text.clone()),
        other => Err(invalid(
            format!("{path}.{key}"),
            format!("expected string, found {}", other.kind()),
        )),
    }
}

fn optional_string(
    map: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<Option<String>, WorkflowError> {
    match map.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(JsonValue::String(text)) => Ok(Some(text.clone())),
        Some(other) => Err(invalid(
            format!("{path}.{key}"),
            format!("expected string or null, found {}", other.kind()),
        )),
    }
}

fn required_i64(
    map: &BTreeMap<String, JsonValue>,
    key: &str,
    path: &str,
) -> Result<i64, WorkflowError> {
    let value = map
        .get(key)
        .ok_or_else(|| invalid(format!("{path}.{key}"), "missing required field"))?;
    value.as_i64().ok_or_else(|| {
        invalid(
            format!("{path}.{key}"),
            format!("expected an integer, found {}", value.kind()),
        )
    })
}

fn optional_i64(
    map: &BTreeMap<String, JsonValue>,
    key: &str,
    default: i64,
    path: &str,
) -> Result<i64, WorkflowError> {
    match map.get(key) {
        None => Ok(default),
        Some(value) => value.as_i64().ok_or_else(|| {
            invalid(
                format!("{path}.{key}"),
                format!("expected an integer, found {}", value.kind()),
            )
        }),
    }
}

fn optional_u64(
    map: &BTreeMap<String, JsonValue>,
    key: &str,
    default: u64,
    path: &str,
) -> Result<u64, WorkflowError> {
    match map.get(key) {
        None => Ok(default),
        Some(value) => value.as_u64().ok_or_else(|| {
            invalid(
                format!("{path}.{key}"),
                format!("expected an unsigned integer, found {}", value.kind()),
            )
        }),
    }
}

fn reject_unknown(
    map: &BTreeMap<String, JsonValue>,
    allowed: &[&str],
    path: &str,
) -> Result<(), WorkflowError> {
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(invalid(format!("{path}.{key}"), "unknown field"));
        }
    }
    Ok(())
}

fn string_map_to_json(map: &BTreeMap<String, String>) -> JsonValue {
    JsonValue::Object(
        map.iter()
            .map(|(key, value)| (key.clone(), JsonValue::String(value.clone())))
            .collect(),
    )
}

fn string_map_from_json(
    value: &JsonValue,
    path: &str,
) -> Result<BTreeMap<String, String>, WorkflowError> {
    let map = require_object(value, path)?;
    let mut output = BTreeMap::new();
    for (key, item) in map {
        if key.is_empty() {
            return Err(invalid(path, "metadata keys must not be empty"));
        }
        match item {
            JsonValue::String(text) => {
                output.insert(key.clone(), text.clone());
            }
            other => {
                return Err(invalid(
                    format!("{path}.{key}"),
                    format!("expected string, found {}", other.kind()),
                ))
            }
        }
    }
    Ok(output)
}

/// A reference to one port of one node.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct PortRef {
    /// Owning node.
    pub(crate) node: NodeId,
    /// Port name on that node.
    pub(crate) port: String,
}

impl PortRef {
    /// Validate and construct.
    pub(crate) fn new(node: NodeId, port: impl Into<String>) -> Result<Self, WorkflowError> {
        let port = port.into();
        validate_port_name(&port)?;
        Ok(Self { node, port })
    }

    /// `node:port` for diagnostics.
    pub(crate) fn label(&self) -> String {
        format!("{}:{}", self.node, self.port)
    }

    fn to_json(&self) -> JsonValue {
        JsonValue::object([
            ("node", JsonValue::String(self.node.as_str().to_owned())),
            ("port", JsonValue::String(self.port.clone())),
        ])
    }

    fn from_json(value: &JsonValue, path: &str) -> Result<Self, WorkflowError> {
        let map = require_object(value, path)?;
        reject_unknown(map, &["node", "port"], path)?;
        let node = NodeId::new(required_string(map, "node", path)?)?;
        let port = required_string(map, "port", path)?;
        Self::new(node, port)
    }
}

/// Optional canvas position (finite coordinates only).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Position {
    /// Horizontal coordinate.
    pub(crate) x: f64,
    /// Vertical coordinate.
    pub(crate) y: f64,
}

impl Position {
    /// Validate finiteness.
    pub(crate) fn new(x: f64, y: f64) -> Result<Self, WorkflowError> {
        if x.is_finite() && y.is_finite() {
            Ok(Self { x, y })
        } else {
            Err(invalid(
                "$.nodes[].position",
                "position coordinates must be finite",
            ))
        }
    }

    fn to_json(self) -> JsonValue {
        JsonValue::object([
            ("x", JsonValue::from(self.x)),
            ("y", JsonValue::from(self.y)),
        ])
    }

    fn from_json(value: &JsonValue, path: &str) -> Result<Self, WorkflowError> {
        let map = require_object(value, path)?;
        reject_unknown(map, &["x", "y"], path)?;
        let x = map
            .get("x")
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| invalid(format!("{path}.x"), "expected a number"))?;
        let y = map
            .get("y")
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| invalid(format!("{path}.y"), "expected a number"))?;
        Self::new(x, y)
    }
}

/// One workflow node: a node kind plus its parameters.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WorkflowNode {
    /// Unique node id.
    pub(crate) id: NodeId,
    /// Registry node type name.
    pub(crate) kind: String,
    /// Parameter values (validated against the manifest).
    pub(crate) params: BTreeMap<String, JsonValue>,
    /// Optional canvas position.
    pub(crate) position: Option<Position>,
}

impl WorkflowNode {
    /// Construct without params/position.
    pub(crate) fn new(id: NodeId, kind: impl Into<String>) -> Self {
        Self {
            id,
            kind: kind.into(),
            params: BTreeMap::new(),
            position: None,
        }
    }

    fn to_json(&self) -> JsonValue {
        JsonValue::object([
            ("id", JsonValue::String(self.id.as_str().to_owned())),
            ("kind", JsonValue::String(self.kind.clone())),
            ("params", JsonValue::Object(self.params.clone())),
            (
                "position",
                self.position.map_or(JsonValue::Null, Position::to_json),
            ),
        ])
    }

    fn from_json(value: &JsonValue, path: &str) -> Result<Self, WorkflowError> {
        let map = require_object(value, path)?;
        reject_unknown(map, &["id", "kind", "params", "position"], path)?;
        let id = NodeId::new(required_string(map, "id", path)?)?;
        let kind = required_string(map, "kind", path)?;
        if kind.trim().is_empty() {
            return Err(invalid(format!("{path}.kind"), "must not be empty"));
        }
        let params = match map.get("params") {
            None | Some(JsonValue::Null) => BTreeMap::new(),
            Some(JsonValue::Object(params)) => params.clone(),
            Some(other) => {
                return Err(invalid(
                    format!("{path}.params"),
                    format!("expected object, found {}", other.kind()),
                ))
            }
        };
        let position = match map.get("position") {
            None | Some(JsonValue::Null) => None,
            Some(value) => Some(Position::from_json(value, &format!("{path}.position"))?),
        };
        Ok(Self {
            id,
            kind,
            params,
            position,
        })
    }
}

/// One directed connection between an output and an input port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WorkflowEdge {
    /// Unique edge id.
    pub(crate) id: EdgeId,
    /// Source output port.
    pub(crate) from: PortRef,
    /// Destination input port.
    pub(crate) to: PortRef,
}

impl WorkflowEdge {
    /// Construct.
    pub(crate) const fn new(id: EdgeId, from: PortRef, to: PortRef) -> Self {
        Self { id, from, to }
    }

    fn to_json(&self) -> JsonValue {
        JsonValue::object([
            ("id", JsonValue::String(self.id.as_str().to_owned())),
            ("from", self.from.to_json()),
            ("to", self.to.to_json()),
        ])
    }

    fn from_json(value: &JsonValue, path: &str) -> Result<Self, WorkflowError> {
        let map = require_object(value, path)?;
        reject_unknown(map, &["id", "from", "to"], path)?;
        let id = EdgeId::new(required_string(map, "id", path)?)?;
        let from_value = map
            .get("from")
            .ok_or_else(|| invalid(format!("{path}.from"), "missing required field"))?;
        let to_value = map
            .get("to")
            .ok_or_else(|| invalid(format!("{path}.to"), "missing required field"))?;
        Ok(Self {
            id,
            from: PortRef::from_json(from_value, &format!("{path}.from"))?,
            to: PortRef::from_json(to_value, &format!("{path}.to"))?,
        })
    }
}

/// A configured workflow output: a user-facing name bound to one output
/// port.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OutputPortConfig {
    /// User-facing output name.
    pub(crate) name: String,
    /// Source output port.
    pub(crate) source: PortRef,
}

impl OutputPortConfig {
    /// Construct.
    pub(crate) fn new(name: impl Into<String>, source: PortRef) -> Self {
        Self {
            name: name.into(),
            source,
        }
    }

    fn to_json(&self) -> JsonValue {
        JsonValue::object([
            ("name", JsonValue::String(self.name.clone())),
            (
                "node",
                JsonValue::String(self.source.node.as_str().to_owned()),
            ),
            ("port", JsonValue::String(self.source.port.clone())),
        ])
    }

    fn from_json(value: &JsonValue, path: &str) -> Result<Self, WorkflowError> {
        let map = require_object(value, path)?;
        reject_unknown(map, &["name", "node", "port"], path)?;
        let name = required_string(map, "name", path)?;
        let node = NodeId::new(required_string(map, "node", path)?)?;
        let port = required_string(map, "port", path)?;
        Ok(Self {
            name,
            source: PortRef::new(node, port)?,
        })
    }
}

/// Reference to the workflow's raw input (the original file/document).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RawInputRef {
    /// Stable input id.
    pub(crate) id: String,
    /// Original file name.
    pub(crate) name: String,
    /// Media type, e.g. `text/csv`.
    pub(crate) media_type: String,
    /// Optional repository-relative path.
    pub(crate) path: Option<String>,
    /// Optional lowercase hex SHA-256 of the contents.
    pub(crate) sha256: Option<String>,
}

impl RawInputRef {
    /// Validate and construct.
    pub(crate) fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        media_type: impl Into<String>,
    ) -> Result<Self, WorkflowError> {
        let value = Self {
            id: id.into(),
            name: name.into(),
            media_type: media_type.into(),
            path: None,
            sha256: None,
        };
        value.validate()?;
        Ok(value)
    }

    /// Field validation.
    pub(crate) fn validate(&self) -> Result<(), WorkflowError> {
        validate_id(&self.id)?;
        if self.name.trim().is_empty() {
            return Err(invalid("$.raw_input.name", "must not be empty"));
        }
        if self.media_type.trim().is_empty() || !self.media_type.contains('/') {
            return Err(invalid(
                "$.raw_input.media_type",
                "must be a media type such as text/csv",
            ));
        }
        if let Some(path) = &self.path {
            if path.trim().is_empty() {
                return Err(invalid("$.raw_input.path", "must not be empty when set"));
            }
        }
        if let Some(hash) = &self.sha256 {
            let valid = hash.len() == 64
                && hash
                    .bytes()
                    .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase());
            if !valid {
                return Err(invalid(
                    "$.raw_input.sha256",
                    "must be 64 lowercase hexadecimal characters",
                ));
            }
        }
        Ok(())
    }

    fn to_json(&self) -> JsonValue {
        JsonValue::object([
            ("id", JsonValue::String(self.id.clone())),
            ("name", JsonValue::String(self.name.clone())),
            ("media_type", JsonValue::String(self.media_type.clone())),
            (
                "path",
                self.path
                    .as_ref()
                    .map_or(JsonValue::Null, |text| JsonValue::String(text.clone())),
            ),
            (
                "sha256",
                self.sha256
                    .as_ref()
                    .map_or(JsonValue::Null, |text| JsonValue::String(text.clone())),
            ),
        ])
    }

    fn from_json(value: &JsonValue, path: &str) -> Result<Self, WorkflowError> {
        let map = require_object(value, path)?;
        reject_unknown(map, &["id", "name", "media_type", "path", "sha256"], path)?;
        let input = Self {
            id: required_string(map, "id", path)?,
            name: required_string(map, "name", path)?,
            media_type: required_string(map, "media_type", path)?,
            path: optional_string(map, "path", path)?,
            sha256: optional_string(map, "sha256", path)?,
        };
        input.validate()?;
        Ok(input)
    }
}

/// A complete workflow document.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Workflow {
    /// Schema version (always [`SCHEMA_VERSION`] after parsing).
    pub(crate) schema_version: u32,
    /// Stable workflow id.
    pub(crate) id: String,
    /// Human name.
    pub(crate) name: String,
    /// Recorded master seed.
    pub(crate) seed: Seed,
    /// Creation time, UTC epoch ms.
    pub(crate) created_at_ms: i64,
    /// Nodes in document order.
    pub(crate) nodes: Vec<WorkflowNode>,
    /// Edges in document order.
    pub(crate) edges: Vec<WorkflowEdge>,
    /// Configured outputs.
    pub(crate) outputs: Vec<OutputPortConfig>,
    /// Raw input reference (serialized as `null` when absent).
    pub(crate) raw_input: Option<RawInputRef>,
    /// Free-form document metadata.
    pub(crate) metadata: BTreeMap<String, String>,
}

impl Workflow {
    /// Empty workflow with the current schema version and default seed.
    pub(crate) fn new(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            id: id.into(),
            name: name.into(),
            seed: Seed::default_seed(),
            created_at_ms: 0,
            nodes: Vec::new(),
            edges: Vec::new(),
            outputs: Vec::new(),
            raw_input: None,
            metadata: BTreeMap::new(),
        }
    }

    // ------------------------------------------------------------------
    // Serialization
    // ------------------------------------------------------------------

    /// Canonical JSON value (sorted keys, every field present).
    pub(crate) fn to_json(&self) -> JsonValue {
        JsonValue::object([
            (
                "schema_version",
                JsonValue::from(i64::from(self.schema_version)),
            ),
            ("id", JsonValue::String(self.id.clone())),
            ("name", JsonValue::String(self.name.clone())),
            ("seed", JsonValue::from(self.seed.get())),
            ("created_at_ms", JsonValue::from(self.created_at_ms)),
            (
                "nodes",
                JsonValue::Array(self.nodes.iter().map(WorkflowNode::to_json).collect()),
            ),
            (
                "edges",
                JsonValue::Array(self.edges.iter().map(WorkflowEdge::to_json).collect()),
            ),
            (
                "outputs",
                JsonValue::Array(self.outputs.iter().map(OutputPortConfig::to_json).collect()),
            ),
            (
                "raw_input",
                self.raw_input
                    .as_ref()
                    .map_or(JsonValue::Null, RawInputRef::to_json),
            ),
            ("metadata", string_map_to_json(&self.metadata)),
        ])
    }

    /// Canonical compact JSON text.
    pub(crate) fn to_json_text(&self) -> Result<String, WorkflowError> {
        to_json_string(&self.to_json())
    }

    /// Canonical pretty JSON text (two-space indent, trailing newline).
    pub(crate) fn to_json_pretty(&self) -> Result<String, WorkflowError> {
        to_json_pretty(&self.to_json())
    }

    /// Parse canonical or hand-written v1 JSON with the default
    /// migration registry (structural checks only; call
    /// [`Self::validate`] for the graph).
    pub(crate) fn from_json(value: &JsonValue) -> Result<Self, WorkflowError> {
        Self::from_json_with_migrations(value, &MigrationRegistry::v1())
    }

    /// Parse JSON text with the default migration registry.
    pub(crate) fn from_json_text(text: &str) -> Result<Self, WorkflowError> {
        Self::from_json(&parse_json(text)?)
    }

    /// Parse with an explicit migration registry.
    pub(crate) fn from_json_with_migrations(
        value: &JsonValue,
        migrations: &MigrationRegistry,
    ) -> Result<Self, WorkflowError> {
        let map = require_object(value, "$")?;
        let Some(version_value) = map.get("schema_version") else {
            return Err(WorkflowError::UnsupportedSchemaVersion {
                found: None,
                supported: SCHEMA_VERSION,
            });
        };
        let version = version_value.as_i64().ok_or_else(|| {
            invalid(
                "$.schema_version",
                format!("expected an integer, found {}", version_value.kind()),
            )
        })?;
        if version == i64::from(SCHEMA_VERSION) {
            return Self::parse_v1(value);
        }
        if version < 0 || u32::try_from(version).is_err() || version > i64::from(SCHEMA_VERSION) {
            return Err(WorkflowError::UnsupportedSchemaVersion {
                found: Some(version),
                supported: SCHEMA_VERSION,
            });
        }
        let from = u32::try_from(version).map_err(|_| WorkflowError::UnsupportedSchemaVersion {
            found: Some(version),
            supported: SCHEMA_VERSION,
        })?;
        let migrated = migrations.migrate(value.clone(), from, SCHEMA_VERSION)?;
        Self::parse_v1(&migrated)
    }

    /// Parse with the default registry, then validate the graph.
    pub(crate) fn from_json_validated(
        value: &JsonValue,
        registry: &NodeRegistry,
    ) -> Result<Self, WorkflowError> {
        let workflow = Self::from_json(value)?;
        workflow.validate(registry)?;
        Ok(workflow)
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one exhaustive v1 field parser; splitting it would scatter the closed schema"
    )]
    fn parse_v1(value: &JsonValue) -> Result<Self, WorkflowError> {
        let map = require_object(value, "$")?;
        reject_unknown(
            map,
            &[
                "schema_version",
                "id",
                "name",
                "seed",
                "created_at_ms",
                "nodes",
                "edges",
                "outputs",
                "raw_input",
                "metadata",
            ],
            "$",
        )?;
        let version = required_i64(map, "schema_version", "$")?;
        if version != i64::from(SCHEMA_VERSION) {
            return Err(WorkflowError::UnsupportedSchemaVersion {
                found: Some(version),
                supported: SCHEMA_VERSION,
            });
        }
        let id = required_string(map, "id", "$")?;
        validate_id(&id)?;
        let name = required_string(map, "name", "$")?;
        if name.trim().is_empty() {
            return Err(invalid("$.name", "must not be empty"));
        }
        let seed = Seed::new(optional_u64(map, "seed", 0, "$")?);
        let created_at_ms = optional_i64(map, "created_at_ms", 0, "$")?;
        let nodes = map
            .get("nodes")
            .ok_or_else(|| invalid("$.nodes", "missing required field"))?
            .as_array()
            .ok_or_else(|| invalid("$.nodes", "expected array"))?;
        if nodes.len() > MAX_WORKFLOW_NODES {
            return Err(invalid(
                "$.nodes",
                format!(
                    "{} nodes exceeds the {MAX_WORKFLOW_NODES}-node cap",
                    nodes.len()
                ),
            ));
        }
        let nodes = nodes
            .iter()
            .enumerate()
            .map(|(index, node)| WorkflowNode::from_json(node, &format!("$.nodes[{index}]")))
            .collect::<Result<Vec<_>, _>>()?;
        let edges = map
            .get("edges")
            .ok_or_else(|| invalid("$.edges", "missing required field"))?
            .as_array()
            .ok_or_else(|| invalid("$.edges", "expected array"))?;
        if edges.len() > MAX_WORKFLOW_EDGES {
            return Err(invalid(
                "$.edges",
                format!(
                    "{} edges exceeds the {MAX_WORKFLOW_EDGES}-edge cap",
                    edges.len()
                ),
            ));
        }
        let edges = edges
            .iter()
            .enumerate()
            .map(|(index, edge)| WorkflowEdge::from_json(edge, &format!("$.edges[{index}]")))
            .collect::<Result<Vec<_>, _>>()?;
        let outputs = match map.get("outputs") {
            None | Some(JsonValue::Null) => Vec::new(),
            Some(JsonValue::Array(items)) => items
                .iter()
                .enumerate()
                .map(|(index, item)| {
                    OutputPortConfig::from_json(item, &format!("$.outputs[{index}]"))
                })
                .collect::<Result<Vec<_>, _>>()?,
            Some(other) => {
                return Err(invalid(
                    "$.outputs",
                    format!("expected array, found {}", other.kind()),
                ))
            }
        };
        let raw_input = match map.get("raw_input") {
            None | Some(JsonValue::Null) => None,
            Some(value) => Some(RawInputRef::from_json(value, "$.raw_input")?),
        };
        let metadata = match map.get("metadata") {
            None | Some(JsonValue::Null) => BTreeMap::new(),
            Some(value) => string_map_from_json(value, "$.metadata")?,
        };
        Ok(Self {
            schema_version: SCHEMA_VERSION,
            id,
            name,
            seed,
            created_at_ms,
            nodes,
            edges,
            outputs,
            raw_input,
            metadata,
        })
    }

    // ------------------------------------------------------------------
    // Graph validation
    // ------------------------------------------------------------------

    /// Full validation against the node registry.
    #[allow(
        clippy::too_many_lines,
        reason = "one linear pass over every documented workflow invariant, in deterministic order"
    )]
    pub(crate) fn validate(&self, registry: &NodeRegistry) -> Result<(), WorkflowError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(WorkflowError::UnsupportedSchemaVersion {
                found: Some(i64::from(self.schema_version)),
                supported: SCHEMA_VERSION,
            });
        }
        validate_id(&self.id)?;
        if self.name.trim().is_empty() {
            return Err(invalid("$.name", "must not be empty"));
        }
        if self.nodes.len() > MAX_WORKFLOW_NODES {
            return Err(invalid("$.nodes", "exceeds the node cap"));
        }
        if self.edges.len() > MAX_WORKFLOW_EDGES {
            return Err(invalid("$.edges", "exceeds the edge cap"));
        }
        for (key, value) in &self.metadata {
            if key.is_empty() {
                return Err(invalid("$.metadata", "keys must not be empty"));
            }
            if value.contains('\u{0}') {
                return Err(invalid(
                    format!("$.metadata.{key}"),
                    "metadata values must not contain NUL",
                ));
            }
        }
        if let Some(raw_input) = &self.raw_input {
            raw_input.validate()?;
        }
        let mut node_ids = BTreeSet::new();
        let mut node_index: BTreeMap<&NodeId, &WorkflowNode> = BTreeMap::new();
        for node in &self.nodes {
            if !node_ids.insert(node.id.clone()) {
                return Err(WorkflowError::DuplicateNodeId {
                    id: node.id.to_string(),
                });
            }
            let manifest =
                registry
                    .get(&node.kind)
                    .ok_or_else(|| WorkflowError::UnknownNodeType {
                        kind: node.kind.clone(),
                    })?;
            manifest.effective_params(node.id.as_str(), &node.params)?;
            node_index.insert(&node.id, node);
        }
        let mut edge_ids = BTreeSet::new();
        let mut connections = BTreeSet::new();
        for edge in &self.edges {
            if !edge_ids.insert(edge.id.clone()) {
                return Err(WorkflowError::DuplicateEdgeId {
                    id: edge.id.to_string(),
                });
            }
            self.validate_connection(&edge.from, &edge.to, registry)?;
            if !connections.insert((edge.from.clone(), edge.to.clone())) {
                return Err(WorkflowError::DuplicateEdge {
                    from: edge.from.label(),
                    to: edge.to.label(),
                });
            }
        }
        let mut output_names = BTreeSet::new();
        for output in &self.outputs {
            if output.name.trim().is_empty() {
                return Err(invalid("$.outputs[].name", "must not be empty"));
            }
            if !output_names.insert(output.name.clone()) {
                return Err(invalid(
                    "$.outputs[].name",
                    format!("duplicate output name {:?}", output.name),
                ));
            }
            let node =
                node_index
                    .get(&output.source.node)
                    .ok_or_else(|| WorkflowError::DanglingEdge {
                        edge_id: format!("output {}", output.name),
                        endpoint: output.source.node.to_string(),
                    })?;
            let manifest =
                registry
                    .get(&node.kind)
                    .ok_or_else(|| WorkflowError::UnknownNodeType {
                        kind: node.kind.clone(),
                    })?;
            let effective = manifest
                .effective_params(node.id.as_str(), &node.params)
                .unwrap_or_else(|_| node.params.clone());
            if manifest
                .output_for_params(&output.source.port, &effective)
                .is_none()
            {
                return Err(WorkflowError::UnknownPort {
                    node_id: node.id.to_string(),
                    port: output.source.port.clone(),
                    direction: "output",
                });
            }
        }
        if let Some(cycle) = self.find_cycle() {
            return Err(WorkflowError::CycleDetected { path: cycle });
        }
        Ok(())
    }

    /// Edit-time check for one connection (does not require the edge to
    /// exist yet).
    pub(crate) fn validate_connection(
        &self,
        from: &PortRef,
        to: &PortRef,
        registry: &NodeRegistry,
    ) -> Result<(), WorkflowError> {
        let from_node = self
            .nodes
            .iter()
            .find(|node| node.id == from.node)
            .ok_or_else(|| WorkflowError::DanglingEdge {
                edge_id: "connection".to_owned(),
                endpoint: from.node.to_string(),
            })?;
        let to_node = self
            .nodes
            .iter()
            .find(|node| node.id == to.node)
            .ok_or_else(|| WorkflowError::DanglingEdge {
                edge_id: "connection".to_owned(),
                endpoint: to.node.to_string(),
            })?;
        let from_manifest =
            registry
                .get(&from_node.kind)
                .ok_or_else(|| WorkflowError::UnknownNodeType {
                    kind: from_node.kind.clone(),
                })?;
        let to_manifest =
            registry
                .get(&to_node.kind)
                .ok_or_else(|| WorkflowError::UnknownNodeType {
                    kind: to_node.kind.clone(),
                })?;
        let from_effective = from_manifest
            .effective_params(from_node.id.as_str(), &from_node.params)
            .unwrap_or_else(|_| from_node.params.clone());
        let to_effective = to_manifest
            .effective_params(to_node.id.as_str(), &to_node.params)
            .unwrap_or_else(|_| to_node.params.clone());
        let from_port = from_manifest
            .output_for_params(&from.port, &from_effective)
            .ok_or_else(|| WorkflowError::UnknownPort {
                node_id: from.node.to_string(),
                port: from.port.clone(),
                direction: "output",
            })?;
        let to_port = to_manifest
            .input_for_params(&to.port, &to_effective)
            .ok_or_else(|| WorkflowError::UnknownPort {
                node_id: to.node.to_string(),
                port: to.port.clone(),
                direction: "input",
            })?;
        if !to_port.ty.accepts(from_port.ty) {
            return Err(WorkflowError::PortTypeMismatch {
                from_ref: from.label(),
                from_type: from_port.ty.name().to_owned(),
                to_ref: to.label(),
                to_type: to_port.ty.name().to_owned(),
            });
        }
        Ok(())
    }

    /// Add one edge after the edit-time checks, returning the updated
    /// workflow (the original is unchanged).
    pub(crate) fn with_edge(
        &self,
        edge: WorkflowEdge,
        registry: &NodeRegistry,
    ) -> Result<Self, WorkflowError> {
        self.validate_connection(&edge.from, &edge.to, registry)?;
        if self
            .edges
            .iter()
            .any(|existing| existing.from == edge.from && existing.to == edge.to)
        {
            return Err(WorkflowError::DuplicateEdge {
                from: edge.from.label(),
                to: edge.to.label(),
            });
        }
        let mut updated = self.clone();
        updated.edges.push(edge);
        Ok(updated)
    }

    /// Adjacency for graph traversal: node -> sorted unique successors.
    fn adjacency(&self) -> BTreeMap<&NodeId, Vec<&NodeId>> {
        let mut adjacency: BTreeMap<&NodeId, Vec<&NodeId>> = BTreeMap::new();
        for node in &self.nodes {
            adjacency.entry(&node.id).or_default();
        }
        for edge in &self.edges {
            let successors = adjacency.entry(&edge.from.node).or_default();
            if !successors.contains(&&edge.to.node) {
                successors.push(&edge.to.node);
            }
        }
        for successors in adjacency.values_mut() {
            successors.sort_unstable();
        }
        adjacency
    }

    /// Deterministic run order (Kahn's algorithm, smallest id first).
    ///
    /// Dangling edges are an error here, not silently ignored: an edge
    /// naming a missing node would otherwise make the returned order
    /// look complete while the graph it describes is not.
    pub(crate) fn topological_order(&self) -> Result<Vec<NodeId>, WorkflowError> {
        let known: BTreeSet<&NodeId> = self.nodes.iter().map(|node| &node.id).collect();
        for edge in &self.edges {
            for endpoint in [&edge.from.node, &edge.to.node] {
                if !known.contains(endpoint) {
                    return Err(WorkflowError::DanglingEdge {
                        edge_id: edge.id.to_string(),
                        endpoint: endpoint.to_string(),
                    });
                }
            }
        }
        let adjacency = self.adjacency();
        let mut indegree: BTreeMap<&NodeId, usize> =
            adjacency.keys().map(|node| (*node, 0_usize)).collect();
        for successors in adjacency.values() {
            for successor in successors {
                if let Some(count) = indegree.get_mut(successor) {
                    *count += 1;
                }
            }
        }
        let mut ready: BTreeSet<&NodeId> = indegree
            .iter()
            .filter_map(|(node, count)| (*count == 0).then_some(*node))
            .collect();
        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(next) = ready.pop_first() {
            order.push(next.clone());
            if let Some(successors) = adjacency.get(next) {
                for successor in successors {
                    if let Some(count) = indegree.get_mut(*successor) {
                        *count -= 1;
                        if *count == 0 {
                            ready.insert(*successor);
                        }
                    }
                }
            }
        }
        if order.len() != self.nodes.len() {
            let path = self.find_cycle().unwrap_or_default();
            return Err(WorkflowError::CycleDetected { path });
        }
        Ok(order)
    }

    /// First cycle as a node-id path (`a -> b -> a`), if any.
    fn find_cycle(&self) -> Option<Vec<String>> {
        let adjacency = self.adjacency();
        let mut state: BTreeMap<&NodeId, u8> = adjacency.keys().map(|node| (*node, 0)).collect();
        for start in adjacency.keys() {
            let start = *start;
            if state.get(start).copied().unwrap_or(0) != 0 {
                continue;
            }
            let mut stack: Vec<(&NodeId, usize)> = vec![(start, 0)];
            state.insert(start, 1);
            while !stack.is_empty() {
                let depth = stack.len() - 1;
                let (node, index) = stack[depth];
                let successors = adjacency.get(node).map_or(&[][..], Vec::as_slice);
                if index < successors.len() {
                    let next = successors[index];
                    stack[depth].1 += 1;
                    match state.get(next).copied().unwrap_or(0) {
                        0 => {
                            state.insert(next, 1);
                            stack.push((next, 0));
                        }
                        1 => {
                            let cycle_start = stack
                                .iter()
                                .position(|(candidate, _)| *candidate == next)
                                .unwrap_or(0);
                            let mut path: Vec<String> = stack[cycle_start..]
                                .iter()
                                .map(|(candidate, _)| (*candidate).to_string())
                                .collect();
                            path.push(next.to_string());
                            return Some(path);
                        }
                        _ => {}
                    }
                } else {
                    state.insert(node, 2);
                    stack.pop();
                }
            }
        }
        None
    }
}

// ----------------------------------------------------------------------
// Migrations
// ----------------------------------------------------------------------

/// One migration step between explicit schema versions.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Migration {
    /// Source version.
    pub(crate) from: u32,
    /// Destination version.
    pub(crate) to: u32,
    /// Pure JSON transform; must not drop fields it does not understand.
    pub(crate) apply: fn(JsonValue) -> Result<JsonValue, WorkflowError>,
}

/// Ordered set of migration steps.
#[derive(Debug, Clone, Default)]
pub(crate) struct MigrationRegistry {
    migrations: Vec<Migration>,
}

impl MigrationRegistry {
    /// No migrations (only the current schema version parses).
    pub(crate) fn empty() -> Self {
        Self::default()
    }

    /// The default registry: the documented legacy v0 -> v1 upgrade.
    pub(crate) fn v1() -> Self {
        Self {
            migrations: vec![Migration {
                from: 0,
                to: 1,
                apply: migrate_v0_to_v1,
            }],
        }
    }

    /// Register one step, rejecting an exact duplicate `(from, to)` edge.
    /// Several steps may leave the same version (the router searches for a
    /// path to the requested target).
    pub(crate) fn register(&mut self, migration: Migration) -> Result<(), WorkflowError> {
        if self
            .migrations
            .iter()
            .any(|existing| existing.from == migration.from && existing.to == migration.to)
        {
            return Err(invalid(
                "$.schema_version",
                format!("duplicate migration {} -> {}", migration.from, migration.to),
            ));
        }
        self.migrations.push(migration);
        self.migrations
            .sort_by_key(|migration| (migration.from, migration.to));
        Ok(())
    }

    /// Apply the shortest deterministic chain from `from` to `to`.
    ///
    /// The search is breadth-first, so a greedy first hop can never lead
    /// into a dead end while a longer path exists. Ties are broken by
    /// ascending destination version.
    pub(crate) fn migrate(
        &self,
        value: JsonValue,
        from: u32,
        to: u32,
    ) -> Result<JsonValue, WorkflowError> {
        if from == to {
            return Ok(value);
        }
        let mut visited: BTreeSet<u32> = BTreeSet::from([from]);
        let mut queue: VecDeque<u32> = VecDeque::from([from]);
        let mut predecessor: BTreeMap<u32, &Migration> = BTreeMap::new();
        while let Some(version) = queue.pop_front() {
            if version == to {
                break;
            }
            let mut candidates: Vec<&Migration> = self
                .migrations
                .iter()
                .filter(|migration| migration.from == version)
                .collect();
            candidates.sort_by_key(|migration| migration.to);
            for migration in candidates {
                if visited.insert(migration.to) {
                    predecessor.insert(migration.to, migration);
                    queue.push_back(migration.to);
                }
            }
        }
        if !visited.contains(&to) {
            return Err(WorkflowError::UnsupportedMigration { from, to });
        }
        let mut chain: Vec<&Migration> = Vec::new();
        let mut version = to;
        while version != from {
            let step = predecessor
                .get(&version)
                .ok_or(WorkflowError::UnsupportedMigration { from, to })?;
            chain.push(step);
            version = step.from;
        }
        chain.reverse();
        let mut value = value;
        for step in chain {
            value = (step.apply)(value)?;
        }
        Ok(value)
    }
}

/// Legacy v0 -> v1 migration.
///
/// v0 was the pre-schema prototype: nodes used `type` instead of
/// `kind`, edges stored flat `from_node`/`from_port`/`to_node`/`to_port`
/// fields, the raw input was called `input`, and `seed`,
/// `created_at_ms`, `outputs`, `metadata` were optional. The migration
/// renames and fills only those fields; anything it does not recognise
/// survives into v1 parsing, which rejects unknown fields instead of
/// dropping them.
fn migrate_v0_to_v1(mut value: JsonValue) -> Result<JsonValue, WorkflowError> {
    let map = object_mut(&mut value, "$")?;
    map.insert(
        "schema_version".to_owned(),
        JsonValue::from(i64::from(SCHEMA_VERSION)),
    );
    map.entry("seed".to_owned())
        .or_insert(JsonValue::from(0_u64));
    map.entry("created_at_ms".to_owned())
        .or_insert(JsonValue::from(0_i64));
    map.entry("outputs".to_owned())
        .or_insert(JsonValue::Array(Vec::new()));
    map.entry("metadata".to_owned())
        .or_insert(JsonValue::Object(BTreeMap::new()));
    if let Some(input) = map.remove("input") {
        if map.contains_key("raw_input") {
            return Err(invalid(
                "$",
                "legacy v0 has both input and raw_input; refusing to guess which wins",
            ));
        }
        map.insert("raw_input".to_owned(), input);
    }
    map.entry("raw_input".to_owned()).or_insert(JsonValue::Null);

    if let Some(nodes) = map.get_mut("nodes") {
        let JsonValue::Array(nodes) = nodes else {
            return Err(invalid(
                "$.nodes",
                format!("expected array, found {}", nodes.kind()),
            ));
        };
        for (index, node) in nodes.iter_mut().enumerate() {
            let node = object_mut(node, &format!("$.nodes[{index}]"))?;
            if let Some(kind) = node.remove("type") {
                if node.contains_key("kind") {
                    return Err(invalid(
                        format!("$.nodes[{index}]"),
                        "legacy v0 node has both type and kind",
                    ));
                }
                node.insert("kind".to_owned(), kind);
            }
            node.entry("params".to_owned())
                .or_insert(JsonValue::Object(BTreeMap::new()));
            node.entry("position".to_owned()).or_insert(JsonValue::Null);
        }
    }
    if let Some(edges) = map.get_mut("edges") {
        let JsonValue::Array(edges) = edges else {
            return Err(invalid(
                "$.edges",
                format!("expected array, found {}", edges.kind()),
            ));
        };
        for (index, edge) in edges.iter_mut().enumerate() {
            let edge = object_mut(edge, &format!("$.edges[{index}]"))?;
            let from_node = edge.remove("from_node");
            let from_port = edge.remove("from_port");
            let to_node = edge.remove("to_node");
            let to_port = edge.remove("to_port");
            if from_node.is_some() || from_port.is_some() || to_node.is_some() || to_port.is_some()
            {
                if edge.contains_key("from") || edge.contains_key("to") {
                    return Err(invalid(
                        format!("$.edges[{index}]"),
                        "legacy v0 edge mixes flat and nested endpoint fields",
                    ));
                }
                let endpoint = |node: Option<JsonValue>, port: Option<JsonValue>| {
                    let node = node.ok_or_else(|| {
                        invalid(format!("$.edges[{index}]"), "legacy endpoint missing node")
                    })?;
                    let port = port.ok_or_else(|| {
                        invalid(format!("$.edges[{index}]"), "legacy endpoint missing port")
                    })?;
                    Ok::<JsonValue, WorkflowError>(JsonValue::object([
                        ("node", node),
                        ("port", port),
                    ]))
                };
                edge.insert("from".to_owned(), endpoint(from_node, from_port)?);
                edge.insert("to".to_owned(), endpoint(to_node, to_port)?);
            }
        }
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::{
        EdgeId, Migration, MigrationRegistry, NodeId, OutputPortConfig, PortRef, Position,
        RawInputRef, Seed, Workflow, WorkflowEdge, WorkflowNode,
    };
    use crate::workflow::error::WorkflowError;
    use crate::workflow::json::{parse_json, JsonValue};
    use crate::workflow::registry::NodeRegistry;

    fn registry() -> NodeRegistry {
        NodeRegistry::standard().expect("registry")
    }

    fn node(id: &str, kind: &str) -> WorkflowNode {
        WorkflowNode::new(NodeId::new(id).expect("id"), kind)
    }

    fn port(node: &str, port: &str) -> PortRef {
        PortRef::new(NodeId::new(node).expect("id"), port).expect("port")
    }

    fn edge(id: &str, from: (&str, &str), to: (&str, &str)) -> WorkflowEdge {
        WorkflowEdge::new(
            EdgeId::new(id).expect("edge id"),
            port(from.0, from.1),
            port(to.0, to.1),
        )
    }

    fn workflow() -> Workflow {
        let mut workflow = Workflow::new("wf_example", "example");
        workflow.seed = Seed::new(42);
        workflow.created_at_ms = 1_700_000_000_000;
        workflow
            .metadata
            .insert("author".to_owned(), "engine".to_owned());
        let mut input = RawInputRef::new("raw0", "sales.csv", "text/csv").expect("input");
        input.path = Some("inputs/sales.csv".to_owned());
        input.sha256 = Some("ab".repeat(32));
        workflow.raw_input = Some(input);
        workflow.nodes = vec![
            node("n_input", "input.timeseries"),
            node("n_diff", "transform.difference"),
            node("n_out", "output.table"),
        ];
        workflow.nodes[1]
            .params
            .insert("order".to_owned(), JsonValue::from(1_i64));
        workflow.edges = vec![
            edge("e0", ("n_input", "series"), ("n_diff", "series")),
            edge("e1", ("n_diff", "series"), ("n_out", "table")),
        ];
        workflow.outputs = vec![OutputPortConfig::new("result", port("n_diff", "series"))];
        workflow
    }

    #[test]
    fn canonical_json_is_deterministic_and_round_trips_exactly() {
        let workflow = workflow();
        let text = workflow.to_json_text().expect("serialize");
        assert_eq!(text, GOLDEN_WORKFLOW_JSON);
        let parsed = Workflow::from_json_text(&text).expect("parse");
        assert_eq!(parsed, workflow);
        assert_eq!(parsed.to_json_text().expect("serialize"), text);
        let pretty = workflow.to_json_pretty().expect("pretty");
        assert!(pretty.ends_with('\n'));
        assert_eq!(
            Workflow::from_json_text(&pretty).expect("parse pretty"),
            workflow
        );
    }

    const GOLDEN_WORKFLOW_JSON: &str = "{\"created_at_ms\":1700000000000,\"edges\":[{\"from\":{\"node\":\"n_input\",\"port\":\"series\"},\"id\":\"e0\",\"to\":{\"node\":\"n_diff\",\"port\":\"series\"}},{\"from\":{\"node\":\"n_diff\",\"port\":\"series\"},\"id\":\"e1\",\"to\":{\"node\":\"n_out\",\"port\":\"table\"}}],\"id\":\"wf_example\",\"metadata\":{\"author\":\"engine\"},\"name\":\"example\",\"nodes\":[{\"id\":\"n_input\",\"kind\":\"input.timeseries\",\"params\":{},\"position\":null},{\"id\":\"n_diff\",\"kind\":\"transform.difference\",\"params\":{\"order\":1},\"position\":null},{\"id\":\"n_out\",\"kind\":\"output.table\",\"params\":{},\"position\":null}],\"outputs\":[{\"name\":\"result\",\"node\":\"n_diff\",\"port\":\"series\"}],\"raw_input\":{\"id\":\"raw0\",\"media_type\":\"text/csv\",\"name\":\"sales.csv\",\"path\":\"inputs/sales.csv\",\"sha256\":\"abababababababababababababababababababababababababababababababab\"},\"schema_version\":1,\"seed\":42}";

    #[test]
    fn unknown_fields_are_rejected_at_every_level() {
        let workflow = workflow();
        let mut root = workflow.to_json();
        let JsonValue::Object(map) = &mut root else {
            panic!("object");
        };
        map.insert("future".to_owned(), JsonValue::from(1_i64));
        assert!(matches!(
            Workflow::from_json(&root),
            Err(WorkflowError::InvalidSchema { .. })
        ));

        let mut node = workflow.to_json();
        let JsonValue::Object(map) = &mut node else {
            panic!("object");
        };
        let Some(JsonValue::Array(nodes)) = map.get_mut("nodes") else {
            panic!("nodes");
        };
        let JsonValue::Object(first) = &mut nodes[0] else {
            panic!("node");
        };
        first.insert("mystery".to_owned(), JsonValue::Null);
        assert!(matches!(
            Workflow::from_json(&node),
            Err(WorkflowError::InvalidSchema { .. })
        ));
    }

    #[test]
    fn schema_version_errors_are_actionable() {
        let workflow = workflow();
        let mut missing = workflow.to_json();
        let JsonValue::Object(map) = &mut missing else {
            panic!("object");
        };
        map.remove("schema_version");
        assert!(matches!(
            Workflow::from_json(&missing),
            Err(WorkflowError::UnsupportedSchemaVersion { found: None, .. })
        ));

        for version in [-1_i64, 2, 99] {
            let mut value = workflow.to_json();
            let JsonValue::Object(map) = &mut value else {
                panic!("object");
            };
            map.insert("schema_version".to_owned(), JsonValue::from(version));
            let error = Workflow::from_json(&value).expect_err("unsupported version");
            assert!(matches!(
                error,
                WorkflowError::UnsupportedSchemaVersion { found: Some(found), .. } if found == version
            ));
            assert!(error.to_string().contains(&version.to_string()));
        }

        let mut string_version = workflow.to_json();
        let JsonValue::Object(map) = &mut string_version else {
            panic!("object");
        };
        map.insert("schema_version".to_owned(), JsonValue::from("one"));
        assert!(matches!(
            Workflow::from_json(&string_version),
            Err(WorkflowError::InvalidSchema { .. })
        ));

        let mut zero = workflow.to_json();
        let JsonValue::Object(map) = &mut zero else {
            panic!("object");
        };
        map.insert("schema_version".to_owned(), JsonValue::from(0_i64));
        assert!(matches!(
            Workflow::from_json_with_migrations(&zero, &MigrationRegistry::empty()),
            Err(WorkflowError::UnsupportedMigration { from: 0, to: 1 })
        ));
    }

    #[test]
    fn legacy_v0_migrates_without_dropping_fields() {
        let legacy = parse_json(
            r#"{
                "schema_version": 0,
                "id": "wf_legacy",
                "name": "legacy",
                "nodes": [
                    {"id": "n0", "type": "input.timeseries"},
                    {"id": "n1", "type": "output.table", "params": {}}
                ],
                "edges": [
                    {"id": "e0", "from_node": "n0", "from_port": "series",
                     "to_node": "n1", "to_port": "table"}
                ],
                "input": {"id": "raw0", "name": "x.csv", "media_type": "text/csv"}
            }"#,
        )
        .expect("json");
        let workflow = Workflow::from_json(&legacy).expect("migrated");
        assert_eq!(workflow.schema_version, 1);
        assert_eq!(workflow.seed, Seed::default_seed());
        assert_eq!(workflow.created_at_ms, 0);
        assert!(workflow.outputs.is_empty());
        assert!(workflow.metadata.is_empty());
        assert_eq!(
            workflow.raw_input.as_ref().expect("input").media_type,
            "text/csv"
        );
        assert_eq!(workflow.nodes[0].kind, "input.timeseries");
        assert_eq!(workflow.nodes[1].position, None);
        assert_eq!(workflow.edges[0].from, port("n0", "series"));
        assert_eq!(workflow.edges[0].to, port("n1", "table"));
        let text = workflow.to_json_text().expect("serialize");
        assert_eq!(Workflow::from_json_text(&text).expect("reparse"), workflow);

        // A field the migration does not understand survives into v1 parsing,
        // which rejects it: never silently dropped.
        let mut with_mystery = legacy.clone();
        let JsonValue::Object(map) = &mut with_mystery else {
            panic!("object");
        };
        map.insert("mystery".to_owned(), JsonValue::Bool(true));
        assert!(matches!(
            Workflow::from_json(&with_mystery),
            Err(WorkflowError::InvalidSchema { .. })
        ));

        let mut both_kinds = legacy.clone();
        let JsonValue::Object(map) = &mut both_kinds else {
            panic!("object");
        };
        let Some(JsonValue::Array(nodes)) = map.get_mut("nodes") else {
            panic!("nodes");
        };
        let JsonValue::Object(first) = &mut nodes[0] else {
            panic!("node");
        };
        first.insert("kind".to_owned(), JsonValue::from("input.dataset"));
        assert!(matches!(
            Workflow::from_json(&both_kinds),
            Err(WorkflowError::InvalidSchema { .. })
        ));
    }

    #[test]
    fn v0_migration_keeps_fields_it_does_not_understand_for_v1_to_reject() {
        // `version` is not part of the documented v0 shape. The migration
        // must not silently delete it: v1 parsing rejects it, which is
        // visible and actionable, unlike a silent drop.
        let mut legacy = parse_json(
            r#"{
                "schema_version": 0,
                "id": "wf_legacy",
                "name": "legacy",
                "version": 7,
                "nodes": [],
                "edges": []
            }"#,
        )
        .expect("json");
        assert!(matches!(
            Workflow::from_json(&legacy),
            Err(WorkflowError::InvalidSchema { .. })
        ));
        // Without the unknown field the same document migrates.
        let JsonValue::Object(map) = &mut legacy else {
            panic!("object");
        };
        map.remove("version");
        Workflow::from_json(&legacy).expect("migrates");
    }

    fn identity_migration(value: JsonValue) -> Result<JsonValue, WorkflowError> {
        Ok(value)
    }

    fn dead_end_migration(_value: JsonValue) -> Result<JsonValue, WorkflowError> {
        Err(WorkflowError::InvalidSchema {
            path: "$".to_owned(),
            message: "dead end".to_owned(),
        })
    }

    #[test]
    fn migration_router_backtracks_instead_of_taking_the_first_hop() {
        let mut migrations = MigrationRegistry::empty();
        // A greedy router would take 0 -> 1 and fail; 0 -> 2 -> 3 exists.
        migrations
            .register(Migration {
                from: 0,
                to: 1,
                apply: dead_end_migration,
            })
            .expect("register");
        migrations
            .register(Migration {
                from: 0,
                to: 2,
                apply: identity_migration,
            })
            .expect("register");
        migrations
            .register(Migration {
                from: 2,
                to: 3,
                apply: identity_migration,
            })
            .expect("register");
        assert_eq!(
            migrations
                .migrate(JsonValue::Null, 0, 3)
                .expect("path exists"),
            JsonValue::Null
        );
        assert!(matches!(
            migrations.migrate(JsonValue::Null, 0, 4),
            Err(WorkflowError::UnsupportedMigration { from: 0, to: 4 })
        ));
    }

    #[test]
    fn validation_accepts_the_fixture() {
        workflow().validate(&registry()).expect("valid workflow");
        workflow().topological_order().expect("acyclic");
    }

    #[test]
    fn edit_time_connection_checks() {
        let registry = registry();
        let workflow = workflow();
        let added = workflow
            .with_edge(
                edge("e2", ("n_input", "series"), ("n_out", "table")),
                &registry,
            )
            .expect("TimeSeriesSet output feeds a Table input");
        assert_eq!(added.edges.len(), 3);
        assert!(matches!(
            added.with_edge(
                edge("e3", ("n_input", "series"), ("n_out", "table")),
                &registry,
            ),
            Err(WorkflowError::DuplicateEdge { .. })
        ));

        let mut with_raw = workflow.clone();
        with_raw.nodes.push(node("n_raw", "largest_gap_ms"));
        let error = with_raw
            .validate_connection(
                &port("n_raw", "output"),
                &port("n_diff", "series"),
                &registry,
            )
            .expect_err("Number cannot feed TimeSeriesSet");
        assert!(matches!(error, WorkflowError::PortTypeMismatch { .. }));
        assert!(error
            .to_string()
            .contains("insert an explicit conversion node"));
    }

    #[test]
    fn port_compatibility_is_enforced_through_the_registry() {
        let registry = registry();
        let mut workflow = workflow();
        workflow.nodes.push(node("n_forecast", "forecast.ar"));
        workflow.nodes.push(node("n_download", "output.download"));
        workflow.nodes.push(node("n_dataset", "input.dataset"));
        workflow.nodes.push(node("n_model", "model.ar"));
        for (from, to) in [
            (("n_forecast", "forecast"), ("n_out", "table")),
            (("n_forecast", "metrics"), ("n_download", "json")),
            (("n_dataset", "dataset"), ("n_out", "table")),
            (("n_model", "model"), ("n_forecast", "model")),
        ] {
            workflow
                .validate_connection(&port(from.0, from.1), &port(to.0, to.1), &registry)
                .unwrap_or_else(|error| panic!("{from:?} -> {to:?}: {error}"));
        }
        for (from, to) in [
            (("n_model", "model"), ("n_out", "table")),
            (("n_forecast", "metrics"), ("n_out", "table")),
        ] {
            assert!(matches!(
                workflow.validate_connection(&port(from.0, from.1), &port(to.0, to.1), &registry),
                Err(WorkflowError::PortTypeMismatch { .. })
            ));
        }
    }

    #[test]
    fn validation_rejects_graph_errors() {
        let registry = registry();
        let check = |workflow: Workflow| workflow.validate(&registry).expect_err("invalid");

        let mut unknown_kind = workflow();
        unknown_kind.nodes.push(node("n_x", "does.not.exist"));
        assert!(matches!(
            check(unknown_kind),
            WorkflowError::UnknownNodeType { .. }
        ));

        let mut duplicate_node = workflow();
        duplicate_node.nodes.push(node("n_input", "input.dataset"));
        assert!(matches!(
            check(duplicate_node),
            WorkflowError::DuplicateNodeId { .. }
        ));

        let mut duplicate_edge_id = workflow();
        duplicate_edge_id
            .edges
            .push(edge("e0", ("n_input", "series"), ("n_out", "table")));
        assert!(matches!(
            check(duplicate_edge_id),
            WorkflowError::DuplicateEdgeId { .. }
        ));

        let mut duplicate_edge = workflow();
        duplicate_edge
            .edges
            .push(edge("e9", ("n_input", "series"), ("n_diff", "series")));
        assert!(matches!(
            check(duplicate_edge),
            WorkflowError::DuplicateEdge { .. }
        ));

        let mut dangling = workflow();
        dangling
            .edges
            .push(edge("e9", ("n_missing", "series"), ("n_out", "table")));
        assert!(matches!(
            check(dangling),
            WorkflowError::DanglingEdge { .. }
        ));

        let mut unknown_port = workflow();
        unknown_port
            .edges
            .push(edge("e9", ("n_diff", "nope"), ("n_out", "table")));
        assert!(matches!(
            check(unknown_port),
            WorkflowError::UnknownPort { .. }
        ));

        let mut cycle = workflow();
        cycle
            .edges
            .push(edge("e9", ("n_diff", "series"), ("n_diff", "series")));
        let error = check(cycle);
        assert!(matches!(error, WorkflowError::CycleDetected { .. }));
        assert!(error.to_string().contains("n_diff"));

        let mut bad_param = workflow();
        bad_param.nodes[1]
            .params
            .insert("order".to_owned(), JsonValue::from("one"));
        assert!(matches!(
            check(bad_param),
            WorkflowError::InvalidParam { .. }
        ));

        let mut unknown_param = workflow();
        unknown_param.nodes[1]
            .params
            .insert("mystery".to_owned(), JsonValue::from(1_i64));
        assert!(matches!(
            check(unknown_param),
            WorkflowError::UnknownParam { .. }
        ));

        let mut missing_param = workflow();
        missing_param.nodes[1].kind = "transform.rolling_mean".to_owned();
        missing_param.nodes[1].params.clear();
        assert!(matches!(
            check(missing_param),
            WorkflowError::MissingParam { .. }
        ));

        let mut bad_output = workflow();
        bad_output.outputs[0] = OutputPortConfig::new("result", port("n_diff", "nope"));
        assert!(matches!(
            check(bad_output),
            WorkflowError::UnknownPort {
                direction: "output",
                ..
            }
        ));

        let mut duplicate_output = workflow();
        duplicate_output
            .outputs
            .push(OutputPortConfig::new("result", port("n_input", "series")));
        assert!(matches!(
            check(duplicate_output),
            WorkflowError::InvalidSchema { .. }
        ));
    }

    #[test]
    fn topological_order_is_deterministic() {
        let mut base = workflow();
        base.nodes.push(node("a_input", "input.timeseries"));
        let order = base.topological_order().expect("order");
        let names: Vec<String> = order.iter().map(ToString::to_string).collect();
        assert_eq!(names, vec!["a_input", "n_input", "n_diff", "n_out"]);

        let mut cycle = workflow();
        cycle
            .edges
            .push(edge("e9", ("n_diff", "series"), ("n_diff", "series")));
        assert!(matches!(
            cycle.topological_order(),
            Err(WorkflowError::CycleDetected { .. })
        ));
    }

    #[test]
    fn topological_order_rejects_dangling_edges_instead_of_ignoring_them() {
        // Missing source: the phantom node used to be skipped silently.
        let mut dangling_source = workflow();
        dangling_source
            .edges
            .push(edge("e9", ("n_missing", "series"), ("n_out", "table")));
        assert!(matches!(
            dangling_source.topological_order(),
            Err(WorkflowError::DanglingEdge { .. })
        ));

        // Missing target: also an error rather than a complete-looking order.
        let mut dangling_target = workflow();
        dangling_target
            .edges
            .push(edge("e9", ("n_input", "series"), ("n_missing", "series")));
        assert!(matches!(
            dangling_target.topological_order(),
            Err(WorkflowError::DanglingEdge { .. })
        ));
    }

    #[test]
    fn raw_input_reference_is_validated() {
        let mut input = RawInputRef::new("raw0", "x.csv", "text/csv").expect("valid");
        input.sha256 = Some("AB".repeat(32));
        assert!(matches!(
            input.validate(),
            Err(WorkflowError::InvalidSchema { .. })
        ));
        input.sha256 = Some("ab".repeat(31));
        assert!(matches!(
            input.validate(),
            Err(WorkflowError::InvalidSchema { .. })
        ));
        input.sha256 = Some("ab".repeat(32));
        input.validate().expect("valid hash");
        assert!(RawInputRef::new("raw0", "x.csv", "csv").is_err());
        assert!(RawInputRef::new("bad id", "x.csv", "text/csv").is_err());
    }

    #[test]
    fn positions_must_be_finite() {
        assert!(Position::new(1.0, 2.0).is_ok());
        assert!(Position::new(f64::NAN, 0.0).is_err());
        assert!(Position::new(0.0, f64::INFINITY).is_err());
    }

    #[test]
    fn from_json_validated_rejects_an_invalid_graph() {
        let mut workflow = workflow();
        workflow.nodes[1].kind = "does.not.exist".to_owned();
        let error = Workflow::from_json_validated(&workflow.to_json(), &registry())
            .expect_err("unknown node kind");
        assert!(matches!(error, WorkflowError::UnknownNodeType { .. }));
    }
}
