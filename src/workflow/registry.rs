//! Node manifest and registry: the single source of truth for every
//! node type a workflow may use.
//!
//! Two populations share one manifest shape:
//!
//! * **curated semantic nodes** ([`NodeSource::Curated`]) are declared
//!   here by hand: stable dotted names (`input.timeseries`,
//!   `forecast.ar`, ...), categories, typed ports, parameter schemas,
//!   work budgets, cancellation support, and documentation links;
//! * **raw WASM export nodes** ([`NodeSource::RawWasm`]) are generated
//!   by `build.rs` from the actual `#[wasm_bindgen]` signatures in
//!   `src/ffi.rs` (see the `RAW_NODE_SPECS` table it writes). Their
//!   ports are the Rust parameter/return types, so a new export appears
//!   automatically and can never drift from its signature.
//!
//! The registry rejects duplicate names and malformed manifests, and
//! parameter validation is part of the same contract:
//! [`NodeManifest::effective_params`] applies defaults, rejects unknown
//! parameters, and requires every required one.

use super::error::WorkflowError;
use super::id::validate_port_name;
use super::json::JsonValue;
use super::port::PortType;

/// A raw port emitted by `build.rs`.
pub(crate) struct RawPortSpec {
    pub(crate) name: &'static str,
    pub(crate) port_type: &'static str,
    pub(crate) optional: bool,
}

/// A raw parameter emitted by `build.rs`.
pub(crate) struct RawParamSpec {
    pub(crate) name: &'static str,
    pub(crate) param_type: &'static str,
    pub(crate) required: bool,
    pub(crate) default: &'static str, // "__none__", "__null__", "time", "value"
    pub(crate) description: &'static str,
}

/// A raw WASM export node emitted by `build.rs`.
pub(crate) struct RawNodeSpec {
    pub(crate) name: &'static str,
    pub(crate) description: &'static str,
    pub(crate) inputs: &'static [RawPortSpec],
    pub(crate) outputs: &'static [RawPortSpec],
    pub(crate) params: &'static [RawParamSpec],
}

include!(concat!(env!("OUT_DIR"), "/raw_nodes.rs"));

/// Broad grouping used by a future node browser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum NodeCategory {
    /// Data ingestion.
    Input,
    /// Cleaning and validation.
    Clean,
    /// Shape/format transforms.
    Transform,
    /// Feature engineering.
    Feature,
    /// Model fitting.
    Model,
    /// Forecasting.
    Forecast,
    /// Evaluation and metrics.
    Evaluation,
    /// Terminal sinks.
    Output,
    /// Auto-generated raw WASM exports.
    RawWasm,
    /// Advanced / raw export nodes.
    Advanced,
    /// Non-compute/meta nodes.
    Meta,
}

impl NodeCategory {
    /// Canonical wire name.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Input => "Input",
            Self::Clean => "Clean",
            Self::Transform => "Transform",
            Self::Feature => "Feature",
            Self::Model => "Model",
            Self::Forecast => "Forecast",
            Self::Evaluation => "Evaluation",
            Self::Output => "Output",
            Self::RawWasm => "RawWasm",
            Self::Advanced => "Advanced",
            Self::Meta => "Meta",
        }
    }

    /// Parse a canonical wire name.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        [
            Self::Input,
            Self::Clean,
            Self::Transform,
            Self::Feature,
            Self::Model,
            Self::Forecast,
            Self::Evaluation,
            Self::Output,
            Self::RawWasm,
            Self::Advanced,
            Self::Meta,
        ]
        .into_iter()
        .find(|category| category.name() == name)
    }
}

/// One typed port on a node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PortSpec {
    /// Port name, unique across the node's inputs and outputs.
    pub(crate) name: String,
    /// Strict port type.
    pub(crate) ty: PortType,
    /// Whether an edge may omit this input.
    pub(crate) optional: bool,
    /// Human description.
    pub(crate) description: String,
}

/// One dynamic port pattern on a node (name prefix match).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct DynamicPortSpec {
    /// Required port-name prefix.
    pub(crate) prefix: String,
    /// Strict port type for matching ports.
    pub(crate) ty: PortType,
    /// Whether an edge may omit this input.
    pub(crate) optional: bool,
    /// Human description.
    pub(crate) description: String,
}

/// Parameter value kinds accepted by a manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ParamType {
    /// Any finite JSON number.
    Number,
    /// An integral JSON number that fits `i64`.
    Integer,
    /// A JSON string.
    String,
    /// A JSON boolean.
    Boolean,
    /// Any finite JSON value.
    Json,
    /// One of a closed set of strings.
    Enum(Vec<String>),
}

impl ParamType {
    /// Canonical wire name (`Enum` renders as `Enum(a|b)`).
    pub(crate) fn name(&self) -> String {
        match self {
            Self::Number => "Number".to_owned(),
            Self::Integer => "Integer".to_owned(),
            Self::String => "String".to_owned(),
            Self::Boolean => "Boolean".to_owned(),
            Self::Json => "JSON".to_owned(),
            Self::Enum(options) => format!("Enum({})", options.join("|")),
        }
    }
}

/// One declared node parameter.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ParamSpec {
    /// Parameter name (unique per node).
    pub(crate) name: String,
    /// Accepted value kind.
    pub(crate) ty: ParamType,
    /// Whether the workflow must provide it (a default still counts as
    /// satisfying it).
    pub(crate) required: bool,
    /// Default applied when absent.
    pub(crate) default: Option<JsonValue>,
    /// Human description.
    pub(crate) description: String,
}

impl ParamSpec {
    /// Validate one provided value against this declaration.
    pub(crate) fn validate(&self, node_id: &str, value: &JsonValue) -> Result<(), WorkflowError> {
        let fail = |message: String| WorkflowError::InvalidParam {
            node_id: node_id.to_owned(),
            param: self.name.clone(),
            message,
        };
        match &self.ty {
            ParamType::Number => match value {
                JsonValue::Number(_) => value.ensure_finite().map_err(|_| {
                    fail("expected a finite number, found a non-finite one".to_owned())
                }),
                other => Err(fail(format!("expected a number, found {}", other.kind()))),
            },
            ParamType::Integer => match value.as_i64() {
                Some(_) => Ok(()),
                None => Err(fail(format!("expected an integer, found {}", value.kind()))),
            },
            ParamType::String => match value {
                JsonValue::String(_) => Ok(()),
                other => Err(fail(format!("expected a string, found {}", other.kind()))),
            },
            ParamType::Boolean => match value {
                JsonValue::Bool(_) => Ok(()),
                other => Err(fail(format!("expected a boolean, found {}", other.kind()))),
            },
            ParamType::Json => value
                .ensure_finite()
                .map_err(|_| fail("JSON parameters must be finite".to_owned())),
            ParamType::Enum(options) => match value.as_str() {
                Some(text) if options.iter().any(|option| option == text) => Ok(()),
                Some(text) => Err(fail(format!("expected one of {options:?}, found {text:?}"))),
                None => Err(fail(format!(
                    "expected one of {options:?}, found {}",
                    value.kind()
                ))),
            },
        }
    }
}

/// Deterministic work budget declared by a node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum WorkBudget {
    /// Linear in the input size; no separate budget.
    Unbounded,
    /// Bounded by the crate's documented `MAX_*` work budgets.
    CrateLimits { notes: String },
    /// An explicit operation budget.
    Explicit { operation: String, limit: u64 },
}

/// Whether a running node can observe cancellation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CancellationSupport {
    /// Cooperative cancellation with a documented check interval.
    Supported { check_interval: String },
    /// Cannot be cancelled; the reason is part of the contract.
    Unsupported { reason: String },
}

/// Where a manifest came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NodeSource {
    /// Hand-declared semantic node.
    Curated,
    /// Generated from a `#[wasm_bindgen]` export.
    RawWasm { export: String },
}

/// Everything the browser/Node engine needs to know about one node
/// type.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NodeManifest {
    /// Unique node type name (`input.timeseries`, or the export name for
    /// raw nodes).
    pub(crate) name: String,
    /// Browser grouping.
    pub(crate) category: NodeCategory,
    /// Human description.
    pub(crate) description: String,
    /// Input ports in declaration order.
    pub(crate) inputs: Vec<PortSpec>,
    /// Output ports in declaration order.
    pub(crate) outputs: Vec<PortSpec>,
    /// Parameter schema in declaration order.
    pub(crate) params: Vec<ParamSpec>,
    /// Deterministic work budget.
    pub(crate) work_budget: WorkBudget,
    /// Cancellation contract.
    pub(crate) cancellation: CancellationSupport,
    /// Documentation link (repo-relative path or URL).
    pub(crate) docs_link: String,
    /// Provenance.
    pub(crate) source: NodeSource,
    /// Dynamic input port patterns (prefix-matched).
    pub(crate) dynamic_inputs: Vec<DynamicPortSpec>,
    /// Dynamic output port patterns (prefix-matched).
    pub(crate) dynamic_outputs: Vec<DynamicPortSpec>,
}

fn is_valid_encoded_port_segment(segment: &str) -> bool {
    if segment.is_empty() {
        return false;
    }
    let bytes = segment.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'%' {
            if i + 2 >= bytes.len() {
                return false;
            }
            let h1 = bytes[i + 1];
            let h2 = bytes[i + 2];
            if !h1.is_ascii_hexdigit() || !h2.is_ascii_hexdigit() {
                return false;
            }
            i += 3;
            continue;
        }
        let ok = b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.');
        if !ok {
            return false;
        }
        i += 1;
    }
    // Percent-decoding must produce valid UTF-8. (Rust strings are UTF-8, but the decoded
    // bytes could form an invalid sequence if someone encoded bad bytes.)
    let mut decoded: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut j = 0usize;
    while j < bytes.len() {
        if bytes[j] == b'%' {
            let hi = (bytes[j + 1] as char).to_digit(16).unwrap() as u8;
            let lo = (bytes[j + 2] as char).to_digit(16).unwrap() as u8;
            decoded.push((hi << 4) | lo);
            j += 3;
        } else {
            decoded.push(bytes[j]);
            j += 1;
        }
    }
    std::str::from_utf8(&decoded).is_ok()
}

fn is_valid_dynamic_port_suffix(prefix: &str, suffix: &str) -> bool {
    if suffix.is_empty() {
        return false;
    }
    match prefix {
        "in_" => {
            let bytes = suffix.as_bytes();
            if bytes.is_empty() {
                return false;
            }
            if bytes.len() == 1 {
                return bytes[0].is_ascii_digit();
            }
            bytes[0] > b'0' && bytes[0] <= b'9' && bytes.iter().all(u8::is_ascii_digit)
        }
        "fold_" => {
            // <digits>_(train|test)
            let (n, rest) = if let Some(r) = suffix.strip_suffix("_train") {
                (r, "_train")
            } else if let Some(r) = suffix.strip_suffix("_test") {
                (r, "_test")
            } else {
                return false;
            };
            let _ = rest;
            let bytes = n.as_bytes();
            if bytes.is_empty() {
                return false;
            }
            if bytes.len() == 1 {
                return bytes[0].is_ascii_digit();
            }
            bytes[0] > b'0' && bytes[0] <= b'9' && bytes.iter().all(u8::is_ascii_digit)
        }
        "out:col:" | "out:series:" => is_valid_encoded_port_segment(suffix),
        _ => !suffix.is_empty(),
    }
}

fn encode_dynamic_port_suffix(value: &str) -> String {
    // Must match JS encodeURIComponent + percent-encode !'()*~
    let mut out = String::with_capacity(value.len());
    for b in value.as_bytes() {
        let ch = *b as char;
        let unreserved = ch.is_ascii_alphanumeric() || matches!(*b, b'-' | b'_' | b'.');
        if unreserved {
            out.push(ch);
        } else {
            // encodeURIComponent leaves !'()*-._~ unescaped except we must also encode !'()* for port-name safety.
            // JS: encodeURIComponent leaves A-Z a-z 0-9 - _ . ! ~ * ' ( )
            // Then we additionally percent-encode ! ' ( ) * ~
            // So final unescaped set is A-Z a-z 0-9 - _ .
            use std::fmt::Write as _;
            let _ = write!(&mut out, "%{:02X}", b);
        }
    }
    // But the above encodes !'()*~ too, which is what we want. It also encodes characters
    // that encodeURIComponent would leave unescaped but that are safe to encode.
    // For compatibility with the JS path (encodeURIComponent then replace !'()*~), we must
    // produce the same bytes for the same UTF-8 input. encodeURIComponent leaves
    // A-Z a-z 0-9 - _ . ! ~ * ' ( ) unescaped; our JS then encodes !'()*~.
    // So the only chars left unescaped are A-Z a-z 0-9 - _ . which matches above.
    out
}

fn percent_encode_label_part(text: &str) -> String {
    let mut out = String::new();
    for b in text.as_bytes() {
        let ch = *b as char;
        if ch.is_ascii_alphanumeric() || matches!(*b, b'_' | b'.' | b'-' | b'~') {
            out.push(ch);
        } else {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "%{:02X}", b);
        }
    }
    out
}

fn canonical_series_key_from_labels(labels: &std::collections::BTreeMap<String, String>) -> String {
    let mut parts: Vec<String> = labels
        .iter()
        .map(|(k, v)| {
            format!(
                "{}={}",
                percent_encode_label_part(k),
                percent_encode_label_part(v)
            )
        })
        .collect();
    parts.sort();
    parts.join("|")
}

fn parse_canonical_series_key_string(
    key: &str,
) -> Option<std::collections::BTreeMap<String, String>> {
    if !key.contains('=') {
        return None;
    }
    let mut out = std::collections::BTreeMap::new();
    for part in key.split('|') {
        let idx = part.find('=')?;
        if idx == 0 {
            return None;
        }
        let raw_k = &part[..idx];
        let raw_v = &part[idx + 1..];
        let k = percent_decode_lossy(raw_k);
        let v = percent_decode_lossy(raw_v);
        out.insert(k, v);
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn percent_decode_lossy(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            ) {
                out.push(((hi << 4) | lo) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_owned())
}

fn canonicalize_selected_group_key(entry: &str, key_columns: &[String]) -> Option<String> {
    if let Some(parsed) = parse_canonical_series_key_string(entry) {
        return Some(canonical_series_key_from_labels(&parsed));
    }
    if key_columns.len() == 1 {
        let mut labels = std::collections::BTreeMap::new();
        labels.insert(key_columns[0].clone(), entry.to_owned());
        return Some(canonical_series_key_from_labels(&labels));
    }
    None
}

fn json_string(value: &JsonValue) -> Option<String> {
    match value {
        JsonValue::String(s) => Some(s.clone()),
        _ => None,
    }
}

fn json_i64(value: &JsonValue) -> Option<i64> {
    value.as_i64()
}

impl NodeManifest {
    /// Look up an input port.
    pub(crate) fn input(&self, name: &str) -> Option<PortSpec> {
        if let Some(port) = self.inputs.iter().find(|port| port.name == name) {
            return Some(port.clone());
        }
        self.dynamic_inputs.iter().find_map(|spec| {
            if name.starts_with(&spec.prefix) && name.len() > spec.prefix.len() {
                let suffix = &name[spec.prefix.len()..];
                if !is_valid_dynamic_port_suffix(&spec.prefix, suffix) {
                    return None;
                }
                Some(PortSpec {
                    name: name.to_owned(),
                    ty: spec.ty,
                    optional: spec.optional,
                    description: spec.description.clone(),
                })
            } else {
                None
            }
        })
    }

    /// Look up an output port.
    pub(crate) fn output(&self, name: &str) -> Option<PortSpec> {
        if let Some(port) = self.outputs.iter().find(|port| port.name == name) {
            return Some(port.clone());
        }
        self.dynamic_outputs.iter().find_map(|spec| {
            if name.starts_with(&spec.prefix) && name.len() > spec.prefix.len() {
                let suffix = &name[spec.prefix.len()..];
                if !is_valid_dynamic_port_suffix(&spec.prefix, suffix) {
                    return None;
                }
                Some(PortSpec {
                    name: name.to_owned(),
                    ty: spec.ty,
                    optional: spec.optional,
                    description: spec.description.clone(),
                })
            } else {
                None
            }
        })
    }

    fn dynamic_port_active_for_params(
        &self,
        spec: &DynamicPortSpec,
        suffix: &str,
        params: &std::collections::BTreeMap<String, JsonValue>,
    ) -> bool {
        match self.name.as_str() {
            "transform.split_columns" if spec.prefix == "out:col:" => {
                let cols = params.get("valueColumns").and_then(|v| v.as_array());
                match cols {
                    None => true, // unspecified => runtime emits all columns; cannot prove invalid
                    Some([]) => true,
                    Some(arr) => arr.iter().any(|v| match v {
                        JsonValue::String(s) => encode_dynamic_port_suffix(s) == suffix,
                        _ => false,
                    }),
                }
            }
            "transform.group_by_key" if spec.prefix == "out:series:" => {
                let selected = params.get("selectedKeys");
                match selected {
                    None => true,
                    Some(JsonValue::String(s)) if s == "all" => true,
                    Some(JsonValue::Array(arr)) => {
                        let key_columns: Vec<String> = params
                            .get("keyColumns")
                            .and_then(|v| v.as_array())
                            .map(|a| a.iter().filter_map(json_string).collect())
                            .filter(|v: &Vec<String>| !v.is_empty())
                            .unwrap_or_else(|| vec!["series_id".to_owned()]);
                        arr.iter().any(|v| {
                            let Some(k) = json_string(v) else {
                                return false;
                            };
                            if let Some(canonical) =
                                canonicalize_selected_group_key(&k, &key_columns)
                            {
                                if encode_dynamic_port_suffix(&canonical) == suffix {
                                    return true;
                                }
                            }
                            encode_dynamic_port_suffix(&k) == suffix
                        })
                    }
                    _ => true,
                }
            }
            "transform.temporal_split" if spec.prefix == "fold_" => {
                let mode = params
                    .get("mode")
                    .and_then(json_string)
                    .unwrap_or_else(|| "fraction".to_owned());
                if mode != "kfold" && mode != "rolling" {
                    return false;
                }
                let (n_str, _kind) = if let Some(r) = suffix.strip_suffix("_train") {
                    (r, "train")
                } else if let Some(r) = suffix.strip_suffix("_test") {
                    (r, "test")
                } else {
                    return false;
                };
                let Ok(idx) = n_str.parse::<i64>() else {
                    return false;
                };
                let folds = params.get("folds").and_then(json_i64).unwrap_or(5);
                folds > 0 && folds <= 200 && idx >= 0 && idx < folds
            }
            "transform.merge" if spec.prefix == "in_" => {
                // Any valid in_<n> is acceptable; count is dynamic.
                true
            }
            _ => true,
        }
    }

    /// Look up an output port with param-aware dynamic-port validation.
    pub(crate) fn output_for_params(
        &self,
        name: &str,
        params: &std::collections::BTreeMap<String, JsonValue>,
    ) -> Option<PortSpec> {
        if let Some(port) = self.outputs.iter().find(|port| port.name == name) {
            return Some(port.clone());
        }
        self.dynamic_outputs.iter().find_map(|spec| {
            if name.starts_with(&spec.prefix) && name.len() > spec.prefix.len() {
                let suffix = &name[spec.prefix.len()..];
                if !is_valid_dynamic_port_suffix(&spec.prefix, suffix) {
                    return None;
                }
                if !self.dynamic_port_active_for_params(spec, suffix, params) {
                    return None;
                }
                Some(PortSpec {
                    name: name.to_owned(),
                    ty: spec.ty,
                    optional: spec.optional,
                    description: spec.description.clone(),
                })
            } else {
                None
            }
        })
    }

    /// Look up an input port with param-aware dynamic-port validation.
    pub(crate) fn input_for_params(
        &self,
        name: &str,
        params: &std::collections::BTreeMap<String, JsonValue>,
    ) -> Option<PortSpec> {
        if let Some(port) = self.inputs.iter().find(|port| port.name == name) {
            return Some(port.clone());
        }
        self.dynamic_inputs.iter().find_map(|spec| {
            if name.starts_with(&spec.prefix) && name.len() > spec.prefix.len() {
                let suffix = &name[spec.prefix.len()..];
                if !is_valid_dynamic_port_suffix(&spec.prefix, suffix) {
                    return None;
                }
                if !self.dynamic_port_active_for_params(spec, suffix, params) {
                    return None;
                }
                Some(PortSpec {
                    name: name.to_owned(),
                    ty: spec.ty,
                    optional: spec.optional,
                    description: spec.description.clone(),
                })
            } else {
                None
            }
        })
    }

    /// Look up a parameter declaration.
    pub(crate) fn param(&self, name: &str) -> Option<&ParamSpec> {
        self.params.iter().find(|param| param.name == name)
    }

    /// Structural validation of the manifest itself.
    pub(crate) fn validate(&self) -> Result<(), WorkflowError> {
        let fail = |message: String| WorkflowError::InvalidNodeManifest {
            name: self.name.clone(),
            message,
        };
        super::id::validate_id(&self.name).map_err(|error| fail(error.to_string()))?;
        if self.description.trim().is_empty() {
            return Err(fail("description must not be empty".to_owned()));
        }
        if self.docs_link.trim().is_empty() {
            return Err(fail("docs_link must not be empty".to_owned()));
        }
        // The same name may appear once as an input and once as an output
        // (a stream threaded through a node, e.g. `series` -> `series`);
        // an edge reference is always qualified by direction.
        for (direction, ports) in [("input", &self.inputs), ("output", &self.outputs)] {
            let mut port_names = std::collections::BTreeSet::new();
            for port in ports {
                validate_port_name(&port.name).map_err(|error| fail(error.to_string()))?;
                if !port_names.insert(port.name.clone()) {
                    return Err(fail(format!(
                        "duplicate {direction} port name {:?}",
                        port.name
                    )));
                }
            }
        }
        let mut param_names = std::collections::BTreeSet::new();
        for param in &self.params {
            if param.name.trim().is_empty() {
                return Err(fail("parameter names must not be empty".to_owned()));
            }
            if !param_names.insert(param.name.clone()) {
                return Err(fail(format!("duplicate parameter {:?}", param.name)));
            }
            if let Some(default) = &param.default {
                param.validate(&self.name, default)?;
            }
        }
        match &self.source {
            NodeSource::RawWasm { export } if export.is_empty() => {
                Err(fail("raw WASM source needs an export name".to_owned()))
            }
            _ => Ok(()),
        }
    }

    /// Merge defaults with the workflow-provided parameters, validating
    /// each value and requiring every required parameter.
    pub(crate) fn effective_params(
        &self,
        node_id: &str,
        provided: &std::collections::BTreeMap<String, JsonValue>,
    ) -> Result<std::collections::BTreeMap<String, JsonValue>, WorkflowError> {
        let mut effective = std::collections::BTreeMap::new();
        for param in &self.params {
            if let Some(default) = &param.default {
                effective.insert(param.name.clone(), default.clone());
            }
        }
        for (name, value) in provided {
            let Some(param) = self.param(name) else {
                return Err(WorkflowError::UnknownParam {
                    node_id: node_id.to_owned(),
                    param: name.clone(),
                });
            };
            param.validate(node_id, value)?;
            effective.insert(name.clone(), value.clone());
        }
        for param in &self.params {
            if param.required && !effective.contains_key(&param.name) {
                return Err(WorkflowError::MissingParam {
                    node_id: node_id.to_owned(),
                    param: param.name.clone(),
                });
            }
        }
        Ok(effective)
    }
}

/// A validated, name-sorted collection of manifests.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NodeRegistry {
    manifests: Vec<NodeManifest>,
}

impl NodeRegistry {
    /// Validate and construct; rejects duplicate and malformed
    /// manifests, then sorts by name for deterministic iteration.
    pub(crate) fn new(mut manifests: Vec<NodeManifest>) -> Result<Self, WorkflowError> {
        for manifest in &manifests {
            manifest.validate()?;
        }
        manifests.sort_by(|left, right| left.name.cmp(&right.name));
        for pair in manifests.windows(2) {
            if pair[0].name == pair[1].name {
                return Err(WorkflowError::DuplicateNodeManifest {
                    name: pair[0].name.clone(),
                });
            }
        }
        Ok(Self { manifests })
    }

    /// The standard registry: curated semantic nodes plus every raw WASM
    /// export generated from `src/ffi.rs`.
    pub(crate) fn standard() -> Result<Self, WorkflowError> {
        let mut manifests = curated_nodes();
        for spec in RAW_NODE_SPECS {
            manifests.push(raw_manifest(spec)?);
        }
        Self::new(manifests)
    }

    /// Look up one manifest.
    pub(crate) fn get(&self, name: &str) -> Option<&NodeManifest> {
        self.manifests
            .binary_search_by(|manifest| manifest.name.as_str().cmp(name))
            .ok()
            .and_then(|index| self.manifests.get(index))
    }

    /// Every manifest in name order.
    pub(crate) fn all(&self) -> &[NodeManifest] {
        &self.manifests
    }

    /// Curated manifests only.
    pub(crate) fn curated(&self) -> impl Iterator<Item = &NodeManifest> {
        self.manifests
            .iter()
            .filter(|manifest| manifest.source == NodeSource::Curated)
    }

    /// Raw WASM manifests only.
    pub(crate) fn raw_wasm(&self) -> impl Iterator<Item = &NodeManifest> {
        self.manifests
            .iter()
            .filter(|manifest| matches!(manifest.source, NodeSource::RawWasm { .. }))
    }

    /// Number of registered nodes.
    pub(crate) const fn len(&self) -> usize {
        self.manifests.len()
    }
}

fn raw_manifest(spec: &RawNodeSpec) -> Result<NodeManifest, WorkflowError> {
    let fail = |message: String| WorkflowError::InvalidNodeManifest {
        name: spec.name.to_owned(),
        message,
    };
    let convert = |ports: &[RawPortSpec], direction: &str| {
        ports
            .iter()
            .map(|port| {
                let ty = PortType::from_name(port.port_type).ok_or_else(|| {
                    fail(format!(
                        "generated {direction} port {:?} has unknown type {:?}",
                        port.name, port.port_type
                    ))
                })?;
                Ok(PortSpec {
                    name: port.name.to_owned(),
                    ty,
                    optional: port.optional,
                    description: format!(
                        "{direction} port generated from the WASM signature parameter {:?}",
                        port.name
                    ),
                })
            })
            .collect::<Result<Vec<_>, WorkflowError>>()
    };
    let description = if spec.description.trim().is_empty() {
        format!("Raw WASM export {}.", spec.name)
    } else {
        spec.description.to_owned()
    };
    let mut params: Vec<ParamSpec> = Vec::new();
    for p in spec.params {
        let ty = match p.param_type {
            "Number" => ParamType::Number,
            "Integer" => ParamType::Integer,
            "String" => ParamType::String,
            "Boolean" => ParamType::Boolean,
            "JSON" => ParamType::Json,
            other => {
                return Err(fail(format!(
                    "unknown raw param type {other:?} for {:?}",
                    p.name
                )))
            }
        };
        let default = match p.default {
            "__none__" => None,
            "__null__" => Some(JsonValue::Null),
            "time" => Some(JsonValue::from("time")),
            "value" => Some(JsonValue::from("value")),
            s => {
                // best-effort: treat as string literal default
                Some(JsonValue::from(s))
            }
        };
        params.push(ParamSpec {
            name: p.name.to_owned(),
            ty,
            required: p.required,
            default,
            description: p.description.to_owned(),
        });
    }
    Ok(NodeManifest {
        name: spec.name.to_owned(),
        category: NodeCategory::Advanced, // ticket: raw nodes in Advanced category
        description,
        inputs: convert(spec.inputs, "input")?,
        outputs: convert(spec.outputs, "output")?,
        params,
        work_budget: WorkBudget::CrateLimits {
            notes: "bounded by the crate's documented MAX_* work budgets".to_owned(),
        },
        cancellation: CancellationSupport::Unsupported {
            reason: "raw WASM calls run as a single synchronous FFI invocation; use the worker/runtime work-budget guard instead of mid-flight cancellation".to_owned(),
        },
        docs_link: "src/ffi.rs".to_owned(),
        source: NodeSource::RawWasm {
            export: spec.name.to_owned(),
        },
        dynamic_inputs: Vec::new(),
        dynamic_outputs: Vec::new(),
    })
}

fn port(name: &str, ty: PortType, description: &str) -> PortSpec {
    PortSpec {
        name: name.to_owned(),
        ty,
        optional: false,
        description: description.to_owned(),
    }
}

fn optional_port(name: &str, ty: PortType, description: &str) -> PortSpec {
    PortSpec {
        optional: true,
        ..port(name, ty, description)
    }
}

fn param(
    name: &str,
    ty: ParamType,
    required: bool,
    default: Option<JsonValue>,
    description: &str,
) -> ParamSpec {
    ParamSpec {
        name: name.to_owned(),
        ty,
        required,
        default,
        description: description.to_owned(),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "a manifest has exactly these eight declarative fields; a builder struct would hide the registry contract"
)]
fn curated(
    name: &str,
    category: NodeCategory,
    description: &str,
    inputs: Vec<PortSpec>,
    outputs: Vec<PortSpec>,
    params: Vec<ParamSpec>,
    work_budget: WorkBudget,
    cancellation: CancellationSupport,
) -> NodeManifest {
    NodeManifest {
        name: name.to_owned(),
        category,
        description: description.to_owned(),
        inputs,
        outputs,
        params,
        work_budget,
        cancellation,
        docs_link: "docs/workflow-foundation.md".to_owned(),
        source: NodeSource::Curated,
        dynamic_inputs: Vec::new(),
        dynamic_outputs: Vec::new(),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "a manifest has exactly these declarative fields; a builder struct would hide the registry contract"
)]
fn curated_dynamic(
    name: &str,
    category: NodeCategory,
    description: &str,
    inputs: Vec<PortSpec>,
    outputs: Vec<PortSpec>,
    params: Vec<ParamSpec>,
    work_budget: WorkBudget,
    cancellation: CancellationSupport,
    dynamic_inputs: Vec<DynamicPortSpec>,
    dynamic_outputs: Vec<DynamicPortSpec>,
) -> NodeManifest {
    NodeManifest {
        name: name.to_owned(),
        category,
        description: description.to_owned(),
        inputs,
        outputs,
        params,
        work_budget,
        cancellation,
        docs_link: "docs/workflow-foundation.md".to_owned(),
        source: NodeSource::Curated,
        dynamic_inputs,
        dynamic_outputs,
    }
}

fn dyn_port(prefix: &str, ty: PortType, optional: bool, description: &str) -> DynamicPortSpec {
    DynamicPortSpec {
        prefix: prefix.to_owned(),
        ty,
        optional,
        description: description.to_owned(),
    }
}

fn compute_cancellation() -> CancellationSupport {
    CancellationSupport::Supported {
        check_interval: "cooperatively between documented work units".to_owned(),
    }
}

fn crate_limits() -> WorkBudget {
    WorkBudget::CrateLimits {
        notes: "bounded by the crate's documented MAX_* work budgets".to_owned(),
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "one declarative catalogue of curated node manifests; splitting it would hide the registry contract"
)]
fn curated_nodes() -> Vec<NodeManifest> {
    use NodeCategory::{Forecast, Input, Model, Output, Transform};
    use PortType::{
        Analysis, Chart, Dataset, Forecast as ForecastType, Json, Metrics, Residuals, String,
        Table, TimeSeriesSet,
    };
    vec![
        curated(
            "input.timeseries",
            Input,
            "Raw input: one time series from the workflow's raw input reference.",
            Vec::new(),
            vec![port("series", TimeSeriesSet, "Loaded time series")],
            Vec::new(),
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported {
                reason: "input loading is a single bounded read".to_owned(),
            },
        ),
        curated(
            "input.dataset",
            Input,
            "Raw input: a partitioned multi-series dataset.",
            Vec::new(),
            vec![port("dataset", Dataset, "Loaded dataset")],
            Vec::new(),
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported {
                reason: "input loading is a single bounded read".to_owned(),
            },
        ),
        curated(
            "input.raw",
            Input,
            "Raw input: an opaque JSON document from the raw input reference.",
            Vec::new(),
            vec![port("raw", Json, "Raw JSON document")],
            vec![param(
                "reference",
                ParamType::String,
                true,
                None,
                "Raw input id declared by the workflow",
            )],
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported {
                reason: "input loading is a single bounded read".to_owned(),
            },
        ),
        curated(
            "transform.difference",
            Transform,
            "Difference a series `order` times.",
            vec![port("series", TimeSeriesSet, "Input series")],
            vec![port("series", TimeSeriesSet, "Differenced series")],
            vec![param(
                "order",
                ParamType::Integer,
                true,
                Some(JsonValue::from(1_i64)),
                "Differencing order (>= 1)",
            )],
            crate_limits(),
            compute_cancellation(),
        ),
        curated(
            "transform.rolling_mean",
            Transform,
            "Trailing time-window rolling mean.",
            vec![port("series", TimeSeriesSet, "Input series")],
            vec![port("series", TimeSeriesSet, "Rolling mean")],
            vec![
                param(
                    "window_ms",
                    ParamType::Integer,
                    true,
                    None,
                    "Trailing window width in milliseconds",
                ),
                param(
                    "min_periods",
                    ParamType::Integer,
                    false,
                    Some(JsonValue::from(1_i64)),
                    "Minimum observations per window",
                ),
            ],
            crate_limits(),
            compute_cancellation(),
        ),
        curated(
            "transform.sort",
            Transform,
            "Stable sort of a series by timestamp.",
            vec![port("series", TimeSeriesSet, "Input series")],
            vec![port("series", TimeSeriesSet, "Sorted series")],
            vec![param(
                "direction",
                ParamType::Enum(vec!["ascending".to_owned(), "descending".to_owned()]),
                false,
                Some(JsonValue::from("ascending")),
                "Sort direction",
            )],
            WorkBudget::Unbounded,
            compute_cancellation(),
        ),
        curated(
            "model.ar",
            Model,
            "Fit an autoregressive model.",
            vec![port("series", TimeSeriesSet, "Training series")],
            vec![port("model", Json, "Fitted model descriptor")],
            vec![param(
                "order",
                ParamType::Integer,
                true,
                None,
                "AR order (>= 1)",
            )],
            crate_limits(),
            compute_cancellation(),
        ),
        curated(
            "forecast.ar",
            Forecast,
            "Forecast with an AR model, returning the forecast and its metrics.",
            vec![
                port("series", TimeSeriesSet, "History to condition on"),
                optional_port("model", Json, "Fitted model; refit when absent"),
            ],
            vec![
                port("forecast", ForecastType, "Point forecasts and intervals"),
                port("metrics", Metrics, "Training/backtest metrics"),
            ],
            vec![param(
                "horizon",
                ParamType::Integer,
                true,
                None,
                "Forecast horizon in observations (>= 1)",
            )],
            crate_limits(),
            compute_cancellation(),
        ),
        curated(
            "model.predict",
            Forecast,
            "Predict node: forecast a target with optional exogenous inputs.",
            vec![port("data", TimeSeriesSet, "Input time series set")],
            vec![
                port("forecast", ForecastType, "Forecasts and intervals"),
                port("residuals", Residuals, "Residuals"),
                port("metrics", Metrics, "Metrics"),
                optional_port("analysis", Analysis, "Analysis"),
            ],
            vec![
                param("targetColumn", ParamType::Json, true, None, "Target column"),
                param("timeColumn", ParamType::Json, false, None, "Time column"),
                param("seriesColumns", ParamType::Json, false, None, "Series columns"),
                param("exogColumns", ParamType::Json, false, None, "Exogenous columns"),
                param("model", ParamType::Json, false, None, "Forecast model"),
                param("modelParams", ParamType::Json, false, None, "Model params"),
                param("horizon", ParamType::Json, false, None, "Forecast horizon"),
                param("horizonMode", ParamType::Json, false, None, "Horizon mode"),
                param("frequency", ParamType::Json, false, None, "Frequency"),
                param("intervalLevel", ParamType::Json, false, None, "Interval level"),
                param("seasonalPeriod", ParamType::Json, false, None, "Seasonal period"),
                param("seed", ParamType::Json, false, None, "Seed"),
                param("evaluation", ParamType::Json, false, None, "Evaluation config"),
                param("outputVisibility", ParamType::Json, false, None, "Output visibility"),
            ],
            crate_limits(),
            compute_cancellation(),
        ),
        curated(
            "predict",
            Forecast,
            "Predict node (alias).",
            vec![port("data", TimeSeriesSet, "Input time series set")],
            vec![
                port("forecast", ForecastType, "Forecasts and intervals"),
                port("residuals", Residuals, "Residuals"),
                port("metrics", Metrics, "Metrics"),
                optional_port("analysis", Analysis, "Analysis"),
            ],
            vec![
                param("targetColumn", ParamType::Json, true, None, "Target column"),
                param("timeColumn", ParamType::Json, false, None, "Time column"),
                param("seriesColumns", ParamType::Json, false, None, "Series columns"),
                param("exogColumns", ParamType::Json, false, None, "Exogenous columns"),
                param("model", ParamType::Json, false, None, "Forecast model"),
                param("modelParams", ParamType::Json, false, None, "Model params"),
                param("horizon", ParamType::Json, false, None, "Forecast horizon"),
                param("horizonMode", ParamType::Json, false, None, "Horizon mode"),
                param("frequency", ParamType::Json, false, None, "Frequency"),
                param("intervalLevel", ParamType::Json, false, None, "Interval level"),
                param("seasonalPeriod", ParamType::Json, false, None, "Seasonal period"),
                param("seed", ParamType::Json, false, None, "Seed"),
                param("evaluation", ParamType::Json, false, None, "Evaluation config"),
                param("outputVisibility", ParamType::Json, false, None, "Output visibility"),
            ],
            crate_limits(),
            compute_cancellation(),
        ),
        curated(
            "evaluate.mae",
            NodeCategory::Evaluation,
            "Mean absolute error of a forecast.",
            vec![port("forecast", ForecastType, "Forecast to score")],
            vec![port("metrics", Metrics, "MAE and related metrics")],
            Vec::new(),
            WorkBudget::Unbounded,
            compute_cancellation(),
        ),
        curated(
            "metrics.summary",
            NodeCategory::Evaluation,
            "Render a metrics record as a JSON summary.",
            vec![port("metrics", Metrics, "Metrics to summarise")],
            vec![port("summary", Json, "JSON summary")],
            Vec::new(),
            WorkBudget::Unbounded,
            compute_cancellation(),
        ),
        curated(
            "convert.dataset_to_table",
            Transform,
            "Explicitly widen a dataset to a table (no implicit coercion at ports).",
            vec![port("dataset", Dataset, "Input dataset")],
            vec![port(
                "table",
                Table,
                "Long table (timestamp, series_id, value)",
            )],
            Vec::new(),
            WorkBudget::Unbounded,
            compute_cancellation(),
        ),
        curated(
            "convert.timeseries_to_table",
            Transform,
            "Explicitly widen a time series to a table.",
            vec![port("series", TimeSeriesSet, "Input series")],
            vec![port(
                "table",
                Table,
                "Long table (timestamp, series_id, value)",
            )],
            Vec::new(),
            WorkBudget::Unbounded,
            compute_cancellation(),
        ),
        curated(
            "convert.table_to_json",
            Transform,
            "Explicitly encode a table as JSON.",
            vec![port("table", Table, "Input table")],
            vec![port("json", Json, "JSON rows")],
            Vec::new(),
            WorkBudget::Unbounded,
            compute_cancellation(),
        ),
        curated(
            "output.table",
            Output,
            "Terminal output: a table.",
            vec![port("table", Table, "Table to display")],
            Vec::new(),
            Vec::new(),
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported {
                reason: "terminal sinks do not compute".to_owned(),
            },
        ),
        curated(
            "output.dataset",
            Output,
            "Terminal output: a dataset.",
            vec![port("dataset", Dataset, "Dataset to display")],
            Vec::new(),
            Vec::new(),
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported {
                reason: "terminal sinks do not compute".to_owned(),
            },
        ),
        curated(
            "output.download",
            Output,
            "Offer a payload for download. Browser triggers explicit download only; CLI writes automatically.",
            vec![
                optional_port("data", Json, "Payload to download (Table/TimeSeriesSet/Forecast/Residuals/Metrics/Analysis/JSON/Chart)"),
                optional_port("json", Json, "Legacy JSON input (alias for data)"),
            ],
            vec![port("download", Json, "Download payload (content + metadata)")],
            vec![
                param("format", ParamType::Enum(vec!["csv".into(),"tsv".into(),"json".into()]), false, Some(JsonValue::from("json")), "Download format"),
                param("fileName", ParamType::String, false, Some(JsonValue::from("download")), "File name"),
                param("filename", ParamType::String, false, None, "Legacy filename alias"),
                param("includeMetadata", ParamType::Boolean, false, Some(JsonValue::Bool(true)), "Include metadata"),
            ],
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported { reason: "download is a terminal sink".to_owned() },
        ),
        curated(
            "meta.constant",
            NodeCategory::Meta,
            "Emit a constant JSON value.",
            Vec::new(),
            vec![port("value", Json, "The constant")],
            vec![param(
                "value",
                ParamType::Json,
                true,
                None,
                "Any finite JSON value",
            )],
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported {
                reason: "constant emission does not compute".to_owned(),
            },
        ),
        curated(
            "meta.series_key",
            NodeCategory::Meta,
            "Build a canonical composite series key from label pairs.",
            Vec::new(),
            vec![port("key", String, "Canonical key text")],
            vec![param(
                "labels",
                ParamType::Json,
                true,
                None,
                "Object of label -> value strings",
            )],
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported {
                reason: "key formatting is linear and bounded".to_owned(),
            },
        ),
        // -----------------------------------------------------------------
        // Core data / date / cleaning / feature nodes
        // -----------------------------------------------------------------
        curated(
            "input.table",
            Input,
            "Load a table from local input and emit a dataset or series set.",
            Vec::new(),
            vec![port(
                "data",
                TimeSeriesSet,
                "Loaded series set (or table when no time column is detected)",
            )],
            vec![
                param(
                    "format",
                    ParamType::Enum(vec![
                        "auto".into(),
                        "csv".into(),
                        "tsv".into(),
                        "json".into(),
                    ]),
                    false,
                    Some(JsonValue::from("auto")),
                    "Input format",
                ),
                param(
                    "delimiter",
                    ParamType::Enum(vec!["auto".into(), ",".into(), "\\t".into(), ";".into()]),
                    false,
                    Some(JsonValue::from("auto")),
                    "Field delimiter",
                ),
                param(
                    "hasHeader",
                    ParamType::Boolean,
                    false,
                    Some(JsonValue::Bool(true)),
                    "Whether the first row is a header",
                ),
                param(
                    "timeColumn",
                    ParamType::String,
                    false,
                    None,
                    "Time column name",
                ),
                param(
                    "timeFormat",
                    ParamType::Enum(vec![
                        "auto".into(),
                        "iso".into(),
                        "epoch_ms".into(),
                        "epoch_s".into(),
                        "custom".into(),
                    ]),
                    false,
                    Some(JsonValue::from("auto")),
                    "Timestamp parse mode",
                ),
                param(
                    "timezone",
                    ParamType::String,
                    false,
                    Some(JsonValue::from("UTC")),
                    "Timezone for parsed timestamps",
                ),
                param(
                    "wideOrLong",
                    ParamType::Enum(vec!["auto".into(), "wide".into(), "long".into()]),
                    false,
                    Some(JsonValue::from("auto")),
                    "Layout detection hint",
                ),
                param(
                    "seriesKeyColumns",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Array(Vec::new())),
                    "Columns identifying a series in long layout",
                ),
                param(
                    "valueColumns",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Array(Vec::new())),
                    "Value columns to load",
                ),
                param(
                    "missingMarkers",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Array(vec![
                        JsonValue::from(""),
                        JsonValue::from("NA"),
                        JsonValue::from("NaN"),
                        JsonValue::from("null"),
                    ])),
                    "Strings treated as missing",
                ),
            ],
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported {
                reason: "input loading is a single bounded read".to_owned(),
            },
        ),
        curated(
            "transform.add_dates",
            Transform,
            "Parse or synthesize a UTC time column and add calendar/Fourier/holiday date features.",
            vec![port("data", Table, "Input table or series set")],
            vec![port(
                "data",
                TimeSeriesSet,
                "Series set with canonical time and date features",
            )],
            vec![
                param(
                    "timeColumn",
                    ParamType::String,
                    false,
                    None,
                    "Existing time column to parse",
                ),
                param(
                    "timeFormat",
                    ParamType::Enum(vec![
                        "auto".into(),
                        "iso".into(),
                        "epoch_ms".into(),
                        "epoch_s".into(),
                        "custom".into(),
                    ]),
                    false,
                    Some(JsonValue::from("auto")),
                    "Timestamp parse mode when parsing",
                ),
                param(
                    "valueColumns",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Array(Vec::new())),
                    "Value columns to parse from table input",
                ),
                param(
                    "timezone",
                    ParamType::String,
                    false,
                    Some(JsonValue::from("UTC")),
                    "Timezone for parsing/local calendar features",
                ),
                param(
                    "parseMode",
                    ParamType::Enum(vec!["parse".into(), "synthesize".into()]),
                    false,
                    Some(JsonValue::from("parse")),
                    "Parse existing timestamps or synthesize a grid",
                ),
                param(
                    "frequency",
                    ParamType::Enum(vec!["auto".into(), "fixed".into(), "calendar".into()]),
                    false,
                    Some(JsonValue::from("auto")),
                    "Synthesis frequency mode",
                ),
                param(
                    "fixedStepMs",
                    ParamType::Number,
                    false,
                    None,
                    "Fixed synthesis step in milliseconds",
                ),
                param(
                    "calendarRule",
                    ParamType::Enum(vec![
                        "hourly".into(),
                        "daily".into(),
                        "weekly".into(),
                        "monthly".into(),
                        "quarterly".into(),
                        "yearly".into(),
                    ]),
                    false,
                    None,
                    "Calendar synthesis rule",
                ),
                param(
                    "features",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Array(vec![
                        JsonValue::from("year"),
                        JsonValue::from("month"),
                        JsonValue::from("week"),
                        JsonValue::from("day"),
                        JsonValue::from("hour"),
                        JsonValue::from("minute"),
                        JsonValue::from("second"),
                        JsonValue::from("dayOfWeek"),
                        JsonValue::from("dayOfYear"),
                        JsonValue::from("isWeekend"),
                        JsonValue::from("isBusinessDay"),
                        JsonValue::from("fourier"),
                        JsonValue::from("holiday"),
                    ])),
                    "Date features to emit",
                ),
                param(
                    "fourierPeriods",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Array(Vec::new())),
                    "Fourier periods",
                ),
                param(
                    "fourierOrder",
                    ParamType::Integer,
                    false,
                    Some(JsonValue::from(2_i64)),
                    "Fourier harmonics per period",
                ),
                param(
                    "holidayRegion",
                    ParamType::String,
                    false,
                    None,
                    "Holiday calendar region code",
                ),
            ],
            WorkBudget::Unbounded,
            compute_cancellation(),
        ),
        curated(
            "clean.remove_nans",
            NodeCategory::Clean,
            "Handle missing values and NaNs with a configurable per-series policy.",
            vec![port("data", TimeSeriesSet, "Input series set")],
            vec![port("data", TimeSeriesSet, "Cleaned series set")],
            vec![
                param(
                    "policy",
                    ParamType::Enum(vec![
                        "linear".into(),
                        "dropRows".into(),
                        "dropSeries".into(),
                        "ffill".into(),
                        "bfill".into(),
                        "nearest".into(),
                        "zero".into(),
                        "mean".into(),
                        "error".into(),
                    ]),
                    false,
                    Some(JsonValue::from("linear")),
                    "Missing-value policy",
                ),
                param(
                    "columns",
                    ParamType::Json,
                    false,
                    Some(JsonValue::from("all-value")),
                    "Columns to clean or \"all-value\"",
                ),
                param(
                    "maxGap",
                    ParamType::Json,
                    false,
                    None,
                    "Maximum gap to fill as row count or duration string (null = no max)",
                ),
                param(
                    "perSeries",
                    ParamType::Boolean,
                    false,
                    Some(JsonValue::Bool(true)),
                    "Apply policy per series",
                ),
                param(
                    "reportCounts",
                    ParamType::Boolean,
                    false,
                    Some(JsonValue::Bool(true)),
                    "Report affected/filled/dropped counts",
                ),
            ],
            WorkBudget::Unbounded,
            compute_cancellation(),
        ),
        curated(
            "feature.select",
            NodeCategory::Feature,
            "Rank/select features against a target with leakage linting.",
            vec![port("data", TimeSeriesSet, "Input series set")],
            vec![
                port("data", TimeSeriesSet, "Dataset with selected features"),
                port("ranking", Table, "Feature ranking table"),
            ],
            vec![
                param(
                    "target",
                    ParamType::String,
                    false,
                    None,
                    "Target column name",
                ),
                param(
                    "method",
                    ParamType::Enum(vec![
                        "pearson".into(),
                        "spearman".into(),
                        "mutualInformation".into(),
                        "fRegression".into(),
                        "randomForest".into(),
                        "rfe".into(),
                    ]),
                    false,
                    Some(JsonValue::from("pearson")),
                    "Ranking method",
                ),
                param(
                    "mode",
                    ParamType::Enum(vec!["supervised".into(), "unsupervised".into()]),
                    false,
                    Some(JsonValue::from("supervised")),
                    "Selection mode",
                ),
                param(
                    "topK",
                    ParamType::Integer,
                    false,
                    None,
                    "Keep top K features",
                ),
                param(
                    "threshold",
                    ParamType::Number,
                    false,
                    None,
                    "Minimum score threshold",
                ),
                param(
                    "maxLag",
                    ParamType::Integer,
                    false,
                    None,
                    "Max lag for leakage/lag checks",
                ),
                param(
                    "features",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Array(Vec::new())),
                    "Candidate feature columns (empty = all non-target)",
                ),
                param(
                    "leakageLint",
                    ParamType::Boolean,
                    false,
                    Some(JsonValue::Bool(true)),
                    "Warn on target-derived/leaky features",
                ),
            ],
            crate_limits(),
            compute_cancellation(),
        ),
        curated(
            "transform.select_rename_role",
            Transform,
            "Select, rename, and assign roles to columns.",
            vec![port("data", Table, "Input table or series set")],
            vec![port("data", Table, "Transformed table")],
            vec![
                param(
                    "select",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Array(Vec::new())),
                    "Columns to keep (empty = keep all)",
                ),
                param(
                    "renames",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Object(std::collections::BTreeMap::new())),
                    "Map of oldName -> newName",
                ),
                param(
                    "roles",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Object(std::collections::BTreeMap::new())),
                    "Map of column -> role",
                ),
            ],
            WorkBudget::Unbounded,
            compute_cancellation(),
        ),
        curated(
            "transform.sort_dedupe",
            Transform,
            "Sort rows and resolve duplicate keys with a configurable policy.",
            vec![port("data", Table, "Input table or series set")],
            vec![port("data", Table, "Sorted/deduped table")],
            vec![
                param(
                    "sortBy",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Array(vec![JsonValue::from("time")])),
                    "Sort columns in order",
                ),
                param(
                    "duplicatePolicy",
                    ParamType::Enum(vec![
                        "error".into(),
                        "dropFirst".into(),
                        "dropLast".into(),
                        "mean".into(),
                        "sum".into(),
                    ]),
                    false,
                    Some(JsonValue::from("error")),
                    "Duplicate key policy",
                ),
            ],
            WorkBudget::Unbounded,
            compute_cancellation(),
        ),
        curated(
            "transform.filter_rows",
            Transform,
            "Filter rows by typed predicates (no expression eval).",
            vec![port("data", Table, "Input table or series set")],
            vec![port("data", Table, "Filtered table")],
            vec![param(
                "predicates",
                ParamType::Json,
                false,
                Some(JsonValue::Array(Vec::new())),
                "List of {column, operator, value} predicates",
            )],
            WorkBudget::Unbounded,
            compute_cancellation(),
        ),
        curated(
            "transform.resample",
            Transform,
            "Resample series to a fixed frequency with aggregation and gap policy.",
            vec![port("data", Table, "Input table or series set")],
            vec![port("data", TimeSeriesSet, "Resampled series set")],
            vec![
                param(
                    "frequency",
                    ParamType::String,
                    true,
                    None,
                    "Target frequency (e.g. 1h, 1d, 3600000ms)",
                ),
                param(
                    "aggregation",
                    ParamType::Enum(vec![
                        "mean".into(),
                        "sum".into(),
                        "min".into(),
                        "max".into(),
                        "count".into(),
                        "last".into(),
                    ]),
                    false,
                    Some(JsonValue::from("mean")),
                    "Aggregation for buckets",
                ),
                param(
                    "gapPolicy",
                    ParamType::Enum(vec![
                        "null".into(),
                        "ffill".into(),
                        "bfill".into(),
                        "zero".into(),
                        "linear".into(),
                        "error".into(),
                    ]),
                    false,
                    Some(JsonValue::from("null")),
                    "Policy for empty buckets",
                ),
            ],
            WorkBudget::Unbounded,
            compute_cancellation(),
        ),
        curated(
            "transform.normalize",
            Transform,
            "Normalize/scale numeric columns.",
            vec![port("data", Table, "Input table or series set")],
            vec![port("data", TimeSeriesSet, "Scaled series set")],
            vec![
                param(
                    "method",
                    ParamType::Enum(vec!["zscore".into(), "minmax".into(), "robust".into()]),
                    false,
                    Some(JsonValue::from("zscore")),
                    "Scaling method",
                ),
                param(
                    "fitOn",
                    ParamType::Enum(vec!["full".into(), "train".into()]),
                    false,
                    Some(JsonValue::from("full")),
                    "Partition to fit statistics on",
                ),
                param(
                    "lintLeakage",
                    ParamType::Boolean,
                    false,
                    Some(JsonValue::Bool(true)),
                    "Warn when fitOn may leak",
                ),
                param(
                    "columns",
                    ParamType::Json,
                    false,
                    Some(JsonValue::from("all-value")),
                    "Columns to scale",
                ),
            ],
            WorkBudget::Unbounded,
            compute_cancellation(),
        ),
        curated(
            "transform.rolling_lag",
            Transform,
            "Create rolling window and lag/lead features with leakage warnings.",
            vec![port("data", Table, "Input table or series set")],
            vec![port(
                "data",
                TimeSeriesSet,
                "Series set with rolling/lag features",
            )],
            vec![
                param(
                    "window",
                    ParamType::Integer,
                    false,
                    None,
                    "Rolling window size (rows)",
                ),
                param(
                    "minPeriods",
                    ParamType::Integer,
                    false,
                    Some(JsonValue::from(1_i64)),
                    "Minimum observations per window",
                ),
                param(
                    "aggregations",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Array(vec![JsonValue::from("mean")])),
                    "Rolling aggregations",
                ),
                param(
                    "lags",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Array(Vec::new())),
                    "Lag steps (positive integers)",
                ),
                param(
                    "leads",
                    ParamType::Json,
                    false,
                    Some(JsonValue::Array(Vec::new())),
                    "Lead steps (positive integers)",
                ),
                param(
                    "columns",
                    ParamType::Json,
                    false,
                    Some(JsonValue::from("all-value")),
                    "Source columns",
                ),
            ],
            crate_limits(),
            compute_cancellation(),
        ),
        curated_dynamic(
            "transform.split_columns",
            Transform,
            "Split a series set into one output per selected value column, keeping shared columns.",
            vec![port("data", TimeSeriesSet, "Input series set")],
            vec![],
            vec![
                param("valueColumns", ParamType::Json, false, Some(JsonValue::Array(Vec::new())), "Value/feature columns to emit as separate outputs"),
                param("sharedColumns", ParamType::Json, false, Some(JsonValue::Null), "Columns to keep in every output (default: time + date_* columns)"),
                param("includeSeriesMetadata", ParamType::Boolean, false, Some(JsonValue::Bool(true)), "Preserve series metadata on each output"),
            ],
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported { reason: "column split is a bounded in-memory projection".to_owned() },
            vec![],
            vec![dyn_port("out:col:", TimeSeriesSet, false, "One output per selected column (out:col:<encoded column>)")],
        ),
        curated_dynamic(
            "transform.group_by_key",
            Transform,
            "Partition a long-format series set by key columns into a partitioned dataset and optional per-key outputs.",
            vec![port("data", TimeSeriesSet, "Input long-format series set")],
            vec![port("partitioned", TimeSeriesSet, "Partitioned series set containing all groups")],
            vec![
                param("keyColumns", ParamType::Json, false, Some(JsonValue::Array(vec![JsonValue::from("series_id")])), "Columns/labels that identify a series group"),
                param("selectedKeys", ParamType::Json, false, Some(JsonValue::from("all")), "Keys to expose as dynamic outputs (\"all\" or array of key strings)"),
                param("maxDynamicOutputs", ParamType::Integer, false, Some(JsonValue::from(50_i64)), "Maximum number of dynamic per-key outputs when selectedKeys=\"all\""),
            ],
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported { reason: "grouping is a bounded in-memory partition".to_owned() },
            vec![],
            vec![dyn_port("out:series:", TimeSeriesSet, false, "One output per selected series key (out:series:<encoded key>)")],
        ),
        curated_dynamic(
            "transform.temporal_split",
            Transform,
            "Split a time series by time into train/test (and optional folds) with deterministic semantics.",
            vec![port("data", TimeSeriesSet, "Input series set")],
            vec![
                port("train", TimeSeriesSet, "Training split"),
                port("test", TimeSeriesSet, "Test split"),
            ],
            vec![
                param("mode", ParamType::Enum(vec!["cutoff".into(),"fraction".into(),"rolling".into(),"kfold".into(),"group".into()]), false, Some(JsonValue::from("fraction")), "Temporal split mode"),
                param("cutoffTime", ParamType::Json, false, Some(JsonValue::Null), "Cutoff timestamp for cutoff mode"),
                param("trainFraction", ParamType::Number, false, Some(JsonValue::from(0.8_f64)), "Train fraction for fraction mode"),
                param("testHorizon", ParamType::Json, false, Some(JsonValue::Null), "Test horizon (row count)"),
                param("folds", ParamType::Integer, false, Some(JsonValue::from(5_i64)), "Number of folds for kfold/rolling modes"),
                param("gap", ParamType::Integer, false, Some(JsonValue::from(0_i64)), "Gap (rows) between train and test"),
                param("seriesMode", ParamType::Enum(vec!["global".into(),"perSeries".into()]), false, Some(JsonValue::from("global")), "Apply split globally or per series"),
                param("seed", ParamType::Integer, false, Some(JsonValue::from(42_i64)), "Deterministic seed"),
                param("shuffle", ParamType::Boolean, false, Some(JsonValue::Bool(false)), "Deterministic shuffle (only where allowed)"),
                param("groupColumn", ParamType::Json, false, Some(JsonValue::Null), "Group/date_feature column for group mode"),
            ],
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported { reason: "temporal split is a bounded in-memory partition".to_owned() },
            vec![],
            vec![dyn_port("fold_", TimeSeriesSet, true, "Fold outputs named fold_<i>_train / fold_<i>_test")],
        ),
        curated_dynamic(
            "transform.merge",
            Transform,
            "Merge or concatenate multiple series-set inputs with explicit join/fill/collision semantics.",
            vec![
                port("in_0", TimeSeriesSet, "First input series set"),
                port("in_1", TimeSeriesSet, "Second input series set"),
            ],
            vec![port("data", TimeSeriesSet, "Merged/concatenated series set")],
            vec![
                param("mode", ParamType::Enum(vec!["join".into(),"concat".into()]), false, Some(JsonValue::from("join")), "Merge mode"),
                param("joinType", ParamType::Enum(vec!["outer".into(),"inner".into(),"left".into(),"right".into()]), false, Some(JsonValue::from("outer")), "Join type for join mode"),
                param("joinKeys", ParamType::Json, false, Some(JsonValue::Array(vec![JsonValue::from("time")])), "Join keys"),
                param("fill", ParamType::Enum(vec!["none".into(),"ffill".into(),"bfill".into(),"linear".into(),"nearest".into(),"asof".into(),"extrapolate".into(),"resample".into()]), false, Some(JsonValue::from("none")), "Fill strategy for missing aligned values"),
                param("ffillMaxGap", ParamType::Json, false, Some(JsonValue::Null), "Max gap for forward fill"),
                param("bfillMaxGap", ParamType::Json, false, Some(JsonValue::Null), "Max gap for backward fill"),
                param("linearMaxGap", ParamType::Json, false, Some(JsonValue::Null), "Max gap for linear interpolation"),
                param("asofToleranceMs", ParamType::Json, false, Some(JsonValue::Null), "As-of tolerance in ms"),
                param("extrapolateMaxGap", ParamType::Json, false, Some(JsonValue::Null), "Max gap for extrapolation"),
                param("resampleFrequency", ParamType::Json, false, Some(JsonValue::Null), "Resample frequency when fill=resample"),
                param("resampleAggregation", ParamType::Enum(vec!["mean".into(),"sum".into(),"min".into(),"max".into(),"count".into(),"last".into()]), false, Some(JsonValue::from("mean")), "Aggregation for resample fill"),
                param("columnCollisionPolicy", ParamType::Enum(vec!["error".into(),"coalesce".into(),"suffix".into()]), false, Some(JsonValue::from("coalesce")), "Policy for same-name value columns"),
                param("seriesKeyCollisionPolicy", ParamType::Enum(vec!["error".into(),"rename".into()]), false, Some(JsonValue::from("error")), "Policy for series key collisions in concat mode"),
                param("columnUnion", ParamType::Boolean, false, Some(JsonValue::Bool(false)), "Allow concat of inputs with different column schemas by unioning columns (missing values become null)"),
                param("unitMismatch", ParamType::Enum(vec!["error".into(),"allow".into(),"convert".into()]), false, Some(JsonValue::from("error")), "Explicit resolution when input units differ: error (default), allow, or convert (explicit opt-in)"),
                param("timezoneMismatch", ParamType::Enum(vec!["error".into(),"allow".into(),"align".into()]), false, Some(JsonValue::from("error")), "Explicit resolution when input timezones differ: error (default), allow, or align (explicit opt-in)"),
            ],
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported { reason: "merge is a bounded in-memory operation".to_owned() },
            vec![dyn_port("in_", TimeSeriesSet, true, "Additional merge inputs (in_0, in_1, ..., in_N)")],
            vec![],
        ),
        curated(
            "analyze.stats",
            NodeCategory::Evaluation,
            "Analyze a time series and emit summary statistics plus an analysis payload.",
            vec![port("data", TimeSeriesSet, "Input time series set")],
            vec![
                port("summary", Table, "Summary statistics table"),
                port("analysis", Analysis, "Analysis payload"),
            ],
            vec![
                param("columns", ParamType::Json, false, Some(JsonValue::from("all-numeric")), "Columns to analyze"),
                param("stats", ParamType::Json, false, Some(JsonValue::Array(vec![JsonValue::from("mean"),JsonValue::from("median"),JsonValue::from("std"),JsonValue::from("min"),JsonValue::from("max"),JsonValue::from("sum"),JsonValue::from("count"),JsonValue::from("missing"),JsonValue::from("quantiles")])), "Statistics to compute"),
                param("quantiles", ParamType::Json, false, Some(JsonValue::Array(vec![JsonValue::from(0.25_f64),JsonValue::from(0.5_f64),JsonValue::from(0.75_f64)])), "Quantiles to compute"),
                param("perSeries", ParamType::Boolean, false, Some(JsonValue::Bool(true)), "Include per-series analysis"),
                param("groupBySeries", ParamType::Boolean, false, Some(JsonValue::Bool(true)), "Group results by series"),
            ],
            WorkBudget::CrateLimits { notes: "bounded by crate limits".to_owned() },
            compute_cancellation(),
        ),
        curated(
            "evaluate.backtest",
            NodeCategory::Evaluation,
            "Evaluate predictions against actuals (backtest).",
            vec![
                port("actual", TimeSeriesSet, "Actual values"),
                optional_port("predicted", TimeSeriesSet, "Predicted values"),
            ],
            vec![
                port("metrics", Metrics, "Evaluation metrics"),
                port("residuals", Residuals, "Residuals"),
            ],
            vec![
                param("actualColumn", ParamType::String, false, None, "Actual column name"),
                param("predictedColumn", ParamType::String, false, None, "Predicted column name"),
                param("metrics", ParamType::Json, false, Some(JsonValue::Array(vec![JsonValue::from("mae"),JsonValue::from("rmse"),JsonValue::from("mape"),JsonValue::from("smape"),JsonValue::from("bias"),JsonValue::from("r2")])), "Metrics to compute"),
                param("evaluation", ParamType::Enum(vec!["holdout".into(),"in_sample".into()]), false, Some(JsonValue::from("in_sample")), "Evaluation mode"),
            ],
            WorkBudget::CrateLimits { notes: "bounded by crate limits".to_owned() },
            compute_cancellation(),
        ),
        curated(
            "transform.decompose",
            Transform,
            "Decompose a series into trend, seasonal and residual components.",
            vec![port("data", TimeSeriesSet, "Input time series set")],
            vec![port("data", TimeSeriesSet, "Series with decomposed components")],
            vec![
                param("targetColumn", ParamType::String, false, None, "Target column"),
                param("method", ParamType::Enum(vec!["additive".into(),"multiplicative".into()]), false, Some(JsonValue::from("additive")), "Decomposition method"),
                param("period", ParamType::Number, true, None, "Seasonal period"),
                param("model", ParamType::Enum(vec!["classical".into(),"stl".into()]), false, Some(JsonValue::from("classical")), "Decomposition model"),
            ],
            WorkBudget::CrateLimits { notes: "bounded by crate limits".to_owned() },
            compute_cancellation(),
        ),
        curated(
            "transform.anomaly",
            Transform,
            "Detect anomalies in a series.",
            vec![port("data", TimeSeriesSet, "Input time series set")],
            vec![port("data", TimeSeriesSet, "Series with anomaly flags and scores")],
            vec![
                param("targetColumn", ParamType::String, false, None, "Target column"),
                param("method", ParamType::Enum(vec!["zscore".into(),"iqr".into(),"rolling".into()]), false, Some(JsonValue::from("zscore")), "Anomaly method"),
                param("threshold", ParamType::Number, false, Some(JsonValue::from(3_f64)), "Anomaly threshold"),
                param("window", ParamType::Json, false, Some(JsonValue::Null), "Rolling window size"),
            ],
            WorkBudget::CrateLimits { notes: "bounded by crate limits".to_owned() },
            compute_cancellation(),
        ),
        curated(
            "output.chart",
            Output,
            "Render a chart specification from a payload.",
            vec![port("data", Json, "Input data (TimeSeriesSet, Forecast, Residuals or Metrics)")],
            vec![port("chart", Chart, "Chart specification")],
            vec![
                param("chartType", ParamType::Enum(vec!["line".into(),"bar".into(),"area".into(),"area-band".into(),"multi".into()]), false, Some(JsonValue::from("line")), "Chart type"),
                param("xColumn", ParamType::String, false, Some(JsonValue::from("time")), "X column"),
                param("yColumns", ParamType::Json, false, Some(JsonValue::Array(vec![])), "Y columns"),
                param("lowerColumn", ParamType::Json, false, Some(JsonValue::Null), "Lower bound column"),
                param("upperColumn", ParamType::Json, false, Some(JsonValue::Null), "Upper bound column"),
                param("yScale", ParamType::Enum(vec!["linear".into(),"log".into()]), false, Some(JsonValue::from("linear")), "Y scale"),
                param("legend", ParamType::Boolean, false, Some(JsonValue::Bool(true)), "Show legend"),
            ],
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported { reason: "chart rendering is a bounded projection".to_owned() },
        ),
        curated(
            "download",
            Output,
            "Offer a payload for download. Browser triggers explicit download only; CLI writes automatically.",
            vec![
                optional_port("data", Json, "Payload to download (Table/TimeSeriesSet/Forecast/Residuals/Metrics/Analysis/JSON/Chart)"),
                optional_port("json", Json, "Legacy JSON input (alias for data)"),
            ],
            vec![port("download", Json, "Download payload (content + metadata)")],
            vec![
                param("format", ParamType::Enum(vec!["csv".into(),"tsv".into(),"json".into()]), false, Some(JsonValue::from("json")), "Download format"),
                param("fileName", ParamType::String, false, Some(JsonValue::from("download")), "File name"),
                param("filename", ParamType::String, false, None, "Legacy filename alias"),
                param("includeMetadata", ParamType::Boolean, false, Some(JsonValue::Bool(true)), "Include metadata"),
            ],
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported { reason: "download is a terminal sink".to_owned() },
        ),
        curated(
            "meta.assert",
            NodeCategory::Meta,
            "Assert conditions on a payload and emit status.",
            vec![port("data", Json, "Payload to validate")],
            vec![
                port("status", Json, "Validation status"),
                optional_port("data", Json, "Passthrough data"),
            ],
            vec![
                param("assertions", ParamType::Json, false, Some(JsonValue::Array(vec![])), "Assertions to check"),
                param("logLevel", ParamType::Enum(vec!["info".into(),"warn".into(),"error".into()]), false, Some(JsonValue::from("info")), "Log level"),
            ],
            WorkBudget::Unbounded,
            CancellationSupport::Unsupported { reason: "assertion check is a bounded scan".to_owned() },
        ),
    ]
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{NodeCategory, NodeRegistry, NodeSource, ParamType, PortType, WorkBudget};
    use crate::workflow::error::WorkflowError;
    use crate::workflow::json::JsonValue;

    fn registry() -> NodeRegistry {
        NodeRegistry::standard().expect("the standard registry is valid")
    }

    #[test]
    fn standard_registry_has_curated_and_generated_nodes() {
        let registry = registry();
        assert!(registry.len() > 20);
        for name in [
            "input.timeseries",
            "input.dataset",
            "transform.difference",
            "forecast.ar",
            "output.table",
            "metrics.summary",
        ] {
            let manifest = registry
                .get(name)
                .unwrap_or_else(|| panic!("missing {name}"));
            assert_eq!(manifest.source, NodeSource::Curated);
            assert!(!manifest.docs_link.is_empty());
        }
        assert!(registry.curated().count() >= 15);
        assert_eq!(registry.raw_wasm().count(), 91);
        assert!(registry
            .raw_wasm()
            .all(|manifest| manifest.category == NodeCategory::Advanced));
    }

    #[test]
    fn raw_nodes_match_the_wasm_exports_exactly() {
        let source = include_str!("../ffi.rs");
        let export_count = source.matches("\n#[wasm_bindgen]\n").count();
        let registry = registry();
        assert_eq!(registry.raw_wasm().count(), export_count);
        for manifest in registry.raw_wasm() {
            let NodeSource::RawWasm { export } = &manifest.source else {
                panic!("raw_wasm() returned a curated manifest");
            };
            assert_eq!(manifest.name, *export);
            assert!(
                source.contains(&format!("pub fn {export}(")),
                "generated node {export} has no matching export"
            );
            assert!(
                !manifest.description.trim().is_empty(),
                "generated node {export} lost its doc description"
            );
            assert!(
                manifest.description.contains("Signature:"),
                "generated node {export} missing signature"
            );
            assert_eq!(manifest.docs_link, "src/ffi.rs");
        }
        // A multi-line `#[allow(...)]` between the doc block and the
        // export must not hide the description.
        let pm = registry.get("placeholder_mean").expect("raw export");
        assert!(pm.description.contains(
            "Placeholder mean of an owned flat `Vec<f64>` (`Float64Array` / `number[]` in JS), demonstrating the owned-input shape at the boundary."
        ));
    }

    #[test]
    fn raw_ports_are_derived_from_the_signature() {
        let registry = registry();
        let summary = registry.get("placeholder_summary").expect("raw export");
        // Array args become input ports; scalar args become params.
        let inputs: Vec<(&str, PortType)> = summary
            .inputs
            .iter()
            .map(|port| (port.name.as_str(), port.ty))
            .collect();
        assert_eq!(
            inputs,
            vec![
                ("timestamps_ms", PortType::TimeSeriesSet),
                ("values", PortType::TimeSeriesSet),
            ]
        );
        // Scalar string arg is exposed as a param, not an input port.
        assert!(summary.params.iter().any(|p| p.name == "options"));
        // Column selector params exist for array inputs.
        assert!(summary
            .params
            .iter()
            .any(|p| p.name == "timestamps_msColumn"));
        assert!(summary.params.iter().any(|p| p.name == "valuesColumn"));
        assert_eq!(summary.outputs.len(), 1);
        assert_eq!(summary.outputs[0].ty, PortType::String);

        let gaps = registry.get("largest_gap_ms").expect("raw export");
        assert_eq!(gaps.inputs[0].ty, PortType::TimeSeriesSet);
        assert_eq!(gaps.outputs[0].ty, PortType::Number);

        let selection = registry
            .get("feature_selection_series")
            .expect("raw export");
        // Scalar optional args are exposed as params (not ports) in the raw-node contract.
        let optional_params: Vec<&str> = selection
            .params
            .iter()
            .filter(|p| !p.required)
            .map(|p| p.name.as_str())
            .collect();
        for name in ["k", "threshold", "threshold_mode", "mutual_info_mode"] {
            assert!(
                optional_params.contains(&name),
                "missing optional param {name}"
            );
        }
        assert!(matches!(
            selection.work_budget,
            WorkBudget::CrateLimits { .. }
        ));
    }

    #[test]
    fn effective_params_applies_defaults_and_validates() {
        let registry = registry();
        let manifest = registry.get("transform.rolling_mean").expect("curated");
        let mut provided = BTreeMap::new();
        assert!(matches!(
            manifest.effective_params("n1", &provided),
            Err(WorkflowError::MissingParam { .. })
        ));
        provided.insert("window_ms".to_owned(), JsonValue::from(1_000_i64));
        let effective = manifest.effective_params("n1", &provided).expect("valid");
        assert_eq!(
            effective.get("window_ms"),
            Some(&JsonValue::from(1_000_i64))
        );
        assert_eq!(effective.get("min_periods"), Some(&JsonValue::from(1_i64)));

        provided.insert("bogus".to_owned(), JsonValue::Null);
        let error = manifest
            .effective_params("n1", &provided)
            .expect_err("unknown");
        assert!(matches!(error, WorkflowError::UnknownParam { .. }));
        assert!(error.to_string().contains("n1"));

        provided.remove("bogus");
        provided.insert("window_ms".to_owned(), JsonValue::from("wide"));
        assert!(matches!(
            manifest.effective_params("n1", &provided),
            Err(WorkflowError::InvalidParam { .. })
        ));

        let sort = registry.get("transform.sort").expect("curated");
        let mut params = BTreeMap::new();
        params.insert("direction".to_owned(), JsonValue::from("sideways"));
        assert!(matches!(
            sort.effective_params("n2", &params),
            Err(WorkflowError::InvalidParam { .. })
        ));
        params.insert("direction".to_owned(), JsonValue::from("descending"));
        sort.effective_params("n2", &params).expect("valid enum");
    }

    #[test]
    fn duplicate_and_malformed_manifests_are_rejected() {
        let registry = registry();
        let manifest = registry.get("input.timeseries").expect("curated").clone();
        let error = NodeRegistry::new(vec![manifest.clone(), manifest.clone()])
            .expect_err("duplicate names");
        assert!(matches!(error, WorkflowError::DuplicateNodeManifest { .. }));

        let mut malformed = manifest;
        malformed.outputs[0].name = String::new();
        assert!(matches!(
            NodeRegistry::new(vec![malformed]),
            Err(WorkflowError::InvalidNodeManifest { .. })
        ));
    }

    #[test]
    fn categories_round_trip() {
        for category in [
            NodeCategory::Input,
            NodeCategory::Clean,
            NodeCategory::Transform,
            NodeCategory::Feature,
            NodeCategory::Model,
            NodeCategory::Forecast,
            NodeCategory::Evaluation,
            NodeCategory::Output,
            NodeCategory::RawWasm,
            NodeCategory::Meta,
        ] {
            assert_eq!(NodeCategory::from_name(category.name()), Some(category));
        }
        assert_eq!(NodeCategory::from_name("unknown"), None);
    }

    #[test]
    fn param_types_render_their_contract() {
        assert_eq!(ParamType::Integer.name(), "Integer");
        assert_eq!(
            ParamType::Enum(vec!["a".to_owned(), "b".to_owned()]).name(),
            "Enum(a|b)"
        );
    }
}
