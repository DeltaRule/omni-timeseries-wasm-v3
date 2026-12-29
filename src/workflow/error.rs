//! One error type for the workflow foundation: every variant, its
//! stable machine-readable code, and its human message.
//!
//! Like [`crate::error::SeriesError`] the codes are a compatibility
//! surface of their own: one code per variant, never reused or
//! renamed for a different meaning. The workflow modules are internal
//! Rust today (no `wasm_bindgen` boundary), so there is no `JsValue`
//! conversion here; when the engine exports them the same
//! `[CODE] <message>` convention applies.

use std::fmt;

/// Error type for workflow schema, registry, port, dataset, codec and
/// adapter operations.
#[derive(Debug, PartialEq)]
pub(crate) enum WorkflowError {
    /// The JSON text is not valid JSON at `offset` bytes into the input.
    JsonSyntax { offset: usize, message: String },
    /// Arrays/objects nested deeper than the parser's stack-safety cap.
    JsonDepthExceeded { limit: usize },
    /// A JSON number was NaN or infinite, which JSON cannot represent.
    JsonNonFiniteNumber,
    /// A JSON value had a different shape than the caller required.
    JsonType {
        expected: &'static str,
        found: &'static str,
    },
    /// The workflow declares a schema version this build cannot read
    /// (missing, zero/negative, or newer than the newest supported).
    UnsupportedSchemaVersion { found: Option<i64>, supported: u32 },
    /// A workflow field is missing or malformed; `path` is a JSON path
    /// such as `nodes[2].params.order`.
    InvalidSchema { path: String, message: String },
    /// Two workflow nodes share an id.
    DuplicateNodeId { id: String },
    /// Two workflow edges share an id.
    DuplicateEdgeId { id: String },
    /// A node names a type absent from the registry.
    UnknownNodeType { kind: String },
    /// An edge names a port the node does not declare.
    UnknownPort {
        node_id: String,
        port: String,
        direction: &'static str,
    },
    /// An edge endpoint names a missing node.
    DanglingEdge { edge_id: String, endpoint: String },
    /// An output port type cannot feed an input port type.
    PortTypeMismatch {
        from_ref: String,
        from_type: String,
        to_ref: String,
        to_type: String,
    },
    /// The same connection is declared twice.
    DuplicateEdge { from: String, to: String },
    /// The node graph is not acyclic; `path` lists the cycle in order.
    CycleDetected { path: Vec<String> },
    /// A node carries a parameter the manifest does not declare.
    UnknownParam { node_id: String, param: String },
    /// A manifest-declared required parameter is absent.
    MissingParam { node_id: String, param: String },
    /// A parameter value does not match its declared schema.
    InvalidParam {
        node_id: String,
        param: String,
        message: String,
    },
    /// A node declares the same parameter twice.
    DuplicateParam { node_id: String, param: String },
    /// No migration path exists between the requested versions.
    UnsupportedMigration { from: u32, to: u32 },
    /// Two registry entries share a name.
    DuplicateNodeManifest { name: String },
    /// A registry entry is malformed.
    InvalidNodeManifest { name: String, message: String },
    /// A composite series key is malformed.
    InvalidSeriesKey { key: String, message: String },
    /// Two series in one dataset share a composite key.
    DuplicateSeriesKey { key: String },
    /// Two sources disagree about one metadata field.
    MetadataCollision {
        key: String,
        first: String,
        second: String,
    },
    /// A columnar table has two columns with the same name.
    DuplicateColumn { name: String },
    /// A required column is absent from a columnar table.
    MissingColumn { name: String },
    /// A column holds a different logical type than the operation needs.
    ColumnTypeMismatch {
        column: String,
        expected: &'static str,
        found: &'static str,
    },
    /// A column's length disagrees with another column or the row count.
    ColumnLengthMismatch {
        column: String,
        expected: usize,
        found: usize,
    },
    /// A table's declared row count disagrees with its columns.
    RowCountMismatch { expected: usize, found: usize },
    /// An infinity (or other non-finite value other than NaN) appeared
    /// where a finite sample is required. NaN is a legal present value
    /// in a dataset (distinct from null) and is never reported here.
    NonFiniteValue { series: String, index: usize },
    /// Timestamps are not strictly increasing. Datasets preserve input
    /// order; sorting is an explicit operation, never implicit.
    UnsortedTimestamps { series: String, index: usize },
    /// A timestamp repeats its predecessor.
    DuplicateTimestamp {
        series: String,
        index: usize,
        timestamp_ms: i64,
    },
    /// Long-format input repeats a `(series, timestamp)` sample and the
    /// selected policy refuses to collapse it.
    DuplicateSample { series: String, timestamp_ms: i64 },
    /// A wide/long table is malformed; `format` is `"wide"` or `"long"`.
    InvalidTable {
        format: &'static str,
        message: String,
    },
    /// A preview limit was zero.
    InvalidPreviewLimit { max_points: usize },
    /// A preview series limit was zero.
    InvalidPreviewSeriesLimit { max_series: usize },
    /// A preview would materialise more points than the safety cap.
    TooManyPreviewPoints { count: u128, limit: usize },
    /// A preview would materialise more series than the safety cap.
    TooManyPreviewSeries { count: usize, limit: usize },
    /// The binary payload does not start with the codec magic.
    CodecMagicMismatch,
    /// The binary payload declares an unsupported codec version.
    CodecVersionUnsupported { found: u16, supported: u16 },
    /// The binary payload sets reserved header flags this build does not
    /// understand.
    CodecUnsupportedFlags { flags: u16 },
    /// The binary payload ends before a field is complete.
    CodecTruncated {
        offset: usize,
        needed: usize,
        remaining: usize,
    },
    /// A column type tag is not part of the codec.
    CodecInvalidColumnType { tag: u8 },
    /// The embedded metadata block is not valid canonical JSON.
    CodecInvalidMetadata { message: String },
    /// A UTF-8 string field contains invalid bytes.
    CodecInvalidUtf8 { offset: usize },
    /// A length prefix disagrees with the surrounding structure.
    CodecLengthMismatch {
        context: &'static str,
        expected: usize,
        found: usize,
    },
    /// A length does not fit the codec's fixed-width length field.
    CodecLengthOverflow {
        context: &'static str,
        length: usize,
    },
    /// The payload checksum does not match its contents.
    CodecChecksumMismatch { expected: u32, actual: u32 },
    /// Bytes remain after the last column.
    CodecTrailingBytes { remaining: usize },
    /// The buffer split does not match the encoded column layout.
    CodecBufferCountMismatch { expected: usize, found: usize },
    /// CSV/TSV input is malformed; `line` is 1-based.
    Csv { line: usize, message: String },
    /// An identifier is empty, too long, or contains a forbidden byte.
    InvalidId { id: String, reason: &'static str },
    /// A port name is empty or contains a forbidden byte.
    InvalidPortName { name: String },
    /// A column name is empty.
    EmptyColumnName,
    /// A column's null bitmap has the wrong length.
    NullBitmapLengthMismatch {
        column: String,
        rows: usize,
        validity: usize,
    },
}

impl WorkflowError {
    /// Stable, machine-readable code for this variant.
    ///
    /// One code per variant, defined here as the single source of
    /// truth and never changed or reused for a different meaning.
    #[allow(
        clippy::too_many_lines,
        reason = "one exhaustive match rendering every WorkflowError variant's stable code; splitting it would scatter the variant-to-code mapping without adding reuse"
    )]
    pub(crate) const fn code(&self) -> &'static str {
        match self {
            Self::JsonSyntax { .. } => "JSON_SYNTAX",
            Self::JsonDepthExceeded { .. } => "JSON_DEPTH_EXCEEDED",
            Self::JsonNonFiniteNumber => "JSON_NON_FINITE_NUMBER",
            Self::JsonType { .. } => "JSON_TYPE",
            Self::UnsupportedSchemaVersion { .. } => "UNSUPPORTED_SCHEMA_VERSION",
            Self::InvalidSchema { .. } => "INVALID_SCHEMA",
            Self::DuplicateNodeId { .. } => "DUPLICATE_NODE_ID",
            Self::DuplicateEdgeId { .. } => "DUPLICATE_EDGE_ID",
            Self::UnknownNodeType { .. } => "UNKNOWN_NODE_TYPE",
            Self::UnknownPort { .. } => "UNKNOWN_PORT",
            Self::DanglingEdge { .. } => "DANGLING_EDGE",
            Self::PortTypeMismatch { .. } => "PORT_TYPE_MISMATCH",
            Self::DuplicateEdge { .. } => "DUPLICATE_EDGE",
            Self::CycleDetected { .. } => "CYCLE_DETECTED",
            Self::UnknownParam { .. } => "UNKNOWN_PARAM",
            Self::MissingParam { .. } => "MISSING_PARAM",
            Self::InvalidParam { .. } => "INVALID_PARAM",
            Self::DuplicateParam { .. } => "DUPLICATE_PARAM",
            Self::UnsupportedMigration { .. } => "UNSUPPORTED_MIGRATION",
            Self::DuplicateNodeManifest { .. } => "DUPLICATE_NODE_MANIFEST",
            Self::InvalidNodeManifest { .. } => "INVALID_NODE_MANIFEST",
            Self::InvalidSeriesKey { .. } => "INVALID_SERIES_KEY",
            Self::DuplicateSeriesKey { .. } => "DUPLICATE_SERIES_KEY",
            Self::MetadataCollision { .. } => "METADATA_COLLISION",
            Self::DuplicateColumn { .. } => "DUPLICATE_COLUMN",
            Self::MissingColumn { .. } => "MISSING_COLUMN",
            Self::ColumnTypeMismatch { .. } => "COLUMN_TYPE_MISMATCH",
            Self::ColumnLengthMismatch { .. } => "COLUMN_LENGTH_MISMATCH",
            Self::RowCountMismatch { .. } => "ROW_COUNT_MISMATCH",
            Self::NonFiniteValue { .. } => "NON_FINITE_VALUE",
            Self::UnsortedTimestamps { .. } => "UNSORTED_TIMESTAMPS",
            Self::DuplicateTimestamp { .. } => "DUPLICATE_TIMESTAMP",
            Self::DuplicateSample { .. } => "DUPLICATE_SAMPLE",
            Self::InvalidTable { .. } => "INVALID_TABLE",
            Self::InvalidPreviewLimit { .. } => "INVALID_PREVIEW_LIMIT",
            Self::InvalidPreviewSeriesLimit { .. } => "INVALID_PREVIEW_SERIES_LIMIT",
            Self::TooManyPreviewPoints { .. } => "TOO_MANY_PREVIEW_POINTS",
            Self::TooManyPreviewSeries { .. } => "TOO_MANY_PREVIEW_SERIES",
            Self::CodecMagicMismatch => "CODEC_MAGIC_MISMATCH",
            Self::CodecVersionUnsupported { .. } => "CODEC_VERSION_UNSUPPORTED",
            Self::CodecUnsupportedFlags { .. } => "CODEC_UNSUPPORTED_FLAGS",
            Self::CodecTruncated { .. } => "CODEC_TRUNCATED",
            Self::CodecInvalidColumnType { .. } => "CODEC_INVALID_COLUMN_TYPE",
            Self::CodecInvalidMetadata { .. } => "CODEC_INVALID_METADATA",
            Self::CodecInvalidUtf8 { .. } => "CODEC_INVALID_UTF8",
            Self::CodecLengthMismatch { .. } => "CODEC_LENGTH_MISMATCH",
            Self::CodecLengthOverflow { .. } => "CODEC_LENGTH_OVERFLOW",
            Self::CodecChecksumMismatch { .. } => "CODEC_CHECKSUM_MISMATCH",
            Self::CodecTrailingBytes { .. } => "CODEC_TRAILING_BYTES",
            Self::CodecBufferCountMismatch { .. } => "CODEC_BUFFER_COUNT_MISMATCH",
            Self::Csv { .. } => "CSV_ERROR",
            Self::InvalidId { .. } => "INVALID_ID",
            Self::InvalidPortName { .. } => "INVALID_PORT_NAME",
            Self::EmptyColumnName => "EMPTY_COLUMN_NAME",
            Self::NullBitmapLengthMismatch { .. } => "NULL_BITMAP_LENGTH_MISMATCH",
        }
    }
}

impl fmt::Display for WorkflowError {
    #[allow(
        clippy::too_many_lines,
        reason = "one exhaustive match rendering every WorkflowError variant; splitting it would scatter the variant-to-message mapping without adding reuse"
    )]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::JsonSyntax { offset, message } => {
                write!(f, "invalid JSON at byte {offset}: {message}")
            }
            Self::JsonDepthExceeded { limit } => write!(
                f,
                "JSON nesting exceeds the supported depth of {limit}: flatten the document"
            ),
            Self::JsonNonFiniteNumber => write!(
                f,
                "JSON cannot represent NaN or infinity: encode missing samples as null"
            ),
            Self::JsonType { expected, found } => {
                write!(f, "expected JSON {expected}, found {found}")
            }
            Self::UnsupportedSchemaVersion { found, supported } => match found {
                Some(version) if *version > i64::from(*supported) => write!(
                    f,
                    "workflow schema version {version} is newer than this build supports \
                     (newest supported: {supported}): upgrade the application instead of \
                     guessing at unknown fields"
                ),
                Some(version) if *version <= 0 => write!(
                    f,
                    "workflow schema version {version} is not a valid version \
                     (supported: 1..={supported}): fix the file or migrate it first"
                ),
                Some(version) => write!(
                    f,
                    "workflow schema version {version} has no registered migration to \
                     the newest supported version {supported}"
                ),
                None => write!(
                    f,
                    "workflow is missing its schema_version field (newest supported: \
                     {supported}): add it or re-save the file with this build"
                ),
            },
            Self::InvalidSchema { path, message } => {
                write!(f, "invalid workflow at {path}: {message}")
            }
            Self::DuplicateNodeId { id } => {
                write!(f, "duplicate workflow node id {id:?}: ids must be unique")
            }
            Self::DuplicateEdgeId { id } => {
                write!(f, "duplicate workflow edge id {id:?}: ids must be unique")
            }
            Self::UnknownNodeType { kind } => write!(
                f,
                "unknown node type {kind:?}: it is not in the node registry"
            ),
            Self::UnknownPort {
                node_id,
                port,
                direction,
            } => write!(
                f,
                "node {node_id:?} has no {direction} port named {port:?}: check the \
                 node manifest"
            ),
            Self::DanglingEdge { edge_id, endpoint } => write!(
                f,
                "edge {edge_id:?} references missing node {endpoint:?}: remove or \
                 reconnect the edge"
            ),
            Self::PortTypeMismatch {
                from_ref,
                from_type,
                to_ref,
                to_type,
            } => write!(
                f,
                "cannot connect {from_ref} ({from_type}) to {to_ref} ({to_type}): \
                 incompatible port types; insert an explicit conversion node"
            ),
            Self::DuplicateEdge { from, to } => {
                write!(
                    f,
                    "duplicate edge {from} -> {to}: the connection already exists"
                )
            }
            Self::CycleDetected { path } => write!(
                f,
                "workflow graph contains a cycle ({}): workflows must be acyclic",
                path.join(" -> ")
            ),
            Self::UnknownParam { node_id, param } => write!(
                f,
                "node {node_id:?} has unknown parameter {param:?}: remove it or check \
                 the manifest"
            ),
            Self::MissingParam { node_id, param } => write!(
                f,
                "node {node_id:?} is missing required parameter {param:?}"
            ),
            Self::InvalidParam {
                node_id,
                param,
                message,
            } => write!(
                f,
                "node {node_id:?} parameter {param:?} is invalid: {message}"
            ),
            Self::DuplicateParam { node_id, param } => {
                write!(f, "node {node_id:?} declares parameter {param:?} twice")
            }
            Self::UnsupportedMigration { from, to } => write!(
                f,
                "no migration registered from workflow schema version {from} to {to}"
            ),
            Self::DuplicateNodeManifest { name } => {
                write!(f, "duplicate node manifest {name:?} in the registry")
            }
            Self::InvalidNodeManifest { name, message } => {
                write!(f, "node manifest {name:?} is invalid: {message}")
            }
            Self::InvalidSeriesKey { key, message } => {
                write!(f, "invalid series key {key:?}: {message}")
            }
            Self::DuplicateSeriesKey { key } => write!(
                f,
                "duplicate series key {key:?}: each series key must identify one series"
            ),
            Self::MetadataCollision { key, first, second } => write!(
                f,
                "metadata collision for {key:?}: {first:?} vs {second:?}; resolve it \
                 explicitly instead of dropping one value"
            ),
            Self::DuplicateColumn { name } => {
                write!(f, "duplicate column {name:?} in the table")
            }
            Self::MissingColumn { name } => write!(f, "missing required column {name:?}"),
            Self::ColumnTypeMismatch {
                column,
                expected,
                found,
            } => write!(f, "column {column:?} has type {found}, expected {expected}"),
            Self::ColumnLengthMismatch {
                column,
                expected,
                found,
            } => write!(f, "column {column:?} has {found} rows, expected {expected}"),
            Self::RowCountMismatch { expected, found } => {
                write!(f, "table has {found} rows, expected {expected}")
            }
            Self::NonFiniteValue { series, index } => write!(
                f,
                "series {series:?} has a non-finite value at index {index}: only NaN \
                 (a present value) is allowed; infinity is not"
            ),
            Self::UnsortedTimestamps { series, index } => write!(
                f,
                "series {series:?} timestamps are not strictly increasing at index \
                 {index}; sort explicitly before calling an order-dependent operation"
            ),
            Self::DuplicateTimestamp {
                series,
                index,
                timestamp_ms,
            } => write!(
                f,
                "series {series:?} has duplicate timestamp {timestamp_ms} at index \
                 {index}; deduplicate explicitly"
            ),
            Self::DuplicateSample {
                series,
                timestamp_ms,
            } => write!(
                f,
                "series {series:?} has more than one sample at timestamp \
                 {timestamp_ms}; choose an explicit long-to-wide policy"
            ),
            Self::InvalidTable { format, message } => {
                write!(f, "invalid {format}-format table: {message}")
            }
            Self::InvalidPreviewLimit { max_points } => write!(
                f,
                "preview limit must be at least 1 point, got {max_points}"
            ),
            Self::InvalidPreviewSeriesLimit { max_series } => write!(
                f,
                "preview series limit must be at least 1 series, got {max_series}"
            ),
            Self::TooManyPreviewPoints { count, limit } => write!(
                f,
                "preview would materialise {count} points, above the {limit}-point \
                 safety cap: lower max_points or max_series"
            ),
            Self::TooManyPreviewSeries { count, limit } => write!(
                f,
                "preview would materialise {count} series, above the {limit}-series \
                 safety cap: lower max_series"
            ),
            Self::CodecMagicMismatch => write!(
                f,
                "binary payload is not an Omni columnar dataset: magic bytes missing"
            ),
            Self::CodecVersionUnsupported { found, supported } => write!(
                f,
                "columnar codec version {found} is not supported (this build reads \
                 version {supported})"
            ),
            Self::CodecUnsupportedFlags { flags } => write!(
                f,
                "columnar codec header sets reserved flags {flags:#06x} that this build \
                 does not understand"
            ),
            Self::CodecTruncated {
                offset,
                needed,
                remaining,
            } => write!(
                f,
                "columnar payload is truncated at byte {offset}: needed {needed} more \
                 bytes, {remaining} remain"
            ),
            Self::CodecInvalidColumnType { tag } => {
                write!(f, "columnar payload declares unknown column type tag {tag}")
            }
            Self::CodecInvalidMetadata { message } => {
                write!(f, "columnar payload metadata is invalid: {message}")
            }
            Self::CodecInvalidUtf8 { offset } => write!(
                f,
                "columnar payload string at byte {offset} is not valid UTF-8"
            ),
            Self::CodecLengthMismatch {
                context,
                expected,
                found,
            } => write!(
                f,
                "columnar payload {context} has length {found}, expected {expected}"
            ),
            Self::CodecLengthOverflow { context, length } => write!(
                f,
                "columnar payload {context} length {length} does not fit its fixed-width field"
            ),
            Self::CodecChecksumMismatch { expected, actual } => write!(
                f,
                "columnar payload checksum mismatch: header says {expected:#010x}, \
                 contents hash to {actual:#010x}"
            ),
            Self::CodecTrailingBytes { remaining } => write!(
                f,
                "columnar payload has {remaining} trailing bytes after the last column"
            ),
            Self::CodecBufferCountMismatch { expected, found } => write!(
                f,
                "columnar buffer split has {found} buffers, expected {expected}"
            ),
            Self::Csv { line, message } => write!(f, "CSV error on line {line}: {message}"),
            Self::InvalidId { id, reason } => write!(f, "invalid id {id:?}: {reason}"),
            Self::InvalidPortName { name } => write!(
                f,
                "invalid port name {name:?}: use 1-256 bytes of [A-Za-z0-9_.:%-]"
            ),
            Self::EmptyColumnName => write!(f, "column name must not be empty"),
            Self::NullBitmapLengthMismatch {
                column,
                rows,
                validity,
            } => write!(
                f,
                "column {column:?} has {validity} validity bits for {rows} rows"
            ),
        }
    }
}

impl std::error::Error for WorkflowError {}
