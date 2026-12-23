//! WASM facade over the shared Rust workflow foundation.
//!
//! The `omni-timeseries-workflow` Node package loads this module at
//! runtime (in Node and in the browser) instead of reimplementing the
//! foundation's JSON, schema, dataset and CSV/TSV contracts in
//! JavaScript. The ABI is deliberately tiny: a caller allocates a UTF-8
//! input buffer with [`omni_alloc`], calls one operation, reads a
//! length-prefixed response (4-byte little-endian length, then one status
//! byte `0` = success / `1` = error, then UTF-8 text), and frees both
//! buffers with [`omni_dealloc`].
//!
//! Error text is `CODE:message`, where `CODE` is the stable
//! `WorkflowError::code()` from the shared core.

#[path = "../../../src/workflow/mod.rs"]
mod workflow;

use std::alloc::{alloc as raw_alloc, dealloc as raw_dealloc, Layout};
use std::collections::BTreeMap;

use workflow::adapters::{
    dataset_from_delimited, dataset_from_json_text, dataset_to_delimited, dataset_to_json_text,
    table_from_delimited, table_to_delimited, DelimitedLayout, DelimitedOptions, Delimiter,
};
use workflow::dataset::{Column, ColumnData, ColumnType, ColumnarTable, Dataset};
use workflow::error::WorkflowError;
use workflow::json::{parse_json, to_json_pretty, to_json_string, JsonValue};
use workflow::registry::NodeRegistry;
use workflow::schema::Workflow;

// ---------------------------------------------------------------------------
// ABI plumbing
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn omni_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    match Layout::from_size_align(len, 1) {
        Ok(layout) => unsafe { raw_alloc(layout) },
        Err(_) => std::ptr::null_mut(),
    }
}

#[no_mangle]
#[allow(
    clippy::not_unsafe_ptr_arg_deref,
    reason = "the C ABI is the module boundary: callers pass pointers returned by omni_alloc, and a null/zero pair is a no-op"
)]
pub extern "C" fn omni_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(len, 1) {
        unsafe { raw_dealloc(ptr, layout) };
    }
}

fn respond(status: u8, text: &str) -> *mut u8 {
    let bytes = text.as_bytes();
    let total = 4 + 1 + bytes.len();
    let ptr = omni_alloc(total);
    if ptr.is_null() {
        return ptr;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(((1 + bytes.len()) as u32).to_le_bytes().as_ptr(), ptr, 4);
        *ptr.add(4) = status;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.add(5), bytes.len());
    }
    ptr
}

fn respond_ok(text: &str) -> *mut u8 {
    respond(0, text)
}

fn respond_error(code: &str, message: &str) -> *mut u8 {
    respond(1, &format!("{code}:{message}"))
}

fn respond_workflow_error(error: &WorkflowError) -> *mut u8 {
    respond_error(error.code(), &error.to_string())
}

fn input_str(ptr: *const u8, len: usize) -> Result<String, (String, String)> {
    if len == 0 {
        return Ok(String::new());
    }
    if ptr.is_null() {
        return Err(("INVALID_SCHEMA".to_owned(), "null input pointer".to_owned()));
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|error| {
            (
                "INVALID_SCHEMA".to_owned(),
                format!("input is not UTF-8: {error}"),
            )
        })
}

fn run(
    input: Result<String, (String, String)>,
    operation: impl FnOnce(&str) -> Result<String, WorkflowError>,
) -> *mut u8 {
    match input {
        Err((code, message)) => respond_error(&code, &message),
        Ok(text) => match operation(&text) {
            Ok(output) => respond_ok(&output),
            Err(error) => respond_workflow_error(&error),
        },
    }
}

// ---------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn omni_canonical_json(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        to_json_string(&parse_json(text)?)
    })
}

#[no_mangle]
pub extern "C" fn omni_canonical_json_pretty(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        to_json_pretty(&parse_json(text)?)
    })
}

// ---------------------------------------------------------------------------
// Workflow schema
// ---------------------------------------------------------------------------

fn validated_workflow(text: &str) -> Result<Workflow, WorkflowError> {
    let registry = NodeRegistry::standard()?;
    let workflow = Workflow::from_json_text(text)?;
    workflow.validate(&registry)?;
    Ok(workflow)
}

/// Validate a workflow document and return its canonical JSON on success.
#[no_mangle]
pub extern "C" fn omni_validate_workflow(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        validated_workflow(text)?.to_json_text()
    })
}

/// Parse (migrating older versions) and return canonical workflow JSON.
#[no_mangle]
pub extern "C" fn omni_migrate_workflow(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        Workflow::from_json_text(text)?.to_json_text()
    })
}

/// Deterministic topological order as a JSON array of node ids.
#[no_mangle]
pub extern "C" fn omni_topological_order(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        let registry = NodeRegistry::standard()?;
        let workflow = Workflow::from_json_text(text)?;
        workflow.validate(&registry)?;
        let order: Vec<JsonValue> = workflow
            .topological_order()?
            .into_iter()
            .map(|id| JsonValue::String(id.as_str().to_owned()))
            .collect();
        to_json_string(&JsonValue::Array(order))
    })
}

/// Canonical JSON of one node's parameters, preserving the source
/// document's integer-vs-float number spelling.
#[no_mangle]
pub extern "C" fn omni_node_params_canonical(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        // Argument format: `<workflow json>\n<node id>`; the workflow is
        // always an object, so a newline separates the two unambiguously.
        let (workflow_text, node_id) =
            text.split_once('\n')
                .ok_or_else(|| WorkflowError::InvalidSchema {
                    path: "$".to_owned(),
                    message: "expected <workflow json>\\n<node id>".to_owned(),
                })?;
        let workflow = Workflow::from_json_text(workflow_text)?;
        let node = workflow
            .nodes
            .iter()
            .find(|node| node.id.as_str() == node_id)
            .ok_or_else(|| WorkflowError::InvalidSchema {
                path: "$.nodes".to_owned(),
                message: format!("unknown node id {node_id:?}"),
            })?;
        to_json_string(&JsonValue::Object(node.params.clone()))
    })
}

// ---------------------------------------------------------------------------
// Dataset JSON / delimited adapters
// ---------------------------------------------------------------------------

fn parse_dataset(text: &str) -> Result<Dataset, WorkflowError> {
    dataset_from_json_text(text)
}

fn dataset_json(dataset: &Dataset) -> Result<String, WorkflowError> {
    dataset_to_json_text(dataset, false)
}

fn dataset_delimited(dataset: &Dataset, delimiter: Delimiter) -> Result<String, WorkflowError> {
    dataset_to_delimited(
        dataset,
        delimiter,
        DelimitedLayout::Long,
        DelimitedOptions::default(),
    )
}

#[no_mangle]
pub extern "C" fn omni_dataset_from_json(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        dataset_json(&parse_dataset(text)?)
    })
}

#[no_mangle]
pub extern "C" fn omni_dataset_from_csv(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        dataset_json(&dataset_from_delimited(text, Delimiter::Comma)?)
    })
}

#[no_mangle]
pub extern "C" fn omni_dataset_from_tsv(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        dataset_json(&dataset_from_delimited(text, Delimiter::Tab)?)
    })
}

#[no_mangle]
pub extern "C" fn omni_dataset_to_json(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        dataset_json(&parse_dataset(text)?)
    })
}

#[no_mangle]
pub extern "C" fn omni_dataset_to_csv(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        dataset_delimited(&parse_dataset(text)?, Delimiter::Comma)
    })
}

#[no_mangle]
pub extern "C" fn omni_dataset_to_tsv(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        dataset_delimited(&parse_dataset(text)?, Delimiter::Tab)
    })
}

// ---------------------------------------------------------------------------
// Table bridges
// ---------------------------------------------------------------------------

fn column_type_name(column_type: ColumnType) -> &'static str {
    match column_type {
        ColumnType::Int64 => "Int64",
        ColumnType::Float64 => "Float64",
        ColumnType::Boolean => "Boolean",
        ColumnType::Utf8 => "Utf8",
    }
}

fn column_type_from_name(name: &str) -> Option<ColumnType> {
    match name {
        "Int64" => Some(ColumnType::Int64),
        "Float64" => Some(ColumnType::Float64),
        "Boolean" => Some(ColumnType::Boolean),
        "Utf8" => Some(ColumnType::Utf8),
        _ => None,
    }
}

fn table_to_json(table: &ColumnarTable) -> JsonValue {
    let columns = table
        .columns
        .iter()
        .map(|column| {
            let values = match &column.data {
                ColumnData::I64(items) => items
                    .iter()
                    .map(|item| item.map_or(JsonValue::Null, JsonValue::from))
                    .collect(),
                ColumnData::F64(items) => items
                    .iter()
                    .map(|item| match item {
                        None => JsonValue::Null,
                        Some(value) if value.is_nan() => JsonValue::String("NaN".to_owned()),
                        Some(value) => JsonValue::from(*value),
                    })
                    .collect(),
                ColumnData::Bool(items) => items
                    .iter()
                    .map(|item| item.map_or(JsonValue::Null, JsonValue::from))
                    .collect(),
                ColumnData::Utf8(items) => items
                    .iter()
                    .map(|item| item.clone().map_or(JsonValue::Null, JsonValue::String))
                    .collect(),
            };
            JsonValue::object([
                ("name", JsonValue::String(column.name.clone())),
                (
                    "type",
                    JsonValue::String(column_type_name(column.data.column_type()).to_owned()),
                ),
                ("values", JsonValue::Array(values)),
            ])
        })
        .collect();
    JsonValue::object([
        ("metadata", table.metadata.clone()),
        ("columns", JsonValue::Array(columns)),
        ("row_count", JsonValue::from(table.row_count as i64)),
    ])
}

fn value_as_array<'a>(value: &'a JsonValue, path: &str) -> Result<&'a [JsonValue], WorkflowError> {
    value.as_array().ok_or_else(|| WorkflowError::InvalidTable {
        format: "table",
        message: format!("{path} must be an array, found {}", value.kind()),
    })
}

fn table_value_error(path: &str, message: String) -> WorkflowError {
    WorkflowError::InvalidTable {
        format: "table",
        message: format!("{path}: {message}"),
    }
}

fn int64_column_value(item: &JsonValue, path: &str) -> Result<Option<i64>, WorkflowError> {
    match item {
        JsonValue::Null => Ok(None),
        other => other.as_i64().map(Some).ok_or_else(|| {
            table_value_error(
                path,
                format!(
                    "expected an exact Int64 integer or null, found {}",
                    other.kind()
                ),
            )
        }),
    }
}

fn float64_column_value(item: &JsonValue, path: &str) -> Result<Option<f64>, WorkflowError> {
    match item {
        JsonValue::Null => Ok(None),
        JsonValue::String(text) if text == "NaN" => Ok(Some(f64::NAN)),
        other => {
            let value = other.as_f64().ok_or_else(|| {
                table_value_error(
                    path,
                    format!("expected a number, \"NaN\" or null, found {}", other.kind()),
                )
            })?;
            // Integers above 2^53 do not round-trip through f64: reject
            // them instead of silently storing a different number.
            let round_trip = JsonValue::from(value);
            if (other.as_i64().is_some() && round_trip.as_i64() != other.as_i64())
                || (other.as_u64().is_some() && round_trip.as_u64() != other.as_u64())
            {
                return Err(table_value_error(
                    path,
                    format!("integer {other:?} is not exactly representable as Float64"),
                ));
            }
            Ok(Some(value))
        }
    }
}

fn table_from_json(value: &JsonValue) -> Result<ColumnarTable, WorkflowError> {
    let map = value
        .as_object()
        .ok_or_else(|| WorkflowError::InvalidTable {
            format: "table",
            message: format!("expected object, found {}", value.kind()),
        })?;
    let metadata = map.get("metadata").cloned().unwrap_or(JsonValue::Null);
    let columns_value = map
        .get("columns")
        .ok_or_else(|| WorkflowError::InvalidTable {
            format: "table",
            message: "missing columns".to_owned(),
        })?;
    let mut columns = Vec::new();
    for (index, column_value) in value_as_array(columns_value, "$.columns")?
        .iter()
        .enumerate()
    {
        let column = column_value
            .as_object()
            .ok_or_else(|| WorkflowError::InvalidTable {
                format: "table",
                message: format!("$.columns[{index}] must be an object"),
            })?;
        let name = column
            .get("name")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| WorkflowError::InvalidTable {
                format: "table",
                message: format!("$.columns[{index}].name must be a string"),
            })?;
        let type_name = column
            .get("type")
            .and_then(JsonValue::as_str)
            .and_then(column_type_from_name)
            .ok_or_else(|| WorkflowError::InvalidTable {
                format: "table",
                message: format!("$.columns[{index}] has an unknown type"),
            })?;
        let values = value_as_array(
            column.get("values").unwrap_or(&JsonValue::Null),
            &format!("$.columns[{index}].values"),
        )?;
        let data = match type_name {
            ColumnType::Int64 => ColumnData::I64(
                values
                    .iter()
                    .map(|item| int64_column_value(item, &format!("$.columns[{index}].values")))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            ColumnType::Float64 => ColumnData::F64(
                values
                    .iter()
                    .map(|item| float64_column_value(item, &format!("$.columns[{index}].values")))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            ColumnType::Boolean => ColumnData::Bool(
                values
                    .iter()
                    .map(|item| match item {
                        JsonValue::Null => Ok(None),
                        JsonValue::Bool(value) => Ok(Some(*value)),
                        other => Err(WorkflowError::InvalidTable {
                            format: "table",
                            message: format!("expected a boolean or null, found {}", other.kind()),
                        }),
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            ColumnType::Utf8 => ColumnData::Utf8(
                values
                    .iter()
                    .map(|item| match item {
                        JsonValue::Null => Ok(None),
                        JsonValue::String(text) => Ok(Some(text.clone())),
                        other => Err(WorkflowError::InvalidTable {
                            format: "table",
                            message: format!("expected a string or null, found {}", other.kind()),
                        }),
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        };
        columns.push(Column::new(name.to_owned(), data)?);
    }
    ColumnarTable::new(metadata, columns)
}

fn table_json_text(table: &ColumnarTable) -> Result<String, WorkflowError> {
    to_json_string(&table_to_json(table))
}

#[no_mangle]
pub extern "C" fn omni_table_from_csv(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        table_json_text(&table_from_delimited(text, Delimiter::Comma)?)
    })
}

#[no_mangle]
pub extern "C" fn omni_table_from_tsv(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        table_json_text(&table_from_delimited(text, Delimiter::Tab)?)
    })
}

#[no_mangle]
pub extern "C" fn omni_table_to_csv(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        let table = table_from_json(&parse_json(text)?)?;
        table_to_delimited(&table, Delimiter::Comma, DelimitedOptions::default())
    })
}

#[no_mangle]
pub extern "C" fn omni_table_to_tsv(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        let table = table_from_json(&parse_json(text)?)?;
        table_to_delimited(&table, Delimiter::Tab, DelimitedOptions::default())
    })
}

#[no_mangle]
pub extern "C" fn omni_table_to_dataset(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        let table = table_from_json(&parse_json(text)?)?;
        let dataset = if table.column("series_id").is_some() {
            Dataset::from_long(&table)?
        } else {
            Dataset::from_wide(&table, &workflow::dataset::WideOptions::default())?
        };
        dataset_json(&dataset)
    })
}

#[no_mangle]
pub extern "C" fn omni_dataset_to_table(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        let dataset = parse_dataset(text)?;
        table_json_text(&dataset.to_long()?)
    })
}

// ---------------------------------------------------------------------------
// Series keys
// ---------------------------------------------------------------------------

#[no_mangle]
pub extern "C" fn omni_series_key_canonical(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        Ok(workflow::dataset::SeriesKey::parse(text)?.canonical())
    })
}

#[no_mangle]
pub extern "C" fn omni_series_key_from_labels(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        let value = parse_json(text)?;
        let map = value
            .as_object()
            .ok_or_else(|| WorkflowError::InvalidSeriesKey {
                key: text.to_owned(),
                message: "labels must be an object".to_owned(),
            })?;
        let mut pairs = Vec::with_capacity(map.len());
        for (name, item) in map {
            let JsonValue::String(value) = item else {
                return Err(WorkflowError::InvalidSeriesKey {
                    key: text.to_owned(),
                    message: format!("label {name:?} must be a string"),
                });
            };
            pairs.push((name.clone(), value.clone()));
        }
        Ok(workflow::dataset::SeriesKey::new(pairs)?.canonical())
    })
}

#[no_mangle]
pub extern "C" fn omni_series_key_labels(ptr: *const u8, len: usize) -> *mut u8 {
    run(input_str(ptr, len), |text| {
        let key = workflow::dataset::SeriesKey::parse(text)?;
        let labels: BTreeMap<String, JsonValue> = key
            .labels()
            .iter()
            .map(|(name, value)| (name.clone(), JsonValue::String(value.clone())))
            .collect();
        to_json_string(&JsonValue::Object(labels))
    })
}
