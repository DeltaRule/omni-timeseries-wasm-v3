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


fn json_str(v: &JsonValue, key: &str) -> String {
    v.get(key).and_then(|x| x.as_str()).unwrap_or("").to_string()
}
fn json_u32(v: &JsonValue, key: &str, default: u32) -> u32 {
    v.get(key)
        .and_then(|x| x.as_f64())
        .map(|x| {
            if !x.is_finite() {
                return default;
            }
            if x < 0.0 {
                0
            } else if x > u32::MAX as f64 {
                u32::MAX
            } else {
                x as u32
            }
        })
        .unwrap_or(default)
}
fn json_f64(v: &JsonValue, key: &str, default: f64) -> f64 {
    v.get(key).and_then(|x| x.as_f64()).unwrap_or(default)
}
fn json_bool(v: &JsonValue, key: &str, default: bool) -> bool {
    v.get(key).and_then(|x| x.as_bool()).unwrap_or(default)
}
fn json_vec_i64(v: &JsonValue, key: &str) -> Result<Vec<i64>, String> {
    match v.get(key) {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(JsonValue::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for (index, entry) in arr.iter().enumerate() {
                match entry.as_i64() {
                    Some(value) => out.push(value),
                    None => {
                        return Err(format!(
                            "{key}[{index}] is not an integer"
                        ))
                    }
                }
            }
            Ok(out)
        }
        Some(_) => Err(format!("{key} must be an array")),
    }
}
fn json_vec_f64(v: &JsonValue, key: &str) -> Result<Vec<f64>, String> {
    match v.get(key) {
        None | Some(JsonValue::Null) => Ok(Vec::new()),
        Some(JsonValue::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for (index, entry) in arr.iter().enumerate() {
                match entry.as_f64() {
                    Some(value) => {
                        if !value.is_finite() {
                            return Err(format!("{key}[{index}] is not finite"));
                        }
                        out.push(value);
                    }
                    None => return Err(format!("{key}[{index}] is not a number")),
                }
            }
            Ok(out)
        }
        Some(_) => Err(format!("{key} must be an array")),
    }
}
fn params<'a>(v: &'a JsonValue) -> &'a JsonValue {
    v.get("params").unwrap_or(v)
}
fn json_escape_string(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len());
    for ch in msg.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn err_json(msg: &str) -> String {
    format!(r#"{{"error":"{}"}}"#, json_escape_string(msg))
}

fn ok_forecast(forecasts: &[f64], lower: Option<&[f64]>, upper: Option<&[f64]>, mae: f64, rmse: f64, mape: Option<f64>, aic: Option<f64>, bic: Option<f64>, extra: Option<f64>) -> String {
    let f = forecasts.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    let l = lower.map(|x| format!("[{}]", x.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","))).unwrap_or_else(|| "null".to_string());
    let u = upper.map(|x| format!("[{}]", x.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(","))).unwrap_or_else(|| "null".to_string());
    let mape_s = mape.map(|x| x.to_string()).unwrap_or_else(|| "null".to_string());
    let aic_s = aic.map(|x| x.to_string()).unwrap_or_else(|| "null".to_string());
    let bic_s = bic.map(|x| x.to_string()).unwrap_or_else(|| "null".to_string());
    let extra_s = extra.map(|x| x.to_string()).unwrap_or_else(|| "null".to_string());
    format!(r#"{{"forecasts":[{}],"lower":{},"upper":{},"mae":{},"rmse":{},"mape":{},"aic":{},"bic":{},"extra":{}}}"#, f, l, u, mae, rmse, mape_s, aic_s, bic_s, extra_s)
}

#[no_mangle]
pub extern "C" fn omni_forecast_series(input_ptr: *const u8, input_len: usize) -> *mut u8 {
    let input = if input_ptr.is_null() || input_len == 0 {
        String::new()
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(input_ptr, input_len) };
        match std::str::from_utf8(bytes) {
            Ok(text) => text.to_owned(),
            Err(error) => {
                return respond_error("PARAMS_INVALID", &format!("input is not UTF-8: {error}"));
            }
        }
    };
    let parsed = match parse_json(&input) {
        Ok(v) => v,
        Err(e) => return respond_error("PARAMS_INVALID", &format!("{e}")),
    };
    let model = json_str(&parsed, "model");
    let ts = match json_vec_i64(&parsed, "timestamps_ms") {
        Ok(v) => v,
        Err(e) => return respond_error("PARAMS_INVALID", &e),
    };
    let values = match json_vec_f64(&parsed, "values") {
        Ok(v) => v,
        Err(e) => return respond_error("PARAMS_INVALID", &e),
    };
    let horizon = json_u32(&parsed, "horizon", 1).max(1);
    let alpha = json_f64(&parsed, "alpha", 0.0);
    if !alpha.is_finite() {
        return respond_error("PARAMS_INVALID", "alpha is not finite");
    }
    let p = params(&parsed);
    let exog = match json_vec_f64(&parsed, "exog") {
        Ok(v) => v,
        Err(e) => return respond_error("PARAMS_INVALID", &e),
    };
    let future_exog = match json_vec_f64(&parsed, "future_exog") {
        Ok(v) => v,
        Err(e) => return respond_error("PARAMS_INVALID", &e),
    };
    let n_exog = json_u32(&parsed, "n_exog", 0);
    let endog = match json_vec_f64(&parsed, "endog") {
        Ok(v) => v,
        Err(e) => return respond_error("PARAMS_INVALID", &e),
    };
    let n_series = json_u32(&parsed, "n_series", 0);
    let target_index = json_u32(&parsed, "targetIndex", 0);

    let result_str = match model.as_str() {
        "seasonalNaive" | "seasonal_naive" => {
            let period = json_u32(p, "seasonalPeriod", json_u32(p, "period", 1)).max(1);
            match time_series_wasm_v3::compute_seasonal_naive_forecast_flat(&ts, &values, period, horizon) {
                Ok(v) => {
                    let h = horizon as usize;
                    let Some(forecasts) = v.get(..h) else {
                        return respond_error("FORECAST_OUTPUT_TOO_SHORT", "forecast output shorter than horizon");
                    };
                    let mae = *v.get(h).unwrap_or(&0.0);
                    let rmse = *v.get(h+1).unwrap_or(&0.0);
                    let mape = v.get(h+2).copied();
                    ok_forecast(forecasts, None, None, mae, rmse, mape, None, None, None)
                }
                Err(e) => err_json(&format!("{e}")),
            }
        }
        "ses" | "simple_exponential_smoothing" => {
            match time_series_wasm_v3::compute_simple_exponential_smoothing_forecast_flat(&ts, &values, horizon) {
                Ok(v) => {
                    let h = horizon as usize;
                    let Some(forecasts) = v.get(..h) else {
                        return respond_error("FORECAST_OUTPUT_TOO_SHORT", "forecast output shorter than horizon");
                    };
                    let mae = *v.get(h).unwrap_or(&0.0);
                    let rmse = *v.get(h+1).unwrap_or(&0.0);
                    let mape = v.get(h+2).copied();
                    ok_forecast(forecasts, None, None, mae, rmse, mape, None, None, None)
                }
                Err(e) => err_json(&format!("{e}")),
            }
        }
        "holt" => {
            match time_series_wasm_v3::compute_holt_forecast_flat(&ts, &values, horizon) {
                Ok(v) => {
                    let h = horizon as usize;
                    let Some(forecasts) = v.get(..h) else {
                        return respond_error("FORECAST_OUTPUT_TOO_SHORT", "forecast output shorter than horizon");
                    };
                    let mae = *v.get(h).unwrap_or(&0.0);
                    let rmse = *v.get(h+1).unwrap_or(&0.0);
                    let mape = v.get(h+2).copied();
                    ok_forecast(forecasts, None, None, mae, rmse, mape, None, None, None)
                }
                Err(e) => err_json(&format!("{e}")),
            }
        }
        "holtWinters" | "holt_winters" => {
            let period = json_u32(p, "seasonalPeriod", json_u32(p, "period", 2)).max(2);
            let model_str = json_str(p, "seasonalModel");
            let m = if model_str.is_empty() { "additive" } else { model_str.as_str() };
            match time_series_wasm_v3::compute_holt_winters_forecast_flat(&ts, &values, period, horizon, m) {
                Ok(v) => {
                    let h = horizon as usize;
                    let Some(forecasts) = v.get(..h) else {
                        return respond_error("FORECAST_OUTPUT_TOO_SHORT", "forecast output shorter than horizon");
                    };
                    let mae = *v.get(h).unwrap_or(&0.0);
                    let rmse = *v.get(h+1).unwrap_or(&0.0);
                    let mape = v.get(h+2).copied();
                    ok_forecast(forecasts, None, None, mae, rmse, mape, None, None, None)
                }
                Err(e) => err_json(&format!("{e}")),
            }
        }
        "ar" => {
            let order = json_u32(p, "order", 1).max(1);
            match time_series_wasm_v3::compute_ar_forecast_flat(&ts, &values, order, horizon) {
                Ok(v) => {
                    let h = horizon as usize;
                    let Some(forecasts) = v.get(..h) else {
                        return respond_error("FORECAST_OUTPUT_TOO_SHORT", "forecast output shorter than horizon");
                    };
                    let mae = *v.get(h).unwrap_or(&0.0);
                    let rmse = *v.get(h+1).unwrap_or(&0.0);
                    let mape = v.get(h+2).copied();
                    ok_forecast(forecasts, None, None, mae, rmse, mape, None, None, None)
                }
                Err(e) => err_json(&format!("{e}")),
            }
        }
        "arx" | "ar_exog" => {
            let order = json_u32(p, "order", 1).max(1);
            match time_series_wasm_v3::compute_ar_exog_forecast_flat(&ts, &values, order, horizon, &exog, n_exog, &future_exog, alpha) {
                Ok(v) => {
                    let h = horizon as usize;
                    if v.len() < h {
                        return respond_error("FORECAST_OUTPUT_TOO_SHORT", "forecast output shorter than horizon");
                    }
                    let has_int = v.len() >= 3 * h + 3;
                    let (forecasts, lower, upper, off) = if has_int {
                        (&v[..h], Some(&v[h..2*h]), Some(&v[2*h..3*h]), 3*h)
                    } else {
                        (&v[..h], None, None, h)
                    };
                    let mae = *v.get(off).unwrap_or(&0.0);
                    let rmse = *v.get(off+1).unwrap_or(&0.0);
                    let mape = v.get(off+2).copied();
                    ok_forecast(forecasts, lower, upper, mae, rmse, mape, None, None, None)
                }
                Err(e) => err_json(&format!("{e}")),
            }
        }
        "direct" => {
            let order = json_u32(p, "order", 1).max(1);
            match time_series_wasm_v3::compute_ar_direct_forecast_flat(&ts, &values, order, horizon, &exog, n_exog, &future_exog, alpha) {
                Ok(v) => {
                    let h = horizon as usize;
                    if v.len() < h {
                        return respond_error("FORECAST_OUTPUT_TOO_SHORT", "forecast output shorter than horizon");
                    }
                    let has_int = v.len() >= 3 * h + 3;
                    let (forecasts, lower, upper, off) = if has_int {
                        (&v[..h], Some(&v[h..2*h]), Some(&v[2*h..3*h]), 3*h)
                    } else {
                        (&v[..h], None, None, h)
                    };
                    let mae = *v.get(off).unwrap_or(&0.0);
                    let rmse = *v.get(off+1).unwrap_or(&0.0);
                    let mape = v.get(off+2).copied();
                    ok_forecast(forecasts, lower, upper, mae, rmse, mape, None, None, None)
                }
                Err(e) => err_json(&format!("{e}")),
            }
        }
        "theta" => {
            let period = json_u32(p, "seasonalPeriod", json_u32(p, "period", 1)).max(1);
            let deseasonalize = json_bool(p, "deseasonalize", false);
            match time_series_wasm_v3::compute_theta_forecast_flat(&ts, &values, period, horizon, deseasonalize) {
                Ok(v) => {
                    let h = horizon as usize;
                    let Some(forecasts) = v.get(..h) else {
                        return respond_error("FORECAST_OUTPUT_TOO_SHORT", "forecast output shorter than horizon");
                    };
                    let mae = *v.get(h).unwrap_or(&0.0);
                    let rmse = *v.get(h+1).unwrap_or(&0.0);
                    let mape = v.get(h+2).copied();
                    ok_forecast(forecasts, None, None, mae, rmse, mape, None, None, None)
                }
                Err(e) => err_json(&format!("{e}")),
            }
        }
        "ets" => {
            let period = json_u32(p, "seasonalPeriod", json_u32(p, "period", 2)).max(2);
            let criterion = json_str(p, "criterion");
            let crit = if criterion.is_empty() { "" } else { criterion.as_str() };
            match time_series_wasm_v3::compute_ets_forecast_flat(&ts, &values, period, horizon, crit, alpha) {
                Ok(v) => {
                    let h = horizon as usize;
                    let Some(forecasts) = v.get(..h) else {
                        return respond_error("FORECAST_OUTPUT_TOO_SHORT", "forecast output shorter than horizon");
                    };
                    if v.len() < 3 * h + 3 {
                        return respond_error("FORECAST_OUTPUT_TOO_SHORT", "forecast output shorter than horizon");
                    }
                    let lower = Some(&v[h..2*h]);
                    let upper = Some(&v[2*h..3*h]);
                    let off = 3*h;
                    let aic = v.get(off+1).copied();
                    let bic = v.get(off+2).copied();
                    ok_forecast(forecasts, lower, upper, 0.0, 0.0, None, aic, bic, None)
                }
                Err(e) => err_json(&format!("{e}")),
            }
        }
        "ucm" | "uc" => {
            let model_str = json_str(p, "ucModel");
            let m = if model_str.is_empty() { "local level" } else { model_str.as_str() };
            let seasonal_period = json_u32(p, "seasonalPeriod", 0);
            let cycle = json_bool(p, "cycle", false);
            let ar_order = json_u32(p, "arOrder", 0);
            match time_series_wasm_v3::compute_uc_forecast_flat(&ts, &values, m, seasonal_period, cycle, ar_order, horizon, alpha) {
                Ok(v) => {
                    let h = horizon as usize;
                    let Some(forecasts) = v.get(..h) else {
                        return respond_error("FORECAST_OUTPUT_TOO_SHORT", "forecast output shorter than horizon");
                    };
                    if v.len() < 3 * h + 3 {
                        return respond_error("FORECAST_OUTPUT_TOO_SHORT", "forecast output shorter than horizon");
                    }
                    let lower = Some(&v[h..2*h]);
                    let upper = Some(&v[2*h..3*h]);
                    let off = 3*h;
                    let aic = v.get(off+1).copied();
                    let bic = v.get(off+2).copied();
                    ok_forecast(forecasts, lower, upper, 0.0, 0.0, None, aic, bic, None)
                }
                Err(e) => err_json(&format!("{e}")),
            }
        }
        "arima" | "sarima" => {
            let pp = json_u32(p, "p", json_u32(p, "arOrder", 1));
            let d = json_u32(p, "d", 0);
            let q = json_u32(p, "q", 0);
            let big_p = json_u32(p, "P", 0);
            let big_d = json_u32(p, "D", 0);
            let big_q = json_u32(p, "Q", 0);
            let s = json_u32(p, "s", json_u32(p, "seasonalPeriod", 0));
            let criterion = json_str(p, "criterion");
            let crit = criterion.as_str();
            let max_order = json_u32(p, "maxOrder", 0);
            match time_series_wasm_v3::compute_arima_forecast_flat(&ts, &values, pp, d, q, big_p, big_d, big_q, s, horizon, crit, max_order, &exog, &future_exog, n_exog, alpha) {
                Ok(v) => {
                    let h = horizon as usize;
                    if v.len() < h {
                        return respond_error("FORECAST_OUTPUT_TOO_SHORT", "forecast output shorter than horizon");
                    }
                    let has_int = v.len() >= 3 * h + 9;
                    let (forecasts, lower, upper, off) = if has_int {
                        (&v[..h], Some(&v[h..2*h]), Some(&v[2*h..3*h]), 3*h)
                    } else {
                        (&v[..h], None, None, h)
                    };
                    let mae = *v.get(off).unwrap_or(&0.0);
                    let rmse = *v.get(off+1).unwrap_or(&0.0);
                    let mape = v.get(off+2).copied();
                    let aic = v.get(off+3).copied();
                    let bic = v.get(off+4).copied();
                    ok_forecast(forecasts, lower, upper, mae, rmse, mape, aic, bic, None)
                }
                Err(e) => err_json(&format!("{e}")),
            }
        }
        "var" => {
            let order = json_u32(p, "order", 1).max(1);
            let ns = if n_series == 0 { 1 } else { n_series };
            let endog_slice = if endog.is_empty() { values.clone() } else { endog.clone() };
            if target_index >= ns {
                return respond_error("INVALID_TARGET_INDEX", "targetIndex is out of range");
            }
            match time_series_wasm_v3::compute_var_forecast_flat(&endog_slice, ns, &exog, n_exog, order, horizon, &future_exog) {
                Ok(forecasts) => {
                    let h = horizon as usize;
                    let nsz = ns as usize;
                    let ti = target_index as usize;
                    let mut target_forecasts = Vec::with_capacity(h);
                    for step in 0..h {
                        let idx = step * nsz + ti;
                        match forecasts.get(idx) {
                            Some(value) => target_forecasts.push(*value),
                            None => {
                                return respond_error(
                                    "FORECAST_OUTPUT_TOO_SHORT",
                                    "VAR forecast output is shorter than expected",
                                );
                            }
                        }
                    }
                    ok_forecast(&target_forecasts, None, None, 0.0, 0.0, None, None, None, None)
                }
                Err(e) => err_json(&format!("{e}")),
            }
        }
        "garch" => {
            match time_series_wasm_v3::compute_garch_forecast_flat(&ts, &values, horizon) {
                Ok((forecasts, aic, bic)) => {
                    ok_forecast(&forecasts, None, None, 0.0, 0.0, None, Some(aic), Some(bic), None)
                }
                Err(e) => err_json(&format!("{e}")),
            }
        }
        other => err_json(&format!("MODEL_UNSUPPORTED: {other}")),
    };

    respond_ok(&result_str)
}
