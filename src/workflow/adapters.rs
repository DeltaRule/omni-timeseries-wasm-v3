//! CSV, TSV and JSON adapters for dataset I/O, preview and download.
//!
//! The delimited adapters operate on the columnar table that
//! [`super::dataset::Dataset::to_wide`] / [`super::dataset::Dataset::to_long`]
//! produce, so a conversion keeps the layout's null/NaN semantics:
//!
//! * an unquoted empty field is **null**;
//! * a quoted empty field (`""`) is the empty string;
//! * `NaN` in a float column is a present NaN;
//! * every other float is parsed as an `f64` and must not be infinite.
//!
//! Metadata travels as a leading comment line,
//! `# omni-metadata: <canonical JSON>`, which the parser restores. Other
//! `#` lines at record boundaries are ignored (a first field beginning
//! with `#` is therefore quoted by the writer). Records use `\n` line
//! endings; the parser also accepts `\r\n`. Quoting follows RFC 4180:
//! fields containing the delimiter, a quote, or a newline are wrapped in
//! double quotes with embedded quotes doubled.
//!
//! The JSON adapter is the dataset's canonical JSON form (see
//! [`super::dataset::Dataset::to_json`]): `null` is null, the string
//! `"NaN"` is NaN, and every other value is a finite number.

use super::dataset::{Column, ColumnData, ColumnType, ColumnarTable, Dataset, WideOptions};
use super::error::WorkflowError;
use super::json::{parse_json, to_json_pretty, to_json_string, JsonValue};

/// Field separator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Delimiter {
    /// CSV: `,`.
    Comma,
    /// TSV: `\t`.
    Tab,
}

impl Delimiter {
    /// The separator character.
    pub(crate) const fn char(self) -> char {
        match self {
            Self::Comma => ',',
            Self::Tab => '\t',
        }
    }

    /// Human name used in diagnostics and docs.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Comma => "CSV",
            Self::Tab => "TSV",
        }
    }
}

/// Which table layout a delimited dataset uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DelimitedLayout {
    /// `timestamp` plus one value column per series.
    Wide,
    /// `timestamp`, `series_id`, `value`.
    Long,
}

/// Delimited writer options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DelimitedOptions {
    /// Emit the `# omni-metadata:` preamble (default true).
    pub(crate) include_metadata: bool,
}

impl Default for DelimitedOptions {
    fn default() -> Self {
        Self {
            include_metadata: true,
        }
    }
}

/// Prefix of the metadata comment line.
pub(crate) const METADATA_PREFIX: &str = "# omni-metadata: ";

fn escape_field(text: &str, delimiter: char, force_quote: bool) -> String {
    let needs_quote = force_quote
        || text.starts_with('#')
        || text.contains(delimiter)
        || text.contains('"')
        || text.contains('\n')
        || text.contains('\r');
    if needs_quote {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_owned()
    }
}

fn render_cell(
    column: &ColumnData,
    row: usize,
    delimiter: char,
    line: usize,
) -> Result<String, WorkflowError> {
    Ok(match column {
        ColumnData::I64(values) => values
            .get(row)
            .copied()
            .flatten()
            .map_or_else(String::new, |value| value.to_string()),
        ColumnData::F64(values) => match values.get(row).copied().flatten() {
            None => String::new(),
            Some(value) if value.is_nan() => "NaN".to_owned(),
            Some(value) if value.is_infinite() => {
                return Err(WorkflowError::Csv {
                    line,
                    message: format!(
                        "column is infinite ({value}); delimited transport carries only \
                         finite values or NaN"
                    ),
                })
            }
            Some(value) => value.to_string(),
        },
        ColumnData::Bool(values) => values
            .get(row)
            .copied()
            .flatten()
            .map_or_else(String::new, |value| value.to_string()),
        ColumnData::Utf8(values) => match values.get(row).cloned().flatten() {
            None => String::new(),
            Some(text) => escape_field(&text, delimiter, text.is_empty()),
        },
    })
}

/// Serialize a columnar table to CSV/TSV with an optional metadata
/// preamble.
pub(crate) fn table_to_delimited(
    table: &ColumnarTable,
    delimiter: Delimiter,
    options: DelimitedOptions,
) -> Result<String, WorkflowError> {
    if table.columns.is_empty() {
        return Err(WorkflowError::InvalidTable {
            format: delimiter.name(),
            message: "cannot serialize a table with no columns".to_owned(),
        });
    }
    let separator = delimiter.char();
    let mut output = String::new();
    let wrote_metadata = options.include_metadata && !is_empty_metadata(&table.metadata);
    if wrote_metadata {
        output.push_str(METADATA_PREFIX);
        output.push_str(&to_json_string(&table.metadata)?);
        output.push('\n');
    }
    for (index, column) in table.columns.iter().enumerate() {
        if index > 0 {
            output.push(separator);
        }
        output.push_str(&escape_field(&column.name, separator, false));
    }
    output.push('\n');
    let first_row_line = if wrote_metadata { 3 } else { 2 };
    for row in 0..table.row_count {
        for (index, column) in table.columns.iter().enumerate() {
            if index > 0 {
                output.push(separator);
            }
            output.push_str(&render_cell(
                &column.data,
                row,
                separator,
                first_row_line + row,
            )?);
        }
        output.push('\n');
    }
    Ok(output)
}

const fn is_empty_metadata(metadata: &JsonValue) -> bool {
    // Only a literal `null` is omitted. An empty object is a real value
    // and must round-trip as `{}`, not reappear as `null` on read.
    matches!(metadata, JsonValue::Null)
}

/// One parsed delimited field; `quoted` distinguishes `""` (empty
/// string) from an unquoted empty field (null).
#[derive(Debug, Clone, PartialEq, Eq)]
struct Field {
    text: String,
    quoted: bool,
}

impl Field {
    const fn is_null(&self) -> bool {
        !self.quoted && self.text.is_empty()
    }
}

/// Parsed delimited document: optional metadata plus header and rows.
#[derive(Debug, Clone, PartialEq)]
struct DelimitedData {
    metadata: JsonValue,
    header: Vec<String>,
    rows: Vec<(usize, Vec<Field>)>,
}

#[allow(
    clippy::too_many_lines,
    reason = "one RFC 4180 state machine handling quoting, metadata comments, line endings and strict errors in a single pass"
)]
fn parse_records(text: &str, delimiter: Delimiter) -> Result<DelimitedData, WorkflowError> {
    // A UTF-8 BOM is common in files written by spreadsheets; it is not
    // part of the first header name or of the metadata comment marker.
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let separator = delimiter.char();
    let mut chars = text.chars().peekable();
    let mut metadata = JsonValue::Null;
    let mut saw_metadata = false;
    let mut records: Vec<(usize, Vec<Field>)> = Vec::new();
    let mut expected_columns: Option<usize> = None;
    let mut line = 1_usize;
    loop {
        // At a record boundary: consume comment lines and blank lines. A
        // blank line after the header of a one-column table is a null row,
        // not layout: the writer emits exactly that for a trailing null, so
        // dropping it would lose data.
        loop {
            match chars.peek() {
                Some('#') => {
                    let mut comment = String::new();
                    while let Some(&ch) = chars.peek() {
                        chars.next();
                        if ch == '\n' {
                            break;
                        }
                        if ch != '\r' {
                            comment.push(ch);
                        }
                    }
                    if let Some(json) = comment.strip_prefix(METADATA_PREFIX) {
                        if saw_metadata {
                            return Err(WorkflowError::Csv {
                                line,
                                message: "duplicate metadata preamble".to_owned(),
                            });
                        }
                        saw_metadata = true;
                        metadata = parse_json(json.trim()).map_err(|error| WorkflowError::Csv {
                            line,
                            message: format!("invalid metadata preamble: {error}"),
                        })?;
                    }
                    line += 1;
                }
                Some('\n') => {
                    chars.next();
                    if expected_columns == Some(1) {
                        records.push((
                            line,
                            vec![Field {
                                text: String::new(),
                                quoted: false,
                            }],
                        ));
                    }
                    line += 1;
                }
                Some('\r') => {
                    chars.next();
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    if expected_columns == Some(1) {
                        records.push((
                            line,
                            vec![Field {
                                text: String::new(),
                                quoted: false,
                            }],
                        ));
                    }
                    line += 1;
                }
                _ => break,
            }
        }
        if chars.peek().is_none() {
            break;
        }
        let record_line = line;
        let mut fields = Vec::new();
        let mut record_done = false;
        while !record_done {
            let mut field = String::new();
            let mut quoted = false;
            if chars.peek() == Some(&'"') {
                quoted = true;
                chars.next();
                loop {
                    match chars.next() {
                        Some('"') => {
                            if chars.peek() == Some(&'"') {
                                chars.next();
                                field.push('"');
                            } else {
                                break;
                            }
                        }
                        Some('\n') => {
                            field.push('\n');
                            line += 1;
                        }
                        Some(ch) => field.push(ch),
                        None => {
                            return Err(WorkflowError::Csv {
                                line: record_line,
                                message: "unterminated quoted field".to_owned(),
                            })
                        }
                    }
                }
                match chars.peek() {
                    None | Some('\n' | '\r') => {}
                    Some(&ch) if ch == separator => {}
                    Some(&ch) => {
                        return Err(WorkflowError::Csv {
                            line,
                            message: format!(
                            "unexpected {ch:?} after closing quote; expected delimiter or newline"
                        ),
                        })
                    }
                }
            } else {
                while let Some(&ch) = chars.peek() {
                    if ch == separator || ch == '\n' || ch == '\r' {
                        break;
                    }
                    chars.next();
                    field.push(ch);
                }
            }
            fields.push(Field {
                text: field,
                quoted,
            });
            match chars.peek() {
                Some(&ch) if ch == separator => {
                    chars.next();
                }
                Some('\n') => {
                    chars.next();
                    line += 1;
                    record_done = true;
                }
                Some('\r') => {
                    chars.next();
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    line += 1;
                    record_done = true;
                }
                None => record_done = true,
                Some(&ch) => {
                    return Err(WorkflowError::Csv {
                        line,
                        message: format!("unexpected character {ch:?}"),
                    })
                }
            }
        }
        records.push((record_line, fields));
        if expected_columns.is_none() {
            expected_columns = records.first().map(|(_, header)| header.len());
        }
    }
    let mut records = records.into_iter();
    let Some((_, header_fields)) = records.next() else {
        return Err(WorkflowError::Csv {
            line: 1,
            message: "missing header row".to_owned(),
        });
    };
    let header: Vec<String> = header_fields.into_iter().map(|field| field.text).collect();
    let rows: Vec<(usize, Vec<Field>)> = records.collect();
    for (line, row) in &rows {
        if row.len() != header.len() {
            return Err(WorkflowError::Csv {
                line: *line,
                message: format!("row has {} fields, header has {}", row.len(), header.len()),
            });
        }
    }
    Ok(DelimitedData {
        metadata,
        header,
        rows,
    })
}

fn parse_i64(field: &Field, line: usize, column: &str) -> Result<Option<i64>, WorkflowError> {
    if field.is_null() {
        return Ok(None);
    }
    field
        .text
        .parse::<i64>()
        .map(Some)
        .map_err(|_| WorkflowError::Csv {
            line,
            message: format!("column {column:?} is not an integer: {:?}", field.text),
        })
}

fn parse_f64(field: &Field, line: usize, column: &str) -> Result<Option<f64>, WorkflowError> {
    if field.is_null() {
        return Ok(None);
    }
    if field.text == "NaN" {
        return Ok(Some(f64::NAN));
    }
    let value = field.text.parse::<f64>().map_err(|_| WorkflowError::Csv {
        line,
        message: format!("column {column:?} is not a number: {:?}", field.text),
    })?;
    if value.is_infinite() {
        return Err(WorkflowError::Csv {
            line,
            message: format!(
                "column {column:?} is infinite; delimited/JSON transport carries only finite values or NaN"
            ),
        });
    }
    Ok(Some(value))
}

fn parse_bool(field: &Field, line: usize, column: &str) -> Result<Option<bool>, WorkflowError> {
    if field.is_null() {
        return Ok(None);
    }
    match field.text.as_str() {
        "true" => Ok(Some(true)),
        "false" => Ok(Some(false)),
        other => Err(WorkflowError::Csv {
            line,
            message: format!("column {column:?} is not a boolean: {other:?}"),
        }),
    }
}

impl DelimitedData {
    /// Infer one logical type per column from the data (integers before
    /// floats, booleans before strings).
    fn infer_types(&self) -> Vec<ColumnType> {
        (0..self.header.len())
            .map(|index| {
                let mut any = false;
                let mut integers = true;
                let mut floats = true;
                let mut booleans = true;
                for (_, row) in &self.rows {
                    let field = &row[index];
                    if field.is_null() {
                        continue;
                    }
                    any = true;
                    integers &= field.text.parse::<i64>().is_ok();
                    floats &= field.text == "NaN" || field.text.parse::<f64>().is_ok();
                    booleans &= matches!(field.text.as_str(), "true" | "false");
                }
                if !any {
                    ColumnType::Utf8
                } else if integers {
                    ColumnType::Int64
                } else if floats {
                    ColumnType::Float64
                } else if booleans {
                    ColumnType::Boolean
                } else {
                    ColumnType::Utf8
                }
            })
            .collect()
    }

    fn into_table(self, types: &[ColumnType]) -> Result<ColumnarTable, WorkflowError> {
        if types.len() != self.header.len() {
            return Err(WorkflowError::ColumnLengthMismatch {
                column: "types".to_owned(),
                expected: self.header.len(),
                found: types.len(),
            });
        }
        let mut columns: Vec<Vec<(usize, Field)>> =
            vec![Vec::with_capacity(self.rows.len()); self.header.len()];
        for (line, row) in &self.rows {
            for (index, field) in row.iter().enumerate() {
                columns[index].push((*line, field.clone()));
            }
        }
        let mut output = Vec::with_capacity(self.header.len());
        for (index, name) in self.header.iter().enumerate() {
            let entries = columns.remove(0);
            let data = match types[index] {
                ColumnType::Int64 => ColumnData::I64(
                    entries
                        .into_iter()
                        .map(|(line, field)| parse_i64(&field, line, name))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                ColumnType::Float64 => ColumnData::F64(
                    entries
                        .into_iter()
                        .map(|(line, field)| parse_f64(&field, line, name))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                ColumnType::Boolean => ColumnData::Bool(
                    entries
                        .into_iter()
                        .map(|(line, field)| parse_bool(&field, line, name))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                ColumnType::Utf8 => ColumnData::Utf8(
                    entries
                        .into_iter()
                        .map(|(_, field)| {
                            if field.is_null() {
                                None
                            } else {
                                Some(field.text)
                            }
                        })
                        .collect(),
                ),
            };
            output.push(Column::new(name.clone(), data)?);
        }
        ColumnarTable::new(self.metadata, output)
    }
}

/// Parse CSV/TSV with inferred column types.
pub(crate) fn table_from_delimited(
    text: &str,
    delimiter: Delimiter,
) -> Result<ColumnarTable, WorkflowError> {
    let data = parse_records(text, delimiter)?;
    let types = data.infer_types();
    data.into_table(&types)
}

/// Parse CSV/TSV with caller-supplied column types.
pub(crate) fn table_from_delimited_typed(
    text: &str,
    delimiter: Delimiter,
    types: &[ColumnType],
) -> Result<ColumnarTable, WorkflowError> {
    parse_records(text, delimiter)?.into_table(types)
}

/// Serialize a dataset as wide or long CSV/TSV.
pub(crate) fn dataset_to_delimited(
    dataset: &Dataset,
    delimiter: Delimiter,
    layout: DelimitedLayout,
    options: DelimitedOptions,
) -> Result<String, WorkflowError> {
    let table = match layout {
        DelimitedLayout::Wide => dataset.to_wide(&WideOptions::default())?,
        DelimitedLayout::Long => dataset.to_long()?,
    };
    table_to_delimited(&table, delimiter, options)
}

/// Parse a dataset from CSV/TSV.
///
/// A header containing `series_id` selects the long layout (exactly
/// `timestamp`, `series_id`, `value`); otherwise the first column must be
/// `timestamp` and the rest are wide value columns. Metadata from the
/// preamble is restored.
pub(crate) fn dataset_from_delimited(
    text: &str,
    delimiter: Delimiter,
) -> Result<Dataset, WorkflowError> {
    dataset_from_delimited_with(text, delimiter, &WideOptions::default())
}

/// Like [`dataset_from_delimited`], with explicit wide-layout options
/// (null cells and the shared time axis only affect the wide branch).
pub(crate) fn dataset_from_delimited_with(
    text: &str,
    delimiter: Delimiter,
    wide: &WideOptions,
) -> Result<Dataset, WorkflowError> {
    let data = parse_records(text, delimiter)?;
    if data.header.iter().any(|name| name == "series_id") {
        let mut types = Vec::with_capacity(data.header.len());
        for name in &data.header {
            types.push(match name.as_str() {
                "timestamp" => ColumnType::Int64,
                "series_id" => ColumnType::Utf8,
                "value" => ColumnType::Float64,
                other => {
                    return Err(WorkflowError::InvalidTable {
                        format: "long",
                        message: format!(
                            "unexpected column {other:?}; long format is exactly \
                             timestamp, series_id, value"
                        ),
                    })
                }
            });
        }
        let table = data.into_table(&types)?;
        Dataset::from_long(&table)
    } else {
        let types: Vec<ColumnType> = data
            .header
            .iter()
            .map(|name| {
                if name == "timestamp" {
                    ColumnType::Int64
                } else {
                    ColumnType::Float64
                }
            })
            .collect();
        let table = data.into_table(&types)?;
        Dataset::from_wide(&table, wide)
    }
}

/// Serialize a dataset as canonical JSON text (compact or pretty).
pub(crate) fn dataset_to_json_text(
    dataset: &Dataset,
    pretty: bool,
) -> Result<String, WorkflowError> {
    let value = dataset.to_json();
    if pretty {
        to_json_pretty(&value)
    } else {
        to_json_string(&value)
    }
}

/// Parse a dataset from JSON text.
pub(crate) fn dataset_from_json_text(text: &str) -> Result<Dataset, WorkflowError> {
    let value = parse_json(text)?;
    Dataset::from_json(&value)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{
        dataset_from_delimited, dataset_from_delimited_with, dataset_from_json_text,
        dataset_to_delimited, dataset_to_json_text, table_from_delimited,
        table_from_delimited_typed, table_to_delimited, DelimitedLayout, DelimitedOptions,
        Delimiter, METADATA_PREFIX,
    };
    use crate::workflow::dataset::{
        Column, ColumnData, ColumnType, ColumnarTable, Dataset, DatasetMetadata, NullCells, Series,
        SeriesKey, SeriesMetadata, WideOptions,
    };
    use crate::workflow::error::WorkflowError;
    use crate::workflow::json::JsonValue;

    fn full_table() -> ColumnarTable {
        ColumnarTable::new(
            JsonValue::object([
                ("z", JsonValue::from("last")),
                ("a", JsonValue::from("first")),
            ]),
            vec![
                Column::new("i", ColumnData::I64(vec![Some(1), None, Some(-2)])).expect("column"),
                Column::new("f", ColumnData::F64(vec![Some(1.5), None, Some(f64::NAN)]))
                    .expect("column"),
                Column::new("b", ColumnData::Bool(vec![Some(true), None, Some(false)]))
                    .expect("column"),
                Column::new(
                    "s",
                    ColumnData::Utf8(vec![Some("a,b".to_owned()), None, Some(String::new())]),
                )
                .expect("column"),
            ],
        )
        .expect("table")
    }

    fn meta(key: &str) -> SeriesMetadata {
        SeriesMetadata {
            key: SeriesKey::parse(key).expect("key"),
            unit: Some("ms".to_owned()),
            timezone: Some("UTC".to_owned()),
            frequency: Some("1h".to_owned()),
            source_column: Some(key.to_owned()),
            labels: BTreeMap::from([("region".to_owned(), "eu".to_owned())]),
        }
    }

    fn series(key: &str, timestamps: &[i64], values: &[Option<f64>]) -> Series {
        Series::from_options(meta(key), timestamps.to_vec(), values.to_vec()).expect("series")
    }

    fn dataset() -> Dataset {
        Dataset::new(
            DatasetMetadata {
                timezone: Some("UTC".to_owned()),
                frequency: Some("1h".to_owned()),
                source: Some("adapter-test".to_owned()),
                labels: BTreeMap::from([("owner".to_owned(), "engine".to_owned())]),
            },
            vec![
                series(
                    "series=a",
                    &[0, 3_600_000, 7_200_000],
                    &[Some(1.0), None, Some(f64::NAN)],
                ),
                series(
                    "series=b",
                    &[0, 1_800_000, 5_400_000],
                    &[Some(2.0), Some(3.0), Some(4.0)],
                ),
            ],
        )
        .expect("dataset")
    }

    #[test]
    fn table_round_trips_through_csv_and_tsv() {
        let table = full_table();
        for delimiter in [Delimiter::Comma, Delimiter::Tab] {
            let text = table_to_delimited(&table, delimiter, DelimitedOptions::default())
                .expect("serialize");
            let types = [
                ColumnType::Int64,
                ColumnType::Float64,
                ColumnType::Boolean,
                ColumnType::Utf8,
            ];
            let back = table_from_delimited_typed(&text, delimiter, &types).expect("parse");
            assert_eq!(back, table, "{delimiter:?}");
            assert_eq!(back.metadata, table.metadata, "metadata preamble");
        }
    }

    #[test]
    fn delimiter_quoting_handles_commas_tabs_quotes_and_newlines() {
        let table = ColumnarTable::new(
            JsonValue::Null,
            vec![Column::new(
                "s",
                ColumnData::Utf8(vec![
                    Some("a,b".to_owned()),
                    Some("a\tb".to_owned()),
                    Some("a\"b".to_owned()),
                    Some("a\nb".to_owned()),
                    Some("#not-a-comment".to_owned()),
                    Some(String::new()),
                    None,
                ]),
            )
            .expect("column")],
        )
        .expect("table");
        for delimiter in [Delimiter::Comma, Delimiter::Tab] {
            let text = table_to_delimited(
                &table,
                delimiter,
                DelimitedOptions {
                    include_metadata: false,
                },
            )
            .expect("serialize");
            let back =
                table_from_delimited_typed(&text, delimiter, &[ColumnType::Utf8]).expect("parse");
            assert_eq!(back, table, "{delimiter:?}");
        }
    }

    #[test]
    fn type_inference_prefers_integers_then_floats_then_booleans() {
        let text = "i,f,b,s\n1,2.5,true,x\n2,3.5,false,y\n";
        let table = table_from_delimited(text, Delimiter::Comma).expect("parse");
        assert_eq!(
            table.column("i").expect("i").data.column_type(),
            ColumnType::Int64
        );
        assert_eq!(
            table.column("f").expect("f").data.column_type(),
            ColumnType::Float64
        );
        assert_eq!(
            table.column("b").expect("b").data.column_type(),
            ColumnType::Boolean
        );
        assert_eq!(
            table.column("s").expect("s").data.column_type(),
            ColumnType::Utf8
        );
    }

    #[test]
    fn metadata_preamble_is_optional_on_write_and_restored_on_read() {
        let table = full_table();
        let with = table_to_delimited(&table, Delimiter::Comma, DelimitedOptions::default())
            .expect("serialize");
        assert!(with.starts_with(METADATA_PREFIX));
        let without = table_to_delimited(
            &table,
            Delimiter::Comma,
            DelimitedOptions {
                include_metadata: false,
            },
        )
        .expect("serialize");
        assert!(!without.contains("omni-metadata"));
        let parsed = table_from_delimited(&with, Delimiter::Comma).expect("parse");
        assert_eq!(parsed.metadata, table.metadata);
        let parsed = table_from_delimited(&without, Delimiter::Comma).expect("parse");
        assert_eq!(parsed.metadata, JsonValue::Null);
    }

    #[test]
    fn dataset_round_trips_through_long_csv_and_tsv() {
        let dataset = dataset();
        for delimiter in [Delimiter::Comma, Delimiter::Tab] {
            let text = dataset_to_delimited(
                &dataset,
                delimiter,
                DelimitedLayout::Long,
                DelimitedOptions::default(),
            )
            .expect("serialize");
            let back = dataset_from_delimited(&text, delimiter).expect("parse");
            assert_eq!(back, dataset, "{delimiter:?}");
            assert!(back.series[0].value(2).expect("present").is_nan());
            assert_eq!(back.series[0].value(1), None);
        }
    }

    #[test]
    fn dataset_round_trips_through_wide_csv_with_explicit_null_policy() {
        let dataset = Dataset::new(
            DatasetMetadata::default(),
            vec![
                series(
                    "series=a",
                    &[0, 1, 2],
                    &[Some(1.0), Some(2.0), Some(f64::NAN)],
                ),
                series("series=b", &[0, 1, 2], &[Some(4.0), None, Some(6.0)]),
            ],
        )
        .expect("dataset");
        let text = dataset_to_delimited(
            &dataset,
            Delimiter::Comma,
            DelimitedLayout::Wide,
            DelimitedOptions::default(),
        )
        .expect("serialize");
        let back = dataset_from_delimited_with(
            &text,
            Delimiter::Comma,
            &WideOptions {
                null_cells: NullCells::Keep,
                ..WideOptions::default()
            },
        )
        .expect("parse");
        assert_eq!(back, dataset);
    }

    #[test]
    fn dataset_json_text_round_trips_compact_and_pretty() {
        let dataset = dataset();
        let compact = dataset_to_json_text(&dataset, false).expect("json");
        assert_eq!(dataset_from_json_text(&compact).expect("parse"), dataset);
        let pretty = dataset_to_json_text(&dataset, true).expect("json");
        assert!(pretty.ends_with('\n'));
        assert_eq!(dataset_from_json_text(&pretty).expect("parse"), dataset);
    }

    #[test]
    fn crlf_and_comment_lines_are_accepted() {
        let text = "# a comment\r\n# omni-metadata: {\"k\":\"v\"}\r\ni\r\n1\r\n2\r\n";
        let table = table_from_delimited(text, Delimiter::Comma).expect("parse");
        assert_eq!(table.row_count, 2);
        assert_eq!(
            table.metadata,
            JsonValue::object([("k", JsonValue::from("v"))])
        );
    }

    #[test]
    fn malformed_delimited_input_is_rejected_with_context() {
        assert!(matches!(
            table_from_delimited("a,b\n1\n", Delimiter::Comma),
            Err(WorkflowError::Csv { .. })
        ));
        assert!(matches!(
            table_from_delimited("a\n\"unterminated\n", Delimiter::Comma),
            Err(WorkflowError::Csv { .. })
        ));
        assert!(matches!(
            table_from_delimited(
                "# omni-metadata: null\n# omni-metadata: null\na\n1\n",
                Delimiter::Comma
            ),
            Err(WorkflowError::Csv { .. })
        ));
        assert!(matches!(
            table_from_delimited_typed("f\ninf\n", Delimiter::Comma, &[ColumnType::Float64]),
            Err(WorkflowError::Csv { .. })
        ));
        assert!(matches!(
            dataset_from_delimited(
                "timestamp,series_id,value,extra\n0,a,1,x\n",
                Delimiter::Comma
            ),
            Err(WorkflowError::InvalidTable { .. })
        ));
    }

    #[test]
    fn empty_object_metadata_round_trips_as_an_object() {
        let table = ColumnarTable::new(
            JsonValue::Object(BTreeMap::new()),
            vec![Column::new("x", ColumnData::I64(vec![Some(1)])).expect("column")],
        )
        .expect("table");
        let text = table_to_delimited(&table, Delimiter::Comma, DelimitedOptions::default())
            .expect("serialize");
        assert!(
            text.starts_with(METADATA_PREFIX),
            "empty-object metadata must be written, not omitted: {text:?}"
        );
        let back = table_from_delimited_typed(&text, Delimiter::Comma, &[ColumnType::Int64])
            .expect("parse");
        assert_eq!(back.metadata, JsonValue::Object(BTreeMap::new()));
    }

    #[test]
    fn writer_refuses_infinite_floats_instead_of_emitting_unreadable_text() {
        let table = ColumnarTable::new(
            JsonValue::Null,
            vec![
                Column::new("f", ColumnData::F64(vec![Some(1.0), Some(f64::INFINITY)]))
                    .expect("column"),
            ],
        )
        .expect("table");
        let error = table_to_delimited(&table, Delimiter::Comma, DelimitedOptions::default())
            .expect_err("infinity cannot be represented");
        assert!(matches!(error, WorkflowError::Csv { .. }));
        assert!(error.to_string().contains("infinite"));
    }

    #[test]
    fn a_leading_utf8_bom_is_ignored() {
        let text = "\u{feff}# omni-metadata: {\"k\":\"v\"}\ntimestamp,value\n0,1.5\n";
        let table = table_from_delimited_typed(
            text,
            Delimiter::Comma,
            &[ColumnType::Int64, ColumnType::Float64],
        )
        .expect("parse");
        assert_eq!(
            table.column("timestamp").expect("column").data,
            ColumnData::I64(vec![Some(0)])
        );
        assert_eq!(
            table.metadata,
            JsonValue::object([("k", JsonValue::from("v"))])
        );
    }
}
