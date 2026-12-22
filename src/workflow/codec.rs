//! Arrow-like columnar binary codec for moving tables between WASM,
//! workers, and Node.
//!
//! The payload is a little-endian, self-describing sequence:
//!
//! ```text
//! magic       8 bytes   b"OMNICOL1"
//! version     u16       1
//! flags       u16       0 (reserved; unknown flags are rejected)
//! metadata_len u32
//! metadata    metadata_len bytes of canonical JSON
//! column_count u32
//! row_count   u64
//! per column:
//!   name_len   u16
//!   name       name_len bytes of UTF-8
//!   type_tag   u8       1=Int64 2=Float64 3=Boolean 4=Utf8
//!   valid_len  u32      0 = no nulls, else ceil(row_count/8)
//!   validity   valid_len bytes, bit i (LSB first) = row i is present
//!   data_len   u64
//!   data       data_len bytes (little-endian; null slots are placeholders)
//! checksum    u32      FNV-1a 32 over every preceding byte
//! ```
//!
//! Per-type data: `Int64` and `Float64` are fixed 8-byte values;
//! `Boolean` is a bit-packed bitmap; `Utf8` is `(row_count + 1)`
//! little-endian `u32` offsets followed by the concatenated UTF-8 bytes.
//! A null has no value: validity is the only source of truth, and the
//! decoder returns `None` regardless of the placeholder bytes.
//!
//! The payload is also exposed as a list of independent byte buffers
//! ([`EncodedTable::buffers`]): one header/metadata buffer, one buffer
//! per column, and the checksum. Concatenating them reproduces the
//! payload exactly. Each buffer maps to its own `ArrayBuffer`, which is
//! what makes the format transferable without copying:
//!
//! * browser `Web Worker`:
//!   `worker.postMessage(buffers, buffers.map((b) => b.buffer))`;
//! * Node `worker_threads`:
//!   `worker.postMessage(buffers, buffers.map((b) => b.buffer))`.
//!
//! Decoding accepts either the single payload or the buffer list, so a
//! worker can forward whichever it received.

use super::dataset::{Column, ColumnData, ColumnType, ColumnarTable};
use super::error::WorkflowError;
use super::json::{parse_json, to_json_string};

/// Codec magic bytes.
pub(crate) const MAGIC: [u8; 8] = *b"OMNICOL1";
/// Codec version understood by this build.
pub(crate) const VERSION: u16 = 1;

fn push_u16(output: &mut Vec<u8>, value: u16) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(output: &mut Vec<u8>, value: u32) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(output: &mut Vec<u8>, value: u64) {
    output.extend_from_slice(&value.to_le_bytes());
}

fn length_u32(context: &'static str, length: usize) -> Result<u32, WorkflowError> {
    u32::try_from(length).map_err(|_| WorkflowError::CodecLengthOverflow { context, length })
}

fn length_u64(context: &'static str, length: usize) -> Result<u64, WorkflowError> {
    u64::try_from(length).map_err(|_| WorkflowError::CodecLengthOverflow { context, length })
}

/// FNV-1a 32-bit checksum.
fn fnv1a32(bytes: &[u8]) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for byte in bytes {
        hash ^= u32::from(*byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash
}

fn validity_bitmap(validity: &[bool]) -> Vec<u8> {
    let mut bytes = vec![0_u8; validity.len().div_ceil(8)];
    for (index, valid) in validity.iter().enumerate() {
        if *valid {
            bytes[index / 8] |= 1 << (index % 8);
        }
    }
    bytes
}

fn bit(bitmap: &[u8], index: usize) -> bool {
    bitmap
        .get(index / 8)
        .is_some_and(|byte| byte & (1 << (index % 8)) != 0)
}

/// Encoded columnar payload split into transferable buffers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EncodedTable {
    buffers: Vec<Vec<u8>>,
}

impl EncodedTable {
    /// Reassemble from buffers received on the other side of a worker
    /// boundary. The buffers are opaque chunks: their concatenation must
    /// be one valid payload, which [`Self::decode`] checks.
    pub(crate) const fn from_buffers(buffers: Vec<Vec<u8>>) -> Self {
        Self { buffers }
    }

    /// The transferable buffers, in payload order.
    pub(crate) fn buffers(&self) -> &[Vec<u8>] {
        &self.buffers
    }

    /// Consume into the transferable buffers.
    pub(crate) fn into_buffers(self) -> Vec<Vec<u8>> {
        self.buffers
    }

    /// Concatenate the buffers into the single payload.
    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let total: usize = self.buffers.iter().map(Vec::len).sum();
        let mut output = Vec::with_capacity(total);
        for buffer in &self.buffers {
            output.extend_from_slice(buffer);
        }
        output
    }

    /// Decode this buffer list.
    pub(crate) fn decode(&self) -> Result<ColumnarTable, WorkflowError> {
        decode_table(&self.to_bytes())
    }
}

fn encode_column(column: &Column) -> Result<Vec<u8>, WorkflowError> {
    let rows = column.data.len();
    let (validity, data) = match &column.data {
        ColumnData::I64(values) => {
            let validity: Vec<bool> = values.iter().map(Option::is_some).collect();
            let mut data = Vec::with_capacity(rows.saturating_mul(8));
            for value in values {
                data.extend_from_slice(&value.unwrap_or(0).to_le_bytes());
            }
            (validity, data)
        }
        ColumnData::F64(values) => {
            let validity: Vec<bool> = values.iter().map(Option::is_some).collect();
            let mut data = Vec::with_capacity(rows.saturating_mul(8));
            for value in values {
                let bits = value.unwrap_or(0.0).to_bits();
                data.extend_from_slice(&bits.to_le_bytes());
            }
            (validity, data)
        }
        ColumnData::Bool(values) => {
            let validity: Vec<bool> = values.iter().map(Option::is_some).collect();
            let mut packed = vec![0_u8; rows.div_ceil(8)];
            for (index, value) in values.iter().enumerate() {
                if value == &Some(true) {
                    packed[index / 8] |= 1 << (index % 8);
                }
            }
            (validity, packed)
        }
        ColumnData::Utf8(values) => {
            let validity: Vec<bool> = values.iter().map(Option::is_some).collect();
            let mut data = Vec::new();
            let mut offsets = Vec::with_capacity(values.len() + 1);
            let mut offset: u32 = 0;
            for value in values {
                offsets.push(offset);
                if let Some(text) = value {
                    let length = length_u32("utf8 value", text.len())?;
                    offset =
                        offset
                            .checked_add(length)
                            .ok_or(WorkflowError::CodecLengthOverflow {
                                context: "utf8 offset",
                                length: text.len(),
                            })?;
                    data.extend_from_slice(text.as_bytes());
                }
            }
            offsets.push(offset);
            let mut output = Vec::with_capacity(offsets.len() * 4 + data.len());
            for value in offsets {
                output.extend_from_slice(&value.to_le_bytes());
            }
            output.extend_from_slice(&data);
            (validity, output)
        }
    };
    let validity = if validity.iter().all(|valid| *valid) {
        Vec::new()
    } else {
        validity_bitmap(&validity)
    };
    let mut buffer = Vec::new();
    push_u16(
        &mut buffer,
        u16::try_from(column.name.len()).map_err(|_| WorkflowError::CodecLengthOverflow {
            context: "column name",
            length: column.name.len(),
        })?,
    );
    buffer.extend_from_slice(column.name.as_bytes());
    buffer.push(column.data.column_type().tag());
    push_u32(&mut buffer, length_u32("validity", validity.len())?);
    buffer.extend_from_slice(&validity);
    push_u64(&mut buffer, length_u64("column data", data.len())?);
    buffer.extend_from_slice(&data);
    Ok(buffer)
}

/// Split an encoded table into transferable buffers.
pub(crate) fn encode_table(table: &ColumnarTable) -> Result<EncodedTable, WorkflowError> {
    let metadata = to_json_string(&table.metadata)?;
    let mut header = Vec::new();
    header.extend_from_slice(&MAGIC);
    push_u16(&mut header, VERSION);
    push_u16(&mut header, 0);
    push_u32(&mut header, length_u32("metadata", metadata.len())?);
    header.extend_from_slice(metadata.as_bytes());
    push_u32(
        &mut header,
        u32::try_from(table.columns.len()).map_err(|_| WorkflowError::CodecLengthOverflow {
            context: "column count",
            length: table.columns.len(),
        })?,
    );
    push_u64(&mut header, length_u64("row count", table.row_count)?);
    let mut buffers = Vec::with_capacity(table.columns.len() + 2);
    buffers.push(header);
    for column in &table.columns {
        buffers.push(encode_column(column)?);
    }
    let checksum = fnv1a32(&buffers.concat());
    let mut tail = Vec::with_capacity(4);
    push_u32(&mut tail, checksum);
    buffers.push(tail);
    Ok(EncodedTable { buffers })
}

/// Encode to one contiguous payload (the concatenation of the buffers).
pub(crate) fn encode_table_bytes(table: &ColumnarTable) -> Result<Vec<u8>, WorkflowError> {
    Ok(encode_table(table)?.to_bytes())
}

struct Reader<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Reader<'a> {
    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], WorkflowError> {
        let end = self
            .offset
            .checked_add(count)
            .ok_or(WorkflowError::CodecLengthOverflow {
                context: "payload offset",
                length: count,
            })?;
        if end > self.bytes.len() {
            return Err(WorkflowError::CodecTruncated {
                offset: self.offset,
                needed: count,
                remaining: self.remaining(),
            });
        }
        let slice = &self.bytes[self.offset..end];
        self.offset = end;
        Ok(slice)
    }

    fn u8(&mut self) -> Result<u8, WorkflowError> {
        let bytes = self.take(1)?;
        Ok(bytes[0])
    }

    fn u16(&mut self) -> Result<u16, WorkflowError> {
        let bytes = self.take(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self) -> Result<u32, WorkflowError> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> Result<u64, WorkflowError> {
        let bytes = self.take(8)?;
        let mut array = [0_u8; 8];
        array.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(array))
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "one exhaustive per-type column decoder keeping the length and validity checks next to their format documentation"
)]
fn decode_column(reader: &mut Reader<'_>, row_count: usize) -> Result<Column, WorkflowError> {
    let name_len = usize::from(reader.u16()?);
    let name_bytes = reader.take(name_len)?;
    let name = std::str::from_utf8(name_bytes).map_err(|_| WorkflowError::CodecInvalidUtf8 {
        offset: reader.offset - name_len,
    })?;
    if name.is_empty() {
        return Err(WorkflowError::EmptyColumnName);
    }
    let tag = reader.u8()?;
    let column_type =
        ColumnType::from_tag(tag).ok_or(WorkflowError::CodecInvalidColumnType { tag })?;
    let validity_len =
        usize::try_from(reader.u32()?).map_err(|_| WorkflowError::CodecLengthOverflow {
            context: "validity",
            length: usize::MAX,
        })?;
    let expected_validity = row_count.div_ceil(8);
    if validity_len != 0 && validity_len != expected_validity {
        return Err(WorkflowError::CodecLengthMismatch {
            context: "validity bitmap",
            expected: expected_validity,
            found: validity_len,
        });
    }
    let validity = reader.take(validity_len)?;
    let data_len =
        usize::try_from(reader.u64()?).map_err(|_| WorkflowError::CodecLengthOverflow {
            context: "column data",
            length: usize::MAX,
        })?;
    let data = reader.take(data_len)?;
    let present = |index: usize| -> bool {
        if validity_len == 0 {
            true
        } else {
            bit(validity, index)
        }
    };
    let column_data = match column_type {
        ColumnType::Int64 => {
            let expected = row_count.saturating_mul(8);
            if data.len() != expected {
                return Err(WorkflowError::CodecLengthMismatch {
                    context: "Int64 data",
                    expected,
                    found: data.len(),
                });
            }
            let mut values = Vec::with_capacity(row_count);
            for (index, chunk) in data.as_chunks::<8>().0.iter().enumerate() {
                let mut array = [0_u8; 8];
                array.copy_from_slice(chunk);
                values.push(present(index).then(|| i64::from_le_bytes(array)));
            }
            ColumnData::I64(values)
        }
        ColumnType::Float64 => {
            let expected = row_count.saturating_mul(8);
            if data.len() != expected {
                return Err(WorkflowError::CodecLengthMismatch {
                    context: "Float64 data",
                    expected,
                    found: data.len(),
                });
            }
            let mut values = Vec::with_capacity(row_count);
            for (index, chunk) in data.as_chunks::<8>().0.iter().enumerate() {
                let mut array = [0_u8; 8];
                array.copy_from_slice(chunk);
                values.push(present(index).then(|| f64::from_bits(u64::from_le_bytes(array))));
            }
            ColumnData::F64(values)
        }
        ColumnType::Boolean => {
            let expected = row_count.div_ceil(8);
            if data.len() != expected {
                return Err(WorkflowError::CodecLengthMismatch {
                    context: "Boolean data",
                    expected,
                    found: data.len(),
                });
            }
            let values = (0..row_count)
                .map(|index| present(index).then(|| bit(data, index)))
                .collect();
            ColumnData::Bool(values)
        }
        ColumnType::Utf8 => {
            let offset_bytes = row_count
                .checked_add(1)
                .and_then(|count| count.checked_mul(4))
                .ok_or(WorkflowError::CodecLengthOverflow {
                    context: "utf8 offsets",
                    length: row_count,
                })?;
            if data.len() < offset_bytes {
                return Err(WorkflowError::CodecLengthMismatch {
                    context: "Utf8 offsets",
                    expected: offset_bytes,
                    found: data.len(),
                });
            }
            let mut offsets = Vec::with_capacity(row_count + 1);
            for chunk in data[..offset_bytes].as_chunks::<4>().0 {
                let mut array = [0_u8; 4];
                array.copy_from_slice(chunk);
                offsets.push(u32::from_le_bytes(array));
            }
            let text = &data[offset_bytes..];
            let text_len = u32::try_from(text.len()).unwrap_or(u32::MAX);
            if offsets.first().copied() != Some(0)
                || offsets.last().copied() != Some(text_len)
                || offsets.windows(2).any(|pair| pair[1] < pair[0])
            {
                return Err(WorkflowError::CodecLengthMismatch {
                    context: "Utf8 offsets",
                    expected: text.len(),
                    found: offsets.last().copied().map_or(0, |value| value as usize),
                });
            }
            let mut values = Vec::with_capacity(row_count);
            for index in 0..row_count {
                let start = usize::try_from(offsets[index]).map_err(|_| {
                    WorkflowError::CodecLengthOverflow {
                        context: "utf8 offset",
                        length: index,
                    }
                })?;
                let end = usize::try_from(offsets[index + 1]).map_err(|_| {
                    WorkflowError::CodecLengthOverflow {
                        context: "utf8 offset",
                        length: index,
                    }
                })?;
                if end < start || end > text.len() {
                    return Err(WorkflowError::CodecLengthMismatch {
                        context: "Utf8 offsets",
                        expected: text.len(),
                        found: end,
                    });
                }
                if present(index) {
                    let slice = &text[start..end];
                    values.push(Some(
                        std::str::from_utf8(slice)
                            .map_err(|_| WorkflowError::CodecInvalidUtf8 { offset: start })?
                            .to_owned(),
                    ));
                } else {
                    values.push(None);
                }
            }
            ColumnData::Utf8(values)
        }
    };
    Ok(Column {
        name: name.to_owned(),
        data: column_data,
    })
}

/// Decode one contiguous payload.
pub(crate) fn decode_table(bytes: &[u8]) -> Result<ColumnarTable, WorkflowError> {
    if bytes.len() < MAGIC.len() + 4 {
        return Err(WorkflowError::CodecTruncated {
            offset: 0,
            needed: MAGIC.len() + 4,
            remaining: bytes.len(),
        });
    }
    let checksum_offset = bytes.len() - 4;
    let (payload, checksum_bytes) = bytes.split_at(checksum_offset);
    let mut checksum_array = [0_u8; 4];
    checksum_array.copy_from_slice(checksum_bytes);
    let expected = u32::from_le_bytes(checksum_array);
    let actual = fnv1a32(payload);
    if expected != actual {
        return Err(WorkflowError::CodecChecksumMismatch { expected, actual });
    }
    let mut reader = Reader {
        bytes: payload,
        offset: 0,
    };
    let magic = reader.take(MAGIC.len())?;
    if magic != MAGIC {
        return Err(WorkflowError::CodecMagicMismatch);
    }
    let version = reader.u16()?;
    if version != VERSION {
        return Err(WorkflowError::CodecVersionUnsupported {
            found: version,
            supported: VERSION,
        });
    }
    let flags = reader.u16()?;
    if flags != 0 {
        return Err(WorkflowError::CodecUnsupportedFlags { flags });
    }
    let metadata_len =
        usize::try_from(reader.u32()?).map_err(|_| WorkflowError::CodecLengthOverflow {
            context: "metadata",
            length: usize::MAX,
        })?;
    let metadata_bytes = reader.take(metadata_len)?;
    let metadata_text =
        std::str::from_utf8(metadata_bytes).map_err(|_| WorkflowError::CodecInvalidUtf8 {
            offset: reader.offset - metadata_len,
        })?;
    let metadata =
        parse_json(metadata_text).map_err(|error| WorkflowError::CodecInvalidMetadata {
            message: error.to_string(),
        })?;
    let column_count =
        usize::try_from(reader.u32()?).map_err(|_| WorkflowError::CodecLengthOverflow {
            context: "column count",
            length: usize::MAX,
        })?;
    let row_count =
        usize::try_from(reader.u64()?).map_err(|_| WorkflowError::CodecLengthOverflow {
            context: "row count",
            length: usize::MAX,
        })?;
    // Each column needs at least a 2-byte name length, one name byte, a type
    // tag, a 4-byte validity length, and an 8-byte data length. Rejecting an
    // impossible count up front keeps a hostile header from driving billions
    // of loop iterations.
    let max_columns = reader.remaining() / 16;
    if column_count > max_columns {
        return Err(WorkflowError::CodecLengthMismatch {
            context: "column count",
            expected: max_columns,
            found: column_count,
        });
    }
    let mut columns = Vec::with_capacity(column_count);
    for _ in 0..column_count {
        columns.push(decode_column(&mut reader, row_count)?);
    }
    if columns.is_empty() && row_count != 0 {
        return Err(WorkflowError::RowCountMismatch {
            expected: row_count,
            found: 0,
        });
    }
    if reader.remaining() != 0 {
        return Err(WorkflowError::CodecTrailingBytes {
            remaining: reader.remaining(),
        });
    }
    ColumnarTable::new(metadata, columns)
}

#[cfg(test)]
mod tests {
    use super::{
        decode_table, encode_table, encode_table_bytes, fnv1a32, push_u16, push_u32, push_u64,
        EncodedTable, MAGIC, VERSION,
    };
    use crate::workflow::dataset::{Column, ColumnData, ColumnarTable};
    use crate::workflow::error::WorkflowError;
    use crate::workflow::json::{parse_json, JsonValue};

    fn sample_table() -> ColumnarTable {
        ColumnarTable::new(
            JsonValue::object([
                ("name", JsonValue::from("sample")),
                (
                    "nested",
                    parse_json(r#"{"b":[1,2.5],"a":null}"#).expect("json"),
                ),
            ]),
            vec![
                Column::new("ts", ColumnData::I64(vec![Some(0), Some(1), None, Some(2)]))
                    .expect("column"),
                Column::new(
                    "value",
                    ColumnData::F64(vec![Some(1.5), None, Some(f64::NAN), Some(-0.0)]),
                )
                .expect("column"),
                Column::new(
                    "flag",
                    ColumnData::Bool(vec![Some(true), Some(false), None, Some(true)]),
                )
                .expect("column"),
                Column::new(
                    "label",
                    ColumnData::Utf8(vec![
                        Some("a".to_owned()),
                        Some(String::new()),
                        None,
                        Some("héllo, world".to_owned()),
                    ]),
                )
                .expect("column"),
            ],
        )
        .expect("table")
    }

    fn empty_table() -> ColumnarTable {
        ColumnarTable::new(JsonValue::Null, vec![]).expect("table")
    }

    fn rechecksum(mut bytes: Vec<u8>) -> Vec<u8> {
        let checksum = fnv1a32(&bytes[..bytes.len() - 4]);
        let length = bytes.len();
        bytes[length - 4..].copy_from_slice(&checksum.to_le_bytes());
        bytes
    }

    #[test]
    fn round_trips_every_column_type_and_metadata() {
        let table = sample_table();
        let bytes = encode_table_bytes(&table).expect("encode");
        let decoded = decode_table(&bytes).expect("decode");
        assert_eq!(decoded, table);
        assert!(matches!(
            decoded.column("value").expect("column").data,
            ColumnData::F64(ref values) if values[2].expect("present").is_nan()
        ));
    }

    #[test]
    fn round_trips_empty_and_zero_row_tables() {
        for table in [
            empty_table(),
            ColumnarTable::new(
                JsonValue::Object(std::collections::BTreeMap::new()),
                vec![
                    Column::new("i", ColumnData::I64(vec![])).expect("column"),
                    Column::new("f", ColumnData::F64(vec![])).expect("column"),
                    Column::new("b", ColumnData::Bool(vec![])).expect("column"),
                    Column::new("s", ColumnData::Utf8(vec![])).expect("column"),
                ],
            )
            .expect("table"),
        ] {
            let bytes = encode_table_bytes(&table).expect("encode");
            assert_eq!(decode_table(&bytes).expect("decode"), table);
        }
    }

    #[test]
    fn buffers_concatenate_to_the_payload_and_decode() {
        let table = sample_table();
        let encoded = encode_table(&table).expect("encode");
        assert_eq!(encoded.buffers().len(), table.columns.len() + 2);
        assert_eq!(
            encoded.to_bytes(),
            encode_table_bytes(&table).expect("bytes")
        );
        let received = EncodedTable::from_buffers(encoded.into_buffers());
        assert_eq!(received.decode().expect("decode"), table);
    }

    #[test]
    fn golden_payload_is_stable() {
        let table = ColumnarTable::new(
            JsonValue::object([("k", JsonValue::from("v"))]),
            vec![Column::new("x", ColumnData::I64(vec![Some(1), None])).expect("column")],
        )
        .expect("table");
        let bytes = encode_table_bytes(&table).expect("encode");
        let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
        // Pinned byte-for-byte so any format drift (field order, endianness,
        // validity bitmap convention) is a test failure, not a silent break
        // of already-transported payloads.
        assert_eq!(hex, GOLDEN_HEX);
        assert_eq!(decode_table(&bytes).expect("decode"), table);
    }

    const GOLDEN_HEX: &str = "4f4d4e49434f4c3101000000090000007b226b223a2276227d010000000200000000000000010078010100000001100000000000000001000000000000000000000000000000eede1fef";

    #[test]
    fn deterministic_property_round_trip() {
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state
        };
        for case in 0..64_u64 {
            let rows = usize::try_from(next() % 17).expect("small");
            let mut columns = Vec::new();
            for column_index in 0..4_u64 {
                let name = format!("c{column_index}");
                let data = match (next() + case) % 4 {
                    0 => ColumnData::I64(
                        (0..rows)
                            .map(|row| {
                                (!(row as u64 + next()).is_multiple_of(5))
                                    .then(|| i64::try_from(row).expect("small") - 3)
                            })
                            .collect(),
                    ),
                    1 => ColumnData::F64(
                        (0..rows)
                            .map(|row| match (row as u64 + next()) % 7 {
                                0 => None,
                                1 => Some(f64::NAN),
                                2 => Some(-0.0),
                                _ => Some((row as f64) / 3.0),
                            })
                            .collect(),
                    ),
                    2 => ColumnData::Bool(
                        (0..rows)
                            .map(|row| {
                                (!(row as u64 + next()).is_multiple_of(3)).then_some(row % 2 == 0)
                            })
                            .collect(),
                    ),
                    _ => ColumnData::Utf8(
                        (0..rows)
                            .map(|row| match (row as u64 + next()) % 4 {
                                0 => None,
                                1 => Some(String::new()),
                                _ => Some(format!("row {row} ✓")),
                            })
                            .collect(),
                    ),
                };
                columns.push(Column::new(name, data).expect("column"));
            }
            let metadata = JsonValue::object([
                ("case", JsonValue::from(case)),
                ("rows", JsonValue::from(u64::try_from(rows).expect("small"))),
            ]);
            let table = ColumnarTable::new(metadata, columns).expect("table");
            let bytes = encode_table_bytes(&table).expect("encode");
            assert_eq!(decode_table(&bytes).expect("decode"), table, "case {case}");
        }
    }

    #[test]
    fn rejects_short_and_corrupt_payloads() {
        assert!(matches!(
            decode_table(&[]),
            Err(WorkflowError::CodecTruncated { .. })
        ));
        let valid = encode_table_bytes(&sample_table()).expect("encode");
        let mut wrong_magic = valid.clone();
        wrong_magic[0] = b'X';
        assert!(matches!(
            decode_table(&rechecksum(wrong_magic)),
            Err(WorkflowError::CodecMagicMismatch)
        ));
        let mut wrong_version = valid.clone();
        wrong_version[8..10].copy_from_slice(&2_u16.to_le_bytes());
        assert!(matches!(
            decode_table(&rechecksum(wrong_version)),
            Err(WorkflowError::CodecVersionUnsupported { found: 2, .. })
        ));
        let mut wrong_flags = valid.clone();
        wrong_flags[10..12].copy_from_slice(&1_u16.to_le_bytes());
        assert!(matches!(
            decode_table(&rechecksum(wrong_flags)),
            Err(WorkflowError::CodecUnsupportedFlags { flags: 1 })
        ));
        let mut flipped = valid.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0xFF;
        assert!(matches!(
            decode_table(&flipped),
            Err(WorkflowError::CodecChecksumMismatch { .. })
        ));
        let cut = valid[..valid.len() - 6].to_vec();
        let mut truncated = cut;
        let checksum = fnv1a32(&truncated);
        truncated.extend_from_slice(&checksum.to_le_bytes());
        assert!(matches!(
            decode_table(&truncated),
            Err(WorkflowError::CodecTruncated { .. })
        ));
        let mut trailing = valid[..valid.len() - 4].to_vec();
        trailing.push(0);
        let checksum = fnv1a32(&trailing);
        trailing.extend_from_slice(&checksum.to_le_bytes());
        assert!(matches!(
            decode_table(&trailing),
            Err(WorkflowError::CodecTrailingBytes { remaining: 1 })
        ));
    }

    #[test]
    fn rejects_structural_header_errors() {
        let header = |metadata: &[u8], columns: u32, rows: u64| {
            let mut payload = Vec::new();
            payload.extend_from_slice(&MAGIC);
            push_u16(&mut payload, VERSION);
            push_u16(&mut payload, 0);
            push_u32(&mut payload, u32::try_from(metadata.len()).expect("small"));
            payload.extend_from_slice(metadata);
            push_u32(&mut payload, columns);
            push_u64(&mut payload, rows);
            payload
        };
        let mut invalid_metadata = header(b"{", 0, 0);
        let checksum = fnv1a32(&invalid_metadata);
        push_u32(&mut invalid_metadata, checksum);
        assert!(matches!(
            decode_table(&invalid_metadata),
            Err(WorkflowError::CodecInvalidMetadata { .. })
        ));

        let mut row_without_columns = header(b"null", 0, 1);
        let checksum = fnv1a32(&row_without_columns);
        push_u32(&mut row_without_columns, checksum);
        assert!(matches!(
            decode_table(&row_without_columns),
            Err(WorkflowError::RowCountMismatch { .. })
        ));

        let mut payload = header(b"null", 1, 0);
        push_u16(&mut payload, 1);
        payload.push(b'c');
        payload.push(99);
        push_u32(&mut payload, 0);
        push_u64(&mut payload, 0);
        let checksum = fnv1a32(&payload);
        push_u32(&mut payload, checksum);
        assert!(matches!(
            decode_table(&payload),
            Err(WorkflowError::CodecInvalidColumnType { tag: 99 })
        ));

        let mut payload = header(b"null", 1, 1);
        push_u16(&mut payload, 1);
        payload.push(b'c');
        payload.push(1);
        push_u32(&mut payload, 0);
        push_u64(&mut payload, 0);
        let checksum = fnv1a32(&payload);
        push_u32(&mut payload, checksum);
        assert!(matches!(
            decode_table(&payload),
            Err(WorkflowError::CodecLengthMismatch { .. })
        ));
    }

    #[test]
    fn rejects_invalid_utf8_offsets() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&MAGIC);
        push_u16(&mut payload, VERSION);
        push_u16(&mut payload, 0);
        push_u32(&mut payload, 4);
        payload.extend_from_slice(b"null");
        push_u32(&mut payload, 1);
        push_u64(&mut payload, 1);
        push_u16(&mut payload, 1);
        payload.push(b's');
        payload.push(4);
        push_u32(&mut payload, 0);
        push_u64(&mut payload, 8);
        push_u32(&mut payload, 1);
        push_u32(&mut payload, 0);
        let checksum = fnv1a32(&payload);
        push_u32(&mut payload, checksum);
        assert!(matches!(
            decode_table(&payload),
            Err(WorkflowError::CodecLengthMismatch { .. })
        ));
    }
}
