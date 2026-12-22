//! Typed, partitioned multi-series dataset plus wide/long conversion
//! and deterministic preview sampling.
//!
//! A [`Dataset`] is an ordered set of named series. Each [`Series`]
//! carries a composite [`SeriesKey`], per-series metadata (unit,
//! timezone, frequency, source column, free labels), an `i64` UTC
//! epoch-ms time axis, `f64` values, and a validity bitmap. The bitmap
//! distinguishes the two missing-value notions the data contract
//! keeps apart:
//!
//! * `validity[i] == false` is **null** (the sample is absent);
//! * `validity[i] == true` with a NaN value is **NaN** (a present,
//!   explicitly-not-a-number observation).
//!
//! Empty series, single-point series, duplicate/unsorted timestamps,
//! irregular gaps, constant series, and all-null series are all
//! representable without loss: this layer preserves what it is given
//! and only order-dependent operations demand sorted input. Series are
//! stored in ascending composite-key order (the stable ordering), and
//! rows inside a series keep their input order exactly.
//!
//! Two table layouts bridge to the columnar transport:
//!
//! * **wide**: one `timestamp` column plus one `f64` value column per
//!   series (null cells are missing samples);
//! * **long**: `timestamp`, `series_id` (the canonical key string),
//!   `value`.
//!
//! Both layouts carry the dataset and per-series metadata in the
//! table's JSON metadata block, so a conversion round-trips every
//! defined metadata field. Metadata is a closed schema: an unknown field
//! is an error, never silently dropped.

use std::collections::{BTreeMap, BTreeSet};

use super::error::WorkflowError;
use super::json::{JsonNumber, JsonValue};

/// Default preview budget per series (~2k points).
pub(crate) const DEFAULT_PREVIEW_POINTS: usize = 2_000;
/// Safety cap on points materialised by one preview.
pub(crate) const MAX_PREVIEW_POINTS: usize = 1_000_000;
/// Safety cap on series materialised by one preview.
pub(crate) const MAX_PREVIEW_SERIES: usize = 10_000;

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

fn optional_string(value: &JsonValue, path: &str) -> Result<Option<String>, WorkflowError> {
    match value {
        JsonValue::Null => Ok(None),
        JsonValue::String(text) => Ok(Some(text.clone())),
        other => Err(invalid(
            path,
            format!("expected string or null, found {}", other.kind()),
        )),
    }
}

fn required_string(value: &JsonValue, path: &str) -> Result<String, WorkflowError> {
    match value {
        JsonValue::String(text) => Ok(text.clone()),
        other => Err(invalid(
            path,
            format!("expected string, found {}", other.kind()),
        )),
    }
}

fn string_map(value: &JsonValue, path: &str) -> Result<BTreeMap<String, String>, WorkflowError> {
    let map = require_object(value, path)?;
    let mut output = BTreeMap::new();
    for (key, item) in map {
        let text = required_string(item, &format!("{path}.{key}"))?;
        output.insert(key.clone(), text);
    }
    Ok(output)
}

fn json_string_map(labels: &BTreeMap<String, String>) -> JsonValue {
    JsonValue::Object(
        labels
            .iter()
            .map(|(key, value)| (key.clone(), JsonValue::String(value.clone())))
            .collect(),
    )
}

fn option_json(value: &Option<String>) -> JsonValue {
    value
        .as_ref()
        .map_or(JsonValue::Null, |text| JsonValue::String(text.clone()))
}

/// Dataset-level metadata carried through every layout and the codec.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct DatasetMetadata {
    /// IANA-style zone name or fixed offset; `None` means unspecified
    /// (consumers default to `"UTC"`).
    pub(crate) timezone: Option<String>,
    /// Sampling frequency label or millisecond period, e.g. `"1h"` or
    /// `"3600000ms"`.
    pub(crate) frequency: Option<String>,
    /// Where the data came from (file, URL, query, ...).
    pub(crate) source: Option<String>,
    /// Free-form dataset labels.
    pub(crate) labels: BTreeMap<String, String>,
}

impl DatasetMetadata {
    /// Canonical JSON object with every field present (`null` when unset).
    pub(crate) fn to_json(&self) -> JsonValue {
        JsonValue::object([
            ("timezone", option_json(&self.timezone)),
            ("frequency", option_json(&self.frequency)),
            ("source", option_json(&self.source)),
            ("labels", json_string_map(&self.labels)),
        ])
    }

    /// Parse the closed metadata schema; unknown fields are errors.
    pub(crate) fn from_json(value: &JsonValue, path: &str) -> Result<Self, WorkflowError> {
        let map = require_object(value, path)?;
        let mut metadata = Self::default();
        for (key, item) in map {
            match key.as_str() {
                "timezone" => metadata.timezone = optional_string(item, &format!("{path}.{key}"))?,
                "frequency" => {
                    metadata.frequency = optional_string(item, &format!("{path}.{key}"))?;
                }
                "source" => metadata.source = optional_string(item, &format!("{path}.{key}"))?,
                "labels" => metadata.labels = string_map(item, &format!("{path}.{key}"))?,
                other => {
                    return Err(invalid(
                        format!("{path}.{other}"),
                        "unknown metadata field (metadata is a closed schema)",
                    ))
                }
            }
        }
        Ok(metadata)
    }

    /// Merge `other` into `self`; equal values are kept, differing values
    /// are a [`WorkflowError::MetadataCollision`] (never silently
    /// overwritten).
    pub(crate) fn merge(&mut self, other: &Self) -> Result<(), WorkflowError> {
        merge_option("timezone", &mut self.timezone, &other.timezone)?;
        merge_option("frequency", &mut self.frequency, &other.frequency)?;
        merge_option("source", &mut self.source, &other.source)?;
        merge_map("labels", &mut self.labels, &other.labels)
    }
}

fn merge_option(
    field: &str,
    target: &mut Option<String>,
    incoming: &Option<String>,
) -> Result<(), WorkflowError> {
    match (target.as_ref(), incoming.as_ref()) {
        (_, None) => Ok(()),
        (None, Some(value)) => {
            *target = Some(value.clone());
            Ok(())
        }
        (Some(current), Some(value)) if current == value => Ok(()),
        (Some(current), Some(value)) => Err(WorkflowError::MetadataCollision {
            key: field.to_owned(),
            first: current.clone(),
            second: value.clone(),
        }),
    }
}

fn merge_map(
    field: &str,
    target: &mut BTreeMap<String, String>,
    incoming: &BTreeMap<String, String>,
) -> Result<(), WorkflowError> {
    for (key, value) in incoming {
        match target.get(key) {
            None => {
                target.insert(key.clone(), value.clone());
            }
            Some(current) if current == value => {}
            Some(current) => {
                return Err(WorkflowError::MetadataCollision {
                    key: format!("{field}.{key}"),
                    first: current.clone(),
                    second: value.clone(),
                })
            }
        }
    }
    Ok(())
}

/// A composite series identifier: ordered `(label, value)` pairs.
///
/// The canonical text form is `label=value|label2=value2` with
/// `%`, `|` and `=` percent-encoded inside labels/values (and any byte
/// outside the unreserved set), so parsing the canonical string always
/// reproduces the same key. A bare id with no `=` is shorthand for the
/// single label `series=<id>`.
#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct SeriesKey(Vec<(String, String)>);

impl SeriesKey {
    /// Build a key from label pairs, sorted by label name.
    ///
    /// Label names must be non-empty and unique. Values may be empty.
    pub(crate) fn new<I>(pairs: I) -> Result<Self, WorkflowError>
    where
        I: IntoIterator<Item = (String, String)>,
    {
        let mut pairs: Vec<(String, String)> = pairs.into_iter().collect();
        pairs.sort();
        for window in pairs.windows(2) {
            if window[0].0 == window[1].0 {
                return Err(WorkflowError::InvalidSeriesKey {
                    key: window[0].0.clone(),
                    message: "duplicate label name".to_owned(),
                });
            }
        }
        for (name, _) in &pairs {
            if name.is_empty() {
                return Err(WorkflowError::InvalidSeriesKey {
                    key: String::new(),
                    message: "label names must not be empty".to_owned(),
                });
            }
        }
        Ok(Self(pairs))
    }

    /// One-label key.
    pub(crate) fn single(name: &str, value: impl Into<String>) -> Result<Self, WorkflowError> {
        Self::new([(name.to_owned(), value.into())])
    }

    /// The ordered label pairs.
    pub(crate) fn labels(&self) -> &[(String, String)] {
        &self.0
    }

    /// Look up one label value.
    pub(crate) fn get(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .find_map(|(key, value)| (key == name).then_some(value.as_str()))
    }

    /// Whether the key has no labels.
    pub(crate) const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Canonical `label=value|...` text (empty for an empty key).
    pub(crate) fn canonical(&self) -> String {
        self.0
            .iter()
            .map(|(name, value)| format!("{}={}", percent_encode(name), percent_encode(value)))
            .collect::<Vec<_>>()
            .join("|")
    }

    /// Parse the canonical text form. An empty string is an error (a
    /// dataset series must be identifiable); a bare id becomes
    /// `series=<id>`.
    pub(crate) fn parse(text: &str) -> Result<Self, WorkflowError> {
        if text.is_empty() {
            return Err(WorkflowError::InvalidSeriesKey {
                key: text.to_owned(),
                message: "series key must not be empty".to_owned(),
            });
        }
        let mut pairs = Vec::new();
        for part in text.split('|') {
            match part.split_once('=') {
                Some((name, value)) => pairs.push((percent_decode(name)?, percent_decode(value)?)),
                None => pairs.push(("series".to_owned(), percent_decode(part)?)),
            }
        }
        Self::new(pairs)
    }

    fn to_json(&self) -> JsonValue {
        JsonValue::Array(
            self.0
                .iter()
                .map(|(name, value)| {
                    JsonValue::Array(vec![
                        JsonValue::String(name.clone()),
                        JsonValue::String(value.clone()),
                    ])
                })
                .collect(),
        )
    }

    fn from_json(value: &JsonValue, path: &str) -> Result<Self, WorkflowError> {
        let items = value.as_array().ok_or_else(|| {
            invalid(
                path,
                format!(
                    "expected an array of [label, value] pairs, found {}",
                    value.kind()
                ),
            )
        })?;
        let mut pairs = Vec::with_capacity(items.len());
        for (index, item) in items.iter().enumerate() {
            let pair = item.as_array().ok_or_else(|| {
                invalid(
                    format!("{path}[{index}]"),
                    format!("expected [label, value], found {}", item.kind()),
                )
            })?;
            if pair.len() != 2 {
                return Err(invalid(
                    format!("{path}[{index}]"),
                    format!("expected exactly 2 entries, found {}", pair.len()),
                ));
            }
            let name = required_string(&pair[0], &format!("{path}[{index}][0]"))?;
            let value = required_string(&pair[1], &format!("{path}[{index}][1]"))?;
            pairs.push((name, value));
        }
        Self::new(pairs)
    }
}

fn percent_encode(text: &str) -> String {
    let mut output = String::new();
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b'~') {
            output.push(char::from(byte));
        } else {
            output.push_str(&format!("%{byte:02X}"));
        }
    }
    output
}

fn percent_decode(text: &str) -> Result<String, WorkflowError> {
    let bytes = text.as_bytes();
    let mut output = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let hex =
                bytes
                    .get(index + 1..index + 3)
                    .ok_or_else(|| WorkflowError::InvalidSeriesKey {
                        key: text.to_owned(),
                        message: "truncated percent escape".to_owned(),
                    })?;
            let high = hex_digit(hex[0]).ok_or_else(|| WorkflowError::InvalidSeriesKey {
                key: text.to_owned(),
                message: "invalid percent escape".to_owned(),
            })?;
            let low = hex_digit(hex[1]).ok_or_else(|| WorkflowError::InvalidSeriesKey {
                key: text.to_owned(),
                message: "invalid percent escape".to_owned(),
            })?;
            output.push(high * 16 + low);
            index += 3;
        } else {
            output.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(output).map_err(|_| WorkflowError::InvalidSeriesKey {
        key: text.to_owned(),
        message: "decoded bytes are not valid UTF-8".to_owned(),
    })
}

const fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Metadata attached to one series.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct SeriesMetadata {
    /// Composite identity; never empty for a dataset series.
    pub(crate) key: SeriesKey,
    /// Measurement unit, e.g. `"ms"` or `"percent"`.
    pub(crate) unit: Option<String>,
    /// Timezone override; `None` inherits the dataset metadata.
    pub(crate) timezone: Option<String>,
    /// Frequency override; `None` inherits the dataset metadata.
    pub(crate) frequency: Option<String>,
    /// Column this series came from in a wide source, when known.
    pub(crate) source_column: Option<String>,
    /// Free-form series labels.
    pub(crate) labels: BTreeMap<String, String>,
}

impl SeriesMetadata {
    /// Metadata with only a key set.
    pub(crate) fn from_key(key: SeriesKey) -> Self {
        Self {
            key,
            ..Self::default()
        }
    }

    /// Canonical JSON object with every field present.
    pub(crate) fn to_json(&self) -> JsonValue {
        JsonValue::object([
            ("key", self.key.to_json()),
            ("unit", option_json(&self.unit)),
            ("timezone", option_json(&self.timezone)),
            ("frequency", option_json(&self.frequency)),
            ("source_column", option_json(&self.source_column)),
            ("labels", json_string_map(&self.labels)),
        ])
    }

    /// Parse the closed metadata schema; `key` is required.
    pub(crate) fn from_json(value: &JsonValue, path: &str) -> Result<Self, WorkflowError> {
        let map = require_object(value, path)?;
        let mut metadata = Self::default();
        let mut saw_key = false;
        for (field, item) in map {
            match field.as_str() {
                "key" => {
                    metadata.key = SeriesKey::from_json(item, &format!("{path}.key"))?;
                    saw_key = true;
                }
                "unit" => metadata.unit = optional_string(item, &format!("{path}.unit"))?,
                "timezone" => {
                    metadata.timezone = optional_string(item, &format!("{path}.timezone"))?;
                }
                "frequency" => {
                    metadata.frequency = optional_string(item, &format!("{path}.frequency"))?;
                }
                "source_column" => {
                    metadata.source_column =
                        optional_string(item, &format!("{path}.source_column"))?;
                }
                "labels" => metadata.labels = string_map(item, &format!("{path}.labels"))?,
                other => {
                    return Err(invalid(
                        format!("{path}.{other}"),
                        "unknown metadata field (metadata is a closed schema)",
                    ))
                }
            }
        }
        if !saw_key {
            return Err(invalid(path, "series metadata is missing its key"));
        }
        if metadata.key.is_empty() {
            return Err(WorkflowError::InvalidSeriesKey {
                key: String::new(),
                message: "dataset series key must not be empty".to_owned(),
            });
        }
        Ok(metadata)
    }
}

/// One time series: metadata, `i64` UTC epoch-ms timestamps, `f64`
/// values, and a validity bitmap (`false` = null, `true` = present).
#[derive(Debug, Clone)]
pub(crate) struct Series {
    /// Series identity and metadata.
    pub(crate) metadata: SeriesMetadata,
    /// Time axis (UTC epoch ms), input order preserved.
    pub(crate) timestamps_ms: Vec<i64>,
    /// Values at every timestamp; null slots are conventionally `0.0`
    /// and are ignored.
    pub(crate) values: Vec<f64>,
    /// `true` = present value (including NaN), `false` = null.
    pub(crate) validity: Vec<bool>,
}

impl Series {
    /// Validate and construct from parallel arrays.
    pub(crate) fn new(
        metadata: SeriesMetadata,
        timestamps_ms: Vec<i64>,
        values: Vec<f64>,
        validity: Vec<bool>,
    ) -> Result<Self, WorkflowError> {
        let series = Self {
            metadata,
            timestamps_ms,
            values,
            validity,
        };
        series.validate()?;
        Ok(series)
    }

    /// Construct from `Option<f64>` values (`None` = null,
    /// `Some(NaN)` = present NaN).
    pub(crate) fn from_options(
        metadata: SeriesMetadata,
        timestamps_ms: Vec<i64>,
        values: Vec<Option<f64>>,
    ) -> Result<Self, WorkflowError> {
        let mut flat = Vec::with_capacity(values.len());
        let mut validity = Vec::with_capacity(values.len());
        for value in values {
            validity.push(value.is_some());
            flat.push(value.unwrap_or(0.0));
        }
        Self::new(metadata, timestamps_ms, flat, validity)
    }

    /// Number of samples.
    pub(crate) const fn len(&self) -> usize {
        self.timestamps_ms.len()
    }

    /// Whether the series has no samples.
    pub(crate) const fn is_empty(&self) -> bool {
        self.timestamps_ms.is_empty()
    }

    /// Logical sample at `index`: `None` = null, `Some(NaN)` = NaN.
    pub(crate) fn value(&self, index: usize) -> Option<f64> {
        match (self.values.get(index), self.validity.get(index)) {
            (Some(value), Some(true)) => Some(*value),
            _ => None,
        }
    }

    /// Number of null samples.
    pub(crate) fn null_count(&self) -> usize {
        self.validity.iter().filter(|valid| !**valid).count()
    }

    /// Structural validation: equal lengths, finite-or-NaN values.
    ///
    /// Ordering is deliberately *not* required here; see
    /// [`Self::order_issue`] and [`Self::require_strict_order`].
    pub(crate) fn validate(&self) -> Result<(), WorkflowError> {
        if self.timestamps_ms.len() != self.values.len() {
            return Err(WorkflowError::ColumnLengthMismatch {
                column: format!("{}.timestamp", self.metadata.key.canonical()),
                expected: self.timestamps_ms.len(),
                found: self.values.len(),
            });
        }
        if self.validity.len() != self.values.len() {
            return Err(WorkflowError::NullBitmapLengthMismatch {
                column: self.metadata.key.canonical(),
                rows: self.values.len(),
                validity: self.validity.len(),
            });
        }
        for (index, value) in self.values.iter().enumerate() {
            if value.is_infinite() {
                return Err(WorkflowError::NonFiniteValue {
                    series: self.metadata.key.canonical(),
                    index,
                });
            }
        }
        Ok(())
    }

    /// First ordering problem, if any: unsorted (decrease) or duplicate
    /// timestamp. Datasets preserve such input; strict exports refuse it.
    pub(crate) fn order_issue(&self) -> Option<OrderIssue> {
        for index in 1..self.timestamps_ms.len() {
            let previous = self.timestamps_ms[index - 1];
            let current = self.timestamps_ms[index];
            if current < previous {
                return Some(OrderIssue::Unsorted { index });
            }
            if current == previous {
                return Some(OrderIssue::Duplicate { index });
            }
        }
        None
    }

    /// Require strictly increasing timestamps (an explicit gate for
    /// order-dependent operations).
    pub(crate) fn require_strict_order(&self) -> Result<(), WorkflowError> {
        match self.order_issue() {
            None => Ok(()),
            Some(OrderIssue::Unsorted { index }) => Err(WorkflowError::UnsortedTimestamps {
                series: self.metadata.key.canonical(),
                index,
            }),
            Some(OrderIssue::Duplicate { index }) => Err(WorkflowError::DuplicateTimestamp {
                series: self.metadata.key.canonical(),
                index,
                timestamp_ms: self.timestamps_ms[index],
            }),
        }
    }

    /// Keep only the samples at `indices` (ascending), preserving
    /// metadata and null/NaN distinctions.
    fn take(&self, indices: &[usize]) -> Result<Self, WorkflowError> {
        let mut timestamps = Vec::with_capacity(indices.len());
        let mut values = Vec::with_capacity(indices.len());
        let mut validity = Vec::with_capacity(indices.len());
        for &index in indices {
            let timestamp =
                *self
                    .timestamps_ms
                    .get(index)
                    .ok_or(WorkflowError::CodecLengthMismatch {
                        context: "series sample",
                        expected: self.len(),
                        found: index,
                    })?;
            timestamps.push(timestamp);
            values.push(self.values[index]);
            validity.push(self.validity[index]);
        }
        Self::new(self.metadata.clone(), timestamps, values, validity)
    }
}

/// Exact float equality: bit patterns must match, so `NaN` round-trips
/// (and `-0.0` stays distinct from `0.0`).
const fn f64_bits_equal(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => left.to_bits() == right.to_bits(),
        (None, None) => true,
        _ => false,
    }
}

impl PartialEq for Series {
    fn eq(&self, other: &Self) -> bool {
        self.metadata == other.metadata
            && self.timestamps_ms == other.timestamps_ms
            && self.validity == other.validity
            && self.values.len() == other.values.len()
            && self
                .values
                .iter()
                .zip(&other.values)
                .all(|(left, right)| left.to_bits() == right.to_bits())
    }
}

impl PartialEq for ColumnData {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::I64(left), Self::I64(right)) => left == right,
            (Self::F64(left), Self::F64(right)) => {
                left.len() == right.len()
                    && left
                        .iter()
                        .zip(right)
                        .all(|(left, right)| f64_bits_equal(*left, *right))
            }
            (Self::Bool(left), Self::Bool(right)) => left == right,
            (Self::Utf8(left), Self::Utf8(right)) => left == right,
            _ => false,
        }
    }
}

/// First ordering problem in a series.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OrderIssue {
    /// Timestamp decreased at `index`.
    Unsorted { index: usize },
    /// Timestamp repeated at `index`.
    Duplicate { index: usize },
}

/// A set of series with unique composite keys, stored in ascending key
/// order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Dataset {
    /// Dataset-level metadata.
    pub(crate) metadata: DatasetMetadata,
    /// Series sorted by composite key (the stable ordering).
    pub(crate) series: Vec<Series>,
}

impl Dataset {
    /// Validate and construct; sorts series by key and rejects
    /// duplicate or empty keys.
    pub(crate) fn new(
        metadata: DatasetMetadata,
        mut series: Vec<Series>,
    ) -> Result<Self, WorkflowError> {
        for item in &series {
            item.validate()?;
            if item.metadata.key.is_empty() {
                return Err(WorkflowError::InvalidSeriesKey {
                    key: String::new(),
                    message: "dataset series key must not be empty".to_owned(),
                });
            }
        }
        series.sort_by(|left, right| left.metadata.key.cmp(&right.metadata.key));
        for pair in series.windows(2) {
            if pair[0].metadata.key == pair[1].metadata.key {
                return Err(WorkflowError::DuplicateSeriesKey {
                    key: pair[0].metadata.key.canonical(),
                });
            }
        }
        Ok(Self { metadata, series })
    }

    /// Number of series.
    pub(crate) const fn len(&self) -> usize {
        self.series.len()
    }

    /// Whether the dataset has no series.
    pub(crate) const fn is_empty(&self) -> bool {
        self.series.is_empty()
    }

    /// Total samples across series, saturating only at the `u128` cap
    /// (which no real input can reach).
    pub(crate) fn total_points(&self) -> u128 {
        self.series
            .iter()
            .map(|series| u128::try_from(series.len()).unwrap_or(u128::MAX))
            .sum()
    }

    /// Look up a series by composite key.
    pub(crate) fn series(&self, key: &SeriesKey) -> Option<&Series> {
        self.series
            .binary_search_by(|series| series.metadata.key.cmp(key))
            .ok()
            .and_then(|index| self.series.get(index))
    }

    /// Re-validate a dataset that may have been mutated through its
    /// public fields.
    pub(crate) fn validate(&self) -> Result<(), WorkflowError> {
        let mut previous: Option<&SeriesKey> = None;
        for series in &self.series {
            series.validate()?;
            if series.metadata.key.is_empty() {
                return Err(WorkflowError::InvalidSeriesKey {
                    key: String::new(),
                    message: "dataset series key must not be empty".to_owned(),
                });
            }
            if let Some(key) = previous {
                if key == &series.metadata.key {
                    return Err(WorkflowError::DuplicateSeriesKey {
                        key: key.canonical(),
                    });
                }
                if key > &series.metadata.key {
                    return Err(WorkflowError::InvalidSeriesKey {
                        key: series.metadata.key.canonical(),
                        message: "series are not in ascending key order".to_owned(),
                    });
                }
            }
            previous = Some(&series.metadata.key);
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Preview
    // ------------------------------------------------------------------

    /// Deterministic preview sampling.
    ///
    /// Each series keeps at most `max_points` samples, evenly spaced
    /// including the first and last sample, so shape and endpoints stay
    /// visible. Sampling is explicitly lossy; the returned flag records
    /// whether anything was dropped, and series beyond `max_series` are
    /// counted in `omitted_series` instead of silently disappearing.
    pub(crate) fn preview(
        &self,
        options: &PreviewOptions,
    ) -> Result<DatasetPreview, WorkflowError> {
        if options.max_points == 0 {
            return Err(WorkflowError::InvalidPreviewLimit { max_points: 0 });
        }
        if let Some(limit) = options.max_series {
            if limit == 0 {
                return Err(WorkflowError::InvalidPreviewSeriesLimit { max_series: 0 });
            }
            if limit.min(self.series.len()) > MAX_PREVIEW_SERIES {
                return Err(WorkflowError::TooManyPreviewSeries {
                    count: limit.min(self.series.len()),
                    limit: MAX_PREVIEW_SERIES,
                });
            }
        } else if self.series.len() > MAX_PREVIEW_SERIES {
            return Err(WorkflowError::TooManyPreviewSeries {
                count: self.series.len(),
                limit: MAX_PREVIEW_SERIES,
            });
        }
        let kept_series = options
            .max_series
            .map_or(self.series.len(), |limit| limit.min(self.series.len()));
        let mut total: u128 = 0;
        for series in self.series.iter().take(kept_series) {
            total += u128::try_from(series.len().min(options.max_points)).unwrap_or(u128::MAX);
        }
        if total > u128::try_from(MAX_PREVIEW_POINTS).unwrap_or(u128::MAX) {
            return Err(WorkflowError::TooManyPreviewPoints {
                count: total,
                limit: MAX_PREVIEW_POINTS,
            });
        }

        let mut sampled = false;
        let mut preview_series = Vec::with_capacity(kept_series);
        for series in self.series.iter().take(kept_series) {
            let indices = preview_indices(series.len(), options.max_points);
            sampled |= indices.len() < series.len();
            preview_series.push(series.take(&indices)?);
        }
        let metadata = if options.include_metadata {
            self.metadata.clone()
        } else {
            DatasetMetadata::default()
        };
        if !options.include_metadata {
            for series in &mut preview_series {
                series.metadata = SeriesMetadata::from_key(series.metadata.key.clone());
            }
        }
        Ok(DatasetPreview {
            dataset: Dataset::new(metadata, preview_series)?,
            sampled,
            omitted_series: self.series.len() - kept_series,
        })
    }

    // ------------------------------------------------------------------
    // JSON adapter
    // ------------------------------------------------------------------

    /// Canonical JSON object: metadata plus per-series timestamps and
    /// values (`null` = null, `"NaN"` = NaN, number = finite value).
    pub(crate) fn to_json(&self) -> JsonValue {
        JsonValue::object([
            ("dataset", self.metadata.to_json()),
            (
                "series",
                JsonValue::Array(
                    self.series
                        .iter()
                        .map(|series| {
                            JsonValue::object([
                                ("metadata", series.metadata.to_json()),
                                (
                                    "timestamps_ms",
                                    JsonValue::Array(
                                        series
                                            .timestamps_ms
                                            .iter()
                                            .map(|value| JsonValue::from(*value))
                                            .collect(),
                                    ),
                                ),
                                (
                                    "values",
                                    JsonValue::Array(
                                        (0..series.len())
                                            .map(|index| match series.value(index) {
                                                None => JsonValue::Null,
                                                Some(value) if value.is_nan() => {
                                                    JsonValue::String("NaN".to_owned())
                                                }
                                                Some(value) => {
                                                    JsonValue::Number(JsonNumber::Float(value))
                                                }
                                            })
                                            .collect(),
                                    ),
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }

    /// Parse the canonical JSON form, preserving metadata, order, and
    /// null/NaN distinctions.
    pub(crate) fn from_json(value: &JsonValue) -> Result<Self, WorkflowError> {
        let map = require_object(value, "$")?;
        let mut metadata = DatasetMetadata::default();
        let mut series = Vec::new();
        for (key, item) in map {
            match key.as_str() {
                "dataset" => metadata = DatasetMetadata::from_json(item, "$.dataset")?,
                "series" => {
                    let items = item.as_array().ok_or_else(|| {
                        invalid("$.series", format!("expected array, found {}", item.kind()))
                    })?;
                    for (index, entry) in items.iter().enumerate() {
                        series.push(series_from_json(entry, index)?);
                    }
                }
                other => return Err(invalid(format!("$.{other}"), "unknown dataset field")),
            }
        }
        Self::new(metadata, series)
    }

    // ------------------------------------------------------------------
    // Columnar encoding used by the binary codec
    // ------------------------------------------------------------------

    /// Canonical columnar form: dataset/Series metadata in the table
    /// metadata block plus three partition columns
    /// (`timestamp` / `series_index` / `value`).
    ///
    /// Flattening by partition (rather than one timestamp/value column
    /// pair per series) keeps every column the same length, which is
    /// what the Arrow-like table and codec require, and it represents
    /// partitioned datasets whose series have different lengths. Rows
    /// stay grouped by series in series-key order and keep their order
    /// inside a series; `series_index` indexes the sorted series list
    /// recorded in the metadata block.
    pub(crate) fn to_columns(&self) -> Result<ColumnarTable, WorkflowError> {
        let mut timestamps = Vec::with_capacity(usize::try_from(self.total_points()).unwrap_or(0));
        let mut series_index = Vec::with_capacity(timestamps.capacity());
        let mut values = Vec::with_capacity(timestamps.capacity());
        for (index, series) in self.series.iter().enumerate() {
            let index = i64::try_from(index).map_err(|_| WorkflowError::InvalidTable {
                format: "columns",
                message: "series index does not fit i64".to_owned(),
            })?;
            for (timestamp, value) in series.timestamps_ms.iter().zip(0..series.len()) {
                timestamps.push(Some(*timestamp));
                series_index.push(Some(index));
                values.push(series.value(value));
            }
        }
        ColumnarTable::new(
            self.table_metadata(),
            vec![
                Column::new("timestamp", ColumnData::I64(timestamps))?,
                Column::new("series_index", ColumnData::I64(series_index))?,
                Column::new("value", ColumnData::F64(values))?,
            ],
        )
    }

    /// Rebuild from [`Self::to_columns`], requiring the three partition
    /// columns and exactly one metadata entry per series index.
    pub(crate) fn from_columns(table: &ColumnarTable) -> Result<Self, WorkflowError> {
        let (metadata, series_meta) = parse_table_metadata(&table.metadata, "columns")?;
        // The metadata block is a JSON object, so it iterates in canonical
        // text order, which is not necessarily `SeriesKey`'s structural
        // order (percent-encoding can reorder values). Sort explicitly so
        // `series_index` means the same thing as in `to_columns`.
        let mut ordered: Vec<(String, SeriesMetadata)> = series_meta.into_iter().collect();
        ordered.sort_by(|left, right| left.1.key.cmp(&right.1.key));
        let mut found: BTreeMap<&str, &ColumnData> = BTreeMap::new();
        for column in &table.columns {
            match column.name.as_str() {
                "timestamp" | "series_index" | "value" => {
                    found.insert(column.name.as_str(), &column.data);
                }
                other => {
                    return Err(WorkflowError::InvalidTable {
                        format: "columns",
                        message: format!("unexpected column {other:?}"),
                    })
                }
            }
        }
        let require = |name: &str, expected: &'static str| -> Result<&ColumnData, WorkflowError> {
            let data = found
                .get(name)
                .copied()
                .ok_or_else(|| WorkflowError::MissingColumn {
                    name: name.to_owned(),
                })?;
            if data.type_name() != expected {
                return Err(WorkflowError::ColumnTypeMismatch {
                    column: name.to_owned(),
                    expected,
                    found: data.type_name(),
                });
            }
            Ok(data)
        };
        let ColumnData::I64(timestamps) = require("timestamp", "Int64")? else {
            unreachable!("require checked the column type");
        };
        let ColumnData::I64(indices) = require("series_index", "Int64")? else {
            unreachable!("require checked the column type");
        };
        let ColumnData::F64(values) = require("value", "Float64")? else {
            unreachable!("require checked the column type");
        };
        let mut per_series: Vec<(Vec<i64>, Vec<Option<f64>>)> =
            ordered.iter().map(|_| (Vec::new(), Vec::new())).collect();
        for (row, ((timestamp, index), value)) in
            timestamps.iter().zip(indices).zip(values).enumerate()
        {
            let timestamp = timestamp.ok_or_else(|| WorkflowError::InvalidTable {
                format: "columns",
                message: format!("timestamp null at row {row}"),
            })?;
            let index = index.ok_or_else(|| WorkflowError::InvalidTable {
                format: "columns",
                message: format!("series_index null at row {row}"),
            })?;
            let slot = usize::try_from(index)
                .ok()
                .and_then(|index| per_series.get_mut(index))
                .ok_or_else(|| WorkflowError::InvalidTable {
                    format: "columns",
                    message: format!("series_index {index} at row {row} has no metadata entry"),
                })?;
            slot.0.push(timestamp);
            slot.1.push(*value);
        }
        let mut series = Vec::with_capacity(ordered.len());
        for ((_, meta), (timestamps, values)) in ordered.into_iter().zip(per_series) {
            series.push(Series::from_options(meta, timestamps, values)?);
        }
        Self::new(metadata, series)
    }

    fn table_metadata(&self) -> JsonValue {
        JsonValue::object([
            ("dataset", self.metadata.to_json()),
            (
                "series",
                JsonValue::Object(
                    self.series
                        .iter()
                        .map(|series| (series.metadata.key.canonical(), series.metadata.to_json()))
                        .collect(),
                ),
            ),
        ])
    }
}

fn series_from_json(value: &JsonValue, index: usize) -> Result<Series, WorkflowError> {
    let path = format!("$.series[{index}]");
    let map = require_object(value, &path)?;
    let mut metadata = None;
    let mut timestamps: Option<Vec<i64>> = None;
    let mut values: Option<Vec<Option<f64>>> = None;
    for (key, item) in map {
        match key.as_str() {
            "metadata" => {
                metadata = Some(SeriesMetadata::from_json(
                    item,
                    &format!("{path}.metadata"),
                )?)
            }
            "timestamps_ms" => {
                let items = item.as_array().ok_or_else(|| {
                    invalid(
                        format!("{path}.timestamps_ms"),
                        format!("expected array, found {}", item.kind()),
                    )
                })?;
                let mut parsed = Vec::with_capacity(items.len());
                for (position, entry) in items.iter().enumerate() {
                    parsed.push(entry.as_i64().ok_or_else(|| {
                        invalid(
                            format!("{path}.timestamps_ms[{position}]"),
                            "expected an integer epoch-ms timestamp",
                        )
                    })?);
                }
                timestamps = Some(parsed);
            }
            "values" => {
                let items = item.as_array().ok_or_else(|| {
                    invalid(
                        format!("{path}.values"),
                        format!("expected array, found {}", item.kind()),
                    )
                })?;
                let mut parsed = Vec::with_capacity(items.len());
                for (position, entry) in items.iter().enumerate() {
                    parsed.push(match entry {
                        JsonValue::Null => None,
                        JsonValue::Number(number) => Some(number.as_f64()),
                        JsonValue::String(text) if text == "NaN" => Some(f64::NAN),
                        other => {
                            return Err(invalid(
                                format!("{path}.values[{position}]"),
                                format!(
                                    "expected null, a number, or \"NaN\", found {}",
                                    other.kind()
                                ),
                            ))
                        }
                    });
                }
                values = Some(parsed);
            }
            other => return Err(invalid(format!("{path}.{other}"), "unknown series field")),
        }
    }
    let metadata = metadata.ok_or_else(|| invalid(&path, "missing metadata"))?;
    let timestamps = timestamps.ok_or_else(|| invalid(&path, "missing timestamps_ms"))?;
    let values = values.ok_or_else(|| invalid(&path, "missing values"))?;
    Series::from_options(metadata, timestamps, values)
}

/// Preview options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PreviewOptions {
    /// Maximum samples kept per series (default 2000).
    pub(crate) max_points: usize,
    /// Optional cap on series; `None` keeps all (up to the safety cap).
    pub(crate) max_series: Option<usize>,
    /// Keep metadata (default) or return keys only.
    pub(crate) include_metadata: bool,
}

impl Default for PreviewOptions {
    fn default() -> Self {
        Self {
            max_points: DEFAULT_PREVIEW_POINTS,
            max_series: None,
            include_metadata: true,
        }
    }
}

/// Result of [`Dataset::preview`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DatasetPreview {
    /// Sampled dataset (metadata kept according to the options).
    pub(crate) dataset: Dataset,
    /// Whether any series was shortened.
    pub(crate) sampled: bool,
    /// Series dropped by the `max_series` cap.
    pub(crate) omitted_series: usize,
}

fn preview_indices(length: usize, max_points: usize) -> Vec<usize> {
    if length <= max_points {
        return (0..length).collect();
    }
    if max_points == 1 {
        return vec![0];
    }
    let span = u128::try_from(length - 1).unwrap_or(u128::MAX);
    let steps = u128::try_from(max_points - 1).unwrap_or(u128::MAX);
    (0..max_points)
        .map(|index| {
            let numerator = u128::try_from(index).unwrap_or(u128::MAX) * span;
            usize::try_from(numerator / steps).unwrap_or(length - 1)
        })
        .collect()
}

// ----------------------------------------------------------------------
// Columnar table
// ----------------------------------------------------------------------

/// Logical column types understood by the codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColumnType {
    /// Signed 64-bit integers (timestamps, counts).
    Int64,
    /// IEEE-754 binary64 values (NaN is a present value).
    Float64,
    /// Booleans.
    Boolean,
    /// UTF-8 strings.
    Utf8,
}

impl ColumnType {
    /// Wire tag (stable, never reused).
    pub(crate) const fn tag(self) -> u8 {
        match self {
            Self::Int64 => 1,
            Self::Float64 => 2,
            Self::Boolean => 3,
            Self::Utf8 => 4,
        }
    }

    /// Parse a wire tag.
    pub(crate) const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::Int64),
            2 => Some(Self::Float64),
            3 => Some(Self::Boolean),
            4 => Some(Self::Utf8),
            _ => None,
        }
    }

    /// Human name used in diagnostics.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Int64 => "Int64",
            Self::Float64 => "Float64",
            Self::Boolean => "Boolean",
            Self::Utf8 => "Utf8",
        }
    }
}

/// One typed column. `None` is null; `Some` is a present value
/// (including `Some(NaN)` for floats).
#[derive(Debug, Clone)]
pub(crate) enum ColumnData {
    /// `i64` values.
    I64(Vec<Option<i64>>),
    /// `f64` values.
    F64(Vec<Option<f64>>),
    /// Boolean values.
    Bool(Vec<Option<bool>>),
    /// UTF-8 strings.
    Utf8(Vec<Option<String>>),
}

impl ColumnData {
    /// Logical type.
    pub(crate) const fn column_type(&self) -> ColumnType {
        match self {
            Self::I64(_) => ColumnType::Int64,
            Self::F64(_) => ColumnType::Float64,
            Self::Bool(_) => ColumnType::Boolean,
            Self::Utf8(_) => ColumnType::Utf8,
        }
    }

    /// Number of rows.
    pub(crate) const fn len(&self) -> usize {
        match self {
            Self::I64(values) => values.len(),
            Self::F64(values) => values.len(),
            Self::Bool(values) => values.len(),
            Self::Utf8(values) => values.len(),
        }
    }

    /// Whether the row is null.
    pub(crate) fn is_null(&self, index: usize) -> bool {
        match self {
            Self::I64(values) => values.get(index).is_none_or(Option::is_none),
            Self::F64(values) => values.get(index).is_none_or(Option::is_none),
            Self::Bool(values) => values.get(index).is_none_or(Option::is_none),
            Self::Utf8(values) => values.get(index).is_none_or(Option::is_none),
        }
    }

    /// Human type name for diagnostics.
    pub(crate) const fn type_name(&self) -> &'static str {
        self.column_type().name()
    }
}

/// A named column.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Column {
    /// Unique, non-empty column name.
    pub(crate) name: String,
    /// Typed values.
    pub(crate) data: ColumnData,
}

impl Column {
    /// Construct a column, rejecting an empty name.
    pub(crate) fn new(name: impl Into<String>, data: ColumnData) -> Result<Self, WorkflowError> {
        let name = name.into();
        if name.is_empty() {
            return Err(WorkflowError::EmptyColumnName);
        }
        Ok(Self { name, data })
    }
}

/// An Arrow-like columnar table plus opaque JSON schema metadata.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ColumnarTable {
    /// Schema metadata (canonical JSON; dataset conversions define
    /// their own closed sub-schema).
    pub(crate) metadata: JsonValue,
    /// Columns in declaration order, all the same length.
    pub(crate) columns: Vec<Column>,
    /// Number of rows (0 for an empty table).
    pub(crate) row_count: usize,
}

impl ColumnarTable {
    /// Validate and construct: unique non-empty column names and one
    /// shared row count.
    pub(crate) fn new(metadata: JsonValue, columns: Vec<Column>) -> Result<Self, WorkflowError> {
        let mut seen = BTreeSet::new();
        let mut row_count: Option<usize> = None;
        for column in &columns {
            if !seen.insert(column.name.clone()) {
                return Err(WorkflowError::DuplicateColumn {
                    name: column.name.clone(),
                });
            }
            match row_count {
                None => row_count = Some(column.data.len()),
                Some(expected) if expected != column.data.len() => {
                    return Err(WorkflowError::ColumnLengthMismatch {
                        column: column.name.clone(),
                        expected,
                        found: column.data.len(),
                    });
                }
                Some(_) => {}
            }
        }
        Ok(Self {
            metadata,
            columns,
            row_count: row_count.unwrap_or(0),
        })
    }

    /// Look up a column by name.
    pub(crate) fn column(&self, name: &str) -> Option<&Column> {
        self.columns.iter().find(|column| column.name == name)
    }

    /// Require a column, with a stable error.
    pub(crate) fn require_column(&self, name: &str) -> Result<&Column, WorkflowError> {
        self.column(name)
            .ok_or_else(|| WorkflowError::MissingColumn {
                name: name.to_owned(),
            })
    }
}

fn parse_table_metadata(
    metadata: &JsonValue,
    format: &'static str,
) -> Result<(DatasetMetadata, BTreeMap<String, SeriesMetadata>), WorkflowError> {
    if metadata.is_null() {
        return Ok((DatasetMetadata::default(), BTreeMap::new()));
    }
    let map = metadata
        .as_object()
        .ok_or_else(|| WorkflowError::InvalidTable {
            format,
            message: format!("metadata must be an object, found {}", metadata.kind()),
        })?;
    let mut dataset = DatasetMetadata::default();
    let mut series = BTreeMap::new();
    for (key, item) in map {
        match key.as_str() {
            "dataset" => dataset = DatasetMetadata::from_json(item, "$.metadata.dataset")?,
            "series" => {
                let entries = item
                    .as_object()
                    .ok_or_else(|| WorkflowError::InvalidTable {
                        format,
                        message: format!(
                            "metadata.series must be an object, found {}",
                            item.kind()
                        ),
                    })?;
                for (key_text, entry) in entries {
                    let parsed = SeriesMetadata::from_json(
                        entry,
                        &format!("$.metadata.series[{key_text:?}]"),
                    )?;
                    if parsed.key.canonical() != *key_text {
                        return Err(WorkflowError::InvalidTable {
                            format,
                            message: format!(
                                "metadata key {key_text:?} does not match series key {:?}",
                                parsed.key.canonical()
                            ),
                        });
                    }
                    series.insert(key_text.clone(), parsed);
                }
            }
            other => {
                return Err(WorkflowError::InvalidTable {
                    format,
                    message: format!("unknown metadata field {other:?}"),
                })
            }
        }
    }
    Ok((dataset, series))
}

// ----------------------------------------------------------------------
// Wide and long layouts
// ----------------------------------------------------------------------

/// How a wide table's shared time axis is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TimeAxis {
    /// Sorted unique union of every series timestamp (default).
    UnionSorted,
    /// The first series' timestamps in first-seen order, deduplicated.
    FirstSeries,
    /// Sorted unique timestamps present in every series.
    Intersection,
}

/// How duplicate `(series, timestamp)` samples collapse into one wide cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DuplicatePolicy {
    /// Refuse (default): never pick a winner silently.
    Error,
    /// First sample in row order.
    First,
    /// Last sample in row order.
    Last,
    /// Mean of present samples (NaN propagates).
    Mean,
    /// Sum of present samples (NaN propagates).
    Sum,
    /// Minimum of present samples (NaN propagates).
    Min,
    /// Maximum of present samples (NaN propagates).
    Max,
}

/// How wide null cells become series rows when converting back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NullCells {
    /// Drop null cells (default: dense wide padding is not data).
    Skip,
    /// Emit them as explicit null samples.
    Keep,
}

/// Options for [`Dataset::to_wide`] / [`Dataset::from_wide`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WideOptions {
    /// Shared time-axis rule.
    pub(crate) time_axis: TimeAxis,
    /// Duplicate collapse rule.
    pub(crate) duplicate_policy: DuplicatePolicy,
    /// Null-cell rule for wide -> dataset.
    pub(crate) null_cells: NullCells,
}

impl Default for WideOptions {
    fn default() -> Self {
        Self {
            time_axis: TimeAxis::UnionSorted,
            duplicate_policy: DuplicatePolicy::Error,
            null_cells: NullCells::Skip,
        }
    }
}

impl Dataset {
    /// Convert to wide layout: `timestamp` plus one `Float64` column per
    /// series, with metadata in the table metadata block.
    pub(crate) fn to_wide(&self, options: &WideOptions) -> Result<ColumnarTable, WorkflowError> {
        let axis = self.time_axis(options.time_axis);
        let mut columns = Vec::with_capacity(self.series.len() + 1);
        columns.push(Column::new(
            "timestamp",
            ColumnData::I64(axis.iter().map(|value| Some(*value)).collect()),
        )?);
        for series in &self.series {
            let mut by_time: BTreeMap<i64, Vec<Option<f64>>> = BTreeMap::new();
            for index in 0..series.len() {
                by_time
                    .entry(series.timestamps_ms[index])
                    .or_default()
                    .push(series.value(index));
            }
            let mut cells = Vec::with_capacity(axis.len());
            for timestamp in &axis {
                cells.push(match by_time.get(timestamp) {
                    None => None,
                    Some(group) => collapse_group(
                        group,
                        options.duplicate_policy,
                        &series.metadata.key.canonical(),
                        *timestamp,
                    )?,
                });
            }
            columns.push(Column::new(
                series.metadata.key.canonical(),
                ColumnData::F64(cells),
            )?);
        }
        ColumnarTable::new(self.table_metadata(), columns)
    }

    fn time_axis(&self, axis: TimeAxis) -> Vec<i64> {
        match axis {
            TimeAxis::UnionSorted => {
                let set: BTreeSet<i64> = self
                    .series
                    .iter()
                    .flat_map(|series| series.timestamps_ms.iter().copied())
                    .collect();
                set.into_iter().collect()
            }
            TimeAxis::FirstSeries => {
                let mut seen = BTreeSet::new();
                self.series.first().map_or_else(Vec::new, |series| {
                    series
                        .timestamps_ms
                        .iter()
                        .copied()
                        .filter(|timestamp| seen.insert(*timestamp))
                        .collect()
                })
            }
            TimeAxis::Intersection => {
                let mut sets: Vec<BTreeSet<i64>> = self
                    .series
                    .iter()
                    .map(|series| series.timestamps_ms.iter().copied().collect())
                    .collect();
                if sets.is_empty() {
                    return Vec::new();
                }
                let mut first = sets.remove(0);
                for set in sets {
                    first.retain(|timestamp| set.contains(timestamp));
                }
                first.into_iter().collect()
            }
        }
    }

    /// Convert a wide table back to a dataset.
    ///
    /// The first column must be `timestamp` (`Int64`); every other
    /// column must be `Float64` and becomes one series. Column metadata is
    /// restored from the table metadata block when present; otherwise a
    /// column `cpu` becomes the key `series=cpu`.
    pub(crate) fn from_wide(
        table: &ColumnarTable,
        options: &WideOptions,
    ) -> Result<Self, WorkflowError> {
        let (metadata, series_meta) = parse_table_metadata(&table.metadata, "wide")?;
        let timestamp_column = table.require_column("timestamp")?;
        let ColumnData::I64(timestamps) = &timestamp_column.data else {
            return Err(WorkflowError::ColumnTypeMismatch {
                column: "timestamp".to_owned(),
                expected: "Int64",
                found: timestamp_column.data.type_name(),
            });
        };
        let mut used_metadata = BTreeSet::new();
        let mut series = Vec::new();
        for column in &table.columns {
            if column.name == "timestamp" {
                continue;
            }
            let ColumnData::F64(values) = &column.data else {
                return Err(WorkflowError::ColumnTypeMismatch {
                    column: column.name.clone(),
                    expected: "Float64",
                    found: column.data.type_name(),
                });
            };
            let meta = match series_meta.get(&column.name) {
                Some(meta) => {
                    used_metadata.insert(column.name.clone());
                    meta.clone()
                }
                None => SeriesMetadata::from_key(SeriesKey::single("series", &column.name)?),
            };
            let mut timestamps_out = Vec::new();
            let mut values_out = Vec::new();
            for (row, timestamp) in timestamps.iter().enumerate() {
                let Some(timestamp) = timestamp else {
                    return Err(WorkflowError::InvalidTable {
                        format: "wide",
                        message: format!("timestamp is null at row {row}"),
                    });
                };
                match values.get(row).copied().flatten() {
                    None => {
                        if options.null_cells == NullCells::Keep {
                            timestamps_out.push(*timestamp);
                            values_out.push(None);
                        }
                    }
                    Some(value) => {
                        timestamps_out.push(*timestamp);
                        values_out.push(Some(value));
                    }
                }
            }
            series.push(Series::from_options(meta, timestamps_out, values_out)?);
        }
        let orphans: Vec<&String> = series_meta
            .keys()
            .filter(|key| !used_metadata.contains(*key))
            .collect();
        if !orphans.is_empty() {
            return Err(WorkflowError::InvalidTable {
                format: "wide",
                message: format!("metadata for absent series columns: {orphans:?}"),
            });
        }
        Self::new(metadata, series)
    }

    /// Convert to long layout: `timestamp`, `series_id`, `value`.
    pub(crate) fn to_long(&self) -> Result<ColumnarTable, WorkflowError> {
        let mut timestamps = Vec::new();
        let mut ids = Vec::new();
        let mut values = Vec::new();
        for series in &self.series {
            let id = series.metadata.key.canonical();
            for index in 0..series.len() {
                timestamps.push(Some(series.timestamps_ms[index]));
                ids.push(Some(id.clone()));
                values.push(series.value(index));
            }
        }
        ColumnarTable::new(
            self.table_metadata(),
            vec![
                Column::new("timestamp", ColumnData::I64(timestamps))?,
                Column::new("series_id", ColumnData::Utf8(ids))?,
                Column::new("value", ColumnData::F64(values))?,
            ],
        )
    }

    /// Convert a long table back to a dataset. Row order within each series
    /// is preserved (duplicates included); series are keyed by
    /// `series_id`.
    pub(crate) fn from_long(table: &ColumnarTable) -> Result<Self, WorkflowError> {
        for column in &table.columns {
            if !matches!(column.name.as_str(), "timestamp" | "series_id" | "value") {
                return Err(WorkflowError::InvalidTable {
                    format: "long",
                    message: format!(
                        "unexpected column {:?}; long format is exactly timestamp, \
                         series_id, value",
                        column.name
                    ),
                });
            }
        }
        let (metadata, series_meta) = parse_table_metadata(&table.metadata, "long")?;
        let timestamp_column = table.require_column("timestamp")?;
        let ColumnData::I64(timestamps) = &timestamp_column.data else {
            return Err(WorkflowError::ColumnTypeMismatch {
                column: "timestamp".to_owned(),
                expected: "Int64",
                found: timestamp_column.data.type_name(),
            });
        };
        let id_column = table.require_column("series_id")?;
        let ColumnData::Utf8(ids) = &id_column.data else {
            return Err(WorkflowError::ColumnTypeMismatch {
                column: "series_id".to_owned(),
                expected: "Utf8",
                found: id_column.data.type_name(),
            });
        };
        let value_column = table.require_column("value")?;
        let ColumnData::F64(values) = &value_column.data else {
            return Err(WorkflowError::ColumnTypeMismatch {
                column: "value".to_owned(),
                expected: "Float64",
                found: value_column.data.type_name(),
            });
        };
        let mut grouped: BTreeMap<String, (Vec<i64>, Vec<Option<f64>>)> = BTreeMap::new();
        for row in 0..table.row_count {
            let timestamp = timestamps.get(row).copied().flatten().ok_or_else(|| {
                WorkflowError::InvalidTable {
                    format: "long",
                    message: format!("timestamp is null at row {row}"),
                }
            })?;
            let id =
                ids.get(row)
                    .cloned()
                    .flatten()
                    .ok_or_else(|| WorkflowError::InvalidTable {
                        format: "long",
                        message: format!("series_id is null at row {row}"),
                    })?;
            let value = values.get(row).copied().flatten();
            let entry = grouped.entry(id).or_default();
            entry.0.push(timestamp);
            entry.1.push(value);
        }
        // A series with metadata but no rows is an empty series, not an
        // error: long format has no row to carry it, so materialise it from
        // its metadata instead of dropping it.
        let mut series = Vec::with_capacity(grouped.len().max(series_meta.len()));
        for (id, meta) in &series_meta {
            if !grouped.contains_key(id) {
                series.push(Series::from_options(meta.clone(), Vec::new(), Vec::new())?);
            }
        }
        for (id, (timestamps_ms, values)) in grouped {
            let meta = match series_meta.get(&id) {
                Some(meta) => meta.clone(),
                None => SeriesMetadata::from_key(SeriesKey::parse(&id)?),
            };
            series.push(Series::from_options(meta, timestamps_ms, values)?);
        }
        Self::new(metadata, series)
    }
}

fn collapse_group(
    group: &[Option<f64>],
    policy: DuplicatePolicy,
    series: &str,
    timestamp: i64,
) -> Result<Option<f64>, WorkflowError> {
    if group.len() <= 1 {
        return Ok(group.first().copied().flatten());
    }
    match policy {
        DuplicatePolicy::Error => Err(WorkflowError::DuplicateSample {
            series: series.to_owned(),
            timestamp_ms: timestamp,
        }),
        DuplicatePolicy::First => Ok(group.first().copied().flatten()),
        DuplicatePolicy::Last => Ok(group.last().copied().flatten()),
        DuplicatePolicy::Mean
        | DuplicatePolicy::Sum
        | DuplicatePolicy::Min
        | DuplicatePolicy::Max => {
            let present: Vec<f64> = group.iter().filter_map(|value| *value).collect();
            if present.is_empty() {
                return Ok(None);
            }
            if present.iter().any(|value| value.is_nan()) {
                return Ok(Some(f64::NAN));
            }
            let result = match policy {
                DuplicatePolicy::Mean => {
                    let sum: f64 = present.iter().sum();
                    let count = u32::try_from(present.len()).map_or(f64::from(u32::MAX), f64::from);
                    sum / count
                }
                DuplicatePolicy::Sum => present.iter().sum(),
                DuplicatePolicy::Min => present.iter().copied().fold(f64::INFINITY, f64::min),
                DuplicatePolicy::Max => present.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                _ => unreachable!("matched aggregate policies above"),
            };
            if result.is_finite() {
                Ok(Some(result))
            } else {
                Err(WorkflowError::NonFiniteValue {
                    series: series.to_owned(),
                    index: present.len(),
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{
        preview_indices, Column, ColumnData, ColumnarTable, Dataset, DatasetMetadata,
        DuplicatePolicy, NullCells, PreviewOptions, Series, SeriesKey, SeriesMetadata, TimeAxis,
        WideOptions, DEFAULT_PREVIEW_POINTS, MAX_PREVIEW_POINTS,
    };
    use crate::workflow::error::WorkflowError;
    use crate::workflow::json::{parse_json, to_json_string, JsonValue};

    fn meta(key: &str) -> SeriesMetadata {
        SeriesMetadata {
            key: SeriesKey::parse(key).expect("valid key"),
            unit: Some("ms".to_owned()),
            timezone: Some("UTC".to_owned()),
            frequency: Some("1h".to_owned()),
            source_column: Some(key.to_owned()),
            labels: BTreeMap::from([("region".to_owned(), "eu".to_owned())]),
        }
    }

    fn series(key: &str, timestamps: &[i64], values: &[Option<f64>]) -> Series {
        Series::from_options(meta(key), timestamps.to_vec(), values.to_vec()).expect("valid series")
    }

    fn dataset_metadata() -> DatasetMetadata {
        DatasetMetadata {
            timezone: Some("UTC".to_owned()),
            frequency: Some("1h".to_owned()),
            source: Some("unit-test".to_owned()),
            labels: BTreeMap::from([("owner".to_owned(), "engine".to_owned())]),
        }
    }

    /// Two series with different time axes, a gap, a null and a NaN.
    fn fixture() -> Dataset {
        Dataset::new(
            dataset_metadata(),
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
        .expect("valid dataset")
    }

    /// Two series sharing one dense axis, with a null and a NaN.
    fn dense() -> Dataset {
        Dataset::new(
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
        .expect("valid dataset")
    }

    #[test]
    fn series_keys_round_trip_through_their_canonical_form() {
        for text in [
            "metric=cpu|region=us",
            "a=b%7Cc",
            "x=",
            "series=hello%20world",
            "a=1|b=2|c=3",
        ] {
            let key = SeriesKey::parse(text).expect("valid key");
            assert_eq!(key.canonical(), text);
            assert_eq!(SeriesKey::parse(&key.canonical()).expect("reparse"), key);
        }
        // Labels sort by name, so a hand-written key normalises.
        assert_eq!(
            SeriesKey::parse("region=us|metric=cpu")
                .expect("valid")
                .canonical(),
            "metric=cpu|region=us"
        );
        assert_eq!(
            SeriesKey::parse("cpu").expect("bare id").canonical(),
            "series=cpu"
        );
        assert!(matches!(
            SeriesKey::new([
                ("a".to_owned(), "1".to_owned()),
                ("a".to_owned(), "2".to_owned())
            ]),
            Err(WorkflowError::InvalidSeriesKey { .. })
        ));
        assert!(SeriesKey::parse("").is_err());
        assert!(SeriesKey::parse("a=%ZZ").is_err());
    }

    #[test]
    fn datasets_sort_series_and_reject_duplicate_or_empty_keys() {
        let dataset = Dataset::new(
            DatasetMetadata::default(),
            vec![
                series("series=z", &[0], &[Some(1.0)]),
                series("series=a", &[0], &[Some(2.0)]),
            ],
        )
        .expect("valid");
        assert_eq!(dataset.series[0].metadata.key.canonical(), "series=a");
        assert_eq!(dataset.series[1].metadata.key.canonical(), "series=z");

        assert!(matches!(
            Dataset::new(
                DatasetMetadata::default(),
                vec![
                    series("series=a", &[0], &[Some(1.0)]),
                    series("series=a", &[1], &[Some(2.0)]),
                ],
            ),
            Err(WorkflowError::DuplicateSeriesKey { .. })
        ));
        let empty_key = Series::from_options(SeriesMetadata::default(), vec![], vec![])
            .expect("structurally valid");
        assert!(matches!(
            Dataset::new(DatasetMetadata::default(), vec![empty_key]),
            Err(WorkflowError::InvalidSeriesKey { .. })
        ));
    }

    #[test]
    fn long_round_trip_preserves_metadata_order_nulls_and_nan() {
        let dataset = fixture();
        let long = dataset.to_long().expect("long");
        let back = Dataset::from_long(&long).expect("from long");
        assert_eq!(back, dataset);
        assert!(back.series[0].value(2).expect("present").is_nan());
        assert_eq!(back.series[0].value(1), None);
        assert_eq!(back.metadata, dataset_metadata());
        assert_eq!(back.series[0].metadata.unit.as_deref(), Some("ms"));
        assert_eq!(
            back.series[0]
                .metadata
                .labels
                .get("region")
                .map(String::as_str),
            Some("eu")
        );
    }

    #[test]
    fn wide_round_trip_preserves_dense_data_and_metadata() {
        let dataset = dense();
        let wide = dataset.to_wide(&WideOptions::default()).expect("wide");
        let options = WideOptions {
            null_cells: NullCells::Keep,
            ..WideOptions::default()
        };
        let back = Dataset::from_wide(&wide, &options).expect("from wide");
        assert_eq!(back, dataset);
        assert!(back.series[0].value(2).expect("present").is_nan());
        assert_eq!(back.series[1].value(1), None);
    }

    #[test]
    fn wide_null_cells_choose_between_gaps_and_explicit_nulls() {
        let dataset = fixture();
        let wide = dataset.to_wide(&WideOptions::default()).expect("wide");
        let skipped = Dataset::from_wide(&wide, &WideOptions::default()).expect("from wide");
        let kept = Dataset::from_wide(
            &wide,
            &WideOptions {
                null_cells: NullCells::Keep,
                ..WideOptions::default()
            },
        )
        .expect("from wide");
        // Skip keeps gaps as gaps but drops the explicit null; Keep does the
        // opposite. Neither silently pretends the dense matrix is sparse.
        assert_eq!(skipped.series[0].len(), 2);
        assert_eq!(kept.series[0].len(), wide.row_count);
        assert_eq!(kept.series[0].null_count(), wide.row_count - 2);
    }

    #[test]
    fn wide_duplicate_policy_is_explicit() {
        let dataset = Dataset::new(
            DatasetMetadata::default(),
            vec![series(
                "series=a",
                &[0, 0, 1],
                &[Some(1.0), Some(2.0), Some(3.0)],
            )],
        )
        .expect("valid");
        assert!(matches!(
            dataset.to_wide(&WideOptions::default()),
            Err(WorkflowError::DuplicateSample { .. })
        ));
        for (policy, expected) in [
            (DuplicatePolicy::First, 1.0),
            (DuplicatePolicy::Last, 2.0),
            (DuplicatePolicy::Mean, 1.5),
            (DuplicatePolicy::Sum, 3.0),
            (DuplicatePolicy::Min, 1.0),
            (DuplicatePolicy::Max, 2.0),
        ] {
            let wide = dataset
                .to_wide(&WideOptions {
                    duplicate_policy: policy,
                    ..WideOptions::default()
                })
                .expect("wide");
            let column = wide.column("series=a").expect("value column");
            let ColumnData::F64(values) = &column.data else {
                panic!("expected f64 column");
            };
            assert_eq!(values, &vec![Some(expected), Some(3.0)], "{policy:?}");
        }
    }

    #[test]
    fn wide_time_axis_rules_are_deterministic() {
        let dataset = Dataset::new(
            DatasetMetadata::default(),
            vec![
                series("series=a", &[0, 2], &[Some(1.0), Some(2.0)]),
                series("series=b", &[1, 2], &[Some(3.0), Some(4.0)]),
            ],
        )
        .expect("valid");
        let axis = |rule| {
            let wide = dataset
                .to_wide(&WideOptions {
                    time_axis: rule,
                    ..WideOptions::default()
                })
                .expect("wide");
            let ColumnData::I64(values) = &wide.column("timestamp").expect("timestamp").data else {
                panic!("expected i64");
            };
            values
                .iter()
                .map(|value| value.expect("present"))
                .collect::<Vec<_>>()
        };
        assert_eq!(axis(TimeAxis::UnionSorted), vec![0, 1, 2]);
        assert_eq!(axis(TimeAxis::FirstSeries), vec![0, 2]);
        assert_eq!(axis(TimeAxis::Intersection), vec![2]);
    }

    #[test]
    fn long_preserves_unsorted_and_duplicate_rows() {
        let table = |timestamps: Vec<i64>| {
            ColumnarTable::new(
                JsonValue::Null,
                vec![
                    Column::new(
                        "timestamp",
                        ColumnData::I64(timestamps.into_iter().map(Some).collect()),
                    )
                    .expect("column"),
                    Column::new(
                        "series_id",
                        ColumnData::Utf8(vec![Some("series=a".to_owned()); 3]),
                    )
                    .expect("column"),
                    Column::new(
                        "value",
                        ColumnData::F64(vec![Some(1.0), Some(2.0), Some(3.0)]),
                    )
                    .expect("column"),
                ],
            )
            .expect("table")
        };
        let unsorted = Dataset::from_long(&table(vec![5, 1, 5])).expect("dataset");
        assert_eq!(unsorted.series[0].timestamps_ms, vec![5, 1, 5]);
        assert!(matches!(
            unsorted.series[0].require_strict_order(),
            Err(WorkflowError::UnsortedTimestamps { .. })
        ));
        let duplicate = Dataset::from_long(&table(vec![1, 5, 5])).expect("dataset");
        assert!(matches!(
            duplicate.series[0].require_strict_order(),
            Err(WorkflowError::DuplicateTimestamp { .. })
        ));
    }

    #[test]
    fn constant_and_all_null_series_round_trip() {
        let dataset = Dataset::new(
            DatasetMetadata::default(),
            vec![
                series("series=c", &[1, 2, 3], &[Some(5.0); 3]),
                series("series=n", &[1, 2, 3], &[None; 3]),
            ],
        )
        .expect("dataset");
        let back = Dataset::from_long(&dataset.to_long().expect("long")).expect("back");
        assert_eq!(back, dataset);
        assert_eq!(back.series[1].null_count(), 3);
        assert_eq!(back.series[0].values, vec![5.0, 5.0, 5.0]);
    }

    #[test]
    fn empty_and_single_point_series_round_trip() {
        let empty = Dataset::new(DatasetMetadata::default(), vec![]).expect("empty");
        assert_eq!(
            Dataset::from_long(&empty.to_long().expect("long")).expect("back"),
            empty
        );
        assert_eq!(
            Dataset::from_wide(
                &empty.to_wide(&WideOptions::default()).expect("wide"),
                &WideOptions::default()
            )
            .expect("back"),
            empty
        );

        let empty_series = Dataset::new(
            DatasetMetadata::default(),
            vec![series("series=e", &[], &[])],
        )
        .expect("empty series");
        assert_eq!(
            Dataset::from_long(&empty_series.to_long().expect("long")).expect("back"),
            empty_series
        );
        assert_eq!(
            Dataset::from_columns(&empty_series.to_columns().expect("columns")).expect("back"),
            empty_series
        );

        let single = Dataset::new(
            DatasetMetadata::default(),
            vec![series("series=s", &[42], &[Some(7.0)])],
        )
        .expect("single");
        assert_eq!(
            Dataset::from_long(&single.to_long().expect("long")).expect("back"),
            single
        );
    }

    #[test]
    fn metadata_collisions_are_explicit() {
        let mut left = DatasetMetadata {
            source: Some("a".to_owned()),
            ..DatasetMetadata::default()
        };
        assert!(matches!(
            left.merge(&DatasetMetadata {
                source: Some("b".to_owned()),
                ..DatasetMetadata::default()
            }),
            Err(WorkflowError::MetadataCollision { .. })
        ));
        left.merge(&DatasetMetadata {
            source: Some("a".to_owned()),
            frequency: Some("1h".to_owned()),
            ..DatasetMetadata::default()
        })
        .expect("equal source, new frequency");
        assert_eq!(left.frequency.as_deref(), Some("1h"));
    }

    #[test]
    fn metadata_is_a_closed_schema() {
        let unknown = parse_json(r#"{"timezone":"UTC","mystery":1}"#).expect("json");
        assert!(matches!(
            DatasetMetadata::from_json(&unknown, "$"),
            Err(WorkflowError::InvalidSchema { .. })
        ));
        let missing_key = parse_json(r#"{"unit":"ms"}"#).expect("json");
        assert!(matches!(
            SeriesMetadata::from_json(&missing_key, "$"),
            Err(WorkflowError::InvalidSchema { .. })
        ));
    }

    #[test]
    fn wide_metadata_for_an_absent_column_is_an_error() {
        let dataset = fixture();
        let wide = dataset.to_wide(&WideOptions::default()).expect("wide");
        let mut metadata = wide.metadata.clone();
        let JsonValue::Object(map) = &mut metadata else {
            panic!("metadata object");
        };
        let Some(JsonValue::Object(series)) = map.get_mut("series") else {
            panic!("series map");
        };
        series.insert(
            "series=zzz".to_owned(),
            dataset.series[0].metadata.to_json(),
        );
        let table = ColumnarTable::new(metadata, wide.columns).expect("table");
        assert!(matches!(
            Dataset::from_wide(&table, &WideOptions::default()),
            Err(WorkflowError::InvalidTable { .. })
        ));
    }

    #[test]
    fn json_round_trip_preserves_null_versus_nan() {
        let dataset = fixture();
        let text = to_json_string(&dataset.to_json()).expect("json");
        let back = Dataset::from_json(&parse_json(&text).expect("parse")).expect("dataset");
        assert_eq!(back, dataset);
        assert_eq!(back.series[0].value(1), None);
        assert!(back.series[0].value(2).expect("present").is_nan());
    }

    #[test]
    fn columnar_round_trip_and_type_checks() {
        let dataset = fixture();
        let table = dataset.to_columns().expect("columns");
        assert_eq!(Dataset::from_columns(&table).expect("back"), dataset);

        // Partitioned datasets may have series of different lengths and
        // empty series; the flat bridge represents all of them.
        let partitioned = Dataset::new(
            dataset_metadata(),
            vec![
                series(
                    "series=a",
                    &[0, 1, 2, 3],
                    &[Some(1.0), None, Some(f64::NAN), Some(4.0)],
                ),
                series("series=b", &[5], &[Some(9.0)]),
                series("series=c", &[], &[]),
            ],
        )
        .expect("partitioned");
        let table = partitioned.to_columns().expect("columns");
        assert_eq!(Dataset::from_columns(&table).expect("back"), partitioned);

        let mut broken = table.clone();
        let column = broken
            .columns
            .iter_mut()
            .find(|column| column.name == "value")
            .expect("value column");
        column.data = ColumnData::I64(vec![Some(0); column.data.len()]);
        assert!(matches!(
            Dataset::from_columns(&broken),
            Err(WorkflowError::ColumnTypeMismatch { .. })
        ));
    }

    #[test]
    fn columnar_bridge_indexes_by_series_key_not_metadata_text_order() {
        // Canonical text order ("x=!" < "x=%20") differs from the
        // structural SeriesKey order (" " < "!"), so a naive index into
        // the metadata object would swap the partitions.
        let dataset = Dataset::new(
            DatasetMetadata::default(),
            vec![
                series("x= ", &[0], &[Some(1.0)]),
                series("x=!", &[1, 2], &[Some(2.0), None]),
            ],
        )
        .expect("dataset");
        let table = dataset.to_columns().expect("columns");
        assert_eq!(Dataset::from_columns(&table).expect("back"), dataset);
    }

    #[test]
    fn series_validation_distinguishes_lengths_nulls_and_infinity() {
        let metadata = meta("series=a");
        assert!(matches!(
            Series::new(metadata.clone(), vec![0], vec![], vec![true]),
            Err(WorkflowError::ColumnLengthMismatch { .. })
        ));
        assert!(matches!(
            Series::new(metadata.clone(), vec![0], vec![1.0], vec![]),
            Err(WorkflowError::NullBitmapLengthMismatch { .. })
        ));
        assert!(matches!(
            Series::new(metadata.clone(), vec![0], vec![f64::INFINITY], vec![true]),
            Err(WorkflowError::NonFiniteValue { .. })
        ));
        Series::new(metadata, vec![0], vec![f64::NAN], vec![true]).expect("NaN is a present value");
    }

    #[test]
    fn dataset_validate_detects_mutated_order_and_duplicates() {
        let mut dataset = fixture();
        dataset.series.swap(0, 1);
        assert!(matches!(
            dataset.validate(),
            Err(WorkflowError::InvalidSeriesKey { .. })
        ));
        let mut duplicated = fixture();
        duplicated.series[1].metadata.key = duplicated.series[0].metadata.key.clone();
        assert!(matches!(
            duplicated.validate(),
            Err(WorkflowError::DuplicateSeriesKey { .. })
        ));
    }

    #[test]
    fn preview_samples_evenly_with_endpoints() {
        let timestamps: Vec<i64> = (0..5_000).collect();
        let values: Vec<Option<f64>> = (0..5_000).map(|index| Some(index as f64)).collect();
        let dataset = Dataset::new(
            DatasetMetadata::default(),
            vec![series("series=a", &timestamps, &values)],
        )
        .expect("dataset");
        let preview = dataset
            .preview(&PreviewOptions::default())
            .expect("preview");
        assert!(preview.sampled);
        assert_eq!(preview.omitted_series, 0);
        let sampled = &preview.dataset.series[0];
        assert_eq!(sampled.len(), DEFAULT_PREVIEW_POINTS);
        assert_eq!(sampled.timestamps_ms.first(), Some(&0));
        assert_eq!(sampled.timestamps_ms.last(), Some(&4_999));
        assert!(sampled
            .timestamps_ms
            .windows(2)
            .all(|pair| pair[0] < pair[1]));

        let short = Dataset::new(
            DatasetMetadata::default(),
            vec![series("series=s", &[1, 2], &[Some(1.0), Some(2.0)])],
        )
        .expect("dataset");
        assert!(
            !short
                .preview(&PreviewOptions::default())
                .expect("preview")
                .sampled
        );
    }

    #[test]
    fn preview_limits_are_validated() {
        let dataset = fixture();
        assert_eq!(
            preview_indices(10, 1),
            vec![0],
            "one-point preview keeps the first sample"
        );
        assert_eq!(preview_indices(3, 10), vec![0, 1, 2]);
        assert!(matches!(
            dataset.preview(&PreviewOptions {
                max_points: 0,
                ..PreviewOptions::default()
            }),
            Err(WorkflowError::InvalidPreviewLimit { .. })
        ));
        assert!(matches!(
            dataset.preview(&PreviewOptions {
                max_series: Some(0),
                ..PreviewOptions::default()
            }),
            Err(WorkflowError::InvalidPreviewSeriesLimit { .. })
        ));
    }

    #[test]
    fn preview_series_cap_reports_omissions() {
        let dataset = Dataset::new(
            DatasetMetadata::default(),
            vec![
                series("series=a", &[0], &[Some(1.0)]),
                series("series=b", &[0], &[Some(2.0)]),
                series("series=c", &[0], &[Some(3.0)]),
            ],
        )
        .expect("dataset");
        let preview = dataset
            .preview(&PreviewOptions {
                max_series: Some(2),
                ..PreviewOptions::default()
            })
            .expect("preview");
        assert_eq!(preview.dataset.len(), 2);
        assert_eq!(preview.omitted_series, 1);
    }

    #[test]
    fn preview_metadata_toggle_keeps_keys() {
        let dataset = fixture();
        let preview = dataset
            .preview(&PreviewOptions {
                include_metadata: false,
                ..PreviewOptions::default()
            })
            .expect("preview");
        assert_eq!(preview.dataset.metadata, DatasetMetadata::default());
        assert_eq!(
            preview.dataset.series[0].metadata.key.canonical(),
            "series=a"
        );
        assert_eq!(preview.dataset.series[0].metadata.unit, None);
        assert!(preview.dataset.series[0].metadata.labels.is_empty());
    }

    #[test]
    fn preview_point_cap_fails_safely() {
        let count = MAX_PREVIEW_POINTS + 1;
        let timestamps: Vec<i64> = vec![0; count];
        let values: Vec<Option<f64>> = vec![Some(1.0); count];
        let dataset = Dataset::new(
            DatasetMetadata::default(),
            vec![series("series=a", &timestamps, &values)],
        )
        .expect("dataset");
        assert!(matches!(
            dataset.preview(&PreviewOptions {
                max_points: count,
                ..PreviewOptions::default()
            }),
            Err(WorkflowError::TooManyPreviewPoints { .. })
        ));
    }
}
