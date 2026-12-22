//! Dependency-free JSON value, strict parser, and deterministic writer.
//!
//! The crate's only runtime dependency is `wasm-bindgen` (see
//! `Cargo.toml`), so the workflow schema does not pull in `serde_json`.
//! This module implements the JSON subset the schema needs, with the
//! determinism rules documented in [`super`]:
//!
//! * objects are [`BTreeMap`]s, so keys always serialize in ascending
//!   Unicode scalar order regardless of insertion order;
//! * strings escape only `"`, `\`, the five short control escapes, and
//!   other control characters as lowercase `\u00xx`; all other Unicode
//!   is emitted verbatim as UTF-8;
//! * integers keep their exact decimal form; floats use Rust's
//!   shortest round-trip `Debug` form (which keeps a `.0` on integral
//!   floats so they re-parse as floats);
//! * NaN and infinity are rejected, never written as invalid JSON.
//!
//! Parsing is strict JSON (RFC 8259): no comments, no trailing commas,
//! no leading zeros, no lone surrogates, and no trailing data. Nesting
//! depth is capped at [`MAX_JSON_DEPTH`] so hostile input cannot
//! exhaust the native stack.

use std::collections::BTreeMap;
use std::fmt;

use super::error::WorkflowError;

/// Maximum array/object nesting accepted by [`parse_json`].
pub(crate) const MAX_JSON_DEPTH: usize = 128;

// Exact powers of two used for range checks on `f64 -> integer`
// conversions. `i64::MAX as f64` is not usable as an inclusive bound
// because it rounds up to 2^63, so the upper bounds are exclusive.
const I64_MIN_AS_F64: f64 = -9_223_372_036_854_775_808.0; // -2^63
const I64_MAX_EXCLUSIVE_AS_F64: f64 = 9_223_372_036_854_775_808.0; // 2^63
const U64_MAX_EXCLUSIVE_AS_F64: f64 = 18_446_744_073_709_551_616.0; // 2^64

/// A JSON number that remembers whether it was written as an integer
/// or a float, so a schema parameter round-trips without changing type.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum JsonNumber {
    /// An integer that fits `i64` (the common case for epoch ms).
    Integer(i64),
    /// A non-negative integer that only fits `u64` (e.g. a large seed).
    Unsigned(u64),
    /// A finite floating-point value.
    Float(f64),
}

impl JsonNumber {
    /// Numeric value as `f64` (may lose integer precision above 2^53).
    #[allow(
        clippy::cast_precision_loss,
        reason = "explicit numeric accessor; exact integer callers use as_i64/as_u64"
    )]
    pub(crate) const fn as_f64(self) -> f64 {
        match self {
            Self::Integer(value) => value as f64,
            Self::Unsigned(value) => value as f64,
            Self::Float(value) => value,
        }
    }

    /// Exact `i64` value when the number is a precisely representable
    /// integer, else `None`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::float_cmp,
        reason = "exact integrality check: the value is range-checked against the i64 bounds before the cast, and an integral f64 in that range converts exactly"
    )]
    pub(crate) fn as_i64(self) -> Option<i64> {
        match self {
            Self::Integer(value) => Some(value),
            Self::Unsigned(value) => i64::try_from(value).ok(),
            Self::Float(value) => {
                // `value as i64` saturates, so an out-of-range float (for
                // example 2^63, which casts to i64::MAX) would otherwise
                // look exact. Check the half-open range first.
                if value.fract() == 0.0
                    && (I64_MIN_AS_F64..I64_MAX_EXCLUSIVE_AS_F64).contains(&value)
                {
                    Some(value as i64)
                } else {
                    None
                }
            }
        }
    }

    /// Exact `u64` value when the number is a precisely representable
    /// non-negative integer, else `None`.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "exact integrality check: the value is range-checked against the u64 bounds before the cast, and an integral f64 in that range converts exactly"
    )]
    pub(crate) fn as_u64(self) -> Option<u64> {
        match self {
            Self::Integer(value) => u64::try_from(value).ok(),
            Self::Unsigned(value) => Some(value),
            Self::Float(value) => {
                // Same saturation hazard as `as_i64`: 2^64 casts to
                // u64::MAX, so require value < 2^64 explicitly.
                if value.fract() == 0.0 && (0.0..U64_MAX_EXCLUSIVE_AS_F64).contains(&value) {
                    Some(value as u64)
                } else {
                    None
                }
            }
        }
    }

    /// Whether this number is a float (has a fractional part or an
    /// exponent in its source spelling).
    pub(crate) const fn is_float(self) -> bool {
        matches!(self, Self::Float(_))
    }
}

/// A parsed JSON value.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum JsonValue {
    /// `null`.
    Null,
    /// `true` / `false`.
    Bool(bool),
    /// A number.
    Number(JsonNumber),
    /// A string.
    String(String),
    /// An array, order preserved.
    Array(Vec<JsonValue>),
    /// An object; keys are kept sorted by [`BTreeMap`].
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Short name used in type-mismatch diagnostics.
    pub(crate) const fn kind(&self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Bool(_) => "boolean",
            Self::Number(_) => "number",
            Self::String(_) => "string",
            Self::Array(_) => "array",
            Self::Object(_) => "object",
        }
    }

    /// Object member lookup (`None` for non-objects and absent keys).
    pub(crate) fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Mutable object member lookup.
    pub(crate) fn get_mut(&mut self, key: &str) -> Option<&mut Self> {
        match self {
            Self::Object(map) => map.get_mut(key),
            _ => None,
        }
    }

    /// Object members in sorted key order.
    pub(crate) const fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Array elements.
    pub(crate) fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    /// Mutable array elements.
    pub(crate) const fn as_array_mut(&mut self) -> Option<&mut Vec<JsonValue>> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    /// Mutable object members.
    pub(crate) const fn as_object_mut(&mut self) -> Option<&mut BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// The string contents.
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(text) => Some(text),
            _ => None,
        }
    }

    /// The boolean contents.
    pub(crate) const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// The number, if this is one.
    pub(crate) const fn as_number(&self) -> Option<JsonNumber> {
        match self {
            Self::Number(value) => Some(*value),
            _ => None,
        }
    }

    /// Exact `i64`, when the value is an integral number.
    pub(crate) fn as_i64(&self) -> Option<i64> {
        self.as_number().and_then(JsonNumber::as_i64)
    }

    /// Exact `u64`, when the value is a non-negative integral number.
    pub(crate) fn as_u64(&self) -> Option<u64> {
        self.as_number().and_then(JsonNumber::as_u64)
    }

    /// Numeric `f64`, when the value is a number.
    #[allow(
        clippy::missing_const_for_fn,
        reason = "Option::map is not const-stable yet (rust issue 143874)"
    )]
    pub(crate) fn as_f64(&self) -> Option<f64> {
        self.as_number().map(JsonNumber::as_f64)
    }

    /// Whether the value is `null`.
    pub(crate) const fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Build an object from `(key, value)` pairs; later duplicates win
    /// (callers that care about duplicates check first).
    pub(crate) fn object<I, K>(entries: I) -> Self
    where
        I: IntoIterator<Item = (K, Self)>,
        K: Into<String>,
    {
        Self::Object(
            entries
                .into_iter()
                .map(|(key, value)| (key.into(), value))
                .collect(),
        )
    }

    /// Build an array.
    pub(crate) const fn array(items: Vec<Self>) -> Self {
        Self::Array(items)
    }

    /// Build a string value.
    pub(crate) fn string(text: impl Into<String>) -> Self {
        Self::String(text.into())
    }

    /// Validate this value can be represented as JSON (no non-finite
    /// floats anywhere) without writing it.
    pub(crate) fn ensure_finite(&self) -> Result<(), WorkflowError> {
        match self {
            Self::Number(JsonNumber::Float(value)) if !value.is_finite() => {
                Err(WorkflowError::JsonNonFiniteNumber)
            }
            Self::Array(items) => items.iter().try_for_each(Self::ensure_finite),
            Self::Object(map) => map.values().try_for_each(Self::ensure_finite),
            _ => Ok(()),
        }
    }
}

impl From<bool> for JsonValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<i64> for JsonValue {
    fn from(value: i64) -> Self {
        Self::Number(JsonNumber::Integer(value))
    }
}

impl From<u64> for JsonValue {
    fn from(value: u64) -> Self {
        match i64::try_from(value) {
            Ok(signed) => Self::Number(JsonNumber::Integer(signed)),
            Err(_) => Self::Number(JsonNumber::Unsigned(value)),
        }
    }
}

impl From<usize> for JsonValue {
    fn from(value: usize) -> Self {
        u64::try_from(value)
            .map_or_else(|_| Self::Number(JsonNumber::Unsigned(u64::MAX)), Self::from)
    }
}

impl From<f64> for JsonValue {
    fn from(value: f64) -> Self {
        Self::Number(JsonNumber::Float(value))
    }
}

impl From<String> for JsonValue {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<&str> for JsonValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_owned())
    }
}

impl From<Vec<JsonValue>> for JsonValue {
    fn from(value: Vec<JsonValue>) -> Self {
        Self::Array(value)
    }
}

impl fmt::Display for JsonValue {
    /// Compact canonical JSON; non-finite numbers render as their
    /// Rust spelling (`NaN`), so callers that need valid JSON use
    /// [`to_json_string`] instead.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null => f.write_str("null"),
            Self::Bool(value) => write!(f, "{value}"),
            Self::Number(JsonNumber::Integer(value)) => write!(f, "{value}"),
            Self::Number(JsonNumber::Unsigned(value)) => write!(f, "{value}"),
            Self::Number(JsonNumber::Float(value)) => write!(f, "{value:?}"),
            Self::String(value) => write_escaped(value, f),
            Self::Array(items) => {
                f.write_str("[")?;
                for (index, item) in items.iter().enumerate() {
                    if index > 0 {
                        f.write_str(",")?;
                    }
                    write!(f, "{item}")?;
                }
                f.write_str("]")
            }
            Self::Object(map) => {
                f.write_str("{")?;
                for (index, (key, value)) in map.iter().enumerate() {
                    if index > 0 {
                        f.write_str(",")?;
                    }
                    write_escaped(key, f)?;
                    write!(f, ":{value}")?;
                }
                f.write_str("}")
            }
        }
    }
}

fn write_escaped(text: &str, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("\"")?;
    for ch in text.chars() {
        match ch {
            '"' => f.write_str("\\\"")?,
            '\\' => f.write_str("\\\\")?,
            '\n' => f.write_str("\\n")?,
            '\r' => f.write_str("\\r")?,
            '\t' => f.write_str("\\t")?,
            '\u{08}' => f.write_str("\\b")?,
            '\u{0c}' => f.write_str("\\f")?,
            ch if ch < '\u{20}' => write!(f, "\\u{:04x}", u32::from(ch))?,
            ch => f.write_str(ch.encode_utf8(&mut [0; 4]))?,
        }
    }
    f.write_str("\"")
}

/// Serialize to compact canonical JSON (sorted keys, no whitespace).
pub(crate) fn to_json_string(value: &JsonValue) -> Result<String, WorkflowError> {
    value.ensure_finite()?;
    Ok(value.to_string())
}

/// Serialize to canonical pretty JSON: sorted keys, two-space indent,
/// `\n` line endings, and one trailing newline (file-friendly).
pub(crate) fn to_json_pretty(value: &JsonValue) -> Result<String, WorkflowError> {
    value.ensure_finite()?;
    let mut output = String::new();
    write_pretty(value, 0, &mut output);
    output.push('\n');
    Ok(output)
}

fn write_pretty(value: &JsonValue, indent: usize, output: &mut String) {
    match value {
        JsonValue::Array(items) if !items.is_empty() => {
            output.push_str("[\n");
            for (index, item) in items.iter().enumerate() {
                push_indent(output, indent + 1);
                write_pretty(item, indent + 1, output);
                if index + 1 < items.len() {
                    output.push(',');
                }
                output.push('\n');
            }
            push_indent(output, indent);
            output.push(']');
        }
        JsonValue::Object(map) if !map.is_empty() => {
            output.push_str("{\n");
            for (index, (key, item)) in map.iter().enumerate() {
                push_indent(output, indent + 1);
                output.push_str(&JsonValue::String(key.clone()).to_string());
                output.push_str(": ");
                write_pretty(item, indent + 1, output);
                if index + 1 < map.len() {
                    output.push(',');
                }
                output.push('\n');
            }
            push_indent(output, indent);
            output.push('}');
        }
        _ => output.push_str(&value.to_string()),
    }
}

fn push_indent(output: &mut String, indent: usize) {
    for _ in 0..indent {
        output.push_str("  ");
    }
}

/// Parse strict JSON text into a [`JsonValue`].
pub(crate) fn parse_json(input: &str) -> Result<JsonValue, WorkflowError> {
    let mut parser = Parser {
        input,
        offset: 0,
        depth: 0,
    };
    parser.skip_whitespace();
    let value = parser.parse_value()?;
    parser.skip_whitespace();
    if parser.offset != input.len() {
        return Err(parser.syntax("trailing characters after the JSON value"));
    }
    Ok(value)
}

struct Parser<'a> {
    input: &'a str,
    offset: usize,
    depth: usize,
}

impl Parser<'_> {
    fn syntax(&self, message: impl Into<String>) -> WorkflowError {
        WorkflowError::JsonSyntax {
            offset: self.offset,
            message: message.into(),
        }
    }

    fn peek(&self) -> Option<char> {
        self.input[self.offset..].chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.offset += ch.len_utf8();
        Some(ch)
    }

    fn expect(&mut self, wanted: char) -> Result<(), WorkflowError> {
        match self.bump() {
            Some(ch) if ch == wanted => Ok(()),
            Some(ch) => Err(self.syntax(format!("expected {wanted:?}, found {ch:?}"))),
            None => Err(self.syntax(format!("expected {wanted:?}, found end of input"))),
        }
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
            self.offset += 1;
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue, WorkflowError> {
        match self.peek() {
            Some('n') => self.parse_literal("null", JsonValue::Null),
            Some('t') => self.parse_literal("true", JsonValue::Bool(true)),
            Some('f') => self.parse_literal("false", JsonValue::Bool(false)),
            Some('"') => self.parse_string().map(JsonValue::String),
            Some('[') => self.parse_array(),
            Some('{') => self.parse_object(),
            Some('-' | '0'..='9') => self.parse_number(),
            Some(ch) => Err(self.syntax(format!("unexpected character {ch:?}"))),
            None => Err(self.syntax("unexpected end of input, expected a JSON value")),
        }
    }

    fn parse_literal(
        &mut self,
        literal: &str,
        value: JsonValue,
    ) -> Result<JsonValue, WorkflowError> {
        if self.input[self.offset..].starts_with(literal) {
            self.offset += literal.len();
            Ok(value)
        } else {
            Err(self.syntax(format!("expected {literal}")))
        }
    }

    const fn enter(&mut self) -> Result<(), WorkflowError> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(WorkflowError::JsonDepthExceeded {
                limit: MAX_JSON_DEPTH,
            });
        }
        Ok(())
    }

    const fn leave(&mut self) {
        self.depth -= 1;
    }

    fn parse_array(&mut self) -> Result<JsonValue, WorkflowError> {
        self.enter()?;
        self.expect('[')?;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(']') {
            self.bump();
            self.leave();
            return Ok(JsonValue::Array(items));
        }
        loop {
            self.skip_whitespace();
            items.push(self.parse_value()?);
            self.skip_whitespace();
            match self.bump() {
                Some(',') => {}
                Some(']') => break,
                Some(ch) => return Err(self.syntax(format!("expected ',' or ']', found {ch:?}"))),
                None => return Err(self.syntax("unterminated array")),
            }
        }
        self.leave();
        Ok(JsonValue::Array(items))
    }

    fn parse_object(&mut self) -> Result<JsonValue, WorkflowError> {
        self.enter()?;
        self.expect('{')?;
        let mut map = BTreeMap::new();
        self.skip_whitespace();
        if self.peek() == Some('}') {
            self.bump();
            self.leave();
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_whitespace();
            if self.peek() != Some('"') {
                return Err(self.syntax("object keys must be JSON strings"));
            }
            let key = self.parse_string()?;
            self.skip_whitespace();
            self.expect(':')?;
            self.skip_whitespace();
            let value = self.parse_value()?;
            if map.insert(key.clone(), value).is_some() {
                return Err(self.syntax(format!("duplicate object key {key:?}")));
            }
            self.skip_whitespace();
            match self.bump() {
                Some(',') => {}
                Some('}') => break,
                Some(ch) => return Err(self.syntax(format!("expected ',' or '}}', found {ch:?}"))),
                None => return Err(self.syntax("unterminated object")),
            }
        }
        self.leave();
        Ok(JsonValue::Object(map))
    }

    fn parse_string(&mut self) -> Result<String, WorkflowError> {
        self.expect('"')?;
        let mut output = String::new();
        loop {
            match self.bump() {
                Some('"') => return Ok(output),
                Some('\\') => output.push(self.parse_escape()?),
                Some(ch) if ch < '\u{20}' => {
                    return Err(self.syntax(format!(
                        "unescaped control character U+{:04X} in string",
                        u32::from(ch)
                    )))
                }
                Some(ch) => output.push(ch),
                None => return Err(self.syntax("unterminated string")),
            }
        }
    }

    fn parse_escape(&mut self) -> Result<char, WorkflowError> {
        match self.bump() {
            Some('"') => Ok('"'),
            Some('\\') => Ok('\\'),
            Some('/') => Ok('/'),
            Some('b') => Ok('\u{08}'),
            Some('f') => Ok('\u{0c}'),
            Some('n') => Ok('\n'),
            Some('r') => Ok('\r'),
            Some('t') => Ok('\t'),
            Some('u') => {
                let first = self.parse_hex4()?;
                if (0xD800..=0xDBFF).contains(&first) {
                    if self.bump() != Some('\\') || self.bump() != Some('u') {
                        return Err(
                            self.syntax("high surrogate must be followed by a \\u low surrogate")
                        );
                    }
                    let second = self.parse_hex4()?;
                    if !(0xDC00..=0xDFFF).contains(&second) {
                        return Err(self.syntax("invalid low surrogate"));
                    }
                    let combined = 0x1_0000
                        + ((u32::from(first) - 0xD800) << 10)
                        + (u32::from(second) - 0xDC00);
                    char::from_u32(combined).ok_or_else(|| self.syntax("invalid surrogate pair"))
                } else if (0xDC00..=0xDFFF).contains(&first) {
                    Err(self.syntax("lone low surrogate"))
                } else {
                    char::from_u32(u32::from(first))
                        .ok_or_else(|| self.syntax("invalid \\u escape"))
                }
            }
            Some(ch) => Err(self.syntax(format!("invalid escape \\{ch}"))),
            None => Err(self.syntax("unterminated escape")),
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, WorkflowError> {
        let mut value: u16 = 0;
        for _ in 0..4 {
            let Some(ch) = self.bump() else {
                return Err(self.syntax("truncated \\u escape"));
            };
            let digit = ch
                .to_digit(16)
                .ok_or_else(|| self.syntax(format!("invalid hex digit {ch:?} in \\u escape")))?;
            let digit = u16::try_from(digit).expect("a hexadecimal digit fits u16");
            value = (value << 4) | digit;
        }
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<JsonValue, WorkflowError> {
        let start = self.offset;
        if self.peek() == Some('-') {
            self.bump();
        }
        match self.bump() {
            Some('0') => {
                if matches!(self.peek(), Some('0'..='9')) {
                    return Err(self.syntax("leading zeros are not allowed in JSON numbers"));
                }
            }
            Some('1'..='9') => {
                while matches!(self.peek(), Some('0'..='9')) {
                    self.bump();
                }
            }
            _ => return Err(self.syntax("expected a digit after the number sign")),
        }
        let mut is_float = false;
        if self.peek() == Some('.') {
            is_float = true;
            self.bump();
            if !matches!(self.peek(), Some('0'..='9')) {
                return Err(self.syntax("expected a digit after the decimal point"));
            }
            while matches!(self.peek(), Some('0'..='9')) {
                self.bump();
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            is_float = true;
            self.bump();
            if matches!(self.peek(), Some('+' | '-')) {
                self.bump();
            }
            if !matches!(self.peek(), Some('0'..='9')) {
                return Err(self.syntax("expected a digit in the exponent"));
            }
            while matches!(self.peek(), Some('0'..='9')) {
                self.bump();
            }
        }
        let token = &self.input[start..self.offset];
        if !is_float {
            if let Ok(value) = token.parse::<i64>() {
                return Ok(JsonValue::Number(JsonNumber::Integer(value)));
            }
            if let Ok(value) = token.parse::<u64>() {
                return Ok(JsonValue::Number(JsonNumber::Unsigned(value)));
            }
            // An integer literal that fits neither i64 nor u64 would be
            // rounded silently by `parse::<f64>()`; refuse instead.
            return Err(self.syntax(
                "integer literal is out of range for i64/u64 (add a fractional part for a float)",
            ));
        }
        let value = token
            .parse::<f64>()
            .map_err(|_| self.syntax("number is out of range"))?;
        if !value.is_finite() {
            return Err(self.syntax("number overflows to infinity"));
        }
        Ok(JsonValue::Number(JsonNumber::Float(value)))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        parse_json, to_json_pretty, to_json_string, JsonNumber, JsonValue, MAX_JSON_DEPTH,
    };
    use crate::workflow::error::WorkflowError;

    fn parsed(text: &str) -> JsonValue {
        parse_json(text).expect("test fixture is valid JSON")
    }

    #[test]
    fn parses_scalars_and_numbers() {
        assert_eq!(parsed("null"), JsonValue::Null);
        assert_eq!(parsed("true"), JsonValue::Bool(true));
        assert_eq!(parsed("false"), JsonValue::Bool(false));
        assert_eq!(parsed("-42"), JsonValue::Number(JsonNumber::Integer(-42)));
        assert_eq!(
            parsed("18446744073709551615"),
            JsonValue::Number(JsonNumber::Unsigned(u64::MAX))
        );
        assert_eq!(parsed("1.5e2"), JsonValue::Number(JsonNumber::Float(150.0)));
    }

    #[test]
    fn parses_string_escapes_and_surrogate_pairs() {
        let value = parsed(r#""a\n\u00e9\ud83d\ude00""#);
        assert_eq!(value, JsonValue::String("a\né😀".to_owned()));
    }

    #[test]
    fn rejects_invalid_json() {
        for text in [
            "",
            "[",
            "{\"a\":}",
            "01",
            "1.",
            "1e",
            "\"unterminated",
            "\"\\x\"",
            "\"\\ud800\"",
            "\"\\udc00\"",
            "\"\\ud800\\u0041\"",
            "tru",
            "null null",
            "{\"a\":1,}",
            "[1,]",
            "\"\u{1}\"",
        ] {
            assert!(parse_json(text).is_err(), "accepted invalid JSON {text:?}");
        }
    }

    #[test]
    fn rejects_duplicate_object_keys_instead_of_dropping_one() {
        let error = parse_json(r#"{"a":1,"a":2}"#).expect_err("duplicate key must fail");
        assert!(matches!(error, WorkflowError::JsonSyntax { .. }));
        assert!(error.to_string().contains("duplicate object key"));
    }

    #[test]
    fn caps_nesting_depth() {
        let text = format!(
            "{}0{}",
            "[".repeat(MAX_JSON_DEPTH + 1),
            "]".repeat(MAX_JSON_DEPTH + 1)
        );
        assert!(matches!(
            parse_json(&text),
            Err(WorkflowError::JsonDepthExceeded { .. })
        ));
        let ok = format!(
            "{}0{}",
            "[".repeat(MAX_JSON_DEPTH),
            "]".repeat(MAX_JSON_DEPTH)
        );
        assert!(parse_json(&ok).is_ok());
    }

    #[test]
    fn object_keys_serialize_sorted_regardless_of_insertion_order() {
        let value = JsonValue::object([
            ("z", JsonValue::from(1_i64)),
            ("a", JsonValue::from(2_i64)),
            ("m", JsonValue::Null),
        ]);
        assert_eq!(
            to_json_string(&value).expect("finite"),
            r#"{"a":2,"m":null,"z":1}"#
        );
    }

    #[test]
    fn pretty_output_is_golden() {
        let value = parsed(r#"{"b":[1,2],"a":null}"#);
        assert_eq!(
            to_json_pretty(&value).expect("finite"),
            "{\n  \"a\": null,\n  \"b\": [\n    1,\n    2\n  ]\n}\n"
        );
    }

    #[test]
    fn round_trips_every_value_shape() {
        for text in [
            "null",
            "true",
            "-1",
            "18446744073709551615",
            "0.1",
            "-0.0",
            "\"héllo\\n\"",
            "[]",
            "{}",
            r#"{"a":[1,2.5,null,{"b":"c"}],"z":false}"#,
        ] {
            let value = parsed(text);
            let encoded = to_json_string(&value).expect("finite");
            assert_eq!(parse_json(&encoded).expect("valid output"), value, "{text}");
        }
    }

    #[test]
    fn integer_and_float_spelling_is_preserved() {
        for text in ["1", "1.0", "-0.0", "18446744073709551615"] {
            assert_eq!(to_json_string(&parsed(text)).expect("finite"), text);
        }
        // Exponents normalise to the shortest round-trip spelling but stay
        // floats, so re-parsing keeps the numeric type.
        assert_eq!(to_json_string(&parsed("1e3")).expect("finite"), "1000.0");
        assert_eq!(parsed("1e3"), parsed("1000.0"));
    }

    #[test]
    fn non_finite_numbers_are_rejected_not_written() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                to_json_string(&JsonValue::from(value)),
                Err(WorkflowError::JsonNonFiniteNumber)
            ));
        }
    }

    #[test]
    fn escapes_quotes_backslashes_and_control_characters() {
        let value = JsonValue::String("\"\\\n\t\u{1}".to_owned());
        assert_eq!(
            to_json_string(&value).expect("finite"),
            "\"\\\"\\\\\\n\\t\\u0001\""
        );
    }

    #[test]
    fn accessors_do_not_confuse_integers_and_floats() {
        assert_eq!(parsed("2").as_i64(), Some(2));
        assert_eq!(parsed("2.0").as_i64(), Some(2));
        assert_eq!(parsed("2.5").as_i64(), None);
        assert_eq!(parsed("-1").as_u64(), None);
        assert_eq!(parsed("2.5").as_f64(), Some(2.5));
        assert_eq!(parsed("\"x\"").as_str(), Some("x"));
        assert!(parsed("[]").as_array().is_some());
        assert!(parsed("{}").as_object().is_some());
    }

    #[test]
    fn out_of_range_numbers_are_rejected_not_rounded() {
        // Integers that fit neither i64 nor u64 would silently lose
        // precision if they fell through to f64.
        for text in [
            "18446744073709551616",
            "-9223372036854775809",
            "123456789012345678901234567890",
        ] {
            assert!(parse_json(text).is_err(), "accepted out-of-range {text}");
        }
        // Floats that overflow to infinity are still rejected.
        assert!(parse_json("1e400").is_err());
        // Exactly representable boundary values are fine.
        assert_eq!(parsed("9223372036854775807").as_i64(), Some(i64::MAX));
        assert_eq!(parsed("-9223372036854775808").as_i64(), Some(i64::MIN));
        assert_eq!(parsed("18446744073709551615").as_u64(), Some(u64::MAX));
    }

    #[test]
    fn float_accessors_do_not_saturate_at_integer_bounds() {
        // 2^63 and 2^64 round-trip through `as` (which saturates), so a
        // naive check would return i64::MAX / u64::MAX for them.
        assert_eq!(parsed("9223372036854775808.0").as_i64(), None);
        assert_eq!(parsed("18446744073709551616.0").as_u64(), None);
        assert_eq!(parsed("1e30").as_i64(), None);
        assert_eq!(
            parsed("9007199254740992.0").as_i64(),
            Some(9_007_199_254_740_992)
        );
        assert_eq!(parsed("1e19").as_u64(), Some(10_000_000_000_000_000_000));
        assert_eq!(parsed("1.5").as_u64(), None);
    }
}
