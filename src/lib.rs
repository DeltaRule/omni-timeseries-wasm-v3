//! `time-series-wasm-v3`: time series analyser in Rust/WebAssembly.
//!
//! Scaffold crate: a small, typed `#[wasm_bindgen]` surface over flat,
//! JS-friendly inputs, with private internal types and `Result` (never a
//! panic/abort) at the boundary for every fallible operation. The
//! `placeholder_*` exports prove the end-to-end pipeline
//! (Rust -> WASM -> JS call) with the exact input shapes the real
//! time-series API will use; they are not the analytics API itself, which
//! lands in follow-up tickets alongside/after `crate_version`.
//!
//! Boundary shapes (see README.md "Exported API" for the JS view):
//! timestamps are `&[i64]` UTC epoch milliseconds (`bigint[]` /
//! `BigInt64Array` in JS), values are `&[f64]` or `Vec<f64>`
//! (`Float64Array` / `number[]` in JS), options are `&str`, and window
//! bounds are scalar `i64` epoch-ms (`bigint` in JS). Passing plain JS
//! numbers for an `i64` input throws in JS before entering WASM, which
//! is the correct typed behaviour for epoch-ms values.
//!
//! Allocations: `wasm-bindgen` copies flat slices into WASM linear
//! memory; `Vec<f64>` additionally allocates an owned buffer here.
//! Parsing `&str` options allocates only on the error path (the
//! offending option is copied into the error message).

use std::fmt;

use wasm_bindgen::prelude::*;

/// Error type for the placeholder series operations.
///
/// Deliberately private: JS and native callers only ever see the
/// `Result` at the boundary (`Err(JsValue)` carrying this message), so
/// the internal representation can change without breaking the API.
#[derive(Debug, PartialEq)]
enum SeriesError {
    /// Input slice/vector was empty.
    EmptyInput,
    /// Timestamps and values had different lengths.
    LengthMismatch { timestamps: usize, values: usize },
    /// A value was NaN or infinite.
    NonFiniteValue { index: usize },
    /// A summed result overflowed to a non-finite value.
    NonFiniteResult,
    /// Timestamps were not strictly increasing at `index`.
    TimestampsNotStrictlyIncreasing { index: usize },
    /// `&str` option was not one of the recognised placeholders.
    UnknownOption(String),
    /// Window bound start was not before the (exclusive) end.
    InvalidWindow { start_ms: i64, end_ms: i64 },
    /// A count did not fit in the `u32` returned to JS (checked, never
    /// silently truncated).
    CountOutOfRange { count: usize },
}

impl fmt::Display for SeriesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "empty input: at least one sample is required"),
            Self::LengthMismatch { timestamps, values } => write!(
                f,
                "length mismatch: {timestamps} timestamps for {values} values"
            ),
            Self::NonFiniteValue { index } => {
                write!(f, "non-finite value at index {index}")
            }
            Self::NonFiniteResult => write!(f, "non-finite result: sum overflowed"),
            Self::TimestampsNotStrictlyIncreasing { index } => write!(
                f,
                "timestamps must be strictly increasing (violation at index {index})"
            ),
            Self::UnknownOption(option) => write!(
                f,
                "unknown option {option:?}: expected \"\", \"summary\" or \"mean\""
            ),
            Self::InvalidWindow { start_ms, end_ms } => write!(
                f,
                "invalid window [{start_ms}, {end_ms}): start must be before end"
            ),
            Self::CountOutOfRange { count } => {
                write!(f, "count {count} does not fit in u32")
            }
        }
    }
}

impl std::error::Error for SeriesError {}

/// Map an internal error to the JS value thrown at the boundary.
///
/// This is the single place where internal errors cross into JS, so no
/// boundary function needs to format (or panic on) its own errors.
fn to_js_value<E: fmt::Display>(error: E) -> JsValue {
    JsValue::from_str(&error.to_string())
}

/// Placeholder summary modes selectable through the `&str` options input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SummaryMode {
    /// Full `count=..;start_ms=..;end_ms=..;mean=..;min=..;max=..` text.
    Summary,
    /// Only `mean=..` text.
    Mean,
}

/// Parse the `&str` options input.
///
/// Surrounding whitespace is trimmed and matching is case-sensitive:
/// `""` and `"summary"` select the full summary, `"mean"` selects the
/// mean only, anything else is an error.
fn parse_summary_mode(options: &str) -> Result<SummaryMode, SeriesError> {
    match options.trim() {
        "" | "summary" => Ok(SummaryMode::Summary),
        "mean" => Ok(SummaryMode::Mean),
        other => Err(SeriesError::UnknownOption(other.to_owned())),
    }
}

/// Summary computed internally; never exposed across the boundary.
#[derive(Debug, PartialEq)]
struct SeriesSummary {
    count: usize,
    start_ms: i64,
    end_ms: i64,
    mean: f64,
    min: f64,
    max: f64,
}

/// Require a non-empty, strictly increasing timestamp axis.
///
/// Strictly increasing (rather than merely sorted) makes duplicate
/// timestamps an explicit error; the gap/duplicate policy for the real
/// API is defined by the follow-up tickets.
fn validate_timestamps(timestamps_ms: &[i64]) -> Result<(), SeriesError> {
    if timestamps_ms.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    for (index, pair) in timestamps_ms.windows(2).enumerate() {
        // `windows(2)` on a non-empty slice only yields full pairs.
        if let [previous, current] = pair {
            if current <= previous {
                return Err(SeriesError::TimestampsNotStrictlyIncreasing { index: index + 1 });
            }
        }
    }
    Ok(())
}

/// Require every value to be finite (no NaN / infinities).
fn validate_values(values: &[f64]) -> Result<(), SeriesError> {
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(SeriesError::NonFiniteValue { index });
        }
    }
    Ok(())
}

/// Validate then sum `values`, rejecting a non-finite (overflowed) sum.
fn finite_sum(values: &[f64]) -> Result<f64, SeriesError> {
    if values.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    validate_values(values)?;
    let sum: f64 = values.iter().sum();
    if !sum.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(sum)
}

/// Mean of a non-empty slice of finite values.
fn compute_mean(values: &[f64]) -> Result<f64, SeriesError> {
    let sum = finite_sum(values)?;
    // `values` is non-empty here, so the divisor is never zero.
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice fits in an f64 exactly enough for a placeholder mean"
    )]
    let count = values.len() as f64;
    Ok(sum / count)
}

/// Internal placeholder summary over a validated series.
fn compute_summary(timestamps_ms: &[i64], values: &[f64]) -> Result<SeriesSummary, SeriesError> {
    if timestamps_ms.len() != values.len() {
        return Err(SeriesError::LengthMismatch {
            timestamps: timestamps_ms.len(),
            values: values.len(),
        });
    }
    validate_timestamps(timestamps_ms)?;
    let mean = compute_mean(values)?;
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    for &value in values {
        if value < min {
            min = value;
        }
        if value > max {
            max = value;
        }
    }
    // Both bounds come from validated non-empty input via `first`/`last`,
    // so these are error returns, never indexing panics.
    let start_ms = *timestamps_ms.first().ok_or(SeriesError::EmptyInput)?;
    let end_ms = *timestamps_ms.last().ok_or(SeriesError::EmptyInput)?;
    Ok(SeriesSummary {
        count: values.len(),
        start_ms,
        end_ms,
        mean,
        min,
        max,
    })
}

/// Count timestamps in the half-open window `[start_ms, end_ms)`.
///
/// A timestamp exactly at `end_ms` belongs to the next window, not this
/// one. The axis must be non-empty and strictly increasing.
fn count_in_window(
    timestamps_ms: &[i64],
    start_ms: i64,
    end_ms: i64,
) -> Result<usize, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    if start_ms >= end_ms {
        return Err(SeriesError::InvalidWindow { start_ms, end_ms });
    }
    Ok(timestamps_ms
        .iter()
        .filter(|&&timestamp| timestamp >= start_ms && timestamp < end_ms)
        .count())
}

/// Return the crate version (`CARGO_PKG_VERSION`).
///
/// Placeholder exported API used to prove the WebAssembly build pipeline;
/// the time-series functions are added alongside it.
#[wasm_bindgen]
pub fn crate_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Placeholder end-to-end summary over a flat `(timestamps, values)` series.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]` (UTC epoch-ms),
/// `values: Float64Array | number[]`, and `options: string` (`""` /
/// `"summary"` for the full summary, `"mean"` for the mean only).
///
/// Returns `Err` (thrown in JS) instead of panicking/aborting for:
/// unknown options, empty or length-mismatched inputs, timestamps that
/// are not strictly increasing, and non-finite values/results.
#[wasm_bindgen]
pub fn placeholder_summary(
    timestamps_ms: &[i64],
    values: &[f64],
    options: &str,
) -> Result<String, JsValue> {
    let mode = parse_summary_mode(options).map_err(to_js_value)?;
    let summary = compute_summary(timestamps_ms, values).map_err(to_js_value)?;
    Ok(match mode {
        SummaryMode::Summary => format!(
            "count={};start_ms={};end_ms={};mean={:.6};min={:.6};max={:.6}",
            summary.count, summary.start_ms, summary.end_ms, summary.mean, summary.min, summary.max
        ),
        SummaryMode::Mean => format!("mean={:.6}", summary.mean),
    })
}

/// Placeholder mean of an owned flat `Vec<f64>` (`Float64Array` / `number[]`
/// in JS), demonstrating the owned-input shape at the boundary.
///
/// Returns `Err` for an empty input, a non-finite value, or a sum that
/// overflows to a non-finite result.
#[wasm_bindgen]
pub fn placeholder_mean(values: Vec<f64>) -> Result<f64, JsValue> {
    compute_mean(&values).map_err(to_js_value)
}

/// Placeholder count of timestamps in the half-open window
/// `[start_ms, end_ms)`.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]` and scalar
/// `start_ms`/`end_ms: bigint` UTC epoch-ms bounds. A timestamp at
/// exactly `end_ms` is excluded. Returns `Err` for an empty or
/// non-strictly-increasing axis, or when `start_ms >= end_ms`.
#[wasm_bindgen]
pub fn placeholder_count_in_window(
    timestamps_ms: &[i64],
    start_ms: i64,
    end_ms: i64,
) -> Result<u32, JsValue> {
    let count = count_in_window(timestamps_ms, start_ms, end_ms).map_err(to_js_value)?;
    u32::try_from(count).map_err(|_| to_js_value(SeriesError::CountOutOfRange { count }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crate_version_matches_package_version() {
        assert_eq!(crate_version(), env!("CARGO_PKG_VERSION"));
        assert!(!crate_version().is_empty());
    }

    #[test]
    fn parse_summary_mode_accepts_documented_options() {
        assert_eq!(parse_summary_mode(""), Ok(SummaryMode::Summary));
        assert_eq!(parse_summary_mode("summary"), Ok(SummaryMode::Summary));
        assert_eq!(parse_summary_mode(" mean "), Ok(SummaryMode::Mean));
    }

    #[test]
    fn parse_summary_mode_rejects_unknown_option_with_context() {
        let error = parse_summary_mode("median").unwrap_err();
        assert_eq!(error, SeriesError::UnknownOption("median".to_owned()));
        assert!(error.to_string().contains("\"median\""));
    }

    #[test]
    fn compute_summary_happy_path() {
        let summary = compute_summary(&[1_000, 2_000, 3_000], &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(
            summary,
            SeriesSummary {
                count: 3,
                start_ms: 1_000,
                end_ms: 3_000,
                mean: 2.0,
                min: 1.0,
                max: 3.0,
            }
        );
    }

    #[test]
    fn compute_summary_single_point() {
        let summary = compute_summary(&[1_700_000_000_000], &[42.5]).unwrap();
        assert_eq!(summary.count, 1);
        assert_eq!(summary.start_ms, summary.end_ms);
        assert_eq!(summary.mean, 42.5);
        assert_eq!(summary.min, summary.max);
    }

    #[test]
    fn compute_summary_rejects_empty_and_length_mismatch() {
        assert_eq!(compute_summary(&[], &[]), Err(SeriesError::EmptyInput));
        assert_eq!(
            compute_summary(&[1, 2], &[1.0]),
            Err(SeriesError::LengthMismatch {
                timestamps: 2,
                values: 1,
            })
        );
    }

    #[test]
    fn compute_summary_rejects_non_increasing_timestamps() {
        // Duplicate timestamp.
        assert_eq!(
            compute_summary(&[1_000, 1_000], &[1.0, 2.0]),
            Err(SeriesError::TimestampsNotStrictlyIncreasing { index: 1 })
        );
        // Going backwards.
        assert_eq!(
            compute_summary(&[2_000, 1_000], &[1.0, 2.0]),
            Err(SeriesError::TimestampsNotStrictlyIncreasing { index: 1 })
        );
    }

    #[test]
    fn compute_summary_rejects_non_finite_values_and_overflow() {
        assert_eq!(
            compute_summary(&[1, 2], &[1.0, f64::NAN]),
            Err(SeriesError::NonFiniteValue { index: 1 })
        );
        assert_eq!(
            compute_summary(&[1, 2], &[1.0, f64::INFINITY]),
            Err(SeriesError::NonFiniteValue { index: 1 })
        );
        // Finite inputs whose sum overflows must be an error, not inf.
        assert_eq!(
            compute_summary(&[1, 2], &[1.0e308, 1.0e308]),
            Err(SeriesError::NonFiniteResult)
        );
    }

    #[test]
    fn compute_mean_happy_and_failure_paths() {
        assert_eq!(compute_mean(&[1.0, 2.0, 3.0, 4.0]), Ok(2.5));
        assert_eq!(compute_mean(&[]), Err(SeriesError::EmptyInput));
        assert_eq!(
            compute_mean(&[f64::NEG_INFINITY]),
            Err(SeriesError::NonFiniteValue { index: 0 })
        );
        assert_eq!(
            compute_mean(&[1.0e308, 1.0e308]),
            Err(SeriesError::NonFiniteResult)
        );
    }

    #[test]
    fn count_in_window_is_half_open() {
        let timestamps = [0, 1_000, 2_000, 3_000];
        // [1000, 3000) includes 1000 and 2000, excludes exactly-end 3000.
        assert_eq!(count_in_window(&timestamps, 1_000, 3_000), Ok(2));
        // Window covering everything except the final instant.
        assert_eq!(count_in_window(&timestamps, 0, 3_001), Ok(4));
        // Window after the last sample (but still start < end) is zero.
        assert_eq!(count_in_window(&timestamps, 4_000, 5_000), Ok(0));
    }

    #[test]
    fn count_in_window_rejects_invalid_inputs() {
        assert_eq!(count_in_window(&[], 0, 1), Err(SeriesError::EmptyInput));
        assert_eq!(
            count_in_window(&[1, 1], 0, 2),
            Err(SeriesError::TimestampsNotStrictlyIncreasing { index: 1 })
        );
        assert_eq!(
            count_in_window(&[1, 2], 2, 2),
            Err(SeriesError::InvalidWindow {
                start_ms: 2,
                end_ms: 2,
            })
        );
        assert_eq!(
            count_in_window(&[1, 2], 3, 2),
            Err(SeriesError::InvalidWindow {
                start_ms: 3,
                end_ms: 2,
            })
        );
    }

    #[test]
    fn errors_carry_actionable_context() {
        assert!(SeriesError::LengthMismatch {
            timestamps: 2,
            values: 1,
        }
        .to_string()
        .contains("length mismatch"));
        assert!(SeriesError::NonFiniteValue { index: 7 }
            .to_string()
            .contains("index 7"));
        assert!(SeriesError::InvalidWindow {
            start_ms: 5,
            end_ms: 5,
        }
        .to_string()
        .contains("[5, 5)"));
    }
}

#[cfg(test)]
mod wasm_tests {
    use wasm_bindgen_test::wasm_bindgen_test;

    use super::*;

    #[wasm_bindgen_test]
    fn crate_version_is_exposed_to_wasm() {
        assert_eq!(crate_version(), env!("CARGO_PKG_VERSION"));
    }

    #[wasm_bindgen_test]
    fn placeholder_summary_end_to_end() {
        let timestamps = [1_700_000_000_000_i64, 1_700_000_001_000, 1_700_000_002_000];
        let values = [1.0, 2.0, 3.0];
        let summary = placeholder_summary(&timestamps, &values, "summary")
            .unwrap_or_else(|err| panic!("expected Ok summary, got {err:?}"));
        assert_eq!(
            summary,
            "count=3;start_ms=1700000000000;end_ms=1700000002000;\
             mean=2.000000;min=1.000000;max=3.000000"
        );
        let mean = placeholder_summary(&timestamps, &values, "mean")
            .unwrap_or_else(|err| panic!("expected Ok mean, got {err:?}"));
        assert_eq!(mean, "mean=2.000000");
        let default = placeholder_summary(&timestamps, &values, "")
            .unwrap_or_else(|err| panic!("expected Ok default, got {err:?}"));
        assert_eq!(default, summary);
    }

    #[wasm_bindgen_test]
    fn placeholder_summary_errors_are_returned_not_thrown_panics() {
        // Each failure must come back as Err(JsValue), so a JS caller can
        // catch it and keep running (verified in the Node example).
        for (timestamps, values, options) in [
            (&[][..], &[1.0][..], "summary"),
            (&[1_i64, 2][..], &[1.0][..], "summary"),
            (&[1_i64, 1][..], &[1.0, 2.0][..], "summary"),
            (&[1_i64, 2][..], &[1.0, f64::NAN][..], "summary"),
            (&[1_i64, 2][..], &[1.0, 2.0][..], "median"),
        ] {
            let error = placeholder_summary(timestamps, values, options).unwrap_err();
            assert!(error.as_string().is_some(), "error should be a message");
        }
    }

    #[wasm_bindgen_test]
    fn placeholder_mean_accepts_owned_vec() {
        assert_eq!(placeholder_mean(vec![1.0, 2.0, 3.0, 4.0]), Ok(2.5));
        assert!(placeholder_mean(Vec::new()).is_err());
        assert!(placeholder_mean(vec![f64::INFINITY]).is_err());
    }

    #[wasm_bindgen_test]
    fn placeholder_count_in_window_is_half_open() {
        let timestamps = [0_i64, 1_000, 2_000, 3_000];
        assert_eq!(
            placeholder_count_in_window(&timestamps, 1_000, 3_000),
            Ok(2)
        );
        assert!(placeholder_count_in_window(&timestamps, 3_000, 3_000).is_err());
        assert!(placeholder_count_in_window(&[], 0, 1).is_err());
    }
}
