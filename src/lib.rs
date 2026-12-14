//! `time-series-wasm-v3`: time series analyser in Rust/WebAssembly.
//!
//! A small, typed `#[wasm_bindgen]` surface over flat, JS-friendly inputs,
//! with private internal types and `Result` (never a panic/abort) at the
//! boundary for every fallible operation.
//!
//! # Core data contract
//!
//! The full contract is documented in `docs/data-contract.md`; in short:
//!
//! * The time axis is UTC epoch milliseconds (`i64`). There is no timezone,
//!   calendar, leap-second, or inferred-frequency arithmetic anywhere:
//!   durations are plain millisecond differences.
//! * Windows partition time as half-open intervals `[start_ms, end_ms)`:
//!   inclusive start, exclusive end. A sample exactly at `end_ms` belongs
//!   to the next window. The one documented exception is a trailing
//!   rolling window anchored at a sample, `(t - window_ms, t]`, which
//!   must include its anchor sample (see `compute_rolling_mean`).
//! * A valid series is non-empty, has equally many timestamps/values,
//!   strictly increasing timestamps (duplicates and unsorted input are
//!   distinct errors), and finite (`f64`) values. Missing samples are
//!   gaps between observed timestamps, never NaN sentinels and never
//!   filled in silently.
//! * Downsampling aggregates observed samples per bucket; upsampling
//!   interpolates linearly only when `upsample_series_linear` is called
//!   explicitly, never extrapolates, and refuses to bridge a gap larger
//!   than the caller's `max_gap_ms`. No operation silently invents data.
//! * Every floating-point output is checked finite before it is returned
//!   and every division is guarded against a zero divisor.
//! * Deterministic validation order: series structure (length, emptiness,
//!   timestamp order, finite values), then scalar parameters, then
//!   per-window/range computation.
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
//! memory; `Vec<f64>` also allocates an owned buffer here. Resampling
//! allocates one output element per bucket/grid point, capped at
//! `MAX_RESAMPLED_POINTS` points checked *before* allocating so an
//! absurd grid fails with a catchable error instead of aborting.
//! Parsing `&str` options allocates only on the error path (the
//! offending option is copied into the error message).

use std::fmt;

use wasm_bindgen::prelude::*;

/// Upper bound on resampled (downsampled bucket / upsampled grid) points
/// produced by one call. Checked before allocating so a hostile or buggy
/// range fails with `TooManyPoints` instead of exhausting WASM memory.
const MAX_RESAMPLED_POINTS: usize = 1_000_000;

/// Error type for the series operations.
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
    /// A computed result overflowed to a non-finite value.
    NonFiniteResult,
    /// A timestamp repeated its predecessor (also covers the all-equal
    /// case: the second sample is the first duplicate).
    DuplicateTimestamp { index: usize, timestamp_ms: i64 },
    /// A timestamp was earlier than its predecessor.
    UnsortedTimestamp {
        index: usize,
        previous_ms: i64,
        current_ms: i64,
    },
    /// Placeholder-summary `&str` option was not recognised.
    UnknownOption(String),
    /// Downsample aggregation `&str` was not recognised.
    UnknownAggregation(String),
    /// Window bound start was not before the (exclusive) end.
    InvalidWindow { start_ms: i64, end_ms: i64 },
    /// Downsample bucket width was zero or negative.
    InvalidBucketWidth { bucket_ms: i64 },
    /// Upsample grid step was zero or negative.
    InvalidStep { step_ms: i64 },
    /// Upsample `max_gap_ms` was negative.
    InvalidMaxGap { max_gap_ms: i64 },
    /// Rolling window length was zero or negative.
    InvalidRollingWindow { window_ms: i64 },
    /// Gap-count threshold was negative.
    InvalidGapThreshold { threshold_ms: i64 },
    /// A half-open window/bucket contained no samples, so a mean/min/max
    /// style aggregate over it is undefined (never reported as NaN).
    EmptyWindow { start_ms: i64, end_ms: i64 },
    /// Downsample bucket `index` contained no samples.
    EmptyBucket {
        index: usize,
        start_ms: i64,
        end_ms: i64,
    },
    /// An upsample grid point lay outside `[first_ms, last_ms]`; the
    /// contract is no extrapolation, so this is an error, not a guess.
    GridPointOutOfRange {
        timestamp_ms: i64,
        first_ms: i64,
        last_ms: i64,
    },
    /// Interpolation would have to bridge the gap before sample `index`,
    /// which is larger than the caller explicitly allowed.
    GapTooLarge {
        index: usize,
        gap_ms: i128,
        max_gap_ms: i64,
    },
    /// A mean-like divisor was zero (guarded; division never happens).
    ZeroDivisor,
    /// Two bracketing timestamps were equal (defensive; validated series
    /// have strictly increasing timestamps, so this cannot be reached
    /// through the public boundary today).
    ZeroDuration,
    /// Checked `i64` arithmetic overflowed (e.g. a gap wider than the
    /// `i64` return type can represent). Never silently wrapped.
    ArithmeticOverflow,
    /// A resampling grid/bucket count exceeded the safety cap.
    TooManyPoints { count: u128, limit: usize },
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
            Self::DuplicateTimestamp {
                index,
                timestamp_ms,
            } => write!(
                f,
                "duplicate timestamp {timestamp_ms} at index {index}: timestamps must be \
                 unique; deduplicate explicitly before calling"
            ),
            Self::UnsortedTimestamp {
                index,
                previous_ms,
                current_ms,
            } => write!(
                f,
                "timestamps must be strictly increasing (decrease at index {index}: \
                 {previous_ms} -> {current_ms}); sort explicitly before calling"
            ),
            Self::UnknownOption(option) => write!(
                f,
                "unknown option {option:?}: expected \"\", \"summary\" or \"mean\""
            ),
            Self::UnknownAggregation(option) => write!(
                f,
                "unknown aggregation {option:?}: expected \"mean\", \"sum\", \"min\", \
                 \"max\" or \"count\""
            ),
            Self::InvalidWindow { start_ms, end_ms } => write!(
                f,
                "invalid window [{start_ms}, {end_ms}): start must be before end"
            ),
            Self::InvalidBucketWidth { bucket_ms } => write!(
                f,
                "invalid bucket width {bucket_ms}: bucket_ms must be positive"
            ),
            Self::InvalidStep { step_ms } => {
                write!(f, "invalid grid step {step_ms}: step_ms must be positive")
            }
            Self::InvalidMaxGap { max_gap_ms } => write!(
                f,
                "invalid max_gap_ms {max_gap_ms}: max_gap_ms must not be negative"
            ),
            Self::InvalidRollingWindow { window_ms } => write!(
                f,
                "invalid rolling window {window_ms}: window_ms must be positive"
            ),
            Self::InvalidGapThreshold { threshold_ms } => write!(
                f,
                "invalid gap threshold {threshold_ms}: threshold_ms must not be negative"
            ),
            Self::EmptyWindow { start_ms, end_ms } => write!(
                f,
                "empty window [{start_ms}, {end_ms}): no samples, aggregate is undefined"
            ),
            Self::EmptyBucket {
                index,
                start_ms,
                end_ms,
            } => write!(
                f,
                "empty bucket {index} [{start_ms}, {end_ms}): no samples in bucket"
            ),
            Self::GridPointOutOfRange {
                timestamp_ms,
                first_ms,
                last_ms,
            } => write!(
                f,
                "grid point {timestamp_ms} is outside the observed range \
                 [{first_ms}, {last_ms}]: extrapolation is not supported"
            ),
            Self::GapTooLarge {
                index,
                gap_ms,
                max_gap_ms,
            } => write!(
                f,
                "gap of {gap_ms} ms before index {index} exceeds max_gap_ms \
                 {max_gap_ms}: refusing to interpolate across a large gap"
            ),
            Self::ZeroDivisor => {
                write!(
                    f,
                    "division by zero: aggregate over zero samples is undefined"
                )
            }
            Self::ZeroDuration => {
                write!(f, "zero duration: bracketing timestamps are equal")
            }
            Self::ArithmeticOverflow => {
                write!(f, "arithmetic overflow: result does not fit in i64")
            }
            Self::TooManyPoints { count, limit } => write!(
                f,
                "too many resampled points: {count} requested, limit is {limit}"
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

/// Aggregation selectable through the downsample `&str` argument.
///
/// Unlike the placeholder summary options there is no empty-string
/// default: downsampling must state its aggregation explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Aggregation {
    Mean,
    Sum,
    Min,
    Max,
    Count,
}

/// Parse the downsample aggregation argument (trimmed, case-sensitive).
fn parse_aggregation(aggregation: &str) -> Result<Aggregation, SeriesError> {
    match aggregation.trim() {
        "mean" => Ok(Aggregation::Mean),
        "sum" => Ok(Aggregation::Sum),
        "min" => Ok(Aggregation::Min),
        "max" => Ok(Aggregation::Max),
        "count" => Ok(Aggregation::Count),
        other => Err(SeriesError::UnknownAggregation(other.to_owned())),
    }
}

/// Summary computed internally; never exposed across the boundary.
///
/// Note the legacy naming trap: `end_ms` here is the *last observed
/// sample* (inclusive), not an exclusive window bound. See
/// `docs/data-contract.md`.
#[derive(Debug, PartialEq)]
struct SeriesSummary {
    count: usize,
    start_ms: i64,
    end_ms: i64,
    mean: f64,
    min: f64,
    max: f64,
}

/// A resampled series computed internally; never exposed as a struct.
///
/// The WASM wrappers return only `values`: bucket/grid timestamps are
/// deterministic (bucket `k` starts at `start_ms + k * bucket_ms`,
/// truncated at `end_ms`; grid point `k` is `grid_start_ms + k * step`),
/// so JS callers reconstruct them exactly from the arguments.
#[derive(Debug, PartialEq)]
struct ResampledSeries {
    timestamps_ms: Vec<i64>,
    values: Vec<f64>,
}

/// Require a non-empty, strictly increasing timestamp axis.
///
/// Duplicates and decreases are distinct errors so callers can tell a
/// double-written sample from merely unsorted input. An all-equal axis
/// of length >= 2 therefore fails as a duplicate at index 1. A single
/// timestamp is valid.
fn validate_timestamps(timestamps_ms: &[i64]) -> Result<(), SeriesError> {
    if timestamps_ms.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    for (index, pair) in timestamps_ms.windows(2).enumerate() {
        // `windows(2)` on a non-empty slice only yields full pairs.
        if let [previous, current] = pair {
            let at = index + 1;
            if current == previous {
                return Err(SeriesError::DuplicateTimestamp {
                    index: at,
                    timestamp_ms: *current,
                });
            }
            if current < previous {
                return Err(SeriesError::UnsortedTimestamp {
                    index: at,
                    previous_ms: *previous,
                    current_ms: *current,
                });
            }
        }
    }
    Ok(())
}

/// Require every value to be finite (no NaN / infinities).
///
/// NaN is rejected rather than treated as "missing": missing samples are
/// represented by gaps between timestamps, so a NaN can never silently
/// poison (or be skipped by) an aggregate.
fn validate_values(values: &[f64]) -> Result<(), SeriesError> {
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(SeriesError::NonFiniteValue { index });
        }
    }
    Ok(())
}

/// Canonical series validation, in deterministic order: equal lengths,
/// non-empty, strictly increasing timestamps, finite values.
fn validate_series(timestamps_ms: &[i64], values: &[f64]) -> Result<(), SeriesError> {
    if timestamps_ms.len() != values.len() {
        return Err(SeriesError::LengthMismatch {
            timestamps: timestamps_ms.len(),
            values: values.len(),
        });
    }
    validate_timestamps(timestamps_ms)?;
    validate_values(values)
}

/// Require a half-open window `[start_ms, end_ms)` to be non-empty:
/// `start_ms < end_ms`. An empty (`start == end`) or reversed window is
/// an error everywhere in this contract, never a zero-length result.
fn validate_window(start_ms: i64, end_ms: i64) -> Result<(), SeriesError> {
    if start_ms >= end_ms {
        return Err(SeriesError::InvalidWindow { start_ms, end_ms });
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

/// Divide `sum` by `count`, guarding the divisor explicitly: a zero
/// count is an error (never a division), and a non-finite quotient
/// (possible only from a non-finite sum, which callers reject first)
/// is an error too.
fn mean_from_sum(sum: f64, count: usize) -> Result<f64, SeriesError> {
    if count == 0 {
        return Err(SeriesError::ZeroDivisor);
    }
    if !sum.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let divisor = count as f64;
    let mean = sum / divisor;
    if !mean.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(mean)
}

/// Mean of a non-empty slice of finite values.
fn compute_mean(values: &[f64]) -> Result<f64, SeriesError> {
    let sum = finite_sum(values)?;
    mean_from_sum(sum, values.len())
}

/// Smallest value of a non-empty slice (callers guarantee non-empty and
/// finite; the result is still checked finite before returning).
fn min_value(values: &[f64]) -> Result<f64, SeriesError> {
    let mut iter = values.iter();
    let mut min = *iter.next().ok_or(SeriesError::EmptyInput)?;
    for &value in iter {
        if value < min {
            min = value;
        }
    }
    if !min.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(min)
}

/// Largest value of a non-empty slice (see `min_value`).
fn max_value(values: &[f64]) -> Result<f64, SeriesError> {
    let mut iter = values.iter();
    let mut max = *iter.next().ok_or(SeriesError::EmptyInput)?;
    for &value in iter {
        if value > max {
            max = value;
        }
    }
    if !max.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(max)
}

/// Aggregate a non-empty slice of a validated series over the half-open
/// window `[start_ms, end_ms)` (the bounds are only used for the
/// empty-window error). Pure per window: the result depends only on the
/// samples inside this slice, never on neighbours outside it.
///
/// Only the requested aggregate is computed: `"min"` over
/// `[1e308, 1e308]` succeeds even though the sum would overflow.
fn aggregate_slice(
    values: &[f64],
    aggregation: Aggregation,
    start_ms: i64,
    end_ms: i64,
) -> Result<f64, SeriesError> {
    if values.is_empty() {
        return Err(SeriesError::EmptyWindow { start_ms, end_ms });
    }
    match aggregation {
        Aggregation::Mean => mean_from_sum(finite_sum(values)?, values.len()),
        Aggregation::Sum => finite_sum(values),
        Aggregation::Min => min_value(values),
        Aggregation::Max => max_value(values),
        Aggregation::Count => {
            #[allow(
                clippy::cast_precision_loss,
                reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
            )]
            let count = values.len() as f64;
            if !count.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            Ok(count)
        }
    }
}

/// Indices `[lo, hi)` of samples inside `[start_ms, end_ms)`.
///
/// Requires a validated strictly-increasing axis, so binary search is
/// exact: a sample exactly at `end_ms` falls outside (next window), a
/// sample exactly at `start_ms` falls inside.
fn indices_in_window(timestamps_ms: &[i64], start_ms: i64, end_ms: i64) -> (usize, usize) {
    let lo = timestamps_ms.partition_point(|&timestamp| timestamp < start_ms);
    let hi = timestamps_ms.partition_point(|&timestamp| timestamp < end_ms);
    (lo, hi)
}

/// Number of buckets/grid points partitioning `[start_ms, end_ms)` into
/// steps of `step_ms > 0` (last step may be partial). Computed in
/// `i128` so full-range `i64` bounds cannot overflow; checked against
/// `MAX_RESAMPLED_POINTS` before any allocation.
fn checked_point_count(start_ms: i64, end_ms: i64, step_ms: i64) -> Result<usize, SeriesError> {
    let duration = end_ms as i128 - start_ms as i128;
    let step = step_ms as i128;
    // Callers guarantee start < end and step > 0, so duration > 0 and
    // the `+ step - 1` ceil adjustment cannot overflow i128 for an
    // i64-bounded duration.
    let count = (duration + step - 1) / step;
    if count > MAX_RESAMPLED_POINTS as i128 {
        let reported = u128::try_from(count).map_err(|_| SeriesError::ArithmeticOverflow)?;
        return Err(SeriesError::TooManyPoints {
            count: reported,
            limit: MAX_RESAMPLED_POINTS,
        });
    }
    usize::try_from(count).map_err(|_| SeriesError::ArithmeticOverflow)
}

/// Convert an `i128` epoch-ms value that must lie inside an `i64` range.
fn i64_from_i128(value: i128) -> Result<i64, SeriesError> {
    i64::try_from(value).map_err(|_| SeriesError::ArithmeticOverflow)
}

/// Ratio of two `i128` millisecond differences as `f64`, for the
/// interpolation weight. Values are bounded by the `i64` timestamp
/// range; the quotient is a fraction in `[0, 1]` whenever it is used
/// for interpolation, and the weighted result is checked finite.
#[allow(
    clippy::cast_precision_loss,
    reason = "epoch-ms differences beyond 2^53 lose integer precision but the resulting weight is only used between two finite endpoints and the output is checked finite"
)]
fn ratio_i128(numerator: i128, denominator: i128) -> f64 {
    numerator as f64 / denominator as f64
}

/// Internal placeholder summary over a validated series.
fn compute_summary(timestamps_ms: &[i64], values: &[f64]) -> Result<SeriesSummary, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let mean = compute_mean(values)?;
    let min = min_value(values)?;
    let max = max_value(values)?;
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
/// one. The axis must be non-empty and strictly increasing. Counting is
/// the one aggregate defined over an empty window (result `0`): the
/// series itself may not be empty, but a valid window inside it may
/// contain no samples (e.g. across a large gap).
fn count_in_window(
    timestamps_ms: &[i64],
    start_ms: i64,
    end_ms: i64,
) -> Result<usize, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    validate_window(start_ms, end_ms)?;
    let (lo, hi) = indices_in_window(timestamps_ms, start_ms, end_ms);
    Ok(hi - lo)
}

/// Largest gap between consecutive samples, in milliseconds.
///
/// Empty axis is an error. A single point has no inter-sample interval;
/// by documented convention this returns `0` ("no gap exists"), which
/// callers can distinguish via the sample count. A gap wider than
/// `i64::MAX` is an `ArithmeticOverflow` error, never a wrap.
fn compute_largest_gap_ms(timestamps_ms: &[i64]) -> Result<i64, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    let mut largest: i64 = 0;
    for pair in timestamps_ms.windows(2) {
        if let [previous, current] = pair {
            let gap = current
                .checked_sub(*previous)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            if gap > largest {
                largest = gap;
            }
        }
    }
    Ok(largest)
}

/// Count inter-sample gaps strictly greater than `threshold_ms`.
///
/// A gap exactly equal to the threshold is *not* counted. Single point:
/// `0`. The count itself is not the gap policy for aggregation —
/// gaps never invalidate a series, they only change which samples fall
/// in a window; this diagnostic lets callers quantify them.
fn compute_gap_count_over(timestamps_ms: &[i64], threshold_ms: i64) -> Result<usize, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    if threshold_ms < 0 {
        return Err(SeriesError::InvalidGapThreshold { threshold_ms });
    }
    let threshold = threshold_ms as i128;
    let mut count: usize = 0;
    for pair in timestamps_ms.windows(2) {
        if let [previous, current] = pair {
            let gap = *current as i128 - *previous as i128;
            if gap > threshold {
                count += 1;
            }
        }
    }
    Ok(count)
}

/// Trailing rolling mean per sample: output `i` is the mean of samples
/// in `(t_i - window_ms, t_i]` — lower bound exclusive, anchor sample
/// inclusive (the one window shape that is not `[start, end)`; see the
/// crate docs). The window is time-based, never count-based, so a
/// large gap simply yields a window containing only its anchor.
///
/// Each window is aggregated purely from its own samples (no sliding
/// subtraction), so overflow in any window is an error for the whole
/// call rather than a silently infinite or drifted output. Atomic:
/// either every output is finite or the call errors.
fn compute_rolling_mean(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    if window_ms <= 0 {
        return Err(SeriesError::InvalidRollingWindow { window_ms });
    }
    let mut output = Vec::with_capacity(values.len());
    for index in 0..timestamps_ms.len() {
        let anchor = *timestamps_ms
            .get(index)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        // First sample strictly after `anchor - window_ms`; computed in
        // i128 so an anchor near i64::MIN cannot overflow. Samples
        // exactly `window_ms` before the anchor are excluded.
        let lower_bound = anchor as i128 - window_ms as i128;
        let lo = timestamps_ms.partition_point(|&timestamp| timestamp as i128 <= lower_bound);
        let window_values = values
            .get(lo..=index)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let mean = mean_from_sum(finite_sum(window_values)?, window_values.len())?;
        output.push(mean);
    }
    Ok(output)
}

/// Downsample by aggregating observed samples per half-open bucket.
///
/// Buckets partition `[start_ms, end_ms)` into `[start + k*bucket_ms,
/// start + (k+1)*bucket_ms)` (the last bucket truncated at `end_ms`),
/// each labelled by its start. The bucket origin is the explicit
/// `start_ms` argument — no implicit epoch/first-sample anchoring and
/// no inferred frequency. A sample exactly on a bucket boundary belongs
/// to the bucket starting there.
///
/// Downsampling *only aggregates*: output values are `mean`/`sum`/
/// `min`/`max`/`count` of observed samples, never interpolated. If any
/// bucket in range is empty (across a large gap, or outside the data
/// span) the whole call errors with `EmptyBucket` instead of emitting
/// a NaN or an invented value: output is all-or-nothing.
fn compute_downsample(
    timestamps_ms: &[i64],
    values: &[f64],
    start_ms: i64,
    end_ms: i64,
    bucket_ms: i64,
    aggregation: &str,
) -> Result<ResampledSeries, SeriesError> {
    // Deterministic order: series structure, then scalar parameters
    // (window, bucket width, aggregation string), then computation.
    validate_series(timestamps_ms, values)?;
    validate_window(start_ms, end_ms)?;
    if bucket_ms <= 0 {
        return Err(SeriesError::InvalidBucketWidth { bucket_ms });
    }
    let aggregation = parse_aggregation(aggregation)?;
    let bucket_count = checked_point_count(start_ms, end_ms, bucket_ms)?;
    let mut bucket_starts = Vec::with_capacity(bucket_count);
    let mut bucket_values = Vec::with_capacity(bucket_count);
    for index in 0..bucket_count {
        let offset = i128::try_from(index).map_err(|_| SeriesError::ArithmeticOverflow)?;
        let bucket_start_128 = start_ms as i128 + offset * bucket_ms as i128;
        let bucket_end_128 = (bucket_start_128 + bucket_ms as i128).min(end_ms as i128);
        let bucket_start = i64_from_i128(bucket_start_128)?;
        let bucket_end = i64_from_i128(bucket_end_128)?;
        let (lo, hi) = indices_in_window(timestamps_ms, bucket_start, bucket_end);
        if lo == hi {
            return Err(SeriesError::EmptyBucket {
                index,
                start_ms: bucket_start,
                end_ms: bucket_end,
            });
        }
        let bucket_values_slice = values.get(lo..hi).ok_or(SeriesError::ArithmeticOverflow)?;
        let value = aggregate_slice(bucket_values_slice, aggregation, bucket_start, bucket_end)?;
        bucket_starts.push(bucket_start);
        bucket_values.push(value);
    }
    Ok(ResampledSeries {
        timestamps_ms: bucket_starts,
        values: bucket_values,
    })
}

/// Upsample by explicit linear interpolation onto a half-open grid.
///
/// This is the *only* interpolating operation in the crate, and calling
/// it is the explicit request: no other function invents samples.
/// Grid points are `grid_start_ms + k * grid_step_ms < grid_end_ms`.
///
/// Rules (all-or-nothing, no partial output on error):
///
/// * No extrapolation: any grid point outside `[first, last]` errors.
/// * A grid point exactly on a sample returns the observed value.
/// * Between samples, linear interpolation with weight
///   `(t - t0) / (t1 - t0)`; the zero-duration case is guarded even
///   though validated timestamps make it unreachable. The weighted form
///   `v0*(1-w) + v1*w` is used so opposite-sign extremes such as
///   `[-1e308, 1e308]` interpolate to a finite midpoint instead of
///   overflowing an intermediate difference.
/// * A bracketing gap larger than `max_gap_ms` errors instead of
///   bridging a large gap the caller did not explicitly allow
///   (`max_gap_ms = 0` therefore only permits grid points that land
///   exactly on samples).
/// * A single-point series can only serve a grid containing exactly
///   that point (see the half-open grid rule above).
fn compute_upsample_linear(
    timestamps_ms: &[i64],
    values: &[f64],
    grid_start_ms: i64,
    grid_end_ms: i64,
    grid_step_ms: i64,
    max_gap_ms: i64,
) -> Result<ResampledSeries, SeriesError> {
    validate_series(timestamps_ms, values)?;
    validate_window(grid_start_ms, grid_end_ms)?;
    if grid_step_ms <= 0 {
        return Err(SeriesError::InvalidStep {
            step_ms: grid_step_ms,
        });
    }
    if max_gap_ms < 0 {
        return Err(SeriesError::InvalidMaxGap { max_gap_ms });
    }
    let point_count = checked_point_count(grid_start_ms, grid_end_ms, grid_step_ms)?;
    let first_ms = *timestamps_ms.first().ok_or(SeriesError::EmptyInput)?;
    let last_ms = *timestamps_ms.last().ok_or(SeriesError::EmptyInput)?;
    let mut grid = Vec::with_capacity(point_count);
    let mut interpolated = Vec::with_capacity(point_count);
    for index in 0..point_count {
        let offset = i128::try_from(index).map_err(|_| SeriesError::ArithmeticOverflow)?;
        let point_128 = grid_start_ms as i128 + offset * grid_step_ms as i128;
        let point_ms = i64_from_i128(point_128)?;
        if point_ms < first_ms || point_ms > last_ms {
            return Err(SeriesError::GridPointOutOfRange {
                timestamp_ms: point_ms,
                first_ms,
                last_ms,
            });
        }
        // First sample at or after the grid point.
        let pos = timestamps_ms.partition_point(|&timestamp| timestamp < point_ms);
        let value = match timestamps_ms.get(pos) {
            Some(&sample_ms) if sample_ms == point_ms => {
                *values.get(pos).ok_or(SeriesError::ArithmeticOverflow)?
            }
            _ => {
                let prev_index = pos.checked_sub(1).ok_or(SeriesError::ArithmeticOverflow)?;
                let t0 = *timestamps_ms
                    .get(prev_index)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let t1 = *timestamps_ms
                    .get(pos)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let v0 = *values
                    .get(prev_index)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let v1 = *values.get(pos).ok_or(SeriesError::ArithmeticOverflow)?;
                let gap = t1 as i128 - t0 as i128;
                if gap == 0 {
                    return Err(SeriesError::ZeroDuration);
                }
                if gap > max_gap_ms as i128 {
                    return Err(SeriesError::GapTooLarge {
                        index: pos,
                        gap_ms: gap,
                        max_gap_ms,
                    });
                }
                if v0 == v1 {
                    v0
                } else {
                    let weight = ratio_i128(point_ms as i128 - t0 as i128, gap);
                    let midpoint = v0 * (1.0 - weight) + v1 * weight;
                    if !midpoint.is_finite() {
                        return Err(SeriesError::NonFiniteResult);
                    }
                    midpoint
                }
            }
        };
        if !value.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        grid.push(point_ms);
        interpolated.push(value);
    }
    Ok(ResampledSeries {
        timestamps_ms: grid,
        values: interpolated,
    })
}

/// Return the crate version (`CARGO_PKG_VERSION`).
///
/// Exported alongside the time-series functions to prove the
/// WebAssembly build pipeline.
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
/// Note `end_ms` in the full summary is the last observed sample
/// (inclusive), not an exclusive window bound.
#[wasm_bindgen]
pub fn placeholder_summary(
    timestamps_ms: &[i64],
    values: &[f64],
    options: &str,
) -> Result<String, JsValue> {
    // Series validation before option parsing (contract order, §3).
    let summary = compute_summary(timestamps_ms, values).map_err(to_js_value)?;
    let mode = parse_summary_mode(options).map_err(to_js_value)?;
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

/// Largest gap between consecutive timestamps, in UTC epoch milliseconds.
///
/// JS input: `timestamps_ms: BigInt64Array | bigint[]`. Returns `0` for
/// a single-point series (no inter-sample interval exists), errors for
/// an empty/duplicate/unsorted axis, and errors if the largest gap
/// does not fit in `i64`.
#[wasm_bindgen]
pub fn largest_gap_ms(timestamps_ms: &[i64]) -> Result<i64, JsValue> {
    compute_largest_gap_ms(timestamps_ms).map_err(to_js_value)
}

/// Count inter-sample gaps strictly greater than `threshold_ms`.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]` and scalar
/// `threshold_ms: bigint` (must be >= 0). Gaps equal to the threshold
/// are not counted. A single-point series has `0` such gaps.
#[wasm_bindgen]
pub fn count_gaps_over_ms(timestamps_ms: &[i64], threshold_ms: i64) -> Result<u32, JsValue> {
    let count = compute_gap_count_over(timestamps_ms, threshold_ms).map_err(to_js_value)?;
    u32::try_from(count).map_err(|_| to_js_value(SeriesError::CountOutOfRange { count }))
}

/// Trailing rolling mean aligned with the input timestamps.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]`,
/// `values: Float64Array | number[]`, `window_ms: bigint` (must be
/// > 0). Output `i` is the mean over `(t_i - window_ms, t_i]`; the
/// output array has the same length as the input. Errors for an
/// invalid series, a non-positive window, or a window sum that
/// overflows to a non-finite result.
#[wasm_bindgen]
pub fn rolling_mean_series(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, JsValue> {
    compute_rolling_mean(timestamps_ms, values, window_ms).map_err(to_js_value)
}

/// Downsample by aggregating per half-open bucket `[start, end)`.
///
/// JS inputs: `timestamps_ms: BigInt64Array | bigint[]`,
/// `values: Float64Array | number[]`, scalar `start_ms`/`end_ms`/
/// `bucket_ms: bigint` (`bucket_ms > 0`), and `aggregation: string`
/// (trimmed, case-sensitive, no empty default: `"mean"`, `"sum"`,
/// `"min"`, `"max"` or `"count"`). Returns one aggregate per bucket in
/// bucket order; bucket `k` covers `[start_ms + k*bucket_ms,
/// min(start_ms + (k+1)*bucket_ms, end_ms))` and is labelled by its
/// start. Errors if any bucket in range is empty — downsampling never
/// interpolates and never emits NaN or invented values.
#[wasm_bindgen]
pub fn downsample_series(
    timestamps_ms: &[i64],
    values: &[f64],
    start_ms: i64,
    end_ms: i64,
    bucket_ms: i64,
    aggregation: &str,
) -> Result<Vec<f64>, JsValue> {
    let resampled = compute_downsample(
        timestamps_ms,
        values,
        start_ms,
        end_ms,
        bucket_ms,
        aggregation,
    )
    .map_err(to_js_value)?;
    Ok(resampled.values)
}

/// Upsample by explicit linear interpolation onto a half-open grid.
///
/// Calling this function is the explicit request to interpolate; no
/// other export invents samples. JS inputs: as `downsample_series`,
/// plus `grid_step_ms: bigint` (> 0) and `max_gap_ms: bigint` (>= 0).
/// Grid points are `grid_start_ms + k*grid_step_ms < grid_end_ms`.
/// Errors (with no partial output) for grid points outside the
/// observed range (no extrapolation), for a bracketing gap larger
/// than `max_gap_ms`, or for any invalid series/parameter.
#[wasm_bindgen]
pub fn upsample_series_linear(
    timestamps_ms: &[i64],
    values: &[f64],
    grid_start_ms: i64,
    grid_end_ms: i64,
    grid_step_ms: i64,
    max_gap_ms: i64,
) -> Result<Vec<f64>, JsValue> {
    let resampled = compute_upsample_linear(
        timestamps_ms,
        values,
        grid_start_ms,
        grid_end_ms,
        grid_step_ms,
        max_gap_ms,
    )
    .map_err(to_js_value)?;
    Ok(resampled.values)
}

#[cfg(test)]
mod golden_tests;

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
    fn parse_aggregation_is_explicit_and_case_sensitive() {
        assert_eq!(parse_aggregation(" mean "), Ok(Aggregation::Mean));
        assert_eq!(parse_aggregation("sum"), Ok(Aggregation::Sum));
        assert_eq!(parse_aggregation("min"), Ok(Aggregation::Min));
        assert_eq!(parse_aggregation("max"), Ok(Aggregation::Max));
        assert_eq!(parse_aggregation("count"), Ok(Aggregation::Count));
        // No empty-string default, and no case folding.
        assert_eq!(
            parse_aggregation(""),
            Err(SeriesError::UnknownAggregation(String::new()))
        );
        assert_eq!(
            parse_aggregation("Mean"),
            Err(SeriesError::UnknownAggregation("Mean".to_owned()))
        );
        assert_eq!(
            parse_aggregation("median"),
            Err(SeriesError::UnknownAggregation("median".to_owned()))
        );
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
    fn pre_epoch_timestamps_are_valid_epoch_ms() {
        // Negative epoch-ms (before 1970-01-01T00:00:00Z) is still a
        // valid strictly increasing axis.
        let summary = compute_summary(&[-2_000, -1_000], &[2.0, 4.0]).unwrap();
        assert_eq!(summary.start_ms, -2_000);
        assert_eq!(summary.mean, 3.0);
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
        // Length mismatch wins over emptiness (deterministic order).
        assert_eq!(
            compute_summary(&[], &[1.0]),
            Err(SeriesError::LengthMismatch {
                timestamps: 0,
                values: 1,
            })
        );
    }

    #[test]
    fn duplicate_and_unsorted_timestamps_are_distinct_errors() {
        // Duplicate timestamp.
        assert_eq!(
            compute_summary(&[1_000, 1_000], &[1.0, 2.0]),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 1_000,
            })
        );
        // All-equal timestamps are duplicates from index 1 on.
        assert_eq!(
            compute_summary(&[7, 7, 7], &[1.0, 2.0, 3.0]),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 7,
            })
        );
        // Going backwards.
        assert_eq!(
            compute_summary(&[2_000, 1_000], &[1.0, 2.0]),
            Err(SeriesError::UnsortedTimestamp {
                index: 1,
                previous_ms: 2_000,
                current_ms: 1_000,
            })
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
    fn mean_from_sum_guards_division_by_zero() {
        assert_eq!(mean_from_sum(10.0, 0), Err(SeriesError::ZeroDivisor));
        assert_eq!(mean_from_sum(10.0, 4), Ok(2.5));
        assert_eq!(
            mean_from_sum(f64::INFINITY, 4),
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
        // Window after the last sample (but still start < end) is zero:
        // counting over an empty window of a valid series is defined.
        assert_eq!(count_in_window(&timestamps, 4_000, 5_000), Ok(0));
        // Start inclusive: a window starting exactly at a sample counts it.
        assert_eq!(count_in_window(&timestamps, 2_000, 2_001), Ok(1));
    }

    #[test]
    fn count_in_window_rejects_invalid_inputs() {
        assert_eq!(count_in_window(&[], 0, 1), Err(SeriesError::EmptyInput));
        assert_eq!(
            count_in_window(&[1, 1], 0, 2),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 1,
            })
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
    fn largest_gap_reports_intervals_and_single_point_zero() {
        assert_eq!(compute_largest_gap_ms(&[]), Err(SeriesError::EmptyInput));
        assert_eq!(compute_largest_gap_ms(&[42]), Ok(0));
        assert_eq!(compute_largest_gap_ms(&[0, 1_000, 5_000]), Ok(4_000));
        // Large gaps are reported, not errors and not filled.
        assert_eq!(
            compute_largest_gap_ms(&[0, 1_000, 1_000_000_000]),
            Ok(999_999_000)
        );
        assert_eq!(
            compute_largest_gap_ms(&[1, 1]),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 1,
            })
        );
        // A gap wider than i64::MAX cannot be represented: checked error.
        assert_eq!(
            compute_largest_gap_ms(&[i64::MIN, i64::MAX]),
            Err(SeriesError::ArithmeticOverflow)
        );
    }

    #[test]
    fn gap_count_over_threshold_is_strict() {
        assert_eq!(compute_gap_count_over(&[42], 0), Ok(0));
        // Gaps are 1000 and 4000; threshold 1000 counts only the 4000 one
        // (strictly greater), threshold 4000 counts none.
        assert_eq!(compute_gap_count_over(&[0, 1_000, 5_000], 1_000), Ok(1));
        assert_eq!(compute_gap_count_over(&[0, 1_000, 5_000], 4_000), Ok(0));
        assert_eq!(compute_gap_count_over(&[0, 1_000, 5_000], 0), Ok(2));
        assert_eq!(
            compute_gap_count_over(&[0, 1_000], -1),
            Err(SeriesError::InvalidGapThreshold { threshold_ms: -1 })
        );
        assert_eq!(compute_gap_count_over(&[], 0), Err(SeriesError::EmptyInput));
    }

    #[test]
    fn rolling_mean_trailing_window_excludes_exact_lower_bound() {
        let timestamps = [0, 1_000, 2_000, 3_000];
        let values = [1.0, 2.0, 3.0, 4.0];
        // Window (t-2000, t]: at t=2000 the sample at 0 is exactly
        // window_ms away and excluded -> (2+3)/2; at t=1000 both fit.
        assert_eq!(
            compute_rolling_mean(&timestamps, &values, 2_000),
            Ok(vec![1.0, 1.5, 2.5, 3.5])
        );
        // A window covering everything so far.
        assert_eq!(
            compute_rolling_mean(&timestamps, &values, 10_000),
            Ok(vec![1.0, 1.5, 2.0, 2.5])
        );
    }

    #[test]
    fn rolling_mean_single_point_large_gap_and_failures() {
        assert_eq!(compute_rolling_mean(&[5], &[42.0], 1_000), Ok(vec![42.0]));
        // Across a large gap the window holds only its anchor sample:
        // nothing is filled or carried across the gap.
        assert_eq!(
            compute_rolling_mean(&[0, 100_000], &[10.0, 20.0], 1_000),
            Ok(vec![10.0, 20.0])
        );
        assert_eq!(
            compute_rolling_mean(&[0], &[1.0], 0),
            Err(SeriesError::InvalidRollingWindow { window_ms: 0 })
        );
        assert_eq!(
            compute_rolling_mean(&[0], &[1.0], -5),
            Err(SeriesError::InvalidRollingWindow { window_ms: -5 })
        );
        assert_eq!(
            compute_rolling_mean(&[], &[], 1_000),
            Err(SeriesError::EmptyInput)
        );
        assert_eq!(
            compute_rolling_mean(&[0, 1], &[1.0e308, 1.0e308], 10),
            Err(SeriesError::NonFiniteResult)
        );
        assert_eq!(
            compute_rolling_mean(&[0, 0], &[1.0, 2.0], 10),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0,
            })
        );
    }

    #[test]
    fn downsample_aggregates_per_half_open_bucket() {
        let timestamps = [0, 500, 1_000, 1_500, 2_000];
        let values = [1.0, 3.0, 10.0, 20.0, 100.0];
        // Buckets [0,1000), [1000,2000), [2000,3000): the boundary sample
        // at 1000 starts the second bucket, not the first.
        let mean = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "mean").unwrap();
        assert_eq!(mean.timestamps_ms, vec![0, 1_000, 2_000]);
        assert_eq!(mean.values, vec![2.0, 15.0, 100.0]);
        let sum = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "sum").unwrap();
        assert_eq!(sum.values, vec![4.0, 30.0, 100.0]);
        let min = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "min").unwrap();
        assert_eq!(min.values, vec![1.0, 10.0, 100.0]);
        let max = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "max").unwrap();
        assert_eq!(max.values, vec![3.0, 20.0, 100.0]);
        let count = compute_downsample(&timestamps, &values, 0, 3_000, 1_000, "count").unwrap();
        assert_eq!(count.values, vec![2.0, 2.0, 1.0]);
    }

    #[test]
    fn downsample_partial_last_bucket_and_single_point() {
        // [2000, 2500) is a partial final bucket holding the 2100 sample.
        let result = compute_downsample(
            &[0, 1_500, 2_100],
            &[2.0, 4.0, 8.0],
            0,
            2_500,
            1_000,
            "mean",
        )
        .unwrap();
        assert_eq!(result.timestamps_ms, vec![0, 1_000, 2_000]);
        assert_eq!(result.values, vec![2.0, 4.0, 8.0]);
        // Single point lands in exactly one bucket.
        let single = compute_downsample(&[1_700], &[42.0], 1_000, 2_000, 1_000, "mean").unwrap();
        assert_eq!(single.timestamps_ms, vec![1_000]);
        assert_eq!(single.values, vec![42.0]);
    }

    #[test]
    fn downsample_empty_bucket_is_atomic_error_not_nan() {
        // Bucket [1000, 2000) is empty across the gap: whole call fails,
        // naming the bucket, instead of emitting NaN for it.
        assert_eq!(
            compute_downsample(&[0, 3_000], &[1.0, 4.0], 0, 4_000, 1_000, "mean"),
            Err(SeriesError::EmptyBucket {
                index: 1,
                start_ms: 1_000,
                end_ms: 2_000,
            })
        );
        // A range extending beyond the data hits empty buckets too.
        assert_eq!(
            compute_downsample(&[0], &[1.0], 0, 2_000, 1_000, "count"),
            Err(SeriesError::EmptyBucket {
                index: 1,
                start_ms: 1_000,
                end_ms: 2_000,
            })
        );
    }

    #[test]
    fn downsample_rejects_invalid_parameters() {
        let timestamps = [0, 1_000];
        let values = [1.0, 2.0];
        assert_eq!(
            compute_downsample(&timestamps, &values, 1_000, 1_000, 1_000, "mean"),
            Err(SeriesError::InvalidWindow {
                start_ms: 1_000,
                end_ms: 1_000,
            })
        );
        assert_eq!(
            compute_downsample(&timestamps, &values, 0, 2_000, 0, "mean"),
            Err(SeriesError::InvalidBucketWidth { bucket_ms: 0 })
        );
        assert_eq!(
            compute_downsample(&timestamps, &values, 0, 2_000, -1, "mean"),
            Err(SeriesError::InvalidBucketWidth { bucket_ms: -1 })
        );
        assert_eq!(
            compute_downsample(&[], &[], 0, 1_000, 500, "mean"),
            Err(SeriesError::EmptyInput)
        );
        // Validation order: series structure beats an unknown aggregation.
        assert_eq!(
            compute_downsample(&[], &[], 0, 1_000, 500, "median"),
            Err(SeriesError::EmptyInput)
        );
        assert_eq!(
            compute_downsample(&timestamps, &values, 0, 2_000, 1_000, "median"),
            Err(SeriesError::UnknownAggregation("median".to_owned()))
        );
        // Overflowing sum errors for mean/sum, but "min" only needs the
        // (finite) extremum, so it succeeds on the same bucket.
        assert_eq!(
            compute_downsample(&[0, 1], &[1.0e308, 1.0e308], 0, 2, 2, "sum"),
            Err(SeriesError::NonFiniteResult)
        );
        assert_eq!(
            compute_downsample(&[0, 1], &[1.0e308, 1.0e308], 0, 2, 2, "min").map(|r| r.values),
            Ok(vec![1.0e308])
        );
        // An absurd bucket count is rejected before any allocation.
        assert_eq!(
            compute_downsample(&[0], &[1.0], 0, 2_000_000, 1, "mean"),
            Err(SeriesError::TooManyPoints {
                count: 2_000_000,
                limit: MAX_RESAMPLED_POINTS,
            })
        );
    }

    #[test]
    fn upsample_interpolates_only_between_samples() {
        let timestamps = [0, 2_000];
        let values = [0.0, 4.0];
        let result = compute_upsample_linear(&timestamps, &values, 0, 2_001, 500, 2_000).unwrap();
        assert_eq!(result.timestamps_ms, vec![0, 500, 1_000, 1_500, 2_000]);
        assert_eq!(result.values, vec![0.0, 1.0, 2.0, 3.0, 4.0]);
        // Grid points exactly on samples return observed values.
        let exact = compute_upsample_linear(&timestamps, &values, 0, 2_001, 2_000, 0).unwrap();
        assert_eq!(exact.values, vec![0.0, 4.0]);
    }

    #[test]
    fn upsample_never_extrapolates_and_never_bridges_large_gaps() {
        let timestamps = [1_000, 3_000];
        let values = [1.0, 3.0];
        // Before the first sample.
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 0, 2_000, 500, 5_000),
            Err(SeriesError::GridPointOutOfRange {
                timestamp_ms: 0,
                first_ms: 1_000,
                last_ms: 3_000,
            })
        );
        // After the last sample: grid points above 3000 (3500 here)
        // would be extrapolation. Note 3000 itself is a valid grid
        // point because the grid end is exclusive.
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 1_000, 4_000, 500, 5_000),
            Err(SeriesError::GridPointOutOfRange {
                timestamp_ms: 3_500,
                first_ms: 1_000,
                last_ms: 3_000,
            })
        );
    }

    #[test]
    fn upsample_gap_gate_and_single_point() {
        let timestamps = [0, 10_000];
        let values = [0.0, 10.0];
        // Midpoint would bridge a 10_000 ms gap the caller capped at 9_999.
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 0, 10_001, 5_000, 9_999),
            Err(SeriesError::GapTooLarge {
                index: 1,
                gap_ms: 10_000,
                max_gap_ms: 9_999,
            })
        );
        // Explicitly allowing the full gap interpolates the midpoint.
        let allowed =
            compute_upsample_linear(&timestamps, &values, 0, 10_001, 5_000, 10_000).unwrap();
        assert_eq!(allowed.values, vec![0.0, 5.0, 10.0]);
        // Single point: a grid containing exactly that point works
        // (the next grid point is the exclusive end, so not included).
        let single = compute_upsample_linear(&[1_700], &[42.0], 1_700, 2_700, 1_000, 0).unwrap();
        assert_eq!(single.values, vec![42.0]);
        // Any other grid point would be extrapolation.
        assert!(compute_upsample_linear(&[1_700], &[42.0], 1_700, 2_701, 1_000, 0).is_err());
    }

    #[test]
    fn upsample_opposite_extremes_stay_finite() {
        // Weighted interpolation: midpoint of -1e308 and 1e308 is 0.
        let result =
            compute_upsample_linear(&[0, 2_000], &[-1.0e308, 1.0e308], 0, 2_001, 1_000, 2_000)
                .unwrap();
        assert_eq!(result.values, vec![-1.0e308, 0.0, 1.0e308]);
        assert!(result.values.iter().all(|v| v.is_finite()));
        // Constant interval returns the constant exactly.
        let constant =
            compute_upsample_linear(&[0, 2_000], &[7.5, 7.5], 0, 2_001, 1_000, 2_000).unwrap();
        assert_eq!(constant.values, vec![7.5, 7.5, 7.5]);
    }

    #[test]
    fn upsample_rejects_invalid_parameters() {
        let timestamps = [0, 1_000];
        let values = [1.0, 2.0];
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 0, 1_000, 0, 1_000),
            Err(SeriesError::InvalidStep { step_ms: 0 })
        );
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 0, 1_000, -1, 1_000),
            Err(SeriesError::InvalidStep { step_ms: -1 })
        );
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 0, 1_000, 500, -1),
            Err(SeriesError::InvalidMaxGap { max_gap_ms: -1 })
        );
        assert_eq!(
            compute_upsample_linear(&timestamps, &values, 1_000, 1_000, 500, 1_000),
            Err(SeriesError::InvalidWindow {
                start_ms: 1_000,
                end_ms: 1_000,
            })
        );
        assert_eq!(
            compute_upsample_linear(&[], &[], 0, 1_000, 500, 1_000),
            Err(SeriesError::EmptyInput)
        );
        assert_eq!(
            compute_upsample_linear(&[0, 0], &[1.0, 2.0], 0, 1, 1, 1_000),
            Err(SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0,
            })
        );
        assert_eq!(
            compute_upsample_linear(&[0], &[1.0], 0, 2_000_000, 1, 0),
            Err(SeriesError::TooManyPoints {
                count: 2_000_000,
                limit: MAX_RESAMPLED_POINTS,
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
        assert!(SeriesError::DuplicateTimestamp {
            index: 1,
            timestamp_ms: 9,
        }
        .to_string()
        .contains("duplicate timestamp 9"));
        assert!(SeriesError::UnsortedTimestamp {
            index: 2,
            previous_ms: 9,
            current_ms: 1,
        }
        .to_string()
        .contains("9 -> 1"));
        assert!(SeriesError::EmptyBucket {
            index: 3,
            start_ms: 10,
            end_ms: 20,
        }
        .to_string()
        .contains("empty bucket 3 [10, 20)"));
        assert!(SeriesError::UnknownAggregation("median".to_owned())
            .to_string()
            .contains("\"median\""));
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

    #[wasm_bindgen_test]
    fn data_contract_exports_end_to_end() {
        let timestamps = [0_i64, 1_000, 2_000, 10_000];
        let values = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(largest_gap_ms(&timestamps), Ok(8_000));
        assert_eq!(count_gaps_over_ms(&timestamps, 1_000), Ok(1));
        assert_eq!(
            rolling_mean_series(&timestamps, &values, 2_000),
            Ok(vec![1.0, 1.5, 2.5, 4.0])
        );
        // Buckets [0,1000), [1000,2000), [2000,3000) over the dense part.
        assert_eq!(
            downsample_series(&timestamps, &values, 0, 3_000, 1_000, "mean"),
            Ok(vec![1.0, 2.0, 3.0])
        );
        // Explicit interpolation between the first two samples only.
        assert_eq!(
            upsample_series_linear(&[0, 2_000], &[0.0, 4.0], 0, 2_001, 1_000, 2_000),
            Ok(vec![0.0, 2.0, 4.0])
        );
    }

    #[wasm_bindgen_test]
    fn data_contract_errors_are_returned_not_panics() {
        let timestamps = [0_i64, 1_000, 3_000];
        let values = [1.0, 2.0, 4.0];
        for error in [
            largest_gap_ms(&[]).unwrap_err(),
            largest_gap_ms(&[1, 1]).unwrap_err(),
            count_gaps_over_ms(&timestamps, -1).unwrap_err(),
            rolling_mean_series(&timestamps, &values, 0).unwrap_err(),
            // Empty bucket [1000, 2000) is inside this range? No:
            // samples at 1000 fill it; use a range with an empty bucket.
            downsample_series(&[0, 3_000], &[1.0, 4.0], 0, 4_000, 1_000, "mean").unwrap_err(),
            downsample_series(&timestamps, &values, 0, 3_000, 1_000, "").unwrap_err(),
            downsample_series(&timestamps, &values, 0, 3_000, 0, "mean").unwrap_err(),
            // Extrapolation before the first sample.
            upsample_series_linear(&timestamps, &values, -1_000, 1_000, 500, 5_000).unwrap_err(),
            // Bridging the 2000 ms gap with max_gap_ms = 1000.
            upsample_series_linear(&timestamps, &values, 1_000, 3_001, 1_000, 1_000).unwrap_err(),
        ] {
            assert!(error.as_string().is_some(), "error should be a message");
        }
    }
}
