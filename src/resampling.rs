//! Basic series operations over the validated axis: summary counts,
//! window/gap queries, the trailing rolling mean, and up/downsampling
//! (aggregate per bucket / interpolate only between samples).

use crate::error::SeriesError;
use crate::limits::{MAX_RESAMPLED_POINTS, MAX_ROLLING_WINDOW_SAMPLES};
use crate::validation::{
    checked_work, compute_mean, finite_sum, max_value, mean_from_sum, min_value, parse_aggregation,
    validate_series, validate_timestamps, validate_window, Aggregation,
};

/// Summary computed internally; never exposed across the boundary.
///
/// Note the legacy naming trap: `end_ms` here is the *last observed
/// sample* (inclusive), not an exclusive window bound. See
/// `docs/data-contract.md`.
#[derive(Debug, PartialEq)]
pub(crate) struct SeriesSummary {
    pub(crate) count: usize,
    pub(crate) start_ms: i64,
    pub(crate) end_ms: i64,
    pub(crate) mean: f64,
    pub(crate) min: f64,
    pub(crate) max: f64,
}

/// A resampled series computed internally; never exposed as a struct.
///
/// The WASM wrappers return only `values`: bucket/grid timestamps are
/// deterministic (bucket `k` starts at `start_ms + k * bucket_ms`,
/// truncated at `end_ms`; grid point `k` is `grid_start_ms + k * step`),
/// so JS callers reconstruct them exactly from the arguments.
#[derive(Debug, PartialEq)]
pub(crate) struct ResampledSeries {
    pub(crate) timestamps_ms: Vec<i64>,
    pub(crate) values: Vec<f64>,
}

/// Aggregate a non-empty slice of a validated series over the half-open
/// window `[start_ms, end_ms)` (the bounds are only used for the
/// empty-window error). Pure per window: the result depends only on the
/// samples inside this slice, never on neighbours outside it.
///
/// Only the requested aggregate is computed: `"min"` over
/// `[1e308, 1e308]` succeeds even though the sum would overflow.
pub(crate) fn aggregate_slice(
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
pub(crate) fn indices_in_window(
    timestamps_ms: &[i64],
    start_ms: i64,
    end_ms: i64,
) -> (usize, usize) {
    let lo = timestamps_ms.partition_point(|&timestamp| timestamp < start_ms);
    let hi = timestamps_ms.partition_point(|&timestamp| timestamp < end_ms);
    (lo, hi)
}

/// Number of buckets/grid points partitioning `[start_ms, end_ms)` into
/// steps of `step_ms > 0` (last step may be partial). Computed in
/// `i128` so full-range `i64` bounds cannot overflow; checked against
/// `MAX_RESAMPLED_POINTS` before any allocation.
pub(crate) fn checked_point_count(
    start_ms: i64,
    end_ms: i64,
    step_ms: i64,
) -> Result<usize, SeriesError> {
    let duration = i128::from(end_ms) - i128::from(start_ms);
    let step = i128::from(step_ms);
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
pub(crate) fn i64_from_i128(value: i128) -> Result<i64, SeriesError> {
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
pub(crate) fn ratio_i128(numerator: i128, denominator: i128) -> f64 {
    numerator as f64 / denominator as f64
}

/// Internal placeholder summary over a validated series.
pub(crate) fn compute_summary(
    timestamps_ms: &[i64],
    values: &[f64],
) -> Result<SeriesSummary, SeriesError> {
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
pub(crate) fn count_in_window(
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
pub(crate) fn compute_largest_gap_ms(timestamps_ms: &[i64]) -> Result<i64, SeriesError> {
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
pub(crate) fn compute_gap_count_over(
    timestamps_ms: &[i64],
    threshold_ms: i64,
) -> Result<usize, SeriesError> {
    validate_timestamps(timestamps_ms)?;
    if threshold_ms < 0 {
        return Err(SeriesError::InvalidGapThreshold { threshold_ms });
    }
    let threshold = i128::from(threshold_ms);
    let mut count: usize = 0;
    for pair in timestamps_ms.windows(2) {
        if let [previous, current] = pair {
            let gap = i128::from(*current) - i128::from(*previous);
            if gap > threshold {
                count += 1;
            }
        }
    }
    Ok(count)
}

/// Total trailing-window samples over all anchors, `sum_i w_i` for
/// the `(t_i - window_ms, t_i]` windows, computed with an `O(n)`
/// two-pointer scan in `u128` (the lower bound only moves forward
/// on the validated strictly-increasing axis; samples exactly
/// `window_ms` before an anchor are excluded). This is the dominant
/// work term of every trailing rolling export, whose per-window
/// statistics are recomputed from each window's own samples (no
/// sliding subtraction), and the quantity the shared
/// `MAX_ROLLING_WINDOW_SAMPLES` budget bounds.
pub(crate) fn trailing_window_total_samples(timestamps_ms: &[i64], window_ms: i64) -> u128 {
    let window = i128::from(window_ms);
    let mut lo = 0_usize;
    let mut total: u128 = 0;
    for (index, &anchor) in timestamps_ms.iter().enumerate() {
        let lower_bound = i128::from(anchor) - window;
        while lo < index && i128::from(timestamps_ms[lo]) <= lower_bound {
            lo += 1;
        }
        total += (index + 1 - lo) as u128;
    }
    total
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
/// either every output is finite or the call errors. Work budget:
/// the total window samples are pre-scanned in `O(n)` and rejected
/// with `TooMuchWork` above `MAX_ROLLING_WINDOW_SAMPLES` before any
/// window is summed (the scan replaces the per-anchor binary search
/// in the computation loop as well, without changing any window).
pub(crate) fn compute_rolling_mean(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    if window_ms <= 0 {
        return Err(SeriesError::InvalidRollingWindow { window_ms });
    }
    checked_work(
        "rolling_mean_series",
        trailing_window_total_samples(timestamps_ms, window_ms),
        MAX_ROLLING_WINDOW_SAMPLES,
    )?;
    let window = i128::from(window_ms);
    let mut lo = 0_usize;
    let mut output = Vec::with_capacity(values.len());
    for (index, &anchor) in timestamps_ms.iter().enumerate() {
        let lower_bound = i128::from(anchor) - window;
        while lo < index && i128::from(timestamps_ms[lo]) <= lower_bound {
            lo += 1;
        }
        let window_values = values
            .get(lo..index + 1)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        // Values were finite-validated once for the whole series
        // above, so the per-window sum needs no re-validation pass
        // (`finite_sum` would repeat it per window); the sequential
        // summation order and the finite-sum error are unchanged
        // (`mean_from_sum` checks the sum).
        let sum: f64 = window_values.iter().sum();
        let mean = mean_from_sum(sum, window_values.len())?;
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
pub(crate) fn compute_downsample(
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
        let bucket_start_128 = i128::from(start_ms) + offset * i128::from(bucket_ms);
        let bucket_end_128 = (bucket_start_128 + i128::from(bucket_ms)).min(i128::from(end_ms));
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
pub(crate) fn compute_upsample_linear(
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
        let point_128 = i128::from(grid_start_ms) + offset * i128::from(grid_step_ms);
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
                let gap = i128::from(t1) - i128::from(t0);
                if gap == 0 {
                    return Err(SeriesError::ZeroDuration);
                }
                if gap > i128::from(max_gap_ms) {
                    return Err(SeriesError::GapTooLarge {
                        index: pos,
                        gap_ms: gap,
                        max_gap_ms,
                    });
                }
                #[allow(
                    clippy::float_cmp,
                    reason = "exact equality is the flat-segment shortcut: identical bracketing values interpolate to that value at any weight"
                )]
                if v0 == v1 {
                    v0
                } else {
                    let weight = ratio_i128(i128::from(point_ms) - i128::from(t0), gap);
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
