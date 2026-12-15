//! Opt-in explicit missing-data handling (contract §10.5): NaN as a
//! missing-sample marker, explicit imputation, and generalized
//! interpolation kinds. Every pre-existing export keeps its
//! finite-or-error default unchanged; only the functions in this
//! module accept NaN, and `±∞` remains an error everywhere.

use crate::error::SeriesError;
use crate::resampling::{checked_point_count, i64_from_i128, ratio_i128, ResampledSeries};
use crate::validation::{
    parse_imputation_method, parse_interpolation_kind, validate_timestamps, validate_window,
    ImputationMethod, InterpolationKind,
};

/// One observed (non-NaN, finite) sample, retaining its index in the
/// caller's arrays so gap errors name the original position.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ObservedPoint {
    index: usize,
    timestamp_ms: i64,
    value: f64,
}

/// Validate a NaN-as-missing series: equal lengths, non-empty,
/// strictly increasing timestamps (validated before any value, so a
/// duplicate adjacent to a NaN is a `DuplicateTimestamp` error, never
/// a missing sample), then values where NaN is the missing marker
/// and `±∞` is a `NonFiniteValue` error.
fn validate_nan_missing_series(timestamps_ms: &[i64], values: &[f64]) -> Result<(), SeriesError> {
    if timestamps_ms.len() != values.len() {
        return Err(SeriesError::LengthMismatch {
            timestamps: timestamps_ms.len(),
            values: values.len(),
        });
    }
    validate_timestamps(timestamps_ms)?;
    for (index, value) in values.iter().enumerate() {
        if !value.is_nan() && !value.is_finite() {
            return Err(SeriesError::NonFiniteValue { index });
        }
    }
    Ok(())
}

/// The observed points of a validated NaN-as-missing series, in
/// timestamp order (the input order, which validation made strictly
/// increasing).
fn observed_points(
    timestamps_ms: &[i64],
    values: &[f64],
) -> Result<Vec<ObservedPoint>, SeriesError> {
    validate_nan_missing_series(timestamps_ms, values)?;
    let mut observed = Vec::new();
    for (index, (&timestamp_ms, &value)) in timestamps_ms.iter().zip(values).enumerate() {
        if !value.is_nan() {
            observed.push(ObservedPoint {
                index,
                timestamp_ms,
                value,
            });
        }
    }
    Ok(observed)
}

/// Impute missing (NaN) samples in place on the caller's axis: the
/// output has the same length and timestamps as the input.
///
/// Per method (contract §10.5): `forward_fill` takes the last
/// observed value and errors on a leading missing run;
/// `back_fill` takes the next observed value and errors on a
/// trailing run; `zero_fill` takes `0.0` and is defined even for an
/// all-missing series. An all-missing series errors under
/// forward/back-fill at the first index in the scan direction.
pub(crate) fn compute_impute(
    timestamps_ms: &[i64],
    values: &[f64],
    method_text: &str,
) -> Result<Vec<f64>, SeriesError> {
    validate_nan_missing_series(timestamps_ms, values)?;
    let method = parse_imputation_method(method_text)?;
    match method {
        ImputationMethod::Zero => Ok(values
            .iter()
            .map(|&value| if value.is_nan() { 0.0 } else { value })
            .collect()),
        ImputationMethod::Forward => {
            let mut output = Vec::with_capacity(values.len());
            let mut last_observed: Option<f64> = None;
            for (index, &value) in values.iter().enumerate() {
                if value.is_nan() {
                    match last_observed {
                        Some(fill) => output.push(fill),
                        None => return Err(SeriesError::UnfillableMissing { index }),
                    }
                } else {
                    last_observed = Some(value);
                    output.push(value);
                }
            }
            Ok(output)
        }
        ImputationMethod::Back => {
            let mut output = vec![0.0_f64; values.len()];
            let mut next_observed: Option<f64> = None;
            for (index, &value) in values.iter().enumerate().rev() {
                if value.is_nan() {
                    match next_observed {
                        Some(fill) => output[index] = fill,
                        None => return Err(SeriesError::UnfillableMissing { index }),
                    }
                } else {
                    next_observed = Some(value);
                    output[index] = value;
                }
            }
            Ok(output)
        }
    }
}

/// Millisecond span between two timestamps as `f64` (the spline works
/// on differences only, never absolute epoch-ms).
#[allow(
    clippy::cast_precision_loss,
    reason = "spans beyond 2^53 ms lose integer precision but only feed interval weights, and every output is checked finite"
)]
fn span_f64(earlier_ms: i64, later_ms: i64) -> f64 {
    (i128::from(later_ms) - i128::from(earlier_ms)) as f64
}

/// Second derivatives (`M_i`) of the not-a-knot cubic spline through
/// the observed points: `SciPy` `CubicSpline`'s default boundary
/// condition. Two points give the straight line (`M = 0`); three
/// points give the single parabola through them (constant `M`).
/// Four or more points solve the interior moment system with the
/// not-a-knot end conditions eliminated into a tridiagonal system
/// (Thomas algorithm); a zero pivot is a `SingularDesign` error and
/// a non-finite moment a `NonFiniteResult` error.
fn cubic_spline_moments(observed: &[ObservedPoint]) -> Result<Vec<f64>, SeriesError> {
    let count = observed.len();
    let spans: Vec<f64> = observed
        .windows(2)
        .map(|pair| match pair {
            [earlier, later] => span_f64(earlier.timestamp_ms, later.timestamp_ms),
            _ => 0.0,
        })
        .collect();
    if count == 2 {
        return Ok(vec![0.0, 0.0]);
    }
    if count == 3 {
        let slope_first = (observed[1].value - observed[0].value) / spans[0];
        let slope_second = (observed[2].value - observed[1].value) / spans[1];
        let moment = 2.0 * (slope_second - slope_first) / (spans[0] + spans[1]);
        if !moment.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        return Ok(vec![moment, moment, moment]);
    }
    let unknowns = count - 2;
    let mut lower = vec![0.0_f64; unknowns];
    let mut diagonal = vec![0.0_f64; unknowns];
    let mut upper = vec![0.0_f64; unknowns];
    let mut rhs = vec![0.0_f64; unknowns];
    for row in 0..unknowns {
        let index = row + 1;
        let span_prev = spans[index - 1];
        let span_curr = spans[index];
        lower[row] = span_prev;
        diagonal[row] = 2.0 * (span_prev + span_curr);
        upper[row] = span_curr;
        rhs[row] = 6.0
            * ((observed[index + 1].value - observed[index].value) / span_curr
                - (observed[index].value - observed[index - 1].value) / span_prev);
        if row == 0 {
            // Not-a-knot at the second point eliminates M_0.
            let lower_original = lower[row];
            diagonal[row] += lower_original * (spans[0] + spans[1]) / spans[1];
            upper[row] += lower_original * (-spans[0] / spans[1]);
        }
        if row == unknowns - 1 {
            // Not-a-knot at the second-to-last point eliminates
            // M_{n-1} (row >= 1 here, since this branch needs n >= 4).
            let upper_original = upper[row];
            diagonal[row] +=
                upper_original * (spans[count - 2] + spans[count - 3]) / spans[count - 3];
            lower[row] += upper_original * (-spans[count - 2] / spans[count - 3]);
        }
    }
    // Thomas forward sweep.
    for row in 1..unknowns {
        let pivot_prev = diagonal[row - 1];
        if pivot_prev == 0.0 {
            return Err(SeriesError::SingularDesign);
        }
        if !pivot_prev.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        let factor = lower[row] / pivot_prev;
        diagonal[row] -= factor * upper[row - 1];
        rhs[row] -= factor * rhs[row - 1];
    }
    if diagonal[unknowns - 1] == 0.0 {
        return Err(SeriesError::SingularDesign);
    }
    let mut solution = vec![0.0_f64; unknowns];
    solution[unknowns - 1] = rhs[unknowns - 1] / diagonal[unknowns - 1];
    if !solution[unknowns - 1].is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    for row in (0..unknowns - 1).rev() {
        if diagonal[row] == 0.0 {
            return Err(SeriesError::SingularDesign);
        }
        let value = (rhs[row] - upper[row] * solution[row + 1]) / diagonal[row];
        if !value.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        solution[row] = value;
    }
    let mut moments = vec![0.0_f64; count];
    for (row, &value) in solution.iter().enumerate() {
        moments[row + 1] = value;
    }
    moments[0] = ((spans[0] + spans[1]) * moments[1] - spans[0] * moments[2]) / spans[1];
    moments[count - 1] = (-spans[count - 2] * moments[count - 3]
        + (spans[count - 2] + spans[count - 3]) * moments[count - 2])
        / spans[count - 3];
    if moments.iter().any(|moment| !moment.is_finite()) {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(moments)
}

/// Cubic-spline value on interval `interval_index` at `point_ms`,
/// from the moment form of the spline polynomial.
#[allow(
    clippy::cast_precision_loss,
    reason = "interval offsets are differences of i64 timestamps; only the resulting weights matter and the caller checks the output finite"
)]
fn cubic_spline_value(
    observed: &[ObservedPoint],
    moments: &[f64],
    interval_index: usize,
    point_ms: i64,
) -> f64 {
    let earlier = observed[interval_index];
    let later = observed[interval_index + 1];
    let span = span_f64(earlier.timestamp_ms, later.timestamp_ms);
    let weight_next = (i128::from(point_ms) - i128::from(earlier.timestamp_ms)) as f64 / span;
    let weight_prev = (i128::from(later.timestamp_ms) - i128::from(point_ms)) as f64 / span;
    let curve_prev = weight_prev * weight_prev * weight_prev - weight_prev;
    let curve_next = weight_next * weight_next * weight_next - weight_next;
    weight_prev * earlier.value
        + weight_next * later.value
        + (curve_prev * moments[interval_index] + curve_next * moments[interval_index + 1])
            * span
            * span
            / 6.0
}

/// Weighted linear value between the bracketing observed points —
/// the same form and flat-interval shortcut as the legacy
/// `upsample_series_linear` computation.
fn linear_value(point_ms: i64, earlier: &ObservedPoint, later: &ObservedPoint, gap: i128) -> f64 {
    #[allow(
        clippy::float_cmp,
        reason = "exact equality is the flat-segment shortcut: identical bracketing values interpolate to that value at any weight"
    )]
    if earlier.value == later.value {
        earlier.value
    } else {
        let weight = ratio_i128(i128::from(point_ms) - i128::from(earlier.timestamp_ms), gap);
        earlier.value * (1.0 - weight) + later.value * weight
    }
}

/// Interpolate onto a half-open grid from the observed (non-NaN)
/// samples only, under an explicit `kind` (contract §10.5).
///
/// Rules reuse the `upsample_series_linear` gate verbatim: no
/// extrapolation beyond the *observed* range (leading/trailing
/// missing runs shrink it), an exact observed sample returns its
/// value, and any other grid point errors when its bracketing
/// observed gap exceeds `max_gap_ms` — for every kind, including
/// the step kinds. A cubic needs at least two observed points (two
/// give a line, three a parabola); one observed point serves only
/// a grid containing exactly it.
pub(crate) fn compute_upsample_series(
    timestamps_ms: &[i64],
    values: &[f64],
    grid_start_ms: i64,
    grid_end_ms: i64,
    grid_step_ms: i64,
    max_gap_ms: i64,
    kind_text: &str,
) -> Result<ResampledSeries, SeriesError> {
    let observed = observed_points(timestamps_ms, values)?;
    validate_window(grid_start_ms, grid_end_ms)?;
    if grid_step_ms <= 0 {
        return Err(SeriesError::InvalidStep {
            step_ms: grid_step_ms,
        });
    }
    if max_gap_ms < 0 {
        return Err(SeriesError::InvalidMaxGap { max_gap_ms });
    }
    let kind = parse_interpolation_kind(kind_text)?;
    let point_count = checked_point_count(grid_start_ms, grid_end_ms, grid_step_ms)?;
    if observed.is_empty() {
        return Err(SeriesError::UnfillableMissing { index: 0 });
    }
    if matches!(kind, InterpolationKind::Cubic) && observed.len() < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: observed.len(),
        });
    }
    let moments = if matches!(kind, InterpolationKind::Cubic) {
        cubic_spline_moments(&observed)?
    } else {
        Vec::new()
    };
    let first_ms = observed
        .first()
        .map(|point| point.timestamp_ms)
        .ok_or(SeriesError::EmptyInput)?;
    let last_ms = observed
        .last()
        .map(|point| point.timestamp_ms)
        .ok_or(SeriesError::EmptyInput)?;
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
        let pos = observed.partition_point(|point| point.timestamp_ms < point_ms);
        let value = match observed.get(pos) {
            Some(exact) if exact.timestamp_ms == point_ms => exact.value,
            _ => {
                let prev_index = pos.checked_sub(1).ok_or(SeriesError::ArithmeticOverflow)?;
                let earlier = *observed
                    .get(prev_index)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let later = *observed.get(pos).ok_or(SeriesError::ArithmeticOverflow)?;
                let gap = i128::from(later.timestamp_ms) - i128::from(earlier.timestamp_ms);
                if gap == 0 {
                    return Err(SeriesError::ZeroDuration);
                }
                if gap > i128::from(max_gap_ms) {
                    return Err(SeriesError::GapTooLarge {
                        index: later.index,
                        gap_ms: gap,
                        max_gap_ms,
                    });
                }
                match kind {
                    InterpolationKind::Linear => linear_value(point_ms, &earlier, &later, gap),
                    InterpolationKind::Nearest => {
                        let distance_prev = i128::from(point_ms) - i128::from(earlier.timestamp_ms);
                        let distance_next = i128::from(later.timestamp_ms) - i128::from(point_ms);
                        if distance_prev <= distance_next {
                            earlier.value
                        } else {
                            later.value
                        }
                    }
                    InterpolationKind::Previous => earlier.value,
                    InterpolationKind::Next => later.value,
                    InterpolationKind::Cubic => {
                        cubic_spline_value(&observed, &moments, prev_index, point_ms)
                    }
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
