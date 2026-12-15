//! Opt-in missing-data handling (`docs/data-contract.md` §10.6):
//! NaN-as-missing imputation (forward/back/zero fill), dense-axis
//! interpolation over NaN runs, and grid upsampling in interpolation
//! kinds beyond linear — all on the observed (finite) samples only.
//!
//! These exports are the *only* ones treating NaN as a missing
//! marker: every pre-existing export keeps the finite-or-error
//! default unchanged. Common rules (defined per method here, not
//! inherited silently from pandas):
//!
//! * NaN is missing; `+inf`/`-inf` are still `NonFiniteValue` errors.
//! * Timestamps stay strictly increasing: a duplicate timestamp is
//!   `DuplicateTimestamp` even when an adjacent value is NaN, and
//!   unsorted input is `UnsortedTimestamp`. Dropping NaN rows never
//!   repairs a bad axis.
//! * With no observed sample at all, forward/back fill and every
//!   interpolation kind error `AllMissing`; zero-fill is the one
//!   documented exception and returns all zeros (the caller's
//!   explicit constant). The `AllMissing` decision is made only
//!   after series validation (stage 1) *and* scalar/method/kind
//!   validation (stage 2) pass, in all three exports alike: an
//!   all-NaN input with an invalid scalar or unknown method/kind
//!   reports that stage-2 error, never `AllMissing`. In
//!   `upsample_series` the decision also precedes the
//!   `TooManyPoints` grid budget (checked after it), so an
//!   all-missing series on an oversized grid reports
//!   `AllMissing`, not `TooManyPoints`.
//! * Interpolation only ever happens *between* the first and last
//!   observed samples: leading/trailing missing runs are
//!   `UnresolvedMissing` (never extrapolated), for every kind —
//!   including `nearest`/`next`, where pandas'
//!   `limit_direction="both"` would fill them from one side.
//! * Every interpolation (dense or grid) refuses a bracketing
//!   observed gap over the caller's `max_gap_ms` (`GapTooLarge`,
//!   the §8.2 gate), with exact observed points exempt as in
//!   `upsample_series_linear`.
//! * Nearest ties (exactly equidistant observed neighbours) resolve
//!   to the earlier observed sample, matching `SciPy` `interp1d`.
//! * `cubic_spline` is `SciPy` `CubicSpline`'s default not-a-knot
//!   spline over the observed samples, built once per call, with
//!   the §8.2 bracketing-interval gate applied per evaluated
//!   point (the spline is a global fit; the gate is on the
//!   interval being evaluated, exactly as for linear).

use crate::error::SeriesError;
use crate::resampling::{checked_point_count, i64_from_i128, ratio_i128, ResampledSeries};
use crate::validation::{finite_checked, validate_timestamps, validate_window};

/// Fill method selectable through the `&str` argument
/// (`impute_series`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImputeMethod {
    /// `"forward_fill"`: each missing sample takes the last observed
    /// value before it.
    Forward,
    /// `"back_fill"`: each missing sample takes the next observed
    /// value after it.
    Back,
    /// `"zero_fill"`: each missing sample becomes `0.0`.
    Zero,
}

/// Parse the imputation method argument (trimmed, case-sensitive, no
/// empty-string default).
pub(crate) fn parse_impute_method(method: &str) -> Result<ImputeMethod, SeriesError> {
    match method.trim() {
        "forward_fill" => Ok(ImputeMethod::Forward),
        "back_fill" => Ok(ImputeMethod::Back),
        "zero_fill" => Ok(ImputeMethod::Zero),
        other => Err(SeriesError::UnknownImputeMethod(other.to_owned())),
    }
}

/// Interpolation kind selectable through the `&str` argument
/// (`interpolate_series` / `upsample_series`). No polynomial kind
/// is offered: a global polynomial through all observed points is
/// numerically unstable at the fixture scales (Runge oscillation,
/// Vandermonde conditioning in epoch-ms) without a defensible
/// degree/stability bound in the contract, so it is deliberately
/// omitted rather than inherited from `interp1d` (see §10.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InterpolationKind {
    /// `"linear"`: time-weighted linear between bracketing observed
    /// samples (the §8.2 weighted form).
    Linear,
    /// `"nearest"`: nearer bracketing observed value by time
    /// distance; exact ties take the earlier sample.
    Nearest,
    /// `"previous"`: step — the last observed value at/before the
    /// point (`SciPy` `interp1d(kind="previous")`).
    Previous,
    /// `"next"`: step — the first observed value at/after the
    /// point (`SciPy` `interp1d(kind="next")`).
    Next,
    /// `"cubic_spline"`: `SciPy` `CubicSpline` default (not-a-knot)
    /// interpolating spline over the observed samples.
    CubicSplineKind,
}

/// Parse the interpolation kind argument (trimmed, case-sensitive,
/// no empty-string default).
pub(crate) fn parse_interpolation_kind(kind: &str) -> Result<InterpolationKind, SeriesError> {
    match kind.trim() {
        "linear" => Ok(InterpolationKind::Linear),
        "nearest" => Ok(InterpolationKind::Nearest),
        "previous" => Ok(InterpolationKind::Previous),
        "next" => Ok(InterpolationKind::Next),
        "cubic_spline" => Ok(InterpolationKind::CubicSplineKind),
        other => Err(SeriesError::UnknownInterpolationKind(other.to_owned())),
    }
}

/// The observed (finite, non-NaN) samples of a NaN-as-missing input,
/// with their original indices. Computed internally; never exposed.
#[derive(Debug, PartialEq)]
pub(crate) struct ObservedSeries {
    pub(crate) timestamps_ms: Vec<i64>,
    pub(crate) values: Vec<f64>,
    pub(crate) indices: Vec<usize>,
}

/// Structural validation for the NaN-as-missing exports, mirroring
/// [`crate::validation::validate_series`] order (length, emptiness,
/// timestamp order, then values) except that NaN values are marked
/// missing instead of rejected. `+inf`/`-inf` remain
/// `NonFiniteValue` errors at their index. An all-NaN input is
/// *not* rejected here: whether zero observed samples is an error
/// depends on the method (see the module docs), and each compute
/// entry point decides after parsing its method/kind arguments
/// (the shared stage-2-then-`AllMissing` order documented above).
fn validate_missing_series(
    timestamps_ms: &[i64],
    values: &[f64],
) -> Result<ObservedSeries, SeriesError> {
    if timestamps_ms.len() != values.len() {
        return Err(SeriesError::LengthMismatch {
            timestamps: timestamps_ms.len(),
            values: values.len(),
        });
    }
    validate_timestamps(timestamps_ms)?;
    let mut observed_timestamps = Vec::with_capacity(values.len());
    let mut observed_values = Vec::with_capacity(values.len());
    let mut observed_indices = Vec::with_capacity(values.len());
    for (index, &value) in values.iter().enumerate() {
        if value.is_nan() {
            continue;
        }
        if !value.is_finite() {
            return Err(SeriesError::NonFiniteValue { index });
        }
        // Lengths are equal (checked above) and `index` enumerates
        // `values`, so this indexing cannot go out of bounds.
        let timestamp = timestamps_ms[index];
        observed_timestamps.push(timestamp);
        observed_values.push(value);
        observed_indices.push(index);
    }
    Ok(ObservedSeries {
        timestamps_ms: observed_timestamps,
        values: observed_values,
        indices: observed_indices,
    })
}

/// Weighted linear value between two observed endpoints (the §8.2
/// form `v0 * (1 - w) + v1 * w`, with the flat-segment shortcut so
/// opposite-sign extremes stay finite).
fn weighted_linear(v0: f64, v1: f64, weight: f64) -> Result<f64, SeriesError> {
    #[allow(
        clippy::float_cmp,
        reason = "exact equality is the flat-segment shortcut: identical bracketing values interpolate to that value at any weight"
    )]
    if v0 == v1 {
        return Ok(v0);
    }
    finite_checked(v0 * (1.0 - weight) + v1 * weight)
}

/// Not-a-knot cubic spline (`SciPy` `CubicSpline` default) over the
/// observed samples, in a span-normalised coordinate so epoch-ms
/// magnitudes never enter the solve. Internal only.
#[derive(Debug)]
struct CubicSpline {
    /// Normalised interval widths `h_i = gap_i / span`, in `(0, 1]`.
    intervals: Vec<f64>,
    /// Second derivatives `M_i` with respect to the normalised
    /// coordinate, one per observed sample.
    second: Vec<f64>,
}

impl CubicSpline {
    /// Build the spline for `n >= 2` observed samples. `n == 2` is
    /// the straight line (`M = [0, 0]`); `n == 3` is the single
    /// quadratic through the three points (constant second
    /// derivative). For `n >= 4` the interior second derivatives
    /// solve the standard tridiagonal system with the not-a-knot
    /// conditions at both ends substituted into the first/last
    /// interior equations (Thomas algorithm; the reduced system is
    /// diagonally dominant for positive widths).
    fn new(timestamps_ms: &[i64], values: &[f64]) -> Result<CubicSpline, SeriesError> {
        let n = timestamps_ms.len();
        if n < 2 {
            return Err(SeriesError::InsufficientSamples {
                required: 2,
                actual: n,
            });
        }
        // `n >= 2` was just checked, so both endpoints exist.
        let first_ms = timestamps_ms[0];
        let last_ms = timestamps_ms[n - 1];
        let span = i128::from(last_ms) - i128::from(first_ms);
        if span == 0 {
            return Err(SeriesError::ZeroDuration);
        }
        let mut intervals = Vec::with_capacity(n - 1);
        for pair in timestamps_ms.windows(2) {
            if let [previous, current] = pair {
                let gap = i128::from(*current) - i128::from(*previous);
                let width = ratio_i128(gap, span);
                if width == 0.0 {
                    return Err(SeriesError::ZeroDuration);
                }
                intervals.push(finite_checked(width)?);
            }
        }
        let second = match n {
            2 => vec![0.0, 0.0],
            3 => {
                let slope0 =
                    finite_checked((finite_checked(values[1] - values[0])?) / intervals[0])?;
                let slope1 =
                    finite_checked((finite_checked(values[2] - values[1])?) / intervals[1])?;
                let constant = finite_checked(2.0 * (slope1 - slope0))?;
                vec![constant, constant, constant]
            }
            _ => Self::solve_interior_seconds(&intervals, values)?,
        };
        Ok(CubicSpline { intervals, second })
    }

    /// Solve for all second derivatives when `n >= 4` (see `new`).
    /// `intervals` holds the `n - 1` normalised widths and
    /// `values` the `n` observed values.
    fn solve_interior_seconds(intervals: &[f64], values: &[f64]) -> Result<Vec<f64>, SeriesError> {
        let n = values.len();
        let m = n - 2;
        // Interior unknowns M_1..=M_{n-2}; row r is sample i = r + 1.
        let mut lower = vec![0.0_f64; m];
        let mut diagonal = vec![0.0_f64; m];
        let mut upper = vec![0.0_f64; m];
        let mut rhs = vec![0.0_f64; m];
        for row in 0..m {
            let i = row + 1;
            let slope_previous =
                finite_checked(finite_checked(values[i] - values[i - 1])? / intervals[i - 1])?;
            let slope_next =
                finite_checked(finite_checked(values[i + 1] - values[i])? / intervals[i])?;
            rhs[row] = finite_checked(6.0 * (slope_next - slope_previous))?;
            if i == 1 {
                let h0 = intervals[0];
                let h1 = intervals[1];
                diagonal[row] = finite_checked((h0 + h1) * (h0 + 2.0 * h1) / h1)?;
                upper[row] = finite_checked((h1 * h1 - h0 * h0) / h1)?;
            } else if i == n - 2 {
                let h_prev = intervals[i - 1];
                let h_next = intervals[i];
                lower[row] = finite_checked(h_prev - h_next * h_next / h_prev)?;
                diagonal[row] =
                    finite_checked(2.0 * (h_prev + h_next) + h_next * (h_prev + h_next) / h_prev)?;
            } else {
                lower[row] = intervals[i - 1];
                diagonal[row] = finite_checked(2.0 * (intervals[i - 1] + intervals[i]))?;
                upper[row] = intervals[i];
            }
        }
        // Thomas algorithm (no pivoting: positive widths keep every
        // pivot away from zero; a zero/non-finite pivot is still
        // checked and errors instead of dividing).
        let mut c_prime = vec![0.0_f64; m];
        let mut d_prime = vec![0.0_f64; m];
        // `m = n - 2 >= 2` here (the `n >= 4` caller path).
        let pivot0 = diagonal[0];
        if pivot0 == 0.0 {
            return Err(SeriesError::SingularDesign);
        }
        c_prime[0] = finite_checked(upper[0] / pivot0)?;
        d_prime[0] = finite_checked(rhs[0] / pivot0)?;
        for row in 1..m {
            let pivot = finite_checked(diagonal[row] - lower[row] * c_prime[row - 1])?;
            if pivot == 0.0 {
                return Err(SeriesError::SingularDesign);
            }
            if row + 1 < m {
                c_prime[row] = finite_checked(upper[row] / pivot)?;
            }
            d_prime[row] = finite_checked((rhs[row] - lower[row] * d_prime[row - 1]) / pivot)?;
        }
        let mut interior = vec![0.0_f64; m];
        interior[m - 1] = d_prime[m - 1];
        for row in (0..m - 1).rev() {
            interior[row] = finite_checked(d_prime[row] - c_prime[row] * interior[row + 1])?;
        }
        let mut second = vec![0.0_f64; n];
        second[1..n - 1].copy_from_slice(&interior);
        let h0 = intervals[0];
        let h1 = intervals[1];
        second[0] = finite_checked(((h0 + h1) * second[1] - h0 * second[2]) / h1)?;
        let h_prev = intervals[n - 3];
        let h_next = intervals[n - 2];
        second[n - 1] =
            finite_checked(((h_prev + h_next) * second[n - 2] - h_next * second[n - 3]) / h_prev)?;
        Ok(second)
    }

    /// Evaluate on interval `interval` (between observed samples
    /// `interval` and `interval + 1`) at `point_ms`, strictly
    /// between them or at an endpoint (endpoints give the observed
    /// values up to rounding; callers short-circuit exact samples).
    fn evaluate(
        &self,
        timestamps_ms: &[i64],
        values: &[f64],
        interval: usize,
        point_ms: i64,
    ) -> Result<f64, SeriesError> {
        let t0 = *timestamps_ms
            .get(interval)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let t1 = *timestamps_ms
            .get(interval + 1)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let y0 = *values
            .get(interval)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let y1 = *values
            .get(interval + 1)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let m0 = *self
            .second
            .get(interval)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let m1 = *self
            .second
            .get(interval + 1)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let width = *self
            .intervals
            .get(interval)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let gap = i128::from(t1) - i128::from(t0);
        if gap == 0 {
            return Err(SeriesError::ZeroDuration);
        }
        let a = ratio_i128(i128::from(t1) - i128::from(point_ms), gap);
        let b = ratio_i128(i128::from(point_ms) - i128::from(t0), gap);
        let a_term = a * a * a - a;
        let b_term = b * b * b - b;
        let curvature = finite_checked((a_term * m0 + b_term * m1) * width * width / 6.0)?;
        finite_checked(a * y0 + b * y1 + curvature)
    }
}

/// Evaluate `kind` at a point strictly between observed samples
/// `interval` and `interval + 1`. The caller has already applied
/// the range and `max_gap_ms` gates. The cubic spline is built
/// lazily on first use so exact-only evaluations never pay (or
/// fail) for it.
fn evaluate_between(
    kind: InterpolationKind,
    observed_timestamps: &[i64],
    observed_values: &[f64],
    interval: usize,
    point_ms: i64,
    spline: &mut Option<CubicSpline>,
) -> Result<f64, SeriesError> {
    let t0 = *observed_timestamps
        .get(interval)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let t1 = *observed_timestamps
        .get(interval + 1)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let v0 = *observed_values
        .get(interval)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let v1 = *observed_values
        .get(interval + 1)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    match kind {
        InterpolationKind::Linear => {
            let gap = i128::from(t1) - i128::from(t0);
            if gap == 0 {
                return Err(SeriesError::ZeroDuration);
            }
            let weight = ratio_i128(i128::from(point_ms) - i128::from(t0), gap);
            weighted_linear(v0, v1, weight)
        }
        InterpolationKind::Previous => Ok(v0),
        InterpolationKind::Next => Ok(v1),
        InterpolationKind::Nearest => {
            let distance_previous = i128::from(point_ms) - i128::from(t0);
            let distance_next = i128::from(t1) - i128::from(point_ms);
            if distance_previous <= distance_next {
                Ok(v0)
            } else {
                Ok(v1)
            }
        }
        InterpolationKind::CubicSplineKind => {
            if spline.is_none() {
                *spline = Some(CubicSpline::new(observed_timestamps, observed_values)?);
            }
            let built = spline.as_ref().ok_or(SeriesError::ArithmeticOverflow)?;
            built.evaluate(observed_timestamps, observed_values, interval, point_ms)
        }
    }
}

/// Impute NaN (missing) samples in place under an explicit fill
/// method; output length and timestamps match the input.
///
/// * `forward_fill`: a missing sample takes the last observed
///   value. A leading run (before the first observed sample) is
///   `UnresolvedMissing`; trailing/interior runs fill.
/// * `back_fill`: mirror image — a trailing run is
///   `UnresolvedMissing`, leading/interior runs fill.
/// * `zero_fill`: every missing sample becomes `0.0`, including
///   leading/trailing runs and the all-missing case (the sole
///   method defined with zero observed samples).
/// * All-missing under forward/back fill is `AllMissing`. A single
///   observed sample fills every missing run on its fill side and
///   errors (unresolved) on the other. With no missing samples the
///   input passes through unchanged (after validation).
/// * No `max_gap_ms` gate: fills are row operations on the given
///   dense axis (the explicit call is the opt-in). Interpolation
///   across time gaps is gated in `compute_interpolate_series` /
///   `compute_upsample_series` instead.
/// * Validation order (§3, shared by all three §10.6 exports):
///   series structure, then the method string, then `AllMissing`
///   — so an unknown method on an all-NaN series is
///   `UnknownImputeMethod`, while `zero_fill` (parsed first) is
///   the documented all-missing exception.
pub(crate) fn compute_impute_series(
    timestamps_ms: &[i64],
    values: &[f64],
    method: &str,
) -> Result<Vec<f64>, SeriesError> {
    let observed = validate_missing_series(timestamps_ms, values)?;
    let method = parse_impute_method(method)?;
    if method != ImputeMethod::Zero && observed.values.is_empty() {
        return Err(SeriesError::AllMissing);
    }
    // Each branch returns its own `Vec` directly: no shared output
    // buffer is allocated only to be discarded by reassignment.
    match method {
        ImputeMethod::Zero => Ok(values
            .iter()
            .map(|&value| if value.is_nan() { 0.0 } else { value })
            .collect()),
        ImputeMethod::Forward => {
            let first_observed = observed
                .indices
                .first()
                .copied()
                .ok_or(SeriesError::AllMissing)?;
            if first_observed > 0 {
                return Err(SeriesError::UnresolvedMissing { index: 0 });
            }
            let mut output = Vec::with_capacity(values.len());
            let mut last_observed: Option<f64> = None;
            for &value in values {
                if value.is_nan() {
                    // The leading-run check above guarantees a
                    // previous observed value exists here.
                    output.push(last_observed.ok_or(SeriesError::UnresolvedMissing { index: 0 })?);
                } else {
                    last_observed = Some(value);
                    output.push(value);
                }
            }
            Ok(output)
        }
        ImputeMethod::Back => {
            let last_observed_index = observed
                .indices
                .last()
                .copied()
                .ok_or(SeriesError::AllMissing)?;
            if last_observed_index + 1 < values.len() {
                return Err(SeriesError::UnresolvedMissing {
                    index: last_observed_index + 1,
                });
            }
            let mut filled_reversed = Vec::with_capacity(values.len());
            let mut next_observed: Option<f64> = None;
            for &value in values.iter().rev() {
                if value.is_nan() {
                    filled_reversed
                        .push(next_observed.ok_or(SeriesError::UnresolvedMissing { index: 0 })?);
                } else {
                    next_observed = Some(value);
                    filled_reversed.push(value);
                }
            }
            filled_reversed.reverse();
            Ok(filled_reversed)
        }
    }
}

/// One validated interior missing run for dense interpolation:
/// original indices `[start, end)` filled between observed
/// positions `previous` and `previous + 1` in the observed arrays.
struct MissingRun {
    start: usize,
    end: usize,
    previous: usize,
}

/// Interpolate NaN (missing) samples in place on the dense axis.
///
/// Only runs *between* the first and last observed samples fill:
/// a leading or trailing run is `UnresolvedMissing`, an
/// all-missing series is `AllMissing`, and a single observed
/// sample with any missing run is `UnresolvedMissing` (its runs
/// are leading/trailing). Each run's bracketing observed gap over
/// `max_gap_ms` errors `GapTooLarge` (index = the original index
/// of the next observed sample), checked in run order before any
/// value is computed. Kinds: `linear` (time-weighted, §8.2),
/// `nearest` (time distance, ties to the earlier sample),
/// `previous`/`next` (steps), and `cubic_spline` (not-a-knot over
/// the observed samples). With no missing samples the input passes
/// through unchanged (after validation).
///
/// Validation order (§3, shared by all three §10.6 exports):
/// series structure, then `max_gap_ms`, then the kind string,
/// then `AllMissing` — so an all-NaN series with a negative
/// `max_gap_ms` or an unknown kind reports that stage-2 error.
pub(crate) fn compute_interpolate_series(
    timestamps_ms: &[i64],
    values: &[f64],
    kind: &str,
    max_gap_ms: i64,
) -> Result<Vec<f64>, SeriesError> {
    let observed = validate_missing_series(timestamps_ms, values)?;
    if max_gap_ms < 0 {
        return Err(SeriesError::InvalidMaxGap { max_gap_ms });
    }
    let kind = parse_interpolation_kind(kind)?;
    if observed.values.is_empty() {
        return Err(SeriesError::AllMissing);
    }
    if observed.values.len() == values.len() {
        return Ok(values.to_vec());
    }
    // Phase 1: validate every missing run in order and record the
    // fill plan (no values computed yet, so the first error in
    // run order wins deterministically).
    let mut runs: Vec<MissingRun> = Vec::new();
    let mut index = 0_usize;
    while index < values.len() {
        let value = *values.get(index).ok_or(SeriesError::ArithmeticOverflow)?;
        if !value.is_nan() {
            index += 1;
            continue;
        }
        let start = index;
        while index < values.len() {
            let current = *values.get(index).ok_or(SeriesError::ArithmeticOverflow)?;
            if !current.is_nan() {
                break;
            }
            index += 1;
        }
        let end = index;
        let observed_before = observed.indices.partition_point(|&at| at < start);
        if observed_before == 0 {
            return Err(SeriesError::UnresolvedMissing { index: start });
        }
        let previous = observed_before - 1;
        if end >= values.len() {
            return Err(SeriesError::UnresolvedMissing { index: start });
        }
        let next = previous + 1;
        let t0 = *observed
            .timestamps_ms
            .get(previous)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let t1 = *observed
            .timestamps_ms
            .get(next)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let gap = i128::from(t1) - i128::from(t0);
        if gap == 0 {
            return Err(SeriesError::ZeroDuration);
        }
        if gap > i128::from(max_gap_ms) {
            return Err(SeriesError::GapTooLarge {
                index: *observed
                    .indices
                    .get(next)
                    .ok_or(SeriesError::ArithmeticOverflow)?,
                gap_ms: gap,
                max_gap_ms,
            });
        }
        runs.push(MissingRun {
            start,
            end,
            previous,
        });
    }
    // Phase 2: fill from the plan.
    let mut output = values.to_vec();
    let mut spline: Option<CubicSpline> = None;
    for run in &runs {
        // Run bounds come from the scan above over `values` (whose
        // length equals both slices'), so these range slices are
        // in bounds by construction.
        let slots = &mut output[run.start..run.end];
        let points = &timestamps_ms[run.start..run.end];
        for (slot, &point_ms) in slots.iter_mut().zip(points.iter()) {
            let value = evaluate_between(
                kind,
                &observed.timestamps_ms,
                &observed.values,
                run.previous,
                point_ms,
                &mut spline,
            )?;
            *slot = value;
        }
    }
    Ok(output)
}

/// Upsample onto a half-open grid in any interpolation kind,
/// treating NaN input values as missing (dropped before
/// interpolation) — the §8.2 rules generalised:
///
/// * No extrapolation outside `[first observed, last observed]`
///   (`GridPointOutOfRange`); leading/trailing NaN rows shrink
///   that range. All-missing input is `AllMissing`.
/// * A grid point exactly on an observed sample returns its value
///   and is exempt from the gap gate (as in linear upsampling).
/// * Any other grid point evaluates its `kind` between the
///   bracketing observed samples, refusing (`GapTooLarge`) when
///   that bracketing gap exceeds `max_gap_ms` — for every kind,
///   steps and nearest included. The reported gap index is the
///   bracketing right sample's index in the *original* input.
/// * A single observed sample serves only a grid containing
///   exactly that point; `cubic_spline` over two observed samples
///   is the straight line between them.
/// * Validation order (§3, shared by all three §10.6 exports):
///   series structure, then window, step, `max_gap_ms` and the
///   kind string, then `AllMissing`, then the `TooManyPoints`
///   grid budget — so an all-missing series reports an invalid
///   scalar/kind error first, and `AllMissing` (not
///   `TooManyPoints`) on an oversized-but-valid grid.
pub(crate) fn compute_upsample_series(
    timestamps_ms: &[i64],
    values: &[f64],
    grid_start_ms: i64,
    grid_end_ms: i64,
    grid_step_ms: i64,
    max_gap_ms: i64,
    kind: &str,
) -> Result<ResampledSeries, SeriesError> {
    let observed = validate_missing_series(timestamps_ms, values)?;
    validate_window(grid_start_ms, grid_end_ms)?;
    if grid_step_ms <= 0 {
        return Err(SeriesError::InvalidStep {
            step_ms: grid_step_ms,
        });
    }
    if max_gap_ms < 0 {
        return Err(SeriesError::InvalidMaxGap { max_gap_ms });
    }
    let kind = parse_interpolation_kind(kind)?;
    // `AllMissing` is the stage-2 domain check after scalar/kind
    // parsing and before the `TooManyPoints` budget below (the
    // same domain-before-budget precedence as the other exports).
    if observed.values.is_empty() {
        return Err(SeriesError::AllMissing);
    }
    let point_count = checked_point_count(grid_start_ms, grid_end_ms, grid_step_ms)?;
    let first_ms = *observed
        .timestamps_ms
        .first()
        .ok_or(SeriesError::AllMissing)?;
    let last_ms = *observed
        .timestamps_ms
        .last()
        .ok_or(SeriesError::AllMissing)?;
    let mut grid = Vec::with_capacity(point_count);
    let mut interpolated = Vec::with_capacity(point_count);
    let mut spline: Option<CubicSpline> = None;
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
        let pos = observed
            .timestamps_ms
            .partition_point(|&timestamp| timestamp < point_ms);
        let value = match observed.timestamps_ms.get(pos) {
            Some(&sample_ms) if sample_ms == point_ms => *observed
                .values
                .get(pos)
                .ok_or(SeriesError::ArithmeticOverflow)?,
            _ => {
                let previous = pos.checked_sub(1).ok_or(SeriesError::ArithmeticOverflow)?;
                let t0 = *observed
                    .timestamps_ms
                    .get(previous)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let t1 = *observed
                    .timestamps_ms
                    .get(pos)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                let gap = i128::from(t1) - i128::from(t0);
                if gap == 0 {
                    return Err(SeriesError::ZeroDuration);
                }
                if gap > i128::from(max_gap_ms) {
                    return Err(SeriesError::GapTooLarge {
                        index: *observed
                            .indices
                            .get(pos)
                            .ok_or(SeriesError::ArithmeticOverflow)?,
                        gap_ms: gap,
                        max_gap_ms,
                    });
                }
                evaluate_between(
                    kind,
                    &observed.timestamps_ms,
                    &observed.values,
                    previous,
                    point_ms,
                    &mut spline,
                )?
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

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close_slice(actual: &[f64], expected: &[f64], context: &str) {
        assert_eq!(actual.len(), expected.len(), "{context}: length");
        for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (got - want).abs() <= 1e-9 + 1e-9 * want.abs(),
                "{context}[{index}]: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn impute_fills_interior_and_edge_runs_per_method() {
        let timestamps = [0_i64, 1_000, 2_000, 3_000, 4_000];
        let interior = [1.0, f64::NAN, f64::NAN, 4.0, 5.0];
        assert_eq!(
            compute_impute_series(&timestamps, &interior, "forward_fill")
                .unwrap_or_else(|e| panic!("forward fill failed: {e}")),
            vec![1.0, 1.0, 1.0, 4.0, 5.0]
        );
        assert_eq!(
            compute_impute_series(&timestamps, &interior, "back_fill")
                .unwrap_or_else(|e| panic!("back fill failed: {e}")),
            vec![1.0, 4.0, 4.0, 4.0, 5.0]
        );
        assert_eq!(
            compute_impute_series(&timestamps, &interior, "zero_fill")
                .unwrap_or_else(|e| panic!("zero fill failed: {e}")),
            vec![1.0, 0.0, 0.0, 4.0, 5.0]
        );
        // Trailing run fills forward but not back; leading mirrors.
        let trailing = [1.0, 2.0, f64::NAN];
        assert_eq!(
            compute_impute_series(&[0, 1_000, 2_000], &trailing, "forward_fill")
                .unwrap_or_else(|e| panic!("trailing forward fill failed: {e}")),
            vec![1.0, 2.0, 2.0]
        );
        assert_eq!(
            compute_impute_series(&[0, 1_000, 2_000], &trailing, "back_fill").unwrap_err(),
            SeriesError::UnresolvedMissing { index: 2 }
        );
        let leading = [f64::NAN, f64::NAN, 3.0];
        assert_eq!(
            compute_impute_series(&[0, 1_000, 2_000], &leading, "forward_fill").unwrap_err(),
            SeriesError::UnresolvedMissing { index: 0 }
        );
        assert_eq!(
            compute_impute_series(&[0, 1_000, 2_000], &leading, "back_fill")
                .unwrap_or_else(|e| panic!("leading back fill failed: {e}")),
            vec![3.0, 3.0, 3.0]
        );
        // Zero-fill is defined at both edges.
        assert_eq!(
            compute_impute_series(&[0, 1_000, 2_000], &leading, "zero_fill")
                .unwrap_or_else(|e| panic!("leading zero fill failed: {e}")),
            vec![0.0, 0.0, 3.0]
        );
        // No missing samples: pass through after validation.
        assert_eq!(
            compute_impute_series(&[0, 1_000], &[1.5, -2.5], "back_fill")
                .unwrap_or_else(|e| panic!("clean impute failed: {e}")),
            vec![1.5, -2.5]
        );
    }

    #[test]
    fn impute_all_missing_and_single_observed_semantics() {
        let all_missing = [f64::NAN, f64::NAN, f64::NAN];
        let timestamps = [0_i64, 1_000, 2_000];
        assert_eq!(
            compute_impute_series(&timestamps, &all_missing, "forward_fill").unwrap_err(),
            SeriesError::AllMissing
        );
        assert_eq!(
            compute_impute_series(&timestamps, &all_missing, "back_fill").unwrap_err(),
            SeriesError::AllMissing
        );
        // Zero-fill is the documented exception: all zeros.
        assert_eq!(
            compute_impute_series(&timestamps, &all_missing, "zero_fill")
                .unwrap_or_else(|e| panic!("all-missing zero fill failed: {e}")),
            vec![0.0, 0.0, 0.0]
        );
        // Single observed sample: fills on its own side only.
        let single_middle = [f64::NAN, 7.0, f64::NAN];
        assert_eq!(
            compute_impute_series(&timestamps, &single_middle, "forward_fill").unwrap_err(),
            SeriesError::UnresolvedMissing { index: 0 }
        );
        assert_eq!(
            compute_impute_series(&timestamps, &single_middle, "back_fill").unwrap_err(),
            SeriesError::UnresolvedMissing { index: 2 }
        );
        assert_eq!(
            compute_impute_series(&timestamps, &single_middle, "zero_fill")
                .unwrap_or_else(|e| panic!("single zero fill failed: {e}")),
            vec![0.0, 7.0, 0.0]
        );
        assert_eq!(
            compute_impute_series(&timestamps, &[f64::NAN, 7.0, 7.0], "back_fill")
                .unwrap_or_else(|e| panic!("single back fill failed: {e}")),
            vec![7.0, 7.0, 7.0]
        );
    }

    #[test]
    fn missing_mode_rejects_inf_duplicates_and_unsorted() {
        // ±inf is an error, never a missing marker.
        assert_eq!(
            compute_impute_series(&[0, 1_000], &[1.0, f64::INFINITY], "zero_fill").unwrap_err(),
            SeriesError::NonFiniteValue { index: 1 }
        );
        assert_eq!(
            compute_interpolate_series(&[0, 1_000], &[f64::NEG_INFINITY, 1.0], "linear", 10)
                .unwrap_err(),
            SeriesError::NonFiniteValue { index: 0 }
        );
        // A duplicate timestamp errors even when an adjacent value
        // is NaN (timestamp validation precedes missing handling).
        assert!(matches!(
            compute_impute_series(&[0, 0], &[f64::NAN, 2.0], "zero_fill").unwrap_err(),
            SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0
            }
        ));
        assert!(matches!(
            compute_impute_series(&[0, 0], &[1.0, f64::NAN], "zero_fill").unwrap_err(),
            SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0
            }
        ));
        assert_eq!(
            compute_impute_series(&[0, 0, 0], &[f64::NAN, f64::NAN, f64::NAN], "zero_fill")
                .unwrap_err(),
            SeriesError::DuplicateTimestamp {
                index: 1,
                timestamp_ms: 0
            }
        );
        // Unsorted and length/empty errors keep their distinct codes.
        assert!(matches!(
            compute_interpolate_series(&[1_000, 0], &[f64::NAN, 2.0], "linear", 10).unwrap_err(),
            SeriesError::UnsortedTimestamp { .. }
        ));
        assert!(matches!(
            compute_impute_series(&[0, 1_000], &[1.0], "zero_fill").unwrap_err(),
            SeriesError::LengthMismatch { .. }
        ));
        assert_eq!(
            compute_impute_series(&[], &[], "zero_fill").unwrap_err(),
            SeriesError::EmptyInput
        );
        // Unknown method/kind spellings (trimmed, case-sensitive).
        assert_eq!(
            compute_impute_series(&[0], &[1.0], "ffill").unwrap_err(),
            SeriesError::UnknownImputeMethod("ffill".to_owned())
        );
        assert_eq!(
            compute_impute_series(&[0], &[1.0], "").unwrap_err(),
            SeriesError::UnknownImputeMethod(String::new())
        );
        assert_eq!(
            compute_interpolate_series(&[0], &[1.0], "polynomial", 0).unwrap_err(),
            SeriesError::UnknownInterpolationKind("polynomial".to_owned())
        );
        assert!(compute_impute_series(&[0], &[1.0], " zero_fill ").is_ok());
        assert!(compute_interpolate_series(&[0], &[1.0], " linear ", 0).is_ok());
    }

    #[test]
    fn interpolate_linear_is_time_weighted_and_gap_gated() {
        // Irregular spacing: the missing sample at 900 of [0, 1000]
        // interpolates to 9.0 by time (pandas positional linear
        // would give 5.0 — a documented deviation, §10.6).
        let timestamps = [0_i64, 900, 1_000, 5_000];
        let values = [0.0, f64::NAN, 10.0, 50.0];
        assert_close_slice(
            &compute_interpolate_series(&timestamps, &values, "linear", 1_000)
                .unwrap_or_else(|e| panic!("linear interpolate failed: {e}")),
            &[0.0, 9.0, 10.0, 50.0],
            "time-weighted linear",
        );
        // Bracketing gap exactly at max_gap_ms passes; one less errors.
        assert_eq!(
            compute_interpolate_series(&timestamps, &values, "linear", 999).unwrap_err(),
            SeriesError::GapTooLarge {
                index: 2,
                gap_ms: 1_000,
                max_gap_ms: 999,
            }
        );
        // Negative max_gap is a stage-2 error (before the kind is
        // even parsed; precedence vs `AllMissing` is pinned in
        // `all_missing_precedence_is_scalar_then_kind_then_all_missing`).
        assert_eq!(
            compute_interpolate_series(&timestamps, &values, "linear", -1).unwrap_err(),
            SeriesError::InvalidMaxGap { max_gap_ms: -1 }
        );
    }

    #[test]
    fn interpolate_kinds_nearest_previous_next_and_edges() {
        // Observed at 0/1000/3000 with values 0/10/30; missing at 400
        // (nearer 0), 600 (nearer 1000), 500 is not on this axis —
        // use a second run for the exact-tie case below.
        let timestamps = [0_i64, 400, 600, 1_000, 3_000];
        let values = [0.0, f64::NAN, f64::NAN, 10.0, 30.0];
        assert_close_slice(
            &compute_interpolate_series(&timestamps, &values, "nearest", 5_000)
                .unwrap_or_else(|e| panic!("nearest interpolate failed: {e}")),
            &[0.0, 0.0, 10.0, 10.0, 30.0],
            "nearest by time distance",
        );
        assert_close_slice(
            &compute_interpolate_series(&timestamps, &values, "previous", 5_000)
                .unwrap_or_else(|e| panic!("previous interpolate failed: {e}")),
            &[0.0, 0.0, 0.0, 10.0, 30.0],
            "previous step",
        );
        assert_close_slice(
            &compute_interpolate_series(&timestamps, &values, "next", 5_000)
                .unwrap_or_else(|e| panic!("next interpolate failed: {e}")),
            &[0.0, 10.0, 10.0, 10.0, 30.0],
            "next step",
        );
        // Exact midpoint tie resolves to the earlier sample
        // (SciPy interp1d nearest semantics, §10.6).
        let tie_ts = [0_i64, 500, 1_000];
        let tie_values = [0.0, f64::NAN, 10.0];
        assert_eq!(
            compute_interpolate_series(&tie_ts, &tie_values, "nearest", 1_000)
                .unwrap_or_else(|e| panic!("tie nearest failed: {e}")),
            vec![0.0, 0.0, 10.0]
        );
        // Leading/trailing runs are unresolved for every kind.
        for kind in ["linear", "nearest", "previous", "next", "cubic_spline"] {
            assert_eq!(
                compute_interpolate_series(&[0, 1_000, 2_000], &[f64::NAN, 2.0, 3.0], kind, 5_000)
                    .unwrap_err(),
                SeriesError::UnresolvedMissing { index: 0 },
                "{kind} leading run"
            );
            assert_eq!(
                compute_interpolate_series(&[0, 1_000, 2_000], &[1.0, 2.0, f64::NAN], kind, 5_000)
                    .unwrap_err(),
                SeriesError::UnresolvedMissing { index: 2 },
                "{kind} trailing run"
            );
        }
        // All-missing and single-observed-with-missing.
        assert_eq!(
            compute_interpolate_series(&[0, 1_000], &[f64::NAN, f64::NAN], "linear", 5_000)
                .unwrap_err(),
            SeriesError::AllMissing
        );
        assert_eq!(
            compute_interpolate_series(&[0, 1_000], &[3.0, f64::NAN], "nearest", 5_000)
                .unwrap_err(),
            SeriesError::UnresolvedMissing { index: 1 }
        );
        // No missing: pass through even with max_gap_ms = 0.
        assert_eq!(
            compute_interpolate_series(&[0, 9_999], &[3.0, 4.0], "cubic_spline", 0)
                .unwrap_or_else(|e| panic!("clean interpolate failed: {e}")),
            vec![3.0, 4.0]
        );
    }

    #[test]
    fn interpolate_cubic_spline_matches_scipy_not_a_knot() {
        // Quadratic data: the not-a-knot spline reproduces the
        // quadratic exactly (SciPy CubicSpline default), unlike
        // the piecewise linear values.
        let timestamps = [0_i64, 500, 1_000, 1_500, 2_000, 2_500, 3_000];
        let values = vec![0.0, f64::NAN, 1.0, f64::NAN, 4.0, f64::NAN, 9.0];
        // Observed: (0,0),(1000,1),(2000,4),(3000,9) = (t/1000)^2.
        let filled = compute_interpolate_series(&timestamps, &values, "cubic_spline", 3_000)
            .unwrap_or_else(|e| panic!("cubic interpolate failed: {e}"));
        assert_close_slice(
            &filled,
            &[0.0, 0.25, 1.0, 2.25, 4.0, 6.25, 9.0],
            "cubic quadratic",
        );
        // Three observed points: single quadratic through them.
        let filled3 = compute_interpolate_series(
            &[0, 500, 1_000, 2_000, 3_000],
            &[0.0, f64::NAN, 1.0, f64::NAN, 9.0],
            "cubic_spline",
            3_000,
        )
        .unwrap_or_else(|e| panic!("cubic 3-point failed: {e}"));
        assert_close_slice(&filled3, &[0.0, 0.25, 1.0, 4.0, 9.0], "cubic three-point");
        // Two observed points: the straight line.
        let filled2 = compute_interpolate_series(
            &[0, 1_000, 2_000],
            &[0.0, f64::NAN, 4.0],
            "cubic_spline",
            2_000,
        )
        .unwrap_or_else(|e| panic!("cubic two-point failed: {e}"));
        assert_close_slice(&filled2, &[0.0, 2.0, 4.0], "cubic two-point line");
        // Non-quadratic literals (SciPy CubicSpline default):
        // x=[0,1000,2000], y=[1,2,4] at 500/1500 -> 1.375 / 2.875.
        let filled_general = compute_interpolate_series(
            &[0, 500, 1_000, 1_500, 2_000],
            &[1.0, f64::NAN, 2.0, f64::NAN, 4.0],
            "cubic_spline",
            2_000,
        )
        .unwrap_or_else(|e| panic!("cubic general failed: {e}"));
        assert_close_slice(
            &filled_general,
            &[1.0, 1.375, 2.0, 2.875, 4.0],
            "cubic general literals",
        );
        // The bracketing gap gate applies to cubic runs too.
        assert!(matches!(
            compute_interpolate_series(
                &[0, 500, 1_000],
                &[0.0, f64::NAN, 1.0],
                "cubic_spline",
                999,
            )
            .unwrap_err(),
            SeriesError::GapTooLarge { .. }
        ));
    }

    #[test]
    fn upsample_kinds_on_grid_with_nan_rows_dropped() {
        // Observed after dropping the NaN row: (0,0), (2000,20),
        // (3000,30). Grid every 500 ms.
        let timestamps = [0_i64, 1_000, 2_000, 3_000];
        let values = [0.0, f64::NAN, 20.0, 30.0];
        let linear = compute_upsample_series(&timestamps, &values, 0, 3_001, 500, 2_000, "linear")
            .unwrap_or_else(|e| panic!("upsample linear failed: {e}"));
        assert_eq!(
            linear.timestamps_ms,
            vec![0, 500, 1_000, 1_500, 2_000, 2_500, 3_000]
        );
        assert_close_slice(
            &linear.values,
            &[0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0],
            "grid linear",
        );
        let previous =
            compute_upsample_series(&timestamps, &values, 0, 3_001, 500, 2_000, "previous")
                .unwrap_or_else(|e| panic!("upsample previous failed: {e}"));
        assert_close_slice(
            &previous.values,
            &[0.0, 0.0, 0.0, 0.0, 20.0, 20.0, 30.0],
            "grid previous",
        );
        let next = compute_upsample_series(&timestamps, &values, 0, 3_001, 500, 2_000, "next")
            .unwrap_or_else(|e| panic!("upsample next failed: {e}"));
        assert_close_slice(
            &next.values,
            &[0.0, 20.0, 20.0, 20.0, 20.0, 30.0, 30.0],
            "grid next",
        );
        // Nearest: 500 ties 0/2000? No: distances 500 vs 1500 -> 0;
        // 1000 is the dropped row's time, equidistant 1000/1000
        // between 0 and 2000 -> earlier (0). 1500 -> 2000 (500<1500).
        let nearest =
            compute_upsample_series(&timestamps, &values, 0, 3_001, 500, 2_000, "nearest")
                .unwrap_or_else(|e| panic!("upsample nearest failed: {e}"));
        assert_close_slice(
            &nearest.values,
            &[0.0, 0.0, 0.0, 20.0, 20.0, 20.0, 30.0],
            "grid nearest with tie at 1000 to earlier",
        );
        // Cubic over the three observed points (quadratic in t/1000
        // through (0,0),(2,20),(3,30) is not quadratic-simple;
        // check endpoints/exact points and finiteness here, exact
        // cubic literals are pinned in the dense-axis test and the
        // golden fixtures).
        let cubic =
            compute_upsample_series(&timestamps, &values, 0, 3_001, 500, 2_000, "cubic_spline")
                .unwrap_or_else(|e| panic!("upsample cubic failed: {e}"));
        assert_eq!(cubic.values[0], 0.0);
        assert_eq!(cubic.values[4], 20.0);
        assert_eq!(cubic.values[6], 30.0);
        assert!(cubic.values.iter().all(|v| v.is_finite()));
        // Finite-only input behaves like upsample_series_linear
        // for the linear kind (same values on the same grid).
        let finite_linear =
            compute_upsample_series(&[0, 2_000], &[0.0, 20.0], 0, 2_001, 500, 2_000, "linear")
                .unwrap_or_else(|e| panic!("finite upsample failed: {e}"));
        assert_close_slice(
            &finite_linear.values,
            &[0.0, 5.0, 10.0, 15.0, 20.0],
            "finite grid",
        );
    }

    #[test]
    fn upsample_series_gates_range_gap_and_single_point() {
        let timestamps = [0_i64, 1_000, 2_000];
        let values = [0.0, f64::NAN, 20.0];
        // Dropping the NaN row makes the bracketing gap 2000 ms:
        // max_gap 1999 refuses, 2000 bridges (boundary passes).
        assert_eq!(
            compute_upsample_series(&timestamps, &values, 0, 2_001, 1_000, 1_999, "linear")
                .unwrap_err(),
            SeriesError::GapTooLarge {
                index: 2,
                gap_ms: 2_000,
                max_gap_ms: 1_999,
            }
        );
        // Exact observed points only: max_gap_ms = 0 suffices.
        let exact = compute_upsample_series(&timestamps, &values, 0, 2_001, 2_000, 0, "nearest")
            .unwrap_or_else(|e| panic!("exact-only grid failed: {e}"));
        assert_eq!(exact.values, vec![0.0, 20.0]);
        // Leading NaN shrinks the observed range: a grid point at
        // the dropped row's time is extrapolation.
        assert_eq!(
            compute_upsample_series(
                &[0, 1_000, 2_000],
                &[f64::NAN, 10.0, 20.0],
                0,
                2_001,
                1_000,
                5_000,
                "linear",
            )
            .unwrap_err(),
            SeriesError::GridPointOutOfRange {
                timestamp_ms: 0,
                first_ms: 1_000,
                last_ms: 2_000,
            }
        );
        // Single observed point serves only its own grid point.
        let single = compute_upsample_series(
            &[1_000, 2_000],
            &[f64::NAN, 5.0],
            2_000,
            3_000,
            1_000,
            0,
            "cubic_spline",
        )
        .unwrap_or_else(|e| panic!("single-point grid failed: {e}"));
        assert_eq!(single.values, vec![5.0]);
        assert!(matches!(
            compute_upsample_series(
                &[1_000, 2_000],
                &[f64::NAN, 5.0],
                1_000,
                3_000,
                1_000,
                5_000,
                "linear",
            )
            .unwrap_err(),
            SeriesError::GridPointOutOfRange { .. }
        ));
        // All-missing, invalid scalars, unknown kind.
        assert_eq!(
            compute_upsample_series(
                &[0, 1_000],
                &[f64::NAN, f64::NAN],
                0,
                1_001,
                1_000,
                0,
                "linear"
            )
            .unwrap_err(),
            SeriesError::AllMissing
        );
        assert_eq!(
            compute_upsample_series(&timestamps, &values, 0, 0, 1_000, 0, "linear").unwrap_err(),
            SeriesError::InvalidWindow {
                start_ms: 0,
                end_ms: 0
            }
        );
        assert_eq!(
            compute_upsample_series(&timestamps, &values, 0, 1_001, 0, 0, "linear").unwrap_err(),
            SeriesError::InvalidStep { step_ms: 0 }
        );
        assert_eq!(
            compute_upsample_series(&timestamps, &values, 0, 1_001, 1_000, -1, "linear")
                .unwrap_err(),
            SeriesError::InvalidMaxGap { max_gap_ms: -1 }
        );
        assert_eq!(
            compute_upsample_series(&timestamps, &values, 0, 1_001, 1_000, 0, "quadratic")
                .unwrap_err(),
            SeriesError::UnknownInterpolationKind("quadratic".to_owned())
        );
    }

    #[test]
    fn all_missing_precedence_is_scalar_then_kind_then_all_missing() {
        // Shared §3 order for all three §10.6 exports: series
        // structure (stage 1), then scalar/method/kind parsing
        // (stage 2), then the `AllMissing` domain decision. In
        // `upsample_series` that decision precedes the
        // `TooManyPoints` grid budget. Pinned here so the three
        // exports cannot drift apart again.
        let timestamps = [0_i64, 1_000];
        let all_missing = [f64::NAN, f64::NAN];
        // impute_series: method parsing decides the outcome —
        // unknown method wins over `AllMissing`, and `zero_fill`
        // (parsed first) is the all-missing exception.
        assert_eq!(
            compute_impute_series(&timestamps, &all_missing, "forward_fill").unwrap_err(),
            SeriesError::AllMissing
        );
        assert_eq!(
            compute_impute_series(&timestamps, &all_missing, "back_fill").unwrap_err(),
            SeriesError::AllMissing
        );
        assert_eq!(
            compute_impute_series(&timestamps, &all_missing, "ffill").unwrap_err(),
            SeriesError::UnknownImputeMethod("ffill".to_owned())
        );
        assert_eq!(
            compute_impute_series(&timestamps, &all_missing, "").unwrap_err(),
            SeriesError::UnknownImputeMethod(String::new())
        );
        assert_eq!(
            compute_impute_series(&timestamps, &all_missing, "zero_fill")
                .unwrap_or_else(|e| panic!("all-missing zero fill failed: {e}")),
            vec![0.0, 0.0]
        );
        // interpolate_series: `max_gap_ms` before kind, both
        // before `AllMissing`.
        assert_eq!(
            compute_interpolate_series(&timestamps, &all_missing, "linear", 1_000).unwrap_err(),
            SeriesError::AllMissing
        );
        for kind in ["linear", "nearest", "previous", "next", "cubic_spline"] {
            assert_eq!(
                compute_interpolate_series(&timestamps, &all_missing, kind, 1_000).unwrap_err(),
                SeriesError::AllMissing,
                "{kind} all-missing with valid scalars"
            );
        }
        assert_eq!(
            compute_interpolate_series(&timestamps, &all_missing, "polynomial", 1_000).unwrap_err(),
            SeriesError::UnknownInterpolationKind("polynomial".to_owned())
        );
        assert_eq!(
            compute_interpolate_series(&timestamps, &all_missing, "linear", -1).unwrap_err(),
            SeriesError::InvalidMaxGap { max_gap_ms: -1 }
        );
        // Both invalid: the scalar (`max_gap_ms`) precedes the kind.
        assert_eq!(
            compute_interpolate_series(&timestamps, &all_missing, "polynomial", -1).unwrap_err(),
            SeriesError::InvalidMaxGap { max_gap_ms: -1 }
        );
        // upsample_series: window, then step, then `max_gap_ms`,
        // then kind — each before `AllMissing`.
        assert_eq!(
            compute_upsample_series(&timestamps, &all_missing, 0, 1_001, 1_000, 0, "linear")
                .unwrap_err(),
            SeriesError::AllMissing
        );
        assert_eq!(
            compute_upsample_series(&timestamps, &all_missing, 0, 0, 1_000, 0, "linear")
                .unwrap_err(),
            SeriesError::InvalidWindow {
                start_ms: 0,
                end_ms: 0
            }
        );
        assert_eq!(
            compute_upsample_series(&timestamps, &all_missing, 0, 1_001, 0, 0, "linear")
                .unwrap_err(),
            SeriesError::InvalidStep { step_ms: 0 }
        );
        assert_eq!(
            compute_upsample_series(&timestamps, &all_missing, 0, 1_001, -5, 0, "linear")
                .unwrap_err(),
            SeriesError::InvalidStep { step_ms: -5 }
        );
        assert_eq!(
            compute_upsample_series(&timestamps, &all_missing, 0, 1_001, 1_000, -1, "linear")
                .unwrap_err(),
            SeriesError::InvalidMaxGap { max_gap_ms: -1 }
        );
        assert_eq!(
            compute_upsample_series(&timestamps, &all_missing, 0, 1_001, 1_000, 0, "quadratic")
                .unwrap_err(),
            SeriesError::UnknownInterpolationKind("quadratic".to_owned())
        );
        // Pairs of invalid scalars pin the intra-stage-2 order.
        assert_eq!(
            compute_upsample_series(&timestamps, &all_missing, 0, 0, 0, -1, "quadratic")
                .unwrap_err(),
            SeriesError::InvalidWindow {
                start_ms: 0,
                end_ms: 0
            }
        );
        assert_eq!(
            compute_upsample_series(&timestamps, &all_missing, 0, 1_001, 0, -1, "quadratic")
                .unwrap_err(),
            SeriesError::InvalidStep { step_ms: 0 }
        );
        assert_eq!(
            compute_upsample_series(&timestamps, &all_missing, 0, 1_001, 1_000, -1, "quadratic")
                .unwrap_err(),
            SeriesError::InvalidMaxGap { max_gap_ms: -1 }
        );
        // `AllMissing` precedes the `TooManyPoints` budget: an
        // all-missing series on a 2,000,000-point grid (over the
        // 1,000,000 cap) is `AllMissing`, while the same grid over
        // an observed series is `TooManyPoints`.
        assert_eq!(
            compute_upsample_series(&timestamps, &all_missing, 0, 2_000_000, 1, 0, "linear")
                .unwrap_err(),
            SeriesError::AllMissing
        );
        assert_eq!(
            compute_upsample_series(&timestamps, &[1.0, 2.0], 0, 2_000_000, 1, 0, "linear")
                .unwrap_err(),
            SeriesError::TooManyPoints {
                count: 2_000_000,
                limit: 1_000_000,
            }
        );
        // Stage 1 still precedes stage 2: a duplicate timestamp
        // beside NaNs wins over both scalars and `AllMissing`.
        assert!(matches!(
            compute_interpolate_series(&[0, 0], &all_missing, "polynomial", -1).unwrap_err(),
            SeriesError::DuplicateTimestamp { .. }
        ));
        assert!(matches!(
            compute_upsample_series(&[0, 0], &all_missing, 0, 0, 0, -1, "quadratic").unwrap_err(),
            SeriesError::DuplicateTimestamp { .. }
        ));
        assert!(matches!(
            compute_impute_series(&[0, 0], &all_missing, "ffill").unwrap_err(),
            SeriesError::DuplicateTimestamp { .. }
        ));
    }

    #[test]
    fn upsample_linear_finite_input_matches_compute_upsample_linear_exactly() {
        use crate::resampling::compute_upsample_linear;

        // Irregular finite axis: grid points land on and between
        // samples, so values, timestamps, and error indices are
        // all exercised. Kind `"linear"` on finite-only input must
        // reproduce `upsample_series_linear` exactly (contract
        // §10.6) — pinned by direct equality, not hand literals.
        let timestamps = [0_i64, 700, 2_000, 3_100];
        let values = [0.0, 7.0, -3.0, 10.0];
        let generic = compute_upsample_series(&timestamps, &values, 0, 3_101, 500, 1_300, "linear");
        let linear = compute_upsample_linear(&timestamps, &values, 0, 3_101, 500, 1_300);
        assert!(
            generic.is_ok(),
            "finite linear upsample failed: {generic:?}"
        );
        assert_eq!(generic, linear);
        // Gap-gated case: the 700 -> 2000 bracketing gap (1300 ms)
        // over a 1299 ms budget. Values cannot drift because the
        // error itself (variant, original index, gap, budget) is
        // compared directly.
        let generic_gap =
            compute_upsample_series(&timestamps, &values, 0, 3_101, 500, 1_299, "linear");
        let linear_gap = compute_upsample_linear(&timestamps, &values, 0, 3_101, 500, 1_299);
        assert_eq!(generic_gap, linear_gap);
        assert_eq!(
            generic_gap.unwrap_err(),
            SeriesError::GapTooLarge {
                index: 2,
                gap_ms: 1_300,
                max_gap_ms: 1_299,
            }
        );
        // Out-of-range (extrapolation) case, the same equality.
        let generic_range =
            compute_upsample_series(&timestamps, &values, -500, 3_101, 500, 1_300, "linear");
        let linear_range = compute_upsample_linear(&timestamps, &values, -500, 3_101, 500, 1_300);
        assert_eq!(generic_range, linear_range);
        assert!(matches!(
            generic_range.unwrap_err(),
            SeriesError::GridPointOutOfRange { .. }
        ));
    }

    #[test]
    fn cubic_spline_defensive_branches_and_extremes() {
        // Direct internal-helper checks for the defensive branches
        // the public gates make unreachable (documented invariants,
        // exercised here so they cannot silently rot).
        assert_eq!(
            CubicSpline::new(&[0], &[1.0]).unwrap_err(),
            SeriesError::InsufficientSamples {
                required: 2,
                actual: 1
            }
        );
        assert_eq!(
            CubicSpline::new(&[5, 5], &[1.0, 2.0]).unwrap_err(),
            SeriesError::ZeroDuration
        );
        // A zero internal gap (duplicate timestamps passed straight
        // to the builder) is a zero normalised width.
        assert_eq!(
            CubicSpline::new(&[0, 0, 1_000], &[1.0, 2.0, 3.0]).unwrap_err(),
            SeriesError::ZeroDuration
        );
        // Three-point slope overflow errors instead of emitting inf.
        assert_eq!(
            CubicSpline::new(&[0, 1_000, 2_000], &[1e308, -1e308, 1e308]).unwrap_err(),
            SeriesError::NonFiniteResult
        );
        // Crafted (non-positive) widths drive both Thomas pivots to
        // zero: the first-row pivot, then the second-row pivot.
        assert_eq!(
            CubicSpline::solve_interior_seconds(&[1.0, -1.0, 1.0], &[0.0, 1.0, 2.0, 3.0])
                .unwrap_err(),
            SeriesError::SingularDesign
        );
        assert_eq!(
            CubicSpline::solve_interior_seconds(&[1.0, 1.0, -1.0], &[0.0, 1.0, 2.0, 3.0])
                .unwrap_err(),
            SeriesError::SingularDesign
        );
        // Zero-duration intervals in evaluation helpers.
        let built = CubicSpline::new(&[0, 1_000], &[0.0, 1.0])
            .unwrap_or_else(|e| panic!("spline build failed: {e}"));
        assert_eq!(
            built.evaluate(&[0, 0], &[0.0, 1.0], 0, 0).unwrap_err(),
            SeriesError::ZeroDuration
        );
        assert_eq!(
            built.evaluate(&[0, 1_000], &[0.0, 1.0], 5, 0).unwrap_err(),
            { SeriesError::ArithmeticOverflow }
        );
        let mut spline: Option<CubicSpline> = None;
        assert_eq!(
            evaluate_between(
                InterpolationKind::Linear,
                &[0, 0],
                &[1.0, 2.0],
                0,
                0,
                &mut spline,
            )
            .unwrap_err(),
            SeriesError::ZeroDuration
        );
        // Extreme alternating values: cubic build overflows its
        // slopes and errors (never a non-finite evaluation), while
        // an exact-only grid never builds the spline at all.
        let extremes = [1e308, -1e308, 1e308, -1e308];
        assert_eq!(
            evaluate_between(
                InterpolationKind::CubicSplineKind,
                &[0, 1_000, 2_000, 3_000],
                &extremes,
                0,
                500,
                &mut spline,
            )
            .unwrap_err(),
            SeriesError::NonFiniteResult
        );
        let exact_only = compute_upsample_series(
            &[0, 1_000],
            &[1e308, -1e308],
            0,
            1_001,
            1_000,
            0,
            "cubic_spline",
        )
        .unwrap_or_else(|e| panic!("exact-only cubic grid failed: {e}"));
        assert_eq!(exact_only.values, vec![1e308, -1e308]);
    }

    #[test]
    fn missing_error_codes_and_messages_are_stable() {
        for (error, code) in [
            (SeriesError::AllMissing, "ALL_MISSING"),
            (
                SeriesError::UnresolvedMissing { index: 3 },
                "UNRESOLVED_MISSING",
            ),
            (
                SeriesError::UnknownImputeMethod("x".to_owned()),
                "UNKNOWN_IMPUTE_METHOD",
            ),
            (
                SeriesError::UnknownInterpolationKind("x".to_owned()),
                "UNKNOWN_INTERPOLATION_KIND",
            ),
        ] {
            let message = error.boundary_message();
            assert!(
                message.starts_with(&format!("[{code}] ")),
                "unexpected boundary message: {message}"
            );
        }
    }
}
