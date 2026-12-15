//! Input validation and finite-output primitives: `&str` option
//! parsing, series/window structural checks, finite-checked scalar
//! helpers, and the generic pre-computation work-budget guard.

use crate::error::SeriesError;

/// Placeholder summary modes selectable through the `&str` options input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SummaryMode {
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
pub(crate) fn parse_summary_mode(options: &str) -> Result<SummaryMode, SeriesError> {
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
pub(crate) enum Aggregation {
    Mean,
    Sum,
    Min,
    Max,
    Count,
}

/// Parse the downsample aggregation argument (trimmed, case-sensitive).
pub(crate) fn parse_aggregation(aggregation: &str) -> Result<Aggregation, SeriesError> {
    match aggregation.trim() {
        "mean" => Ok(Aggregation::Mean),
        "sum" => Ok(Aggregation::Sum),
        "min" => Ok(Aggregation::Min),
        "max" => Ok(Aggregation::Max),
        "count" => Ok(Aggregation::Count),
        other => Err(SeriesError::UnknownAggregation(other.to_owned())),
    }
}

/// ADF deterministic-regressor specification (`&str` at the boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AdfRegression {
    /// `"n"`: no constant, no trend.
    None,
    /// `"c"`: constant only (the statsmodels default).
    Constant,
    /// `"ct"`: constant and linear trend.
    ConstantTrend,
    /// `"ctt"`: constant, linear and quadratic trend.
    ConstantTrendQuadratic,
}

impl AdfRegression {
    /// Number of deterministic regressors appended after the lagged
    /// level and lagged differences (statsmodels' `ntrend`).
    pub(crate) const fn deterministic_count(self) -> usize {
        match self {
            Self::None => 0,
            Self::Constant => 1,
            Self::ConstantTrend => 2,
            Self::ConstantTrendQuadratic => 3,
        }
    }
}

/// Parse the ADF regression argument (trimmed, case-sensitive).
pub(crate) fn parse_adf_regression(regression: &str) -> Result<AdfRegression, SeriesError> {
    match regression.trim() {
        "n" => Ok(AdfRegression::None),
        "c" => Ok(AdfRegression::Constant),
        "ct" => Ok(AdfRegression::ConstantTrend),
        "ctt" => Ok(AdfRegression::ConstantTrendQuadratic),
        other => Err(SeriesError::UnknownRegression(other.to_owned())),
    }
}

/// Seasonal-decomposition model selectable through the `&str` argument.
/// Like the downsample aggregation there is no empty-string default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SeasonalModel {
    Additive,
    Multiplicative,
}

/// Parse the seasonal model argument (trimmed, case-sensitive).
pub(crate) fn parse_seasonal_model(model: &str) -> Result<SeasonalModel, SeriesError> {
    match model.trim() {
        "additive" => Ok(SeasonalModel::Additive),
        "multiplicative" => Ok(SeasonalModel::Multiplicative),
        other => Err(SeriesError::UnknownSeasonalModel(other.to_owned())),
    }
}

/// Explicit imputation method for the opt-in NaN-as-missing export
/// (`impute_series`, contract §10.5). No empty-string default: the
/// caller must state how missing samples are filled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImputationMethod {
    /// `"forward_fill"`: each missing sample takes the last observed
    /// value; a leading missing run is an `UnfillableMissing` error.
    Forward,
    /// `"back_fill"`: each missing sample takes the next observed
    /// value; a trailing missing run is an `UnfillableMissing` error.
    Back,
    /// `"zero_fill"`: each missing sample takes `0.0`; defined even
    /// when no sample is observed.
    Zero,
}

/// Parse the imputation method argument (trimmed, case-sensitive).
pub(crate) fn parse_imputation_method(method: &str) -> Result<ImputationMethod, SeriesError> {
    match method.trim() {
        "forward_fill" => Ok(ImputationMethod::Forward),
        "back_fill" => Ok(ImputationMethod::Back),
        "zero_fill" => Ok(ImputationMethod::Zero),
        other => Err(SeriesError::UnknownImputationMethod(other.to_owned())),
    }
}

/// Interpolation kind for the opt-in generalized upsampling export
/// (`upsample_series`, contract §10.5). `"previous"`/`"next"` are the
/// step kinds; `"cubic"` is the `SciPy` `CubicSpline` not-a-knot spline.
/// A global polynomial kind is deliberately not offered (see the
/// contract §10.5 stability note).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InterpolationKind {
    /// `"linear"`: weighted linear interpolation (the legacy kind).
    Linear,
    /// `"nearest"`: the nearer bracketing observed value; an exact
    /// midpoint tie takes the previous value (`SciPy` `interp1d`
    /// `kind="nearest"` behaviour, verified in the harness).
    Nearest,
    /// `"previous"`: step holding the previous observed value.
    Previous,
    /// `"next"`: step taking the next observed value.
    Next,
    /// `"cubic"`: not-a-knot cubic spline (`SciPy` `CubicSpline`
    /// default boundary condition).
    Cubic,
}

/// Parse the interpolation-kind argument (trimmed, case-sensitive).
pub(crate) fn parse_interpolation_kind(kind: &str) -> Result<InterpolationKind, SeriesError> {
    match kind.trim() {
        "linear" => Ok(InterpolationKind::Linear),
        "nearest" => Ok(InterpolationKind::Nearest),
        "previous" => Ok(InterpolationKind::Previous),
        "next" => Ok(InterpolationKind::Next),
        "cubic" => Ok(InterpolationKind::Cubic),
        other => Err(SeriesError::UnknownInterpolationKind(other.to_owned())),
    }
}

/// Univariate feature-selection method (`&str` at the boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SelectionMethod {
    /// `"pearson"`: `SciPy` `pearsonr` correlation coefficient.
    Pearson,
    /// `"spearman"`: `SciPy` `spearmanr` rank correlation coefficient.
    Spearman,
    /// `"f_regression"`: scikit-learn univariate F-statistic.
    FRegression,
    /// `"mutual_info"`: scikit-learn `mutual_info_regression`.
    MutualInfo,
}

/// Parse the feature-selection method argument (trimmed, case-sensitive).
pub(crate) fn parse_selection_method(method: &str) -> Result<SelectionMethod, SeriesError> {
    match method.trim() {
        "pearson" => Ok(SelectionMethod::Pearson),
        "spearman" => Ok(SelectionMethod::Spearman),
        "f_regression" => Ok(SelectionMethod::FRegression),
        "mutual_info" => Ok(SelectionMethod::MutualInfo),
        other => Err(SeriesError::UnknownSelectionMethod(other.to_owned())),
    }
}

/// Require a non-empty, strictly increasing timestamp axis.
///
/// Duplicates and decreases are distinct errors so callers can tell a
/// double-written sample from merely unsorted input. An all-equal axis
/// of length >= 2 therefore fails as a duplicate at index 1. A single
/// timestamp is valid.
pub(crate) fn validate_timestamps(timestamps_ms: &[i64]) -> Result<(), SeriesError> {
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
pub(crate) fn validate_values(values: &[f64]) -> Result<(), SeriesError> {
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(SeriesError::NonFiniteValue { index });
        }
    }
    Ok(())
}

/// Canonical series validation, in deterministic order: equal lengths,
/// non-empty, strictly increasing timestamps, finite values.
pub(crate) fn validate_series(timestamps_ms: &[i64], values: &[f64]) -> Result<(), SeriesError> {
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
pub(crate) const fn validate_window(start_ms: i64, end_ms: i64) -> Result<(), SeriesError> {
    if start_ms >= end_ms {
        return Err(SeriesError::InvalidWindow { start_ms, end_ms });
    }
    Ok(())
}

/// Validate then sum `values`, rejecting a non-finite (overflowed) sum.
pub(crate) fn finite_sum(values: &[f64]) -> Result<f64, SeriesError> {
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
pub(crate) fn mean_from_sum(sum: f64, count: usize) -> Result<f64, SeriesError> {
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
pub(crate) fn compute_mean(values: &[f64]) -> Result<f64, SeriesError> {
    let sum = finite_sum(values)?;
    mean_from_sum(sum, values.len())
}

/// Smallest value of a non-empty slice (callers guarantee non-empty and
/// finite; the result is still checked finite before returning).
pub(crate) fn min_value(values: &[f64]) -> Result<f64, SeriesError> {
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
pub(crate) fn max_value(values: &[f64]) -> Result<f64, SeriesError> {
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

/// Return `value` if finite, else a `NonFiniteResult` error. The single
/// finite-check used by the analytics below.
pub(crate) const fn finite_checked(value: f64) -> Result<f64, SeriesError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SeriesError::NonFiniteResult)
    }
}

/// Reject a deterministic work estimate above its budget.
///
/// `work` is computed in `u128` from already-validated shape counts
/// (input sizes, window sizes, fixed optimiser budgets), so the check
/// itself is `O(1)` or `O(n)` pointer scans only — never the heavy
/// computation it guards. `operation` is the exported function name
/// carried into the JS error message.
pub(crate) const fn checked_work(
    operation: &'static str,
    work: u128,
    limit: usize,
) -> Result<(), SeriesError> {
    if work > limit as u128 {
        return Err(SeriesError::TooMuchWork {
            operation,
            work,
            limit,
        });
    }
    Ok(())
}
