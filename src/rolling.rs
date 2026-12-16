//! Count-based and exponentially-weighted rolling windows
//! (contract §10.7): observation-count trailing/centred/forward
//! windows for the rolling mean, population standard deviation, and
//! rolling feature rows, plus EWMA mean/standard deviation with an
//! explicit alpha/span/halflife parameterisation and adjust rule.
//!
//! These are additive exports: the pre-existing trailing *time*
//! windows (`rolling_mean_series`, `rolling_std_series`,
//! `rolling_features_series`) keep their signatures, semantics, and
//! work budget unchanged and stay the default.

use crate::error::SeriesError;
use crate::features::{
    checked_feature_entries, rolling_window_selected_features,
    rolling_window_std_and_autocorrelation, window_centred_params,
};
use crate::limits::{MAX_EWMA_STD_VISITS, MAX_ROLLING_WINDOW_SAMPLES};
use crate::stats::shifted_scaled_values;
use crate::validation::{
    checked_work, ewma_alpha, finite_checked, mean_from_sum, parse_ewma_mode,
    parse_rolling_feature_columns, parse_rolling_kind, validate_series, EwmaMode,
    RollingFeatureColumn, RollingKind, ALL_ROLLING_FEATURE_COLUMNS,
};

/// Nominal (unclipped) half-open observation-index range
/// `[lo, hi)` of the count window anchored at `anchor`:
///
/// * `TrailingCount`: `[anchor - window + 1, anchor + 1)`.
/// * `Centred`: `[anchor - window/2, anchor - window/2 + window)`
///   (integer division) — the pandas `center=True` alignment: for
///   odd `window = 2k+1` that is `[anchor-k, anchor+k]` inclusive,
///   for even `window = 2k` it is `[anchor-k, anchor+k-1]`.
/// * `Forward`: `[anchor, anchor + window)`.
///
/// Signed `i128` arithmetic keeps anchors at the series edges (and
/// absurd `window` values) from wrapping; callers clip the result
/// to `[0, n)`.
fn nominal_count_range(kind: RollingKind, anchor: usize, window: usize) -> (i128, i128) {
    let anchor = i128::try_from(anchor).unwrap_or(i128::MAX);
    let window = i128::try_from(window).unwrap_or(i128::MAX);
    match kind {
        RollingKind::TrailingCount => (anchor - window + 1, anchor + 1),
        RollingKind::Centred => {
            let lo = anchor - window / 2;
            (lo, lo + window)
        }
        RollingKind::Forward => (anchor, anchor + window),
    }
}

/// Clip a nominal range to `[0, n)` as `(lo, hi)` index pair. The
/// nominal bounds are within `i128` distance of the anchor, so the
/// clamped values always fit in `usize` when `n` does.
fn clipped_count_range(
    kind: RollingKind,
    anchor: usize,
    n: usize,
    window: usize,
) -> (usize, usize) {
    let (lo, hi) = nominal_count_range(kind, anchor, window);
    let n128 = i128::try_from(n).unwrap_or(i128::MAX);
    let lo = lo.clamp(0, n128);
    let hi = hi.clamp(0, n128);
    (
        usize::try_from(lo).unwrap_or(n),
        usize::try_from(hi).unwrap_or(n),
    )
}

/// Allocation-free count-window plan: how many anchors emit, the
/// total emitted sample count (the work-budget quantity), and the
/// validated `usize` window shape the range iterator reuses.
#[derive(Debug, Clone, Copy)]
struct CountWindowPlan {
    emitted: usize,
    total_samples: u128,
    window: usize,
    min_periods: usize,
}

/// Validate the count-window shape (`window >= 1`,
/// `1 <= min_periods <= window`, and `min_periods <= n` so at least
/// one anchor can ever emit) and return its plan in one
/// allocation-free scan: the count of anchors whose clipped sample
/// count is at least `min_periods`, plus their total sample count.
///
/// Boundary rule (§10.7): anchors whose clipped window holds fewer
/// than `min_periods` samples are *omitted* — never emitted as NaN
/// or as a partial statistic the caller did not ask for. With
/// `min_periods == window` (the full-window setting) only anchors
/// whose whole nominal window lies inside the series emit: the
/// first `window - 1` trailing anchors, the `window/2`-ish centred
/// edge anchors, and the final `window - 1` forward anchors drop
/// out. `window > n` is allowed with `min_periods <= n`: every
/// emitted window is then the clipped range.
///
/// Callers run the work-budget check (and, for feature rows, the
/// entry-cap check) on this plan *before* iterating ranges with
/// [`EmittedCountWindows`] or allocating the output, so an
/// over-budget request fails with `TooMuchWork`/`TooManyFeatures`
/// without any `O(n)` range allocation having happened.
fn count_window_plan(
    n: usize,
    kind: RollingKind,
    window: u32,
    min_periods: u32,
) -> Result<CountWindowPlan, SeriesError> {
    if window == 0 || min_periods == 0 || min_periods > window {
        return Err(SeriesError::InvalidRollingCount {
            window,
            min_periods,
        });
    }
    let window_usize = usize::try_from(window).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let min_usize = usize::try_from(min_periods).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if min_usize > n {
        return Err(SeriesError::InsufficientSamples {
            required: min_usize,
            actual: n,
        });
    }
    let mut emitted: usize = 0;
    let mut total: u128 = 0;
    for anchor in 0..n {
        let (lo, hi) = clipped_count_range(kind, anchor, n, window_usize);
        let size = hi - lo;
        if size >= min_usize {
            emitted += 1;
            total += size as u128;
        }
    }
    Ok(CountWindowPlan {
        emitted,
        total_samples: total,
        window: window_usize,
        min_periods: min_usize,
    })
}

/// Allocation-free iterator over the emitted clipped `[lo, hi)`
/// ranges of a validated [`CountWindowPlan`], in anchor order.
/// Constructed only after the caller has run its budget checks on
/// the plan, so iterating (and the output allocation it feeds)
/// never precedes a `TooMuchWork`/`TooManyFeatures` rejection.
struct EmittedCountWindows {
    kind: RollingKind,
    n: usize,
    window: usize,
    min_periods: usize,
    anchor: usize,
}

impl EmittedCountWindows {
    const fn new(kind: RollingKind, n: usize, plan: &CountWindowPlan) -> Self {
        Self {
            kind,
            n,
            window: plan.window,
            min_periods: plan.min_periods,
            anchor: 0,
        }
    }
}

impl Iterator for EmittedCountWindows {
    type Item = (usize, usize);

    fn next(&mut self) -> Option<Self::Item> {
        while self.anchor < self.n {
            let anchor = self.anchor;
            self.anchor += 1;
            let (lo, hi) = clipped_count_range(self.kind, anchor, self.n, self.window);
            if hi - lo >= self.min_periods {
                return Some((lo, hi));
            }
        }
        None
    }
}

/// Count-based rolling mean: one mean per *emitted* anchor (see
/// [`count_window_plan`] for the emission/boundary rule), over
/// the clipped observation-count window of the requested `kind`.
/// Windows count observations, never milliseconds, so irregular
/// spacing (including across large gaps) changes nothing. Each
/// window is aggregated purely from its own samples (sequential
/// sum, no sliding subtraction), so an overflowing window sum
/// errors the whole call. Work budget: the emitted total window
/// samples, from the allocation-free plan scan, checked against
/// `MAX_ROLLING_WINDOW_SAMPLES` before any window is summed or the
/// output is allocated.
pub(crate) fn compute_rolling_mean_window(
    timestamps_ms: &[i64],
    values: &[f64],
    kind: &str,
    window: u32,
    min_periods: u32,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let kind = parse_rolling_kind(kind)?;
    let plan = count_window_plan(values.len(), kind, window, min_periods)?;
    checked_work(
        "rolling_mean_window_series",
        plan.total_samples,
        MAX_ROLLING_WINDOW_SAMPLES,
    )?;
    let mut output = Vec::with_capacity(plan.emitted);
    for (lo, hi) in EmittedCountWindows::new(kind, values.len(), &plan) {
        let window_values = values.get(lo..hi).ok_or(SeriesError::ArithmeticOverflow)?;
        let sum: f64 = window_values.iter().sum();
        output.push(mean_from_sum(sum, window_values.len())?);
    }
    Ok(output)
}

/// Count-based rolling population standard deviation (`ddof=0`),
/// mirroring [`compute_rolling_mean_window`]'s windows and emission
/// rule. A one-sample emitted window yields `0.0` (defined, unlike
/// the sample `ddof=1` standard deviation pandas defaults to).
pub(crate) fn compute_rolling_std_window(
    timestamps_ms: &[i64],
    values: &[f64],
    kind: &str,
    window: u32,
    min_periods: u32,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let kind = parse_rolling_kind(kind)?;
    let plan = count_window_plan(values.len(), kind, window, min_periods)?;
    checked_work(
        "rolling_std_window_series",
        plan.total_samples,
        MAX_ROLLING_WINDOW_SAMPLES,
    )?;
    let mut output = Vec::with_capacity(plan.emitted);
    for (lo, hi) in EmittedCountWindows::new(kind, values.len(), &plan) {
        let window_values = values.get(lo..hi).ok_or(SeriesError::ArithmeticOverflow)?;
        let params = window_centred_params(window_values)?;
        let (std, _) = rolling_window_std_and_autocorrelation(window_values, &params)?;
        output.push(std);
    }
    Ok(output)
}

/// Rolling feature rows over count-based windows (the §10.7
/// counterpart of the trailing-time `rolling_features_series`):
/// one `[mean, std, min, max, median, slope, autocorr_lag1]` row
/// per *emitted* anchor, with exactly the column definitions of
/// §10.2 evaluated over the emitted clipped window (population
/// std; OLS slope of value on timestamp-ms; lag-1 `adjusted=False`
/// autocorrelation in observation order; `0.0` slope/autocorr for
/// one-sample or constant windows). The mean/std columns are
/// identical to `rolling_mean_window_series` /
/// `rolling_std_window_series` for the same kind/window/
/// `min_periods`. EWMA has no finite window slice, so feature rows
/// are defined for the three count kinds only (§10.7).
///
/// Leakage (§10.2, extended): trailing-count rows use the anchor
/// sample, so they target strictly later samples; centred and
/// forward rows also read samples *after* the anchor, so pairing
/// them with the anchor as target leaks the future.
pub(crate) fn compute_rolling_features_window(
    timestamps_ms: &[i64],
    values: &[f64],
    kind: &str,
    window: u32,
    min_periods: u32,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let kind = parse_rolling_kind(kind)?;
    let plan = count_window_plan(values.len(), kind, window, min_periods)?;
    rolling_features_window_selected(
        timestamps_ms,
        values,
        kind,
        &plan,
        &ALL_ROLLING_FEATURE_COLUMNS,
        "rolling_features_window_series",
    )
}

/// Count-window rolling feature rows restricted to a caller-chosen
/// statistic subset/order (§10.11(c)): the §10.7 counterpart of
/// `rolling_features_window_series` (which is this export with all
/// seven columns in canonical order, byte-for-byte). `columns` is
/// the documented comma-separated list (see
/// `parse_rolling_feature_columns` in `src/validation.rs`); the
/// trailing-time counterpart is `compute_rolling_features_selected`
/// in `src/features.rs`. EWMA defines no finite window slice, so
/// there is deliberately no exponentially-weighted selected variant
/// (§10.7/§10.11). Validation order: series structure, kind string,
/// count-window shape/plan, column list, entry cap, work budget.
pub(crate) fn compute_rolling_features_window_selected(
    timestamps_ms: &[i64],
    values: &[f64],
    kind: &str,
    window: u32,
    min_periods: u32,
    columns: &str,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let kind = parse_rolling_kind(kind)?;
    let plan = count_window_plan(values.len(), kind, window, min_periods)?;
    let selected = parse_rolling_feature_columns(columns)?;
    rolling_features_window_selected(
        timestamps_ms,
        values,
        kind,
        &plan,
        &selected,
        "rolling_features_window_selected_series",
    )
}

/// Shared emitted-count-window feature-row loop behind
/// `compute_rolling_features_window` (all seven columns) and
/// `compute_rolling_features_window_selected` (caller subset): the
/// plan's entry cap and shared work budget are checked (naming
/// `operation` in the budget error) before any range is iterated.
fn rolling_features_window_selected(
    timestamps_ms: &[i64],
    values: &[f64],
    kind: RollingKind,
    plan: &CountWindowPlan,
    selected: &[RollingFeatureColumn],
    operation: &'static str,
) -> Result<Vec<f64>, SeriesError> {
    let entries = checked_feature_entries(plan.emitted, selected.len())?;
    checked_work(operation, plan.total_samples, MAX_ROLLING_WINDOW_SAMPLES)?;
    let mut output = Vec::with_capacity(entries);
    for (lo, hi) in EmittedCountWindows::new(kind, values.len(), plan) {
        let window_timestamps = timestamps_ms
            .get(lo..hi)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let window_values = values.get(lo..hi).ok_or(SeriesError::ArithmeticOverflow)?;
        output.extend(rolling_window_selected_features(
            window_timestamps,
            window_values,
            selected,
        )?);
    }
    Ok(output)
}

/// Resolve `alpha` for an EWMA export (see `ewma_alpha`), with the
/// standard-deviation exports additionally requiring `alpha < 1`:
/// at `alpha = 1` every weight sits on the current sample, the
/// bias-correction denominator `1 - sum(w^2)` is zero at every
/// step, and pandas reports NaN variance throughout — an error
/// here, never a fabricated `0.0` far from the current value.
fn ewma_alpha_for(
    mode: &str,
    parameter: f64,
    deviation: bool,
) -> Result<(EwmaMode, f64), SeriesError> {
    let mode = parse_ewma_mode(mode)?;
    let alpha = ewma_alpha(mode, parameter)?;
    if deviation && alpha >= 1.0 {
        return Err(SeriesError::InvalidEwmaParameter {
            mode: mode.name().to_owned(),
            parameter,
        });
    }
    Ok((mode, alpha))
}

/// Exponentially-weighted moving average (pandas `ewm(...).mean()`),
/// one output per observation, in observation order (`alpha` from
/// `"alpha"`/`"span"`/`"halflife"` per `ewma_alpha`):
///
/// * `adjust = false`: `y_0 = x_0`, then the recursion
///   `y_t = (1-alpha) * y_{t-1} + alpha * x_t`.
/// * `adjust = true` (the pandas default): the normalised weighted
///   average `y_t = sum_j (1-alpha)^(t-j) x_j / sum_j (1-alpha)^(t-j)`
///   over `j <= t`, evaluated by the algebraically identical convex
///   recurrence `y_t = ((W_t - 1) / W_t) * y_{t-1} + x_t / W_t` with
///   `W_t = 1 + (1-alpha) * W_{t-1}` (`W_0 = 1`), so no unnormalised
///   weighted sum (which could overflow for tiny alpha) is formed.
///
/// Each step is a convex combination of finite values and is
/// finite-checked, so opposite-sign extremes stay finite.
pub(crate) fn compute_ewma(
    timestamps_ms: &[i64],
    values: &[f64],
    mode: &str,
    parameter: f64,
    adjust: bool,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let (_, alpha) = ewma_alpha_for(mode, parameter, false)?;
    ewma_mean_values(values, alpha, adjust)
}

/// EWMA mean of already-validated finite values. Used by the mean
/// export only: `compute_ewma_std` maintains its own mean state on
/// the shift/scale-normalised series alongside its weighted
/// sum-of-squares and bias-correction recurrences (below), because
/// it needs the previous mean at every step.
fn ewma_mean_values(values: &[f64], alpha: f64, adjust: bool) -> Result<Vec<f64>, SeriesError> {
    let mut output = Vec::with_capacity(values.len());
    let mut current = *values.first().ok_or(SeriesError::EmptyInput)?;
    output.push(current);
    let decay = 1.0 - alpha;
    let mut weight_sum = 1.0_f64;
    for &value in &values[1..] {
        current = if adjust {
            weight_sum = finite_checked(1.0 + decay * weight_sum)?;
            let previous_share = finite_checked((weight_sum - 1.0) / weight_sum)?;
            finite_checked(previous_share * current + value / weight_sum)?
        } else {
            finite_checked(decay * current + alpha * value)?
        };
        output.push(current);
    }
    Ok(output)
}

/// Exponentially-weighted standard deviation (pandas
/// `ewm(...).std()`), one output per observation:
///
/// `std_t = sqrt( var_pop_t / (1 - sum_j w_j^2) )` for `t >= 1`,
/// where `w` are the normalised EWMA weights of the matching
/// `compute_ewma` adjust rule, `var_pop_t = sum_j w_j (x_j - mu_t)^2`
/// is the weighted population variance around the EWMA mean
/// `mu_t`, and the denominator is pandas' bias correction for
/// reliability weights (its sample-style EWMA variance; the
/// count-window standard deviations above stay population
/// `ddof=0` per §10.7). The first output (a single effective
/// sample, where pandas reports NaN) is `0.0`, matching the
/// anchor-only convention of `rolling_std_series`; `alpha = 1`
/// is rejected (see `ewma_alpha_for`). A constant series yields
/// all zeros.
///
/// Computed on the shift/scale-normalised series (as the
/// population moments are) so centred squares cannot overflow for
/// ordinary extremes; the result is rescaled and finite-checked.
///
/// Evaluation is West's one-pass incremental weighted recurrence
/// (beta = `1 - alpha`, `d_t = x_t - mu_{t-1}`), never the direct
/// `1 - sum_j w_j^2` subtraction:
///
/// * `adjust = true` (unnormalised weights `u_j = beta^(t-j)`,
///   `W_t = sum_j u_j`, `S_t = sum_j u_j (x_j - mu_t)^2`,
///   `D_t = W_t^2 - sum_j u_j^2`): `W_t = 1 + beta * W_{t-1}`,
///   `S_t = beta * S_{t-1} + (beta * W_{t-1} / W_t) * d_t^2`,
///   `D_t = 2 * beta * W_{t-1} + beta^2 * D_{t-1}`,
///   `mu_t = mu_{t-1} + d_t / W_t`, and
///   `var_t = S_t * W_t / D_t` (= `var_pop_t / (1 - sum w_j^2)`).
/// * `adjust = false` (normalised weights, `S_t` their weighted
///   sum of squared deviations, `D_t = 1 - sum_j w_j^2`):
///   `S_t = beta * S_{t-1} + alpha * beta * d_t^2`,
///   `D_t = beta^2 * D_{t-1} + 2 * alpha * beta`,
///   `mu_t = mu_{t-1} + alpha * d_t`, and `var_t = S_t / D_t`.
///
/// Every update is a sum of non-negative terms, so as
/// `alpha -> 1` (`beta -> 0`) the quantities that cancel in the
/// direct formula (`S_t` and `D_t` are both proportional to
/// `beta` there, and their ratio is the variance) keep full
/// relative accuracy instead of rounding `1 - sum_j w_j^2` to
/// zero (`alpha = 0.9999999999999999`, `adjust = true`) or losing
/// roughly `eps / beta` of it (`alpha = 0.999999999999`).
///
/// Work: one pass over the samples. The §9 admission ceiling is
/// nevertheless retained unchanged — counted work
/// `n * (n + 1) <= MAX_EWMA_STD_VISITS`, the former direct
/// evaluation's pair-visit count, kept so over-budget inputs
/// error exactly as before — and is checked before the scaled
/// copy is allocated or any statistic runs.
pub(crate) fn compute_ewma_std(
    timestamps_ms: &[i64],
    values: &[f64],
    mode: &str,
    parameter: f64,
    adjust: bool,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let (_, alpha) = ewma_alpha_for(mode, parameter, true)?;
    let n = values.len();
    let n128 = n as u128;
    checked_work("ewma_std_series", n128 * (n128 + 1), MAX_EWMA_STD_VISITS)?;
    let (scaled, scale) = shifted_scaled_values(values)?;
    if scale == 0.0 {
        return Ok(vec![0.0; n]);
    }
    let mut output = Vec::with_capacity(n);
    output.push(0.0);
    let decay = 1.0 - alpha;
    let mut mean = *scaled.first().ok_or(SeriesError::EmptyInput)?;
    // West state (see the doc comment): `weighted_ss` is `S_t`
    // (unnormalised under `adjust = true`, normalised under
    // `adjust = false`), `denominator` is `D_t`, and `weight_sum`
    // is `W_t` under `adjust = true` (unused otherwise).
    let mut weighted_ss = 0.0_f64;
    let mut denominator = 0.0_f64;
    let mut weight_sum = 1.0_f64;
    for &value in &scaled[1..] {
        let delta = finite_checked(value - mean)?;
        let variance = if adjust {
            let new_weight_sum = finite_checked(1.0 + decay * weight_sum)?;
            weighted_ss = finite_checked(
                decay * weighted_ss + (decay * weight_sum / new_weight_sum) * delta * delta,
            )?;
            denominator = finite_checked(2.0 * decay * weight_sum + decay * decay * denominator)?;
            mean = finite_checked(mean + delta / new_weight_sum)?;
            weight_sum = new_weight_sum;
            if denominator <= 0.0 {
                return Err(SeriesError::NonFiniteResult);
            }
            finite_checked(weighted_ss * weight_sum / denominator)?
        } else {
            weighted_ss = finite_checked(decay * weighted_ss + alpha * decay * delta * delta)?;
            denominator = finite_checked(decay * decay * denominator + 2.0 * alpha * decay)?;
            mean = finite_checked(mean + alpha * delta)?;
            if denominator <= 0.0 {
                return Err(SeriesError::NonFiniteResult);
            }
            finite_checked(weighted_ss / denominator)?
        };
        output.push(finite_checked(scale * variance.sqrt())?);
    }
    Ok(output)
}
