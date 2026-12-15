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
    checked_feature_entries, median_value, rolling_window_slope,
    rolling_window_std_and_autocorrelation, window_centred_params,
};
use crate::limits::{MAX_EWMA_STD_VISITS, MAX_ROLLING_WINDOW_SAMPLES};
use crate::stats::shifted_scaled_values;
use crate::validation::{
    checked_work, ewma_alpha, finite_checked, mean_from_sum, parse_ewma_mode, parse_rolling_kind,
    validate_series, EwmaMode, RollingKind,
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

/// Validate the count-window shape (`window >= 1`,
/// `1 <= min_periods <= window`, and `min_periods <= n` so at least
/// one anchor can ever emit) and return the emitted windows: one
/// clipped `[lo, hi)` range per anchor whose clipped sample count
/// is at least `min_periods`, in anchor order, plus their total
/// sample count (the work-budget quantity).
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
fn emitted_count_windows(
    n: usize,
    kind: RollingKind,
    window: u32,
    min_periods: u32,
) -> Result<(Vec<(usize, usize)>, u128), SeriesError> {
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
    let mut ranges = Vec::new();
    let mut total: u128 = 0;
    for anchor in 0..n {
        let (lo, hi) = clipped_count_range(kind, anchor, n, window_usize);
        let size = hi - lo;
        if size >= min_usize {
            ranges.push((lo, hi));
            total += size as u128;
        }
    }
    Ok((ranges, total))
}

/// Count-based rolling mean: one mean per *emitted* anchor (see
/// [`emitted_count_windows`] for the emission/boundary rule), over
/// the clipped observation-count window of the requested `kind`.
/// Windows count observations, never milliseconds, so irregular
/// spacing (including across large gaps) changes nothing. Each
/// window is aggregated purely from its own samples (sequential
/// sum, no sliding subtraction), so an overflowing window sum
/// errors the whole call. Work budget: the emitted total window
/// samples, checked against `MAX_ROLLING_WINDOW_SAMPLES` before any
/// window is summed.
pub(crate) fn compute_rolling_mean_window(
    timestamps_ms: &[i64],
    values: &[f64],
    kind: &str,
    window: u32,
    min_periods: u32,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let kind = parse_rolling_kind(kind)?;
    let (ranges, total) = emitted_count_windows(values.len(), kind, window, min_periods)?;
    checked_work(
        "rolling_mean_window_series",
        total,
        MAX_ROLLING_WINDOW_SAMPLES,
    )?;
    let mut output = Vec::with_capacity(ranges.len());
    for &(lo, hi) in &ranges {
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
    let (ranges, total) = emitted_count_windows(values.len(), kind, window, min_periods)?;
    checked_work(
        "rolling_std_window_series",
        total,
        MAX_ROLLING_WINDOW_SAMPLES,
    )?;
    let mut output = Vec::with_capacity(ranges.len());
    for &(lo, hi) in &ranges {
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
    let (ranges, total) = emitted_count_windows(values.len(), kind, window, min_periods)?;
    let entries = checked_feature_entries(ranges.len(), 7)?;
    checked_work(
        "rolling_features_window_series",
        total,
        MAX_ROLLING_WINDOW_SAMPLES,
    )?;
    let mut output = Vec::with_capacity(entries);
    for &(lo, hi) in &ranges {
        let window_timestamps = timestamps_ms
            .get(lo..hi)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let window_values = values.get(lo..hi).ok_or(SeriesError::ArithmeticOverflow)?;
        let params = window_centred_params(window_values)?;
        let mean = mean_from_sum(params.sum, window_values.len())?;
        let (std, autocorrelation) =
            rolling_window_std_and_autocorrelation(window_values, &params)?;
        output.push(mean);
        output.push(std);
        output.push(params.min);
        output.push(params.max);
        output.push(median_value(window_values)?);
        output.push(rolling_window_slope(
            window_timestamps,
            window_values,
            &params,
        )?);
        output.push(autocorrelation);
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

/// EWMA mean of already-validated finite values (shared by the
/// mean export and the scaled deviation computation).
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

/// Backward EWMA weight iterator for the deviation computation:
/// yields `(index, weight)` for `j = t, t-1, .., 0` at anchor `t`
/// (callers use `t >= 1`). For `adjust = true` the weights are the
/// *unnormalised* `(1-alpha)^(t-j)` (the caller divides by their
/// sum); for `adjust = false` they are the normalised weights of
/// the recursive mean — `alpha * (1-alpha)^(t-j)` for `j >= 1` and
/// `(1-alpha)^t` for `j = 0` — generated backwards so no `powf` is
/// needed and old weights simply underflow to `0.0` exactly as the
/// direct formula's would.
struct EwmaWeights {
    next_index: usize,
    weight: f64,
    weight_at_one: f64,
    alpha: f64,
    decay: f64,
    adjust: bool,
    finished: bool,
}

impl EwmaWeights {
    fn new(anchor: usize, alpha: f64, adjust: bool) -> Self {
        Self {
            next_index: anchor,
            weight: if adjust { 1.0 } else { alpha },
            weight_at_one: 0.0,
            alpha,
            decay: 1.0 - alpha,
            adjust,
            finished: false,
        }
    }
}

impl Iterator for EwmaWeights {
    type Item = (usize, f64);

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        if self.next_index == 0 {
            self.finished = true;
            let weight = if self.adjust {
                self.weight
            } else {
                self.weight_at_one * self.decay / self.alpha
            };
            return Some((0, weight));
        }
        let index = self.next_index;
        let weight = self.weight;
        if index == 1 {
            self.weight_at_one = weight;
        }
        self.next_index -= 1;
        self.weight = weight * self.decay;
        Some((index, weight))
    }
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
/// Direct evaluation visits every prefix sample twice (mean, then
/// centred squares) per anchor: work `n * (n + 1)` pair visits,
/// budgeted at `MAX_EWMA_STD_VISITS` before any statistic runs.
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
    for anchor in 1..n {
        // Pass 1: weight sum (adjust only; the adjust=false weights
        // are already normalised) and the direct weighted mean, so
        // the centred squares below are taken around the very mean
        // the same weights imply.
        let mut weight_sum = 0.0_f64;
        let mut weighted_sum = 0.0_f64;
        for (index, weight) in EwmaWeights::new(anchor, alpha, adjust) {
            weight_sum += weight;
            weighted_sum += weight * scaled[index];
        }
        if !weight_sum.is_finite() || weight_sum <= 0.0 {
            return Err(SeriesError::NonFiniteResult);
        }
        let mean = finite_checked(weighted_sum / weight_sum)?;
        let mut variance_pop = 0.0_f64;
        let mut squared_weight_sum = 0.0_f64;
        for (index, weight) in EwmaWeights::new(anchor, alpha, adjust) {
            let normalised = finite_checked(weight / weight_sum)?;
            let centred = finite_checked(scaled[index] - mean)?;
            variance_pop += normalised * centred * centred;
            squared_weight_sum += normalised * normalised;
        }
        if !variance_pop.is_finite() || !squared_weight_sum.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        let denominator = 1.0 - squared_weight_sum;
        if denominator <= 0.0 {
            return Err(SeriesError::NonFiniteResult);
        }
        let variance = finite_checked(variance_pop / denominator)?;
        if variance < 0.0 {
            return Err(SeriesError::NonFiniteResult);
        }
        output.push(finite_checked(scale * variance.sqrt())?);
    }
    Ok(output)
}
