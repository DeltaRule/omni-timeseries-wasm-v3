//! Feature extraction and selection: past-only lag features,
//! differencing, time-windowed rolling features, the dominant FFT
//! period (direct DFT / Bluestein), univariate feature selection
//! (Pearson/Spearman/F scores and Kraskov mutual information with
//! its MT19937 jitter replication), and recursive feature
//! elimination over an OLS base estimator.

use std::collections::{BTreeMap, HashSet};

use crate::error::SeriesError;
use crate::limits::{
    FFT_DIRECT_MAX_POINTS, MAX_FEATURE_ENTRIES, MAX_FFT_POINTS, MAX_LOMB_SCARGLE_VISITS,
    MAX_MUTUAL_INFO_PAIR_VISITS, MAX_QR_WORK, MAX_ROLLING_WINDOW_SAMPLES, MAX_SPECTRAL_VISITS,
    MI_N_NEIGHBORS, MI_RANDOM_STATE_SEED,
};
use crate::resampling::trailing_window_total_samples;
use crate::stats::{
    centred_scaled_values, centred_scaled_with_scale, compute_population_moments, least_squares_qr,
};
use crate::validation::{
    checked_work, finite_checked, max_value, mean_from_sum, min_value, parse_mutual_info_mode,
    parse_rolling_feature_columns, parse_scaler_method, parse_selection_method,
    parse_selection_threshold_mode, parse_spectral_scaling, parse_spectral_window, validate_series,
    validate_values, MutualInfoMode, RollingFeatureColumn, ScalerMethod, SelectionMethod,
    SelectionThresholdMode, SpectralScaling, SpectralWindow, ALL_ROLLING_FEATURE_COLUMNS,
};

/// Dominant FFT result computed internally; never exposed as a struct.
#[derive(Debug, PartialEq)]
pub(crate) struct DominantFft {
    /// Dominant period in observations (`n / bin`).
    pub(crate) period_samples: f64,
    /// Raw (unnormalised) periodogram power at the dominant bin.
    pub(crate) power: f64,
    /// Dominant non-DC DFT bin index (1-based frequency bin).
    pub(crate) bin_index: usize,
    /// Dominant frequency in cycles per observation (`bin / n`).
    pub(crate) frequency: f64,
}

/// Feature-selection result computed internally; never exposed as a struct.
///
/// `scores` are the per-feature method scores in feature order
/// (signed correlations for Pearson/Spearman), and `ranking` lists
/// feature indices best-first (criterion descending, ties by lower
/// index). `support` is the optional SelectKBest-style mask (feature
/// order, `true` = kept) filled only when the caller requested a `k`
/// or a score threshold; the flat export concatenates
/// `[scores, ranking(as f64)]` and appends the mask as `0`/`1` when it
/// is present.
#[derive(Debug, PartialEq)]
pub(crate) struct FeatureSelection {
    pub(crate) scores: Vec<f64>,
    pub(crate) ranking: Vec<usize>,
    pub(crate) support: Option<Vec<bool>>,
}

/// Checked feature-matrix entry count (`rows * cols`), rejected
/// before allocating when it exceeds `MAX_FEATURE_ENTRIES`.
pub(crate) fn checked_feature_entries(rows: usize, cols: usize) -> Result<usize, SeriesError> {
    let count = rows as u128 * cols as u128;
    if count > MAX_FEATURE_ENTRIES as u128 {
        return Err(SeriesError::TooManyFeatures {
            count,
            limit: MAX_FEATURE_ENTRIES,
        });
    }
    usize::try_from(count).map_err(|_| SeriesError::ArithmeticOverflow)
}

/// Median of a non-empty finite slice: the middle value, or the mean
/// of the two middle values for an even count (the NumPy/pandas
/// convention). Callers guarantee non-empty. Selection
/// (`select_nth_unstable`) replaces the historical full sort, so the
/// cost is linear (expected) in the window size instead of
/// `O(m log m)`; the returned values are exactly the sorted-order
/// middle value(s).
pub(crate) fn median_value(values: &[f64]) -> Result<f64, SeriesError> {
    if values.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    let mut scratch: Vec<f64> = values.to_vec();
    let middle = scratch.len() / 2;
    if scratch.len() % 2 == 1 {
        let (_, value, _) = scratch.select_nth_unstable_by(middle, f64::total_cmp);
        finite_checked(*value)
    } else {
        // Partition at `middle`: scratch[middle] is the upper middle
        // value, and the lower middle value is the maximum of the
        // left partition `scratch[..middle]`.
        let (_, upper, _) = scratch.select_nth_unstable_by(middle, f64::total_cmp);
        let upper = *upper;
        let lower = scratch[..middle]
            .iter()
            .copied()
            .max_by(f64::total_cmp)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        finite_checked(lower / 2.0 + upper / 2.0)
    }
}

/// Shift/scale/mean parameters of one rolling window, shared by the
/// std/slope/autocorrelation statistics so each is evaluated without
/// materialising centred copies: the centred value of `x` is
/// `(x - shift) / scale - mean_scaled`, exactly the
/// `centred_scaled_with_scale` formulation (and with the same
/// sequential summation order), just recomputed on the fly.
/// `scale == 0.0` exactly when the window is constant. The same
/// first pass also accumulates the raw `sum` (for the mean column,
/// in `finite_sum`'s sequential order — the window's values were
/// already finite-validated once for the whole series) and the
/// window `(min, max)`, so those columns need no extra pass.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WindowCentredParams {
    pub(crate) shift: f64,
    pub(crate) scale: f64,
    pub(crate) mean_scaled: f64,
    pub(crate) sum: f64,
    pub(crate) min: f64,
    pub(crate) max: f64,
}

pub(crate) fn window_centred_params(values: &[f64]) -> Result<WindowCentredParams, SeriesError> {
    let shift = *values.first().ok_or(SeriesError::EmptyInput)?;
    let (mut scale, mut sum) = (0.0_f64, 0.0_f64);
    let (mut min, mut max) = (shift, shift);
    for &value in values {
        sum += value;
        if value < min {
            min = value;
        }
        if value > max {
            max = value;
        }
        let diff = value - shift;
        if !diff.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        if diff.abs() > scale {
            scale = diff.abs();
        }
    }
    if scale == 0.0 {
        return Ok(WindowCentredParams {
            shift,
            scale,
            mean_scaled: 0.0,
            sum,
            min,
            max,
        });
    }
    let mut scaled_sum = 0.0_f64;
    for &value in values {
        scaled_sum += (value - shift) / scale;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let mean_scaled = finite_checked(scaled_sum / values.len() as f64)?;
    Ok(WindowCentredParams {
        shift,
        scale,
        mean_scaled,
        sum,
        min,
        max,
    })
}

/// Centred/scaled value under `params` (callers guarantee
/// `params.scale > 0.0`).
#[inline]
pub(crate) fn window_centred_at(params: &WindowCentredParams, value: f64) -> f64 {
    (value - params.shift) / params.scale - params.mean_scaled
}

/// Population (`ddof=0`) standard deviation and lag-1 autocorrelation
/// of one rolling window in a single pass: the autocorrelation
/// denominator `sum c^2` is exactly the std's raw second moment, and
/// the numerator accumulates adjacent centred products in the same
/// order as the separate helpers did. Arithmetic matches
/// `compute_population_moments`' std and the window-restricted
/// `adjusted=False` ACF exactly (only the second moment is evaluated,
/// not the skew/kurtosis terms feature rows do not need); a constant
/// window yields `(0.0, 0.0)`, and a one-sample window likewise.
pub(crate) fn rolling_window_std_and_autocorrelation(
    window_values: &[f64],
    params: &WindowCentredParams,
) -> Result<(f64, f64), SeriesError> {
    if params.scale == 0.0 || window_values.len() < 2 {
        return Ok((0.0, 0.0));
    }
    let mut denominator = 0.0_f64;
    let mut numerator = 0.0_f64;
    let mut previous: Option<f64> = None;
    for &value in window_values {
        let centred = window_centred_at(params, value);
        if !centred.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        denominator += centred * centred;
        if let Some(previous) = previous {
            numerator += previous * centred;
        }
        previous = Some(centred);
    }
    if denominator == 0.0 {
        // Defensive mirror of `compute_population_moments`: a positive
        // scale means some centred value is non-zero.
        return Ok((0.0, 0.0));
    }
    if !denominator.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = window_values.len() as f64;
    let m2 = finite_checked(denominator / count)?;
    if !m2.is_finite() || m2 < 0.0 {
        return Err(SeriesError::NonFiniteResult);
    }
    let std = finite_checked(params.scale * m2.sqrt())?;
    let autocorrelation = finite_checked(numerator / denominator)?;
    Ok((std, autocorrelation))
}

/// OLS slope of value on timestamp-ms inside one trailing window:
/// `sum((t-tbar)(x-xbar)) / sum((t-tbar)^2)` with times shifted to
/// the window anchor (slope is shift-invariant). A one-sample or
/// constant window has slope `0.0` by the feature definition.
#[allow(
    clippy::cast_precision_loss,
    reason = "millisecond offsets inside a window are converted from exact i128 differences; sub-2^53 offsets are exact and larger ones only feed a finite-checked ratio"
)]
pub(crate) fn rolling_window_slope(
    window_timestamps_ms: &[i64],
    window_values: &[f64],
    params: &WindowCentredParams,
) -> Result<f64, SeriesError> {
    if window_values.len() < 2 || params.scale == 0.0 {
        return Ok(0.0);
    }
    let anchor = *window_timestamps_ms
        .last()
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let count = window_values.len() as f64;
    let mut offset_sum = 0.0_f64;
    for &timestamp in window_timestamps_ms {
        offset_sum += (i128::from(timestamp) - i128::from(anchor)) as f64;
    }
    let mean_offset = finite_checked(offset_sum / count)?;
    let (mut numerator, mut denominator) = (0.0_f64, 0.0_f64);
    for (&timestamp, &value) in window_timestamps_ms.iter().zip(window_values) {
        let offset = (i128::from(timestamp) - i128::from(anchor)) as f64;
        let centred_offset = offset - mean_offset;
        let centred_value = window_centred_at(params, value);
        if !centred_value.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        numerator += centred_offset * centred_value;
        denominator += centred_offset * centred_offset;
    }
    if denominator == 0.0 {
        // Defensive: >= 2 distinct timestamps (validated axis) always
        // give a positive denominator.
        return Ok(0.0);
    }
    let slope_scaled = finite_checked(numerator / denominator)?;
    finite_checked(slope_scaled * params.scale)
}

/// Past-only lag feature matrix, flattened row-major: rows are
/// target indices `t = max_lag..n-1`, columns are lags `1..=max_lag`,
/// so row `t - max_lag` is `[x_{t-1}, ..., x_{t-max_lag}]`. No entry
/// reads `x_t` or later (strictly past-only; see the leakage rules in
/// `docs/data-contract.md` §10.2). Lags count observations.
pub(crate) fn compute_lag_features(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    if max_lag == 0 {
        return Err(SeriesError::InvalidLag { lag: max_lag });
    }
    let lag = usize::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let n = values.len();
    if lag >= n {
        return Err(SeriesError::LagTooLarge {
            max_lag,
            max_allowed: i64::try_from(n - 1).map_err(|_| SeriesError::ArithmeticOverflow)?,
        });
    }
    let entries = checked_feature_entries(n - lag, lag)?;
    let mut output = Vec::with_capacity(entries);
    for t in lag..n {
        for k in 1..=lag {
            output.push(values[t - k]);
        }
    }
    Ok(output)
}

/// Lag/lead feature matrix with caller-chosen, possibly
/// non-contiguous offsets (§10.11(a)): `lags` are past offsets and
/// `leads` are future offsets, each in caller order, lags first. Row
/// for target index `t` is `[x_{t-lag} for lag in lags] ++ [x_{t+lead}
/// for lead in leads]`, flattened row-major. Rows are exactly the
/// `t` with every referenced index in range:
/// `t = max_lag .. n-max_lead` (`max()` over the empty side is `0`),
/// so a pure-lag selection with `lags = [1..=k]` reproduces
/// [`compute_lag_features`]'s matrix byte-for-byte, while any
/// non-empty `leads` reads samples *after* the target — leakage-prone
/// by construction, which is why leads exist only in this explicit
/// export and never in the default past-only `lag_features_series`
/// (see `docs/data-contract.md` §10.11). Lags/leads count
/// observations.
///
/// Validation order: series structure, then the selection's linear
/// scans (at least one of `lags`/`leads` non-empty —
/// `EmptyFeatureSelection`; every entry at least 1 — `InvalidLag`,
/// computing each list's maximum in the same pass), then the row
/// domain (`max_lag + max_lead < n`, else
/// `InvalidOffsetSelection` — computed in `u128` so absurd
/// `u32::MAX` offsets cannot wrap), then the feature-entry cap,
/// and only then the no-repeat check within each list
/// (`DuplicateLagOffset`, lags checked before leads, each list in
/// caller order). The duplicate scan runs after both caps — so a
/// huge duplicate list the domain/cap would reject anyway never
/// pays for it — and is linear (a `HashSet` of seen offsets), not
/// quadratic in the list length.
pub(crate) fn compute_lag_lead_features(
    timestamps_ms: &[i64],
    values: &[f64],
    lags: &[u32],
    leads: &[u32],
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    if lags.is_empty() && leads.is_empty() {
        return Err(SeriesError::EmptyFeatureSelection);
    }
    // Linear zero/maxima scan first (one pass per list): the maxima
    // feed the cheap domain and entry caps below, which run before
    // any duplicate scan.
    let mut max_lag = 0_u32;
    for &offset in lags {
        if offset == 0 {
            return Err(SeriesError::InvalidLag { lag: offset });
        }
        max_lag = max_lag.max(offset);
    }
    let mut max_lead = 0_u32;
    for &offset in leads {
        if offset == 0 {
            return Err(SeriesError::InvalidLag { lag: offset });
        }
        max_lead = max_lead.max(offset);
    }
    let n = values.len();
    if u128::from(max_lag) + u128::from(max_lead) + 1 > n as u128 {
        return Err(SeriesError::InvalidOffsetSelection {
            max_lag,
            max_lead,
            observations: n,
        });
    }
    // Both maxima now fit below n, so both casts are exact.
    let max_lag_usize = usize::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let max_lead_usize = usize::try_from(max_lead).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let rows = n - max_lag_usize - max_lead_usize;
    let cols = lags.len() + leads.len();
    let entries = checked_feature_entries(rows, cols)?;
    // Duplicate scan last, linear via a seen-set (lags before
    // leads, caller order within each list: the first repeated
    // offset encountered is the one reported). Both caps above
    // have passed, so the lists are bounded by the entry cap
    // (`cols <= entries <= MAX_FEATURE_ENTRIES` since `rows >= 1`).
    for (list, lead) in [(lags, false), (leads, true)] {
        let mut seen: HashSet<u32> = HashSet::with_capacity(list.len());
        for &offset in list {
            if !seen.insert(offset) {
                return Err(SeriesError::DuplicateLagOffset { lag: offset, lead });
            }
        }
    }
    // Every offset is <= its list maximum, so every index below is
    // in range by the row domain (direct indexing, as in
    // `compute_lag_features`'s loop bounds).
    let mut output = Vec::with_capacity(entries);
    for t in max_lag_usize..(n - max_lead_usize) {
        for &lag in lags {
            let lag_usize = usize::try_from(lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
            output.push(values[t - lag_usize]);
        }
        for &lead in leads {
            let lead_usize = usize::try_from(lead).map_err(|_| SeriesError::ArithmeticOverflow)?;
            output.push(values[t + lead_usize]);
        }
    }
    Ok(output)
}

/// Lagged first difference `x_t - x_{t-lag}` for `t = lag..n-1`
/// (observation lag; `lag = 1` is the ordinary first difference).
/// Each term uses the current sample, so as a feature it targets a
/// strictly later sample (see §10.2 leakage rules).
pub(crate) fn compute_differenced(
    timestamps_ms: &[i64],
    values: &[f64],
    lag: u32,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    if lag == 0 {
        return Err(SeriesError::InvalidLag { lag });
    }
    let lag_usize = usize::try_from(lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let n = values.len();
    if lag_usize >= n {
        return Err(SeriesError::LagTooLarge {
            max_lag: lag,
            max_allowed: i64::try_from(n - 1).map_err(|_| SeriesError::ArithmeticOverflow)?,
        });
    }
    let mut output = Vec::with_capacity(n - lag_usize);
    for t in lag_usize..n {
        output.push(finite_checked(values[t] - values[t - lag_usize])?);
    }
    Ok(output)
}

/// Rolling feature rows over the trailing time window
/// `(t_i - window_ms, t_i]` (the §7 window), flattened row-major
/// with `n` rows and seven columns per row:
/// `[mean, std, min, max, median, slope, autocorr_lag1]`. `std` is
/// the population (`ddof=0`) standard deviation; `slope` and
/// `autocorr_lag1` are the custom helpers above. Atomic like the
/// rolling mean: an overflowing window sum errors the whole call.
///
/// Work budget: each window is aggregated from its own samples, so
/// the dominant cost is the sum of window sizes. That sum is computed
/// first with an `O(n)` two-pointer scan (`trailing_window_total_samples`,
/// shared with the rolling mean/std) and rejected with `TooMuchWork`
/// when it exceeds `MAX_ROLLING_WINDOW_SAMPLES` — before any window
/// statistic runs. The same two-pointer scan drives the computation
/// loop below.
pub(crate) fn compute_rolling_features(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    if window_ms <= 0 {
        return Err(SeriesError::InvalidRollingWindow { window_ms });
    }
    rolling_features_time_window(
        timestamps_ms,
        values,
        window_ms,
        &ALL_ROLLING_FEATURE_COLUMNS,
        "rolling_features_series",
    )
}

/// One rolling window's selected feature values, in `selected`
/// order (§10.11(c)): each column is the §10.2 statistic of the same
/// name over exactly this window slice (population std; OLS slope on
/// timestamp-ms; lag-1 autocorrelation; `0.0` slope/autocorr for
/// one-sample or constant windows). Only selected statistics are
/// evaluated (the std/autocorr pair is computed once when either is
/// selected) on the shared shifted/scaled window parameters, with
/// the same arithmetic — and therefore the same values — as the
/// fixed seven-column rows when `selected` is
/// [`ALL_ROLLING_FEATURE_COLUMNS`]. The centred parameters
/// themselves are evaluated only when a selected column needs them
/// (`std`/`autocorr_lag1`/`slope`): a `mean`/`min`/`max`/`median`-only
/// selection never forms the `x - x0` differences, so opposite
/// extremes (whose difference overflows) cannot poison those columns
/// — `mean` uses the raw sequential sum, `min`/`max` a direct scan,
/// `median` its own selection. Callers guarantee a non-empty
/// window slice from a validated series.
pub(crate) fn rolling_window_selected_features(
    window_timestamps: &[i64],
    window_values: &[f64],
    selected: &[RollingFeatureColumn],
) -> Result<Vec<f64>, SeriesError> {
    // `params` (when a selected column needs it) carries this
    // window's raw sum/min/max from its first pass, reused for the
    // `mean`/`min`/`max` columns exactly as before; without it those
    // columns compute their own sum/scan lazily below.
    // `mean_from_sum` finite-checks the sum exactly as the
    // rolling-mean overflow path always has (only when `mean` is
    // actually selected).
    let needs_params = selected.iter().any(|&column| {
        matches!(
            column,
            RollingFeatureColumn::Std
                | RollingFeatureColumn::AutocorrLag1
                | RollingFeatureColumn::Slope
        )
    });
    let params = if needs_params {
        Some(window_centred_params(window_values)?)
    } else {
        None
    };
    let mut sum = params.map(|params| params.sum);
    let mut min = params.map(|params| params.min);
    let mut max = params.map(|params| params.max);
    let mut std_autocorr: Option<(f64, f64)> = None;
    let mut row = Vec::with_capacity(selected.len());
    for &column in selected {
        let value = match column {
            RollingFeatureColumn::Mean => {
                let window_sum = match sum {
                    Some(window_sum) => window_sum,
                    None => {
                        let window_sum: f64 = window_values.iter().sum();
                        sum = Some(window_sum);
                        window_sum
                    }
                };
                mean_from_sum(window_sum, window_values.len())?
            }
            RollingFeatureColumn::Std | RollingFeatureColumn::AutocorrLag1 => {
                // `needs_params` guarantees `params` is present.
                let params = params.ok_or(SeriesError::ArithmeticOverflow)?;
                let pair = match std_autocorr {
                    Some(pair) => pair,
                    None => {
                        let pair = rolling_window_std_and_autocorrelation(window_values, &params)?;
                        std_autocorr = Some(pair);
                        pair
                    }
                };
                if column == RollingFeatureColumn::Std {
                    pair.0
                } else {
                    pair.1
                }
            }
            RollingFeatureColumn::Min => match min {
                Some(min) => min,
                None => {
                    let value = min_value(window_values)?;
                    min = Some(value);
                    value
                }
            },
            RollingFeatureColumn::Max => match max {
                Some(max) => max,
                None => {
                    let value = max_value(window_values)?;
                    max = Some(value);
                    value
                }
            },
            RollingFeatureColumn::Median => median_value(window_values)?,
            RollingFeatureColumn::Slope => {
                // `needs_params` guarantees `params` is present.
                let params = params.ok_or(SeriesError::ArithmeticOverflow)?;
                rolling_window_slope(window_timestamps, window_values, &params)?
            }
        };
        row.push(value);
    }
    Ok(row)
}

/// Trailing-time rolling feature rows restricted to `selected`
/// columns, after series/window/selection validation by the caller:
/// the shared loop behind `rolling_features_series` (all seven
/// columns, historical behaviour) and
/// `rolling_features_selected_series` (§10.11(c)). Entry cap and
/// work budget are checked (naming `operation` in the budget error)
/// before any window is evaluated.
fn rolling_features_time_window(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
    selected: &[RollingFeatureColumn],
    operation: &'static str,
) -> Result<Vec<f64>, SeriesError> {
    let entries = checked_feature_entries(values.len(), selected.len())?;
    checked_work(
        operation,
        trailing_window_total_samples(timestamps_ms, window_ms),
        MAX_ROLLING_WINDOW_SAMPLES,
    )?;
    let window = i128::from(window_ms);
    let mut lo = 0_usize;
    let mut output = Vec::with_capacity(entries);
    for (index, &anchor) in timestamps_ms.iter().enumerate() {
        let lower_bound = i128::from(anchor) - window;
        while lo < index && i128::from(timestamps_ms[lo]) <= lower_bound {
            lo += 1;
        }
        let hi = index + 1;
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

/// Rolling feature rows over the trailing time window (§7) with a
/// caller-chosen statistic subset/order (§10.11(c); the
/// count-window counterpart is `compute_rolling_features_window_selected`
/// in `src/rolling.rs`). `columns` is the documented comma-separated
/// list (`"mean,std,min,max,median,slope,autocorr_lag1"` spellings —
/// see `parse_rolling_feature_columns`); an unknown token, a
/// duplicate, or an empty list errors before any window runs. Each
/// emitted value is exactly the corresponding column of
/// `rolling_features_series` for the same window, in caller order.
/// Validation order: series structure, rolling window, column list,
/// entry cap, work budget (shared `MAX_ROLLING_WINDOW_SAMPLES`).
pub(crate) fn compute_rolling_features_selected(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
    columns: &str,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    if window_ms <= 0 {
        return Err(SeriesError::InvalidRollingWindow { window_ms });
    }
    let selected = parse_rolling_feature_columns(columns)?;
    rolling_features_time_window(
        timestamps_ms,
        values,
        window_ms,
        &selected,
        "rolling_features_selected_series",
    )
}

/// Exact `f64` image of an in-memory slice count / `u32` shape
/// count (all callers bound these far below 2^53, mostly by the
/// feature-entry and work caps checked before conversion).
#[allow(
    clippy::cast_precision_loss,
    reason = "slice/shape counts are far below 2^53 for any input that fits the entry/work caps"
)]
const fn count_f64(count: usize) -> f64 {
    count as f64
}

/// Row count of a flat row-major matrix (`rows × n_features`),
/// shared by the §10.11 matrix exports: `n_features = 0` is an
/// `InvalidFeatureShape`, an empty matrix is `EmptyInput`, and a
/// length that is not a whole number of rows is
/// `InvalidFeatureShape` (the `feature_selection_series` shape rule).
fn matrix_rows(values: &[f64], n_features: u32) -> Result<usize, SeriesError> {
    if n_features == 0 {
        return Err(SeriesError::InvalidFeatureShape {
            entries: values.len(),
            rows: values.len(),
            n_features,
        });
    }
    if values.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    let ncols = usize::try_from(n_features).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if !values.len().is_multiple_of(ncols) {
        return Err(SeriesError::InvalidFeatureShape {
            entries: values.len(),
            rows: values.len() / ncols,
            n_features,
        });
    }
    Ok(values.len() / ncols)
}

/// Per-column parameters of one fitted scaler (§10.11(b)): the fit
/// slice's column location and scale. `Standard` stores the fit
/// column's first value as `shift` and its mean as a difference from
/// that shift (`mean_diff`), so centring extreme columns cannot
/// overflow before the division by `scale` (a zero population
/// standard deviation is stored as scale `1`, mirroring
/// scikit-learn's `_handle_zeros_in_scale`, so a constant fit column
/// transforms its fit value to `0`). `MinMax` stores the fit minimum
/// and `1 / (max - min)` (`1` for a constant fit column, the same
/// zero-range handling), so the fit slice maps onto `[0, 1]` per
/// column and out-of-range values extrapolate linearly
/// (`clip=False`).
#[derive(Debug, Clone, Copy)]
enum ScalerParams {
    Standard {
        shift: f64,
        mean_diff: f64,
        scale: f64,
    },
    MinMax {
        min: f64,
        scale: f64,
    },
}

impl ScalerParams {
    fn transform(self, value: f64) -> Result<f64, SeriesError> {
        match self {
            Self::Standard {
                shift,
                mean_diff,
                scale,
            } => {
                let diff = finite_checked(value - shift)?;
                finite_checked(finite_checked(diff - mean_diff)? / scale)
            }
            Self::MinMax { min, scale } => finite_checked(finite_checked(value - min)? * scale),
        }
    }
}

/// Fit per-column parameters of `method` on the fit matrix's columns
/// (scikit-learn `StandardScaler` / `MinMaxScaler` defaults: pure
/// column-wise statistics — population variance for the standard
/// scaler — computed on a shift/scaled copy so centred squares
/// cannot overflow for ordinary extremes; an opposite-extremes
/// column overflows its difference to a `NonFiniteResult` error
/// where scikit-learn would emit `inf`). Callers guarantee the
/// matrix shape and finiteness.
fn fit_scaler_params(
    fit_features: &[f64],
    fit_rows: usize,
    ncols: usize,
    method: ScalerMethod,
) -> Result<Vec<ScalerParams>, SeriesError> {
    let mut params = Vec::with_capacity(ncols);
    for column in 0..ncols {
        // Direct indexing: `matrix_rows` proved the fit matrix is
        // exactly `fit_rows × ncols`, so every index is in range.
        let fitted = match method {
            ScalerMethod::Standard => {
                let shift = fit_features[column];
                let mut max_abs_diff = 0.0_f64;
                for row in 0..fit_rows {
                    let diff = finite_checked(fit_features[row * ncols + column] - shift)?;
                    if diff.abs() > max_abs_diff {
                        max_abs_diff = diff.abs();
                    }
                }
                if max_abs_diff == 0.0 {
                    ScalerParams::Standard {
                        shift,
                        mean_diff: 0.0,
                        scale: 1.0,
                    }
                } else {
                    let mut scaled_sum = 0.0_f64;
                    for row in 0..fit_rows {
                        scaled_sum = finite_checked(
                            scaled_sum
                                + finite_checked(fit_features[row * ncols + column] - shift)?
                                    / max_abs_diff,
                        )?;
                    }
                    let mean_scaled = finite_checked(scaled_sum / count_f64(fit_rows))?;
                    let mut scaled_ss = 0.0_f64;
                    for row in 0..fit_rows {
                        let centred = finite_checked(fit_features[row * ncols + column] - shift)?
                            / max_abs_diff
                            - mean_scaled;
                        scaled_ss = finite_checked(scaled_ss + centred * centred)?;
                    }
                    let variance_scaled = finite_checked(scaled_ss / count_f64(fit_rows))?;
                    if !variance_scaled.is_finite() || variance_scaled < 0.0 {
                        return Err(SeriesError::NonFiniteResult);
                    }
                    let std = finite_checked(max_abs_diff * variance_scaled.sqrt())?;
                    ScalerParams::Standard {
                        shift,
                        mean_diff: finite_checked(mean_scaled * max_abs_diff)?,
                        scale: if std == 0.0 { 1.0 } else { std },
                    }
                }
            }
            ScalerMethod::MinMax => {
                let (mut min, mut max) = (fit_features[column], fit_features[column]);
                for row in 1..fit_rows {
                    let value = fit_features[row * ncols + column];
                    if value < min {
                        min = value;
                    }
                    if value > max {
                        max = value;
                    }
                }
                let range = finite_checked(max - min)?;
                ScalerParams::MinMax {
                    min,
                    scale: if range == 0.0 {
                        1.0
                    } else {
                        finite_checked(1.0 / range)?
                    },
                }
            }
        };
        params.push(fitted);
    }
    Ok(params)
}

/// Scale a flat row-major matrix with per-column parameters fitted
/// on a separate fit matrix (§10.11(b); scikit-learn
/// `StandardScaler`/`MinMaxScaler` semantics with their defaults —
/// see [`ScalerParams`]). `fit_features` is the matrix the scaler is
/// fitted on and `features` the matrix being transformed: passing
/// the *training slice only* as `fit_features` is the leak-free use
/// (fit-on-train semantics — fitting on the full matrix leaks the
/// held-out tail's mean/range into every transformed row; see
/// `docs/data-contract.md` §10.11). The parameters are not returned
/// (flat boundary): re-pass the same fit matrix to transform further
/// slices consistently. Validation order: fit shape, transform
/// shape, finiteness (fit matrix then transform matrix), method
/// string, output entry cap — checked before any column is fitted,
/// so an over-cap transform matrix reports the cap rather than a
/// fit overflow. Constant fit columns follow
/// scikit-learn (scale `1`, fit value maps to `0`) rather than
/// erroring.
pub(crate) fn compute_scale_matrix(
    fit_features: &[f64],
    features: &[f64],
    n_features: u32,
    method: &str,
) -> Result<Vec<f64>, SeriesError> {
    let fit_rows = matrix_rows(fit_features, n_features)?;
    let rows = matrix_rows(features, n_features)?;
    validate_values(fit_features)?;
    validate_values(features)?;
    let method = parse_scaler_method(method)?;
    let ncols = usize::try_from(n_features).map_err(|_| SeriesError::ArithmeticOverflow)?;
    // The entry cap precedes fitting (the documented validation
    // order): an over-cap output must report `TooManyFeatures`,
    // never a fit overflow from columns that will not be emitted.
    let entries = checked_feature_entries(rows, ncols)?;
    let params = fit_scaler_params(fit_features, fit_rows, ncols, method)?;
    let mut output = Vec::with_capacity(entries);
    for row in 0..rows {
        for (column, fitted) in params.iter().enumerate() {
            let value = features[row * ncols + column];
            output.push(fitted.transform(value)?);
        }
    }
    Ok(output)
}

/// Canonical one-hot category value: both zeroes map to `+0.0`.
///
/// scikit-learn's `OneHotEncoder` treats `-0.0` and `0.0` as the
/// same category (they compare and hash equal), so a fit column
/// containing either (or both) sign(s) yields a single zero
/// category and a transform value of either sign matches it. The
/// total-order sort/search below would otherwise keep them apart
/// (`-0.0 < 0.0` in `f64::total_cmp`), wrongly reporting the
/// opposite-signed zero as an unseen category — canonicalising
/// both the fit values and the lookup value makes the exact-match
/// semantics match scikit-learn's.
#[allow(
    clippy::float_cmp,
    reason = "zero-sign canonicalisation is exact category identity, as in scikit-learn: -0.0 and 0.0 are the same category"
)]
fn canonical_category_value(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value
    }
}

/// One-hot encode a flat row-major matrix against the categories of
/// a separate fit matrix (§10.11(b); scikit-learn `OneHotEncoder`
/// with `handle_unknown="error"`, dense output): per column, the
/// categories are the fit column's distinct values in ascending
/// order (exact `f64` equality after a total-order sort, with
/// `-0.0`/`0.0` canonicalised to a single category — see
/// [`canonical_category_value`]), and each transformed row emits
/// one `1.0` at its value's category position per column and `0.0`
/// elsewhere, flattened row-major with `rows × total_categories`
/// entries (columns in order). A value with no fit category is an
/// `UnknownCategory` error — never an all-zero row (scikit-learn's
/// `handle_unknown="ignore"` is deliberately not exposed, as it
/// would silently change the row width's meaning). Like the
/// scaler, the fit matrix should be the training slice only when
/// the encoding feeds a train/test split. Validation order: fit
/// shape, transform shape, finiteness, output entry cap; category
/// lookup happens per row in row-major order.
pub(crate) fn compute_one_hot_encode(
    fit_values: &[f64],
    values: &[f64],
    n_features: u32,
) -> Result<Vec<f64>, SeriesError> {
    let fit_rows = matrix_rows(fit_values, n_features)?;
    let rows = matrix_rows(values, n_features)?;
    validate_values(fit_values)?;
    validate_values(values)?;
    let ncols = usize::try_from(n_features).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let mut categories: Vec<Vec<f64>> = Vec::with_capacity(ncols);
    let mut offsets: Vec<usize> = Vec::with_capacity(ncols);
    let mut total_cols = 0_usize;
    for column in 0..ncols {
        let mut column_values: Vec<f64> = Vec::with_capacity(fit_rows);
        for row in 0..fit_rows {
            // In range by the `matrix_rows` shape proof above.
            column_values.push(canonical_category_value(fit_values[row * ncols + column]));
        }
        column_values.sort_by(f64::total_cmp);
        let mut distinct: Vec<f64> = Vec::new();
        for value in column_values {
            #[allow(
                clippy::float_cmp,
                reason = "exact equality defines category identity: one-hot lookup is exact-match, as in scikit-learn, and an epsilon margin would merge distinct categories"
            )]
            let seen = distinct.last().is_some_and(|&last| last == value);
            if !seen {
                distinct.push(value);
            }
        }
        offsets.push(total_cols);
        total_cols += distinct.len();
        categories.push(distinct);
    }
    let entries = checked_feature_entries(rows, total_cols)?;
    let mut output = vec![0.0_f64; entries];
    for row in 0..rows {
        for (column, column_categories) in categories.iter().enumerate() {
            let value = values[row * ncols + column];
            // Canonicalise only for the lookup (so `-0.0` matches a
            // `+0.0` fit category and vice versa, as in
            // scikit-learn); the error below reports the caller's
            // original value.
            let lookup = canonical_category_value(value);
            let position = column_categories
                .binary_search_by(|candidate| candidate.total_cmp(&lookup))
                .map_err(|_| SeriesError::UnknownCategory { column, value })?;
            let offset = offsets[column];
            let slot = row * total_cols + offset + position;
            output[slot] = 1.0;
        }
    }
    Ok(output)
}

/// Periodic `SciPy` window values of length `n` (the §10.11 pinned
/// subset; `SciPy` `get_window(name, n, fftbins=True)` formulas with
/// the periodic denominator `n`, not `n - 1`): `boxcar` all ones;
/// `hann`/`hamming`/`blackman` the cosine sums documented on
/// [`SpectralWindow`]; `bartlett` the periodic triangle
/// `1 - |(i - n/2)/(n/2)|`; `flattop` the alternating five-term
/// cosine sum with `SciPy`'s coefficients. Callers guarantee
/// `n >= 2` (segment lengths and whole-series windows alike).
pub(crate) fn spectral_window_values(window: SpectralWindow, n: usize) -> Vec<f64> {
    let count = count_f64(n);
    let mut values = Vec::with_capacity(n);
    for index in 0..n {
        let angle = 2.0 * core::f64::consts::PI * count_f64(index) / count;
        let value = match window {
            SpectralWindow::Boxcar => 1.0,
            SpectralWindow::Hann => 0.5 - 0.5 * angle.cos(),
            SpectralWindow::Hamming => 0.54 - 0.46 * angle.cos(),
            SpectralWindow::Blackman => 0.42 - 0.5 * angle.cos() + 0.08 * (2.0 * angle).cos(),
            SpectralWindow::Bartlett => {
                1.0 - ((count_f64(index) - count / 2.0) / (count / 2.0)).abs()
            }
            SpectralWindow::Flattop => {
                const FLATTOP: [f64; 5] = [
                    0.215_578_95,
                    0.416_631_58,
                    0.277_263_158,
                    0.083_578_947,
                    0.006_947_368,
                ];
                let mut sum = 0.0_f64;
                for (k, &coefficient) in FLATTOP.iter().enumerate() {
                    // Alternating signs (+, -, +, -, +) as in `SciPy`'s
                    // general-cosine window definition.
                    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                    #[allow(
                        clippy::cast_precision_loss,
                        reason = "cosine harmonic index k < 5 is exact in f64"
                    )]
                    let harmonic = (k as f64) * angle;
                    sum += sign * coefficient * harmonic.cos();
                }
                sum
            }
        };
        values.push(value);
    }
    values
}

/// One direct-DFT bin `X_k = Σ_t y_t·exp(-2πi·k·t/n)` of a real
/// slice (exact integer phase steps reduced modulo `n`, the
/// `dominant_bin_direct` argument discipline). The segment spectra
/// of §10.11(d) use it bin by bin (their sizes are budget-bounded,
/// below); the windowed dominant search uses it for `n <= 1,024`
/// and the Bluestein spectrum above.
pub(crate) fn direct_dft_bin(values: &[f64], bin: usize) -> Result<Complex, SeriesError> {
    let n = values.len();
    if n == 0 {
        return Err(SeriesError::EmptyInput);
    }
    let count = count_f64(n);
    let (mut real, mut imag) = (0.0_f64, 0.0_f64);
    for (t, &value) in values.iter().enumerate() {
        let steps = (bin as u128 * t as u128) % n as u128;
        #[allow(
            clippy::cast_precision_loss,
            reason = "exact integer phase steps below n are far below 2^53"
        )]
        let angle = 2.0 * core::f64::consts::PI * steps as f64 / count;
        let (sin, cos) = angle.sin_cos();
        real += value * cos;
        imag -= value * sin;
    }
    Ok(Complex {
        re: finite_checked(real)?,
        im: finite_checked(imag)?,
    })
}

/// Validate the sampling frequency `fs` for the §10.11(d) spectral
/// exports: finite and strictly positive (`SciPy`'s `fs`, in samples
/// per time unit — pass `1.0` for cycles per observation, the
/// crate's observation-order convention).
pub(crate) fn parse_sampling_frequency(fs: f64) -> Result<f64, SeriesError> {
    if fs.is_finite() && fs > 0.0 {
        Ok(fs)
    } else {
        Err(SeriesError::InvalidSamplingFrequency { fs })
    }
}

/// Segment plan for Welch/spectrogram (§10.11(d)): validate
/// `nperseg`/`noverlap` against the observation count and return
/// `(segment_count, step)` — the full segments starting at
/// `0, step, 2·step, …` with `step = nperseg - noverlap` while the
/// whole segment fits (`start + nperseg <= n`), exactly `SciPy`'s
/// segment extraction without its `nperseg`-truncation warning
/// path: `nperseg > n` is an `InvalidSpectralSegment` error here,
/// never a silent truncation to `n` (`SciPy` truncates and warns;
/// §11 deviance row). `nperseg < 2` (a one-sample segment detrends
/// to zero under every window) and `noverlap >= nperseg` are the
/// same error.
pub(crate) fn spectral_segment_plan(
    nperseg: u32,
    noverlap: u32,
    observations: usize,
) -> Result<(usize, usize), SeriesError> {
    let invalid = || SeriesError::InvalidSpectralSegment {
        nperseg,
        noverlap,
        observations,
    };
    if nperseg < 2 || noverlap >= nperseg || u128::from(nperseg) > observations as u128 {
        return Err(invalid());
    }
    let nperseg_usize = usize::try_from(nperseg).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let noverlap_usize = usize::try_from(noverlap).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let step = nperseg_usize - noverlap_usize;
    let segments = 1 + (observations - nperseg_usize) / step;
    Ok((segments, step))
}

/// One segment's one-sided PSD (§10.11(d), the pinned `SciPy`
/// `_spectral_helper` arithmetic): detrend the segment by its mean
/// (`detrend="constant"`, `SciPy`'s Welch default), apply the window,
/// take the direct DFT bins `0..=floor(nperseg/2)`, scale by
/// `1/(fs·Σw²)` (`"density"`) or `1/(Σw)²` (`"spectrum"`), and double
/// every bin except DC and — for even `nperseg` — the Nyquist bin
/// (`SciPy`'s one-sided correction). Segment/window slices have equal
/// length `nperseg >= 2` (callers guarantee).
#[allow(
    clippy::too_many_arguments,
    reason = "one cohesive segment-PSD evaluation threading the segment, its window, fs/scaling and the precomputed scale factor; a parameter struct would only hide the same fields"
)]
fn segment_psd(
    segment: &[f64],
    window: &[f64],
    scale_factor: f64,
) -> Result<Vec<f64>, SeriesError> {
    let nperseg = segment.len();
    // Constant detrend: the segment mean (sequential sum, the crate's
    // rolling-mean overflow rule — an overflowing segment sum errors).
    let segment_sum: f64 = segment.iter().sum();
    let mean = mean_from_sum(segment_sum, nperseg)?;
    let mut windowed = Vec::with_capacity(nperseg);
    for (&value, &weight) in segment.iter().zip(window) {
        windowed.push(finite_checked(finite_checked(value - mean)? * weight)?);
    }
    let bins = nperseg / 2 + 1;
    let mut psd = Vec::with_capacity(bins);
    for bin in 0..bins {
        let entry = direct_dft_bin(&windowed, bin)?;
        let raw = finite_checked(entry.re * entry.re + entry.im * entry.im)?;
        let mut power = finite_checked(raw * scale_factor)?;
        let is_nyquist = nperseg.is_multiple_of(2) && bin == bins - 1;
        if bin > 0 && !is_nyquist {
            power = finite_checked(2.0 * power)?;
        }
        psd.push(power);
    }
    Ok(psd)
}

/// The segment scale factor of [`segment_psd`] under `scaling`
/// (pinned in §10.11(d)): density `1/(fs·Σw²)`, spectrum `1/(Σw)²`;
/// a zero denominator (a window of all zeros over this segment
/// length) is a guarded `ZeroDivisor`, never a division.
fn spectral_scale_factor(
    window: &[f64],
    fs: f64,
    scaling: SpectralScaling,
) -> Result<f64, SeriesError> {
    let denominator = match scaling {
        SpectralScaling::Density => {
            let sum_w2: f64 = window.iter().map(|&weight| weight * weight).sum();
            finite_checked(fs * finite_checked(sum_w2)?)?
        }
        SpectralScaling::Spectrum => {
            let sum_w: f64 = window.iter().sum();
            finite_checked(finite_checked(sum_w)? * sum_w)?
        }
    };
    if denominator == 0.0 {
        return Err(SeriesError::ZeroDivisor);
    }
    finite_checked(1.0 / denominator)
}

/// Frequencies `k·fs/nperseg` for bins `0..=floor(nperseg/2)`
/// (`SciPy`'s `rfftfreq(nperseg, 1/fs)`), finite-checked per bin.
fn spectral_frequencies(bins: usize, nperseg: usize, fs: f64) -> Result<Vec<f64>, SeriesError> {
    let mut frequencies = Vec::with_capacity(bins);
    for bin in 0..bins {
        frequencies.push(finite_checked(count_f64(bin) * fs / count_f64(nperseg))?);
    }
    Ok(frequencies)
}

/// Shared validation/budget front-half of the Welch and spectrogram
/// exports (§10.11(d)): sampling frequency, window, scaling, segment
/// plan, then the `segments × nperseg × bins` direct-DFT work budget
/// (checked before any segment runs). Returns the parsed options,
/// the segment count/step, the bin count and the scale factor.
#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "one cohesive front-half threading fs/window/scaling/segment options and their validated results into the two spectral exports; a parameter struct would only hide the same fields"
)]
fn spectral_front_half(
    operation: &'static str,
    values: &[f64],
    fs: f64,
    window: &str,
    nperseg: u32,
    noverlap: u32,
    scaling: &str,
) -> Result<
    (
        SpectralWindow,
        SpectralScaling,
        usize,
        usize,
        usize,
        f64,
        f64,
    ),
    SeriesError,
> {
    let fs = parse_sampling_frequency(fs)?;
    let window = parse_spectral_window(window)?;
    let scaling = parse_spectral_scaling(scaling)?;
    let (segments, step) = spectral_segment_plan(nperseg, noverlap, values.len())?;
    let nperseg_usize = usize::try_from(nperseg).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let window_values = spectral_window_values(window, nperseg_usize);
    let scale_factor = spectral_scale_factor(&window_values, fs, scaling)?;
    let bins = nperseg_usize / 2 + 1;
    checked_work(
        operation,
        segments as u128 * nperseg_usize as u128 * bins as u128,
        MAX_SPECTRAL_VISITS,
    )?;
    Ok((window, scaling, segments, step, bins, scale_factor, fs))
}

/// Welch power spectral density (§10.11(d); `SciPy` `signal.welch`
/// with `nfft = nperseg`, `detrend="constant"`, `average="mean"`,
/// one-sided output): the segment PSDs (see [`segment_psd`]) are
/// averaged over all full segments. `scaling` is pinned as
/// `"density"` (`|DFT|²/(fs·Σw²)`, power per unit frequency — `SciPy`'s
/// default) or `"spectrum"` (`|DFT|²/(Σw)²`); `normalised = true`
/// additionally divides by the summed one-sided power so the bins
/// sum to `1` (a zero-power — e.g. constant — series then errors
/// `ZeroVariance` instead of dividing by zero). Output is the flat
/// concatenation `[frequencies (bins), psd (bins)]` with
/// `frequency_k = k·fs/nperseg` cycles per time unit (`fs = 1`:
/// cycles per observation — timestamps are validated, their spacing
/// is never converted; §10.1). Validation order: series structure,
/// `fs`, window, scaling, segment shape, work budget. A constant
/// series is defined here (all-zero PSD, `SciPy`'s values) unless
/// normalised.
#[allow(
    clippy::too_many_arguments,
    reason = "the flat boundary's explicit spectral options (fs/window/segment/scaling/normalised) over the validated series; one cohesive call threading them into the shared front-half"
)]
pub(crate) fn compute_welch_psd(
    timestamps_ms: &[i64],
    values: &[f64],
    fs: f64,
    window: &str,
    nperseg: u32,
    noverlap: u32,
    scaling: &str,
    normalised: bool,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let (window_kind, _scaling, segments, step, bins, scale_factor, fs) = spectral_front_half(
        "welch_psd_series",
        values,
        fs,
        window,
        nperseg,
        noverlap,
        scaling,
    )?;
    let nperseg_usize = usize::try_from(nperseg).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let window_values = spectral_window_values(window_kind, nperseg_usize);
    let mut sums = vec![0.0_f64; bins];
    for segment_index in 0..segments {
        let start = segment_index * step;
        // In range by the segment plan (`start + nperseg <= n`).
        let segment = &values[start..start + nperseg_usize];
        let psd = segment_psd(segment, &window_values, scale_factor)?;
        for (sum, &power) in sums.iter_mut().zip(&psd) {
            *sum = finite_checked(*sum + power)?;
        }
    }
    let mut averaged = Vec::with_capacity(bins);
    for &sum in &sums {
        averaged.push(finite_checked(sum / count_f64(segments))?);
    }
    if normalised {
        let total: f64 = averaged.iter().sum();
        let total = finite_checked(total)?;
        if total == 0.0 {
            return Err(SeriesError::ZeroVariance);
        }
        for power in &mut averaged {
            *power = finite_checked(*power / total)?;
        }
    }
    let mut output = spectral_frequencies(bins, nperseg_usize, fs)?;
    output.extend(averaged);
    Ok(output)
}

/// Spectrogram (§10.11(d); `SciPy` `signal.spectrogram` with
/// `nfft = nperseg`, `detrend="constant"`, one-sided output, no
/// averaging across segments): the per-segment PSDs of
/// [`segment_psd`] under the same pinned `density`/`spectrum`
/// scaling as `welch_psd_series`. `normalised = true` normalises
/// *each segment's* spectrum separately (its bins sum to `1`; a
/// zero-power segment errors `ZeroVariance`). Output is the flat
/// concatenation `[frequencies (bins), segment_centres (segments),
/// sxx (bins × segments)]` where `sxx` is `SciPy`'s matrix in
/// C (freq-major) order — bin `k`'s row lists every segment — and
/// segment centre `j` is `(start_j + nperseg/2)/fs` in the time
/// units of `fs` (`SciPy`'s returned `t` grid; the observation index
/// when `fs = 1`). *Total* output entries — `bins + segments +
/// bins × segments`, counting the leading frequency and
/// segment-centre blocks as well as `sxx` — are capped at
/// `MAX_FEATURE_ENTRIES` before allocating, so the returned vector
/// can never exceed the stated cap. Validation order as
/// `welch_psd_series`, with the entry cap after the segment shape
/// and before the work budget.
#[allow(
    clippy::too_many_arguments,
    reason = "the flat boundary's explicit spectral options (fs/window/segment/scaling/normalised) over the validated series; one cohesive call mirroring compute_welch_psd"
)]
pub(crate) fn compute_spectrogram(
    timestamps_ms: &[i64],
    values: &[f64],
    fs: f64,
    window: &str,
    nperseg: u32,
    noverlap: u32,
    scaling: &str,
    normalised: bool,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let fs = parse_sampling_frequency(fs)?;
    let window_kind = parse_spectral_window(window)?;
    let scaling_kind = parse_spectral_scaling(scaling)?;
    let (segments, step) = spectral_segment_plan(nperseg, noverlap, values.len())?;
    let nperseg_usize = usize::try_from(nperseg).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let bins = nperseg_usize / 2 + 1;
    // The cap counts the whole flat output (frequencies + centres +
    // `sxx`), not just `sxx`: `bins + segments + bins * segments`,
    // computed in `u128` so absurd shapes cannot wrap. Checking
    // here also keeps the `bins * segments` allocation below
    // bounded by the cap.
    let total_entries = bins as u128 + segments as u128 + bins as u128 * segments as u128;
    if total_entries > MAX_FEATURE_ENTRIES as u128 {
        return Err(SeriesError::TooManyFeatures {
            count: total_entries,
            limit: MAX_FEATURE_ENTRIES,
        });
    }
    let window_values = spectral_window_values(window_kind, nperseg_usize);
    let scale_factor = spectral_scale_factor(&window_values, fs, scaling_kind)?;
    checked_work(
        "spectrogram_series",
        segments as u128 * nperseg_usize as u128 * bins as u128,
        MAX_SPECTRAL_VISITS,
    )?;
    let mut output = spectral_frequencies(bins, nperseg_usize, fs)?;
    for segment_index in 0..segments {
        let start = segment_index * step;
        let centre = finite_checked((count_f64(start) + count_f64(nperseg_usize) / 2.0) / fs)?;
        output.push(centre);
    }
    let mut matrix = vec![0.0_f64; bins * segments];
    for segment_index in 0..segments {
        let start = segment_index * step;
        // In range by the segment plan (`start + nperseg <= n`).
        let segment = &values[start..start + nperseg_usize];
        let mut psd = segment_psd(segment, &window_values, scale_factor)?;
        if normalised {
            let total: f64 = psd.iter().sum();
            let total = finite_checked(total)?;
            if total == 0.0 {
                return Err(SeriesError::ZeroVariance);
            }
            for power in &mut psd {
                *power = finite_checked(*power / total)?;
            }
        }
        for (bin, &power) in psd.iter().enumerate() {
            let slot = bin * segments + segment_index;
            matrix[slot] = power;
        }
    }
    output.extend(matrix);
    Ok(output)
}

/// Dominant bin of the windowed periodogram with phase and
/// normalised power (§10.11(d)): the whole centred series
/// detrended by its mean and tapered by the periodic `window`
/// (`SciPy` `get_window` definitions), DFT bins `1..=floor(n/2)`,
/// raw power `|X_k|²` (no density/spectrum scaling — the
/// `dominant_fft_series` convention extended by the window; the
/// Welch/spectrogram exports carry the pinned scalings). Returns
/// `[period, power, bin, frequency, phase, normalised_power]`:
/// `period = n/k` observations and `frequency = k/n` cycles per
/// observation for the maximising bin `k` (ties to the smallest
/// bin; the Bluestein path above 1,024 samples keeps the 1e-9
/// relative tie rule of `dominant_fft_series`), `phase = arg(X_k)`
/// in `(-π, π]` radians, and `normalised_power = P_k / Σ_{j>=1} P_j`
/// over the searched non-DC bins (clamped to `[0, 1]` against
/// rounding). `normalised = true` reports `normalised_power` in the
/// power slot instead of the raw power; the normalised value is
/// returned either way. Small inputs use the direct DFT bins;
/// larger ones the Bluestein spectrum — the same DFT. Powers are
/// computed on the centred/scaled series times the window and
/// rescaled by the scale factor, exactly as `dominant_fft_series`;
/// phase is scale-invariant. A constant series errors
/// `ZeroVariance` (no dominant bin exists), as there.
pub(crate) fn compute_dominant_windowed_fft(
    timestamps_ms: &[i64],
    values: &[f64],
    window: &str,
    normalised: bool,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let window_kind = parse_spectral_window(window)?;
    let n = values.len();
    if n < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: n,
        });
    }
    checked_work("dominant_windowed_fft_series", n as u128, MAX_FFT_POINTS)?;
    let window_values = spectral_window_values(window_kind, n);
    let (centred, scale) = centred_scaled_with_scale(values)?;
    let mut windowed = Vec::with_capacity(n);
    for (&centred_value, &weight) in centred.iter().zip(&window_values) {
        windowed.push(finite_checked(centred_value * weight)?);
    }
    let spectrum: Option<Vec<Complex>> = if n <= FFT_DIRECT_MAX_POINTS {
        None
    } else {
        Some(fft_power_spectrum(&windowed)?)
    };
    let (mut best_bin, mut best_power_scaled, mut best_entry, mut total_scaled) =
        (1_usize, None::<f64>, Complex::ZERO, 0.0_f64);
    for bin in 1..=(n / 2) {
        let entry = match &spectrum {
            // `bin <= n/2 < spectrum.len()` by construction.
            Some(spectrum_values) => spectrum_values[bin],
            None => direct_dft_bin(&windowed, bin)?,
        };
        let power_scaled = finite_checked(entry.re * entry.re + entry.im * entry.im)?;
        total_scaled = finite_checked(total_scaled + power_scaled)?;
        let is_better = match best_power_scaled {
            None => true,
            Some(best) => {
                if spectrum.is_some() {
                    power_scaled > best + best * 1e-9
                } else {
                    power_scaled > best
                }
            }
        };
        if is_better {
            best_power_scaled = Some(power_scaled);
            best_bin = bin;
            best_entry = entry;
        }
    }
    let best_power_scaled = best_power_scaled.ok_or(SeriesError::ArithmeticOverflow)?;
    if total_scaled == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    let normalised_power = finite_checked(best_power_scaled / total_scaled)?.clamp(0.0, 1.0);
    let magnitude = finite_checked(best_power_scaled.sqrt() * scale)?;
    let power = finite_checked(magnitude * magnitude)?;
    let raw_phase = finite_checked(best_entry.im.atan2(best_entry.re))?;
    // `atan2` returns `-pi` for a bin on the negative real axis whose
    // imaginary part is a tiny negative residual (the true angle
    // rounds to `-pi`): outside the documented `(-pi, pi]`. The two
    // branch-cut values denote the same angle, so canonicalise
    // `-pi` to `pi`.
    #[allow(
        clippy::float_cmp,
        reason = "exact branch-cut canonicalisation: only the single out-of-range value -pi is remapped to pi, as atan2 already yields +pi for the same bin with a positive-zero imaginary part"
    )]
    let phase = if raw_phase == -core::f64::consts::PI {
        core::f64::consts::PI
    } else {
        raw_phase
    };
    let bin_f = count_f64(best_bin);
    let count = count_f64(n);
    Ok(vec![
        finite_checked(count / bin_f)?,
        if normalised { normalised_power } else { power },
        bin_f,
        finite_checked(bin_f / count)?,
        phase,
        normalised_power,
    ])
}

/// Validate the Lomb-Scargle frequency grid and apply its caps.
///
/// Two documented input modes:
///
/// * explicit grid (`frequencies` non-empty): every entry must be
///   finite and strictly positive, and at least two distinct values
///   are required; the range arguments are then ignored (pass zeroes);
/// * range (`frequencies` empty): `start + k*step` for
///   `k = 0..ceil((end-start)/step) - 1` (half-open `[start, end)`),
///   requiring finite `start > 0`, `end > start` and `step > 0`.
///   An all-zero range is the documented "nothing supplied"
///   sentinel and reports `EmptyFrequencyGrid`. The generated grid
///   must also hold at least two distinct values *after* f64
///   rounding (a step far below one ulp of `start` can collapse every
///   entry to `start`), otherwise it reports
///   `TooFewDistinctFrequencies` exactly like an explicit grid.
///
/// The generated/echoed grid length is capped so the flat output
/// (`2*m`, plus two peak entries) fits `MAX_FEATURE_ENTRIES`, and the
/// `observations * m` point-frequency work is checked against
/// `MAX_LOMB_SCARGLE_VISITS` before any grid entry is allocated.
fn lomb_scargle_frequency_grid(
    operation: &'static str,
    observations: usize,
    frequencies: &[f64],
    start: f64,
    end: f64,
    step: f64,
    include_peak: bool,
) -> Result<Vec<f64>, SeriesError> {
    let check_limits = |count: usize| -> Result<(), SeriesError> {
        let entries = 2_u128 * count as u128 + if include_peak { 2 } else { 0 };
        if entries > MAX_FEATURE_ENTRIES as u128 {
            return Err(SeriesError::TooManyFeatures {
                count: entries,
                limit: MAX_FEATURE_ENTRIES,
            });
        }
        checked_work(
            operation,
            observations as u128 * count as u128,
            MAX_LOMB_SCARGLE_VISITS,
        )
    };
    if !frequencies.is_empty() {
        let mut distinct: HashSet<u64> = HashSet::with_capacity(frequencies.len());
        for (index, &frequency) in frequencies.iter().enumerate() {
            if !frequency.is_finite() || frequency <= 0.0 {
                return Err(SeriesError::InvalidFrequency { index, frequency });
            }
            distinct.insert(frequency.to_bits());
        }
        if distinct.len() < 2 {
            return Err(SeriesError::TooFewDistinctFrequencies {
                distinct: distinct.len(),
            });
        }
        check_limits(frequencies.len())?;
        return Ok(frequencies.to_vec());
    }
    if start == 0.0 && end == 0.0 && step == 0.0 {
        return Err(SeriesError::EmptyFrequencyGrid);
    }
    if !(start.is_finite()
        && end.is_finite()
        && step.is_finite()
        && start > 0.0
        && end > start
        && step > 0.0)
    {
        return Err(SeriesError::InvalidFrequencyRange { start, end, step });
    }
    let ratio = (end - start) / step;
    // With at least two observations, a ratio this large already exceeds
    // the work budget; reject before converting or allocating.
    if !ratio.is_finite() || ratio > count_f64(MAX_LOMB_SCARGLE_VISITS) {
        return Err(SeriesError::TooMuchWork {
            operation,
            work: u128::MAX,
            limit: MAX_LOMB_SCARGLE_VISITS,
        });
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "ratio is finite, positive and bounded by the work budget above, so ceil fits usize"
    )]
    let count = ratio.ceil() as usize;
    if count < 2 {
        return Err(SeriesError::TooFewDistinctFrequencies { distinct: count });
    }
    // The grid is non-decreasing (`step > 0`), so it has at least two
    // distinct values exactly when its last entry differs from its
    // first. Rounding can collapse a multi-entry range to a single
    // frequency (for example a step below half an ulp of `start`), and
    // that degenerate grid must be rejected here just as the explicit
    // grid path rejects duplicate frequencies. The bit comparison is
    // exact for the finite positive values this path accepts; a
    // non-finite endpoint differs from `start` and is reported by the
    // grid loop's finiteness check below.
    let last = start + count_f64(count - 1) * step;
    if last.to_bits() == start.to_bits() {
        return Err(SeriesError::TooFewDistinctFrequencies { distinct: 1 });
    }
    check_limits(count)?;
    let mut grid = Vec::with_capacity(count);
    for index in 0..count {
        grid.push(finite_checked(start + count_f64(index) * step)?);
    }
    Ok(grid)
}

/// Lomb-Scargle periodogram (§10.11(d); `SciPy`
/// `signal.lombscargle` with its default `precenter=False`,
/// `floating_mean=False` and uniform weights).
///
/// The crate's epoch-ms axis is mapped explicitly to `SciPy`'s `x`
/// units as **seconds since the first sample**:
/// `x_i = (t_i - t_0) / 1000`. Frequencies are therefore angular
/// frequencies in radians per second (`SciPy`'s `freqs` argument,
/// not cycles per second). Values are used as given: no mean is
/// subtracted (`precenter=False`) and no per-frequency floating mean
/// is fitted (`floating_mean=False`); a series with an offset should
/// be mean-centred by the caller first. `normalised` selects
/// `normalize=False` (raw periodogram power, scaled by
/// `observations/4` exactly as `SciPy`) or `normalize=True`
/// (`0.5·pgram/YY` with `pgram = 2·(a·YC + b·YS)`, `YY = Σ y²/observations`,
/// i.e. `2/Σ y²` times the unnormalised power; all-zero is `ZeroVariance`).
///
/// Returns the flat concatenation `[frequencies (m), powers (m)]`,
/// with `[peak_frequency, peak_power]` appended when `include_peak`
/// is set (the first maximum in caller order, so ties are
/// deterministic). The per-frequency arithmetic mirrors `SciPy`'s
/// tau-rotated least-squares evaluation, so powers match it to
/// ordinary floating-point accuracy. Validation order: series
/// structure, sample count (at least two), frequency grid/range,
/// output-entry cap, work budget.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the flat boundary's explicit Lomb-Scargle inputs (grid or range, normalisation, peak) over the validated series; one cohesive call mirroring the export, kept together so the SciPy-reference arithmetic reads in one place"
)]
pub(crate) fn compute_lomb_scargle(
    timestamps_ms: &[i64],
    values: &[f64],
    frequencies: &[f64],
    frequency_start: f64,
    frequency_end: f64,
    frequency_step: f64,
    normalised: bool,
    include_peak: bool,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let observations = values.len();
    if observations < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: observations,
        });
    }
    let grid = lomb_scargle_frequency_grid(
        "lomb_scargle_series",
        observations,
        frequencies,
        frequency_start,
        frequency_end,
        frequency_step,
        include_peak,
    )?;
    // Explicit mapping of the epoch-ms axis to SciPy's x units:
    // seconds since the first sample (the i128 difference cannot
    // overflow for i64 timestamps).
    let origin = timestamps_ms[0];
    let mut axis = Vec::with_capacity(observations);
    for &timestamp in timestamps_ms {
        let delta = i128::from(timestamp) - i128::from(origin);
        #[allow(
            clippy::cast_precision_loss,
            reason = "epoch-ms deltas beyond 2^53 lose integer precision but stay finite; the trig arguments are finite-checked"
        )]
        let seconds = delta as f64 / 1000.0;
        axis.push(seconds);
    }
    let count = count_f64(observations);
    let weight = 1.0 / count;
    let y_squared = if normalised {
        let mut total = 0.0_f64;
        for &value in values {
            total += (weight * value) * value;
        }
        let total = finite_checked(total)?;
        if total == 0.0 {
            return Err(SeriesError::ZeroVariance);
        }
        Some(total)
    } else {
        None
    };
    let mut powers = Vec::with_capacity(grid.len());
    let mut peak_index = 0_usize;
    let mut peak_power = f64::NEG_INFINITY;
    for &omega in &grid {
        // SciPy's tau-rotated evaluation with uniform weights 1/n:
        // first the phase offset from the raw moments, then the
        // rotated projections.
        let mut cc = 0.0_f64;
        let mut cs = 0.0_f64;
        for &time in &axis {
            let angle = finite_checked(omega * time)?;
            let (sin, cos) = angle.sin_cos();
            cc += weight * cos * cos;
            cs += weight * cos * sin;
        }
        let cc = finite_checked(cc)?;
        let cs = finite_checked(cs)?;
        let ss = 1.0 - cc;
        let tau = 0.5 * (2.0 * cs).atan2(cc - ss);
        let mut yc = 0.0_f64;
        let mut ys = 0.0_f64;
        let mut cc_rotated = 0.0_f64;
        for (&time, &value) in axis.iter().zip(values) {
            // The product was finite-checked above for this frequency.
            let (sin, cos) = (omega * time - tau).sin_cos();
            let weighted = weight * value;
            yc += weighted * cos;
            ys += weighted * sin;
            cc_rotated += weight * cos * cos;
        }
        let yc = finite_checked(yc)?;
        let ys = finite_checked(ys)?;
        let cc_rotated = finite_checked(cc_rotated)?;
        let ss_rotated = 1.0 - cc_rotated;
        // SciPy clamps both denominators to `np.finfo(float).epsneg`.
        let epsneg = f64::EPSILON / 2.0;
        let cc_rotated = if cc_rotated < epsneg {
            epsneg
        } else {
            cc_rotated
        };
        let ss_rotated = if ss_rotated < epsneg {
            epsneg
        } else {
            ss_rotated
        };
        let a = yc / cc_rotated;
        let b = ys / ss_rotated;
        let raw = 2.0 * (a * yc + b * ys);
        let power = match y_squared {
            Some(total) => raw * (0.5 / total),
            None => raw * (count / 4.0),
        };
        let power = finite_checked(power)?;
        // Strict comparison keeps the first frequency on exact ties.
        if power > peak_power {
            peak_power = power;
            peak_index = powers.len();
        }
        powers.push(power);
    }
    let peak_frequency = grid[peak_index];
    let mut output = grid;
    output.extend_from_slice(&powers);
    if include_peak {
        output.push(peak_frequency);
        output.push(peak_power);
    }
    Ok(output)
}

/// Minimal complex number for the Bluestein FFT below (private; the
/// public surface stays flat `f64` arrays).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Complex {
    pub(crate) re: f64,
    pub(crate) im: f64,
}

impl Complex {
    pub(crate) const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub(crate) const ONE: Self = Self { re: 1.0, im: 0.0 };

    pub(crate) fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }
}

/// Iterative radix-2 FFT for power-of-two lengths (forward sign
/// `exp(-2 pi i ...)`; `invert` uses the conjugate sign and divides
/// by `n`). Internal invariant errors are `ArithmeticOverflow`, never
/// panics; callers only pass power-of-two sizes they construct.
pub(crate) fn fft_pow2(data: &mut [Complex], invert: bool) -> Result<(), SeriesError> {
    let n = data.len();
    if n == 0 || (n & (n - 1)) != 0 {
        return Err(SeriesError::ArithmeticOverflow);
    }
    // Bit-reversal permutation.
    let mut reversed = 0_usize;
    for index in 1..n {
        let mut bit = n >> 1;
        while bit != 0 && (reversed & bit) != 0 {
            reversed ^= bit;
            bit >>= 1;
        }
        reversed ^= bit;
        if index < reversed {
            data.swap(index, reversed);
        }
    }
    let sign = if invert { 1.0 } else { -1.0 };
    let mut len = 2_usize;
    while len <= n {
        #[allow(
            clippy::cast_precision_loss,
            reason = "FFT length is a power of two bounded by the input cap, far below 2^53"
        )]
        let angle = sign * 2.0 * core::f64::consts::PI / len as f64;
        let wlen = Complex {
            re: angle.cos(),
            im: angle.sin(),
        };
        let half = len / 2;
        let mut base = 0_usize;
        while base < n {
            let mut w = Complex::ONE;
            for offset in 0..half {
                let u = data[base + offset];
                let v = data[base + offset + half].mul(w);
                data[base + offset] = Complex {
                    re: u.re + v.re,
                    im: u.im + v.im,
                };
                data[base + offset + half] = Complex {
                    re: u.re - v.re,
                    im: u.im - v.im,
                };
                w = w.mul(wlen);
            }
            base += len;
        }
        len = len.checked_shl(1).ok_or(SeriesError::ArithmeticOverflow)?;
    }
    if invert {
        #[allow(
            clippy::cast_precision_loss,
            reason = "FFT length is a power of two bounded by the input cap, far below 2^53"
        )]
        let divisor = n as f64;
        for entry in data.iter_mut() {
            entry.re /= divisor;
            entry.im /= divisor;
        }
    }
    Ok(())
}

/// Bluestein chirp factor `exp(sign * pi * i * index^2 / n)` with the
/// exponent reduced modulo `2n` (exact integer arithmetic) so the
/// trig argument stays in `(-2 pi, 2 pi]`.
pub(crate) fn bluestein_chirp(index: usize, n: usize, sign: f64) -> Complex {
    let steps = (index as u128 * index as u128) % (2_u128 * n as u128);
    #[allow(
        clippy::cast_precision_loss,
        reason = "reduced chirp steps and n are far below 2^53 for inputs under the FFT cap"
    )]
    let angle = sign * core::f64::consts::PI * steps as f64 / n as f64;
    let (sine, cosine) = angle.sin_cos();
    Complex {
        re: cosine,
        im: sine,
    }
}

/// Full DFT `X_k = sum_t c_t exp(-2 pi i k t / n)` for arbitrary `n`
/// via Bluestein's convolution reduction: with
/// `k t = (k^2 + t^2 - (k-t)^2) / 2` the DFT becomes the chirp
/// `exp(-pi i k^2 / n)` times a convolution of
/// `c_t exp(-pi i t^2 / n)` with the symmetric chirp
/// `exp(pi i j^2 / n)`, evaluated as one power-of-two circular
/// convolution of size `>= 2n - 1`. Mathematically the same DFT the
/// direct path computes — same raw (unnormalised) scaling — at
/// `O(n log n)` instead of `O(n^2)`.
pub(crate) fn fft_power_spectrum(centred: &[f64]) -> Result<Vec<Complex>, SeriesError> {
    let n = centred.len();
    if n == 0 {
        return Err(SeriesError::EmptyInput);
    }
    let needed = 2_usize
        .checked_mul(n)
        .and_then(|double| double.checked_sub(1))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let mut size = 1_usize;
    while size < needed {
        size = size.checked_shl(1).ok_or(SeriesError::ArithmeticOverflow)?;
    }
    let mut fa = vec![Complex::ZERO; size];
    for (t, &value) in centred.iter().enumerate() {
        fa[t] = Complex { re: value, im: 0.0 }.mul(bluestein_chirp(t, n, -1.0));
    }
    // Wrapped symmetric chirp: fb[j] = fb[size-j] = exp(+pi i j^2/n).
    let mut fb = vec![Complex::ZERO; size];
    fb[0] = Complex::ONE;
    for j in 1..n {
        let chirp = bluestein_chirp(j, n, 1.0);
        fb[j] = chirp;
        fb[size - j] = chirp;
    }
    fft_pow2(&mut fa, false)?;
    fft_pow2(&mut fb, false)?;
    for (a, b) in fa.iter_mut().zip(&fb) {
        *a = a.mul(*b);
    }
    fft_pow2(&mut fa, true)?;
    let mut spectrum = Vec::with_capacity(n);
    for (k, entry) in fa.iter().take(n).enumerate() {
        spectrum.push(entry.mul(bluestein_chirp(k, n, -1.0)));
    }
    Ok(spectrum)
}

/// Dominant non-DC bin by the direct `O(n^2)` DFT — the historical
/// computation, kept verbatim for `n <= FFT_DIRECT_MAX_POINTS` so
/// small-series results (including exact ties) are bit-identical.
/// Returns `(bin, scaled power)` with the same strict-`>` smallest
/// bin tie-break as the FFT path.
pub(crate) fn dominant_bin_direct(centred: &[f64]) -> Result<(usize, f64), SeriesError> {
    let n = centred.len();
    #[allow(
        clippy::cast_precision_loss,
        reason = "slice-derived counts are far below 2^53 for any series that fits in memory here"
    )]
    let count = n as f64;
    let mut best_bin = 1_usize;
    let mut best_power_scaled: Option<f64> = None;
    for bin in 1..=(n / 2) {
        // Exact integer phase steps keep the trig arguments small.
        let mut real = 0.0_f64;
        let mut imag = 0.0_f64;
        for (t, &centred_value) in centred.iter().enumerate() {
            let steps = (bin as u128 * t as u128) % n as u128;
            #[allow(
                clippy::cast_precision_loss,
                reason = "exact integer phase steps below n are far below 2^53"
            )]
            let angle = 2.0 * core::f64::consts::PI * steps as f64 / count;
            let (sin, cos) = angle.sin_cos();
            real += centred_value * cos;
            imag -= centred_value * sin;
        }
        let power_scaled = finite_checked(real * real + imag * imag)?;
        // Strict `>` keeps the smallest bin on ties (deterministic).
        if best_power_scaled.is_none_or(|best| power_scaled > best) {
            best_power_scaled = Some(power_scaled);
            best_bin = bin;
        }
    }
    let power_scaled = best_power_scaled.ok_or(SeriesError::ArithmeticOverflow)?;
    Ok((best_bin, power_scaled))
}

/// Dominant non-DC periodogram bin of the centred series:
/// `P_k = |sum_t c_t exp(-2 pi i k t / n)|^2` for
/// `k = 1..=floor(n/2)` on the centred series `c` (raw power, no
/// normalisation — the NumPy/SciPy `rfft` scaling). The dominant bin
/// maximises `P_k` with ties to the smallest `k`; the period is
/// `n / k` observations and the frequency `k / n` cycles/observation
/// (observation-order semantics, §10.1; no cadence is inferred).
/// Small inputs use the direct DFT; larger ones use the Bluestein
/// FFT (`fft_power_spectrum`) computing the same DFT in
/// `O(n log n)` (powers within 1e-9 relative count as ties there,
/// guarding exact mathematical ties against rounding noise).
/// Powers are computed on the centred/scaled series
/// and rescaled by the squared scale factor. Inputs beyond
/// `MAX_FFT_POINTS` samples are rejected (`TooMuchWork`) before the
/// centred copy is allocated.
pub(crate) fn compute_dominant_fft(
    timestamps_ms: &[i64],
    values: &[f64],
) -> Result<DominantFft, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let n = values.len();
    if n < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: n,
        });
    }
    checked_work("dominant_fft_series", n as u128, MAX_FFT_POINTS)?;
    let (centred, scale) = centred_scaled_with_scale(values)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "slice-derived counts are far below 2^53 for any series that fits in memory here"
    )]
    let count = n as f64;
    let (best_bin, power_scaled) = if n <= FFT_DIRECT_MAX_POINTS {
        dominant_bin_direct(&centred)?
    } else {
        let spectrum = fft_power_spectrum(&centred)?;
        let mut best_bin = 1_usize;
        let mut best_power_scaled: Option<f64> = None;
        for (bin, entry) in spectrum.iter().enumerate().skip(1).take(n / 2) {
            let power_scaled = finite_checked(entry.re * entry.re + entry.im * entry.im)?;
            // Tie-break: strict `>` keeps the smallest bin on ties.
            // On the FFT path, powers within 1e-9 relative of the
            // incumbent also count as ties — that is the Bluestein
            // path's rounding-noise level, so an exact mathematical
            // tie (two equal-amplitude components) still resolves
            // to the smallest bin instead of whichever bin rounding
            // happened to inflate. The direct path above needs no
            // such tolerance and uses strict `>` verbatim.
            let is_better = best_power_scaled.is_none_or(|best| power_scaled > best + best * 1e-9);
            if is_better {
                best_power_scaled = Some(power_scaled);
                best_bin = bin;
            }
        }
        let power_scaled = best_power_scaled.ok_or(SeriesError::ArithmeticOverflow)?;
        (best_bin, power_scaled)
    };
    let magnitude = finite_checked(power_scaled.sqrt() * scale)?;
    let power = finite_checked(magnitude * magnitude)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "slice-derived counts are far below 2^53 for any series that fits in memory here"
    )]
    let bin = best_bin as f64;
    Ok(DominantFft {
        period_samples: finite_checked(count / bin)?,
        power,
        bin_index: best_bin,
        frequency: finite_checked(bin / count)?,
    })
}

/// Pearson correlation of two equal-length finite slices (`SciPy`
/// `pearsonr`'s coefficient), computed on centred/scaled copies and
/// clamped to `[-1, 1]` against rounding. A constant slice is a
/// `ZeroVariance` error (`SciPy` returns NaN there).
pub(crate) fn pearson_correlation(x: &[f64], y: &[f64]) -> Result<f64, SeriesError> {
    let centred_x = centred_scaled_values(x)?;
    let centred_y = centred_scaled_values(y)?;
    let sxx: f64 = centred_x.iter().map(|&c| c * c).sum();
    let syy: f64 = centred_y.iter().map(|&c| c * c).sum();
    let mut sxy = 0.0_f64;
    for (&a, &b) in centred_x.iter().zip(&centred_y) {
        sxy += a * b;
    }
    if sxx == 0.0 || syy == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    if !sxx.is_finite() || !syy.is_finite() || !sxy.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let correlation = finite_checked(sxy / (sxx.sqrt() * syy.sqrt()))?;
    Ok(correlation.clamp(-1.0, 1.0))
}

/// Average ranks (1-based) with ties sharing their mean rank —
/// `SciPy` `rankdata`'s default `method="average"`, as used by
/// `spearmanr`.
pub(crate) fn average_ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]).then_with(|| a.cmp(&b)));
    let mut ranks = vec![0.0_f64; values.len()];
    let mut start = 0_usize;
    while start < order.len() {
        let mut end = start + 1;
        #[allow(
            clippy::float_cmp,
            reason = "exact equality defines rank ties: SciPy rankdata groups exactly-equal values, and an epsilon margin would merge distinct values"
        )]
        while end < order.len() && values[order[end]] == values[order[start]] {
            end += 1;
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "rank positions in an in-memory slice are far below 2^53"
        )]
        let average_rank = (start + 1 + end) as f64 / 2.0;
        for &index in &order[start..end] {
            ranks[index] = average_rank;
        }
        start = end;
    }
    ranks
}

/// Legacy MT19937 with `NumPy` `RandomState`'s polar Gaussian — the
/// exact generator scikit-learn's `check_random_state(42)` draws its
/// mutual-information jitter from. Reproduced so the Rust estimator
/// matches scikit-learn bit-for-bit on the jittered counts (the
/// jitter only matters where boundary distances tie, which is common
/// on quantised real data). Seeded once per selection call.
pub(crate) struct Mt19937 {
    pub(crate) state: [u32; 624],
    pub(crate) index: usize,
    pub(crate) has_gauss: bool,
    pub(crate) gauss: f64,
}

impl Mt19937 {
    pub(crate) fn new(seed: u32) -> Self {
        let mut state = [0_u32; 624];
        state[0] = seed;
        for i in 1..624 {
            let previous = state[i - 1];
            #[allow(
                clippy::cast_possible_truncation,
                reason = "loop counter fits u32 by construction (i < 624)"
            )]
            let offset = i as u32;
            state[i] = 1_812_433_253_u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(offset);
        }
        Self {
            state,
            index: 624,
            has_gauss: false,
            gauss: 0.0,
        }
    }

    pub(crate) fn twist(&mut self) {
        for i in 0..624 {
            let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
            let mut value = self.state[(i + 397) % 624] ^ (y >> 1);
            if y & 1 == 1 {
                value ^= 0x9908_b0df;
            }
            self.state[i] = value;
        }
        self.index = 0;
    }

    pub(crate) fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            self.twist();
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    pub(crate) fn next_double(&mut self) -> f64 {
        let high = f64::from(self.next_u32() >> 5);
        let low = f64::from(self.next_u32() >> 6);
        (high * 67_108_864.0 + low) / 9_007_199_254_740_992.0
    }

    /// Next standard normal, `NumPy` legacy polar method: the pair is
    /// generated together, `f*x2` returned first, `f*x1` cached.
    pub(crate) fn next_standard_normal(&mut self) -> f64 {
        if self.has_gauss {
            self.has_gauss = false;
            return self.gauss;
        }
        let (x1, x2) = loop {
            let candidate1 = 2.0 * self.next_double() - 1.0;
            let candidate2 = 2.0 * self.next_double() - 1.0;
            let radius_sq = candidate1 * candidate1 + candidate2 * candidate2;
            if radius_sq < 1.0 && radius_sq != 0.0 {
                break (candidate1, candidate2);
            }
        };
        let radius_sq = x1 * x1 + x2 * x2;
        let factor = (-2.0 * radius_sq.ln() / radius_sq).sqrt();
        self.gauss = factor * x1;
        self.has_gauss = true;
        factor * x2
    }
}

/// Mutual-information scores in one of the four discreteness
/// combinations of scikit-learn's `_compute_mi` (see
/// [`MutualInfoMode`]): the default continuous path is exactly
/// `mutual_info_regression(n_neighbors=3, random_state=42)` (Kraskov
/// CC, described on [`kraskov_mi_cc`]), `discrete_features` matches
/// `mutual_info_regression(discrete_features=True)` (Ross CD), and
/// the two target-discrete modes match `mutual_info_classif`
/// (`discrete` is its `mutual_info_score` DD contingency estimator).
/// Continuous columns/target are population-std scaled
/// (`scale(with_mean=False)`) and jittered with the `1e-10` MT19937
/// draws in scikit-learn's order (continuous feature columns in column
/// order, row-major, then the continuous target); discrete sides are
/// used as given, exactly as scikit-learn's `discrete_mask` does.
/// Constant columns and a constant target stay `ZeroVariance`
/// errors in every mode (the crate-wide contract; scikit-learn
/// returns 0 or NaN in some discrete cases instead).
pub(crate) fn mutual_info_scores(
    columns: &[Vec<f64>],
    target: &[f64],
    mode: MutualInfoMode,
) -> Result<Vec<f64>, SeriesError> {
    let rows = target.len();
    #[allow(
        clippy::float_cmp,
        reason = "exact equality: the target is constant iff min and max are the identical value; an epsilon margin would misclassify near-constant data"
    )]
    if min_value(target)? == max_value(target)? {
        return Err(SeriesError::ZeroVariance);
    }
    // Scale by population std (sklearn `scale(with_mean=False)`),
    // rejecting constant columns like every other method here. A
    // discrete side is left exactly as given (scikit-learn's
    // `discrete_mask` branch), so it is neither scaled nor jittered.
    let features_discrete = mode.features_discrete();
    let target_discrete = mode.target_discrete();
    let numpy_exact = mode != MutualInfoMode::Continuous;
    let mut jittered_columns: Vec<Vec<f64>> = Vec::with_capacity(columns.len());
    let mut amplitudes = Vec::with_capacity(columns.len());
    for column in columns {
        #[allow(
            clippy::float_cmp,
            reason = "exact equality: a column is constant iff min and max are the identical value; an epsilon margin would misclassify near-constant data"
        )]
        if min_value(column)? == max_value(column)? {
            return Err(SeriesError::ZeroVariance);
        }
        if features_discrete {
            jittered_columns.push(column.clone());
            continue;
        }
        // scikit-learn scales `X[:, continuous_mask]`, and boolean
        // column indexing of a C-contiguous matrix yields an
        // F-contiguous view: every column is unit-stride in memory, so
        // NumPy reduces each one with its pairwise kernel.
        let (scaled, amplitude) = scale_for_mutual_info(column, numpy_exact)?;
        amplitudes.push(amplitude);
        jittered_columns.push(scaled);
    }
    let (mut jittered_target, target_amplitude) = if target_discrete {
        (target.to_vec(), 0.0)
    } else {
        // The target is always a 1-D array (unit stride).
        scale_for_mutual_info(target, numpy_exact)?
    };
    // Jitter draws: continuous feature columns row-major (discrete
    // columns consume no draws), then the continuous target
    // (scikit-learn's draw order on its single RandomState).
    let mut rng = Mt19937::new(MI_RANDOM_STATE_SEED);
    if !features_discrete {
        for row in 0..rows {
            for (column_index, column) in jittered_columns.iter_mut().enumerate() {
                let noise = rng.next_standard_normal();
                let entry = *column.get(row).ok_or(SeriesError::ArithmeticOverflow)?
                    + amplitudes[column_index] * noise;
                *column.get_mut(row).ok_or(SeriesError::ArithmeticOverflow)? =
                    finite_checked(entry)?;
            }
        }
    }
    if !target_discrete {
        for entry in &mut jittered_target {
            let noise = rng.next_standard_normal();
            *entry = finite_checked(*entry + target_amplitude * noise)?;
        }
    }
    // Harmonic numbers H_0..H_{n-1} for the digamma identity above.
    let mut harmonics = Vec::with_capacity(rows);
    let mut harmonic = 0.0_f64;
    harmonics.push(0.0);
    for k in 1..rows {
        #[allow(
            clippy::cast_precision_loss,
            reason = "harmonic index is far below 2^53"
        )]
        let divisor = k as f64;
        harmonic = finite_checked(harmonic + 1.0 / divisor)?;
        harmonics.push(harmonic);
    }
    let mut scores = Vec::with_capacity(columns.len());
    // Reused per-point scratch for the Kraskov CC path: the marginal
    // differences `(dx, dy)` are computed once, the Chebyshev radius
    // is selected from their maxima, and the strict-`< radius` counts
    // read the stored pairs back — identical differences/counts to
    // recomputing them, without the second subtraction pass over
    // every pair.
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(rows - 1);
    let mut distances: Vec<f64> = Vec::with_capacity(rows - 1);
    for column in &jittered_columns {
        let score = match (features_discrete, target_discrete) {
            (false, false) => kraskov_mi_cc(
                column,
                &jittered_target,
                &harmonics,
                &mut pairs,
                &mut distances,
            )?,
            (true, false) => discrete_continuous_mi(&jittered_target, column, &harmonics)?,
            (false, true) => discrete_continuous_mi(column, &jittered_target, &harmonics)?,
            (true, true) => discrete_mutual_info(column, &jittered_target)?,
        };
        scores.push(score);
    }
    Ok(scores)
}

/// Kraskov CC estimator for one already-scaled/jittered column and
/// target, exactly as scikit-learn `mutual_info_regression`
/// (`n_neighbors=3`) computes it: Chebyshev joint-space radii to the
/// 3rd nearest *other* point, marginal counts strictly inside the
/// radius, and `MI = psi(n) + psi(3) - mean psi(nx+1) - mean psi(ny+1)`
/// clamped at 0. For positive-integer arguments
/// `psi(m) = H_{m-1} - gamma`, and the Euler constant cancels,
/// leaving `H_{n-1} + 3/2 - mean H_{nx} - mean H_{ny}` (harmonic
/// numbers `harmonics`).
fn kraskov_mi_cc(
    column: &[f64],
    target: &[f64],
    harmonics: &[f64],
    pairs: &mut Vec<(f64, f64)>,
    distances: &mut Vec<f64>,
) -> Result<f64, SeriesError> {
    let rows = column.len();
    let mut feature_harmonic_sum = 0.0_f64;
    let mut target_harmonic_sum = 0.0_f64;
    for i in 0..rows {
        pairs.clear();
        distances.clear();
        for j in 0..rows {
            if j == i {
                continue;
            }
            let dx = finite_checked(column[j] - column[i])?.abs();
            let dy = finite_checked(target[j] - target[i])?.abs();
            pairs.push((dx, dy));
            distances.push(dx.max(dy));
        }
        // Radius: distance to the 3rd nearest *other* point
        // (scikit-learn's `kneighbors` excludes the point itself).
        let (_, kth, _) = distances.select_nth_unstable_by(MI_N_NEIGHBORS - 1, f64::total_cmp);
        let radius = *kth;
        let mut nx = 0_usize;
        let mut ny = 0_usize;
        for &(dx, dy) in pairs.iter() {
            if dx < radius {
                nx += 1;
            }
            if dy < radius {
                ny += 1;
            }
        }
        feature_harmonic_sum += harmonics[nx];
        target_harmonic_sum += harmonics[ny];
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = rows as f64;
    let last_harmonic = *harmonics
        .get(rows - 1)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let raw = finite_checked(
        last_harmonic + 1.5 - feature_harmonic_sum / count - target_harmonic_sum / count,
    )?;
    Ok(if raw > 0.0 { raw } else { 0.0 })
}

/// `NumPy`'s pairwise summation for `f64` reductions (8 accumulators,
/// 128-element blocks, recursive halving). Every reduction this module
/// replicates is unit-stride: `scale`/`mean` over `X[:, continuous_mask]`
/// see an F-contiguous view (each column contiguous), and the target is
/// 1-D, so `NumPy` always selects this kernel.
fn numpy_pairwise_sum(values: &[f64]) -> f64 {
    const BLOCK: usize = 128;
    let n = values.len();
    if n < 8 {
        let mut result = 0.0_f64;
        for &value in values {
            result += value;
        }
        return result;
    }
    if n <= BLOCK {
        let mut accumulators = [0.0_f64; 8];
        accumulators.copy_from_slice(&values[..8]);
        let mut index = 8_usize;
        while index < n - (n % 8) {
            for (accumulator, &value) in accumulators.iter_mut().zip(&values[index..index + 8]) {
                *accumulator += value;
            }
            index += 8;
        }
        let mut halves = [
            accumulators[0] + accumulators[1],
            accumulators[2] + accumulators[3],
            accumulators[4] + accumulators[5],
            accumulators[6] + accumulators[7],
        ];
        halves[0] += halves[1];
        halves[2] += halves[3];
        let mut result = halves[0] + halves[2];
        while index < n {
            result += values[index];
            index += 1;
        }
        return result;
    }
    let mut half = n / 2;
    half -= half % 8;
    numpy_pairwise_sum(&values[..half]) + numpy_pairwise_sum(&values[half..])
}

/// Population standard deviation exactly as `numpy.std` computes it
/// (pairwise-summed mean and squared deviations), used only by the
/// discrete MI modes so their neighbour-radius boundaries agree with
/// scikit-learn.
pub(crate) fn numpy_standard_deviation(values: &[f64]) -> Result<f64, SeriesError> {
    if values.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = values.len() as f64;
    let mean = finite_checked(numpy_pairwise_sum(values) / count)?;
    let squared: Vec<f64> = values
        .iter()
        .map(|&value| {
            let difference = value - mean;
            difference * difference
        })
        .collect();
    let variance = finite_checked(numpy_pairwise_sum(&squared) / count)?;
    finite_checked(variance.sqrt())
}

/// Scale one continuous MI side by its population std and return the
/// `1e-10 * max(1, mean |scaled|)` jitter amplitude, exactly as
/// scikit-learn's `scale(with_mean=False)` plus jitter setup. With
/// `numpy_exact` the std and mean use `NumPy`'s pairwise summation (the
/// discrete modes); otherwise the crate's shifted/scaled moments and
/// sequential sum keep the historical continuous path bit-identical.
fn scale_for_mutual_info(
    values: &[f64],
    numpy_exact: bool,
) -> Result<(Vec<f64>, f64), SeriesError> {
    let std = if numpy_exact {
        numpy_standard_deviation(values)?
    } else {
        compute_population_moments(values)?.std
    };
    let scaled: Vec<f64> = values
        .iter()
        .map(|&value| finite_checked(value / std))
        .collect::<Result<Vec<f64>, SeriesError>>()?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = values.len() as f64;
    let absolute_sum = if numpy_exact {
        let absolute: Vec<f64> = scaled.iter().map(|value| value.abs()).collect();
        numpy_pairwise_sum(&absolute)
    } else {
        scaled.iter().map(|value| value.abs()).sum::<f64>()
    };
    let mean_abs = finite_checked(absolute_sum / count)?;
    Ok((scaled, 1e-10 * mean_abs.max(1.0)))
}

/// Sorted distinct labels of one discrete side (exact `f64` equality,
/// with `-0.0` canonicalised to `0.0` as `numpy.unique` treats them).
fn sorted_unique_labels(values: &[f64]) -> Vec<f64> {
    let mut labels: Vec<f64> = values
        .iter()
        .map(|&value| canonical_category_value(value))
        .collect();
    labels.sort_by(f64::total_cmp);
    labels.dedup();
    labels
}

/// Position of `value` among sorted unique `labels` (the label list was
/// built from values containing it, so a miss is defensive only).
fn label_position(labels: &[f64], value: f64) -> Result<usize, SeriesError> {
    let lookup = canonical_category_value(value);
    labels
        .binary_search_by(|candidate| candidate.total_cmp(&lookup))
        .map_err(|_| SeriesError::ArithmeticOverflow)
}

/// Ross mutual information between one continuous variable `continuous`
/// and one discrete variable `discrete` (scikit-learn `_compute_mi_cd`,
/// `n_neighbors = 3`): for every repeated label, the radius is the
/// next-lower `f64` from the k-th nearest other continuous value
/// (`k = min(3, count - 1)`), `m_all` counts continuous points within
/// that radius (KD-tree query, self included), and
/// `MI = psi(n) + mean psi(k) - mean psi(label_count) - mean psi(m)`
/// clamped at 0. Through `psi(m) = H_{m-1} - gamma` the Euler
/// constant cancels, leaving harmonic numbers. The neighbour-distance
/// arithmetic mirrors scikit-learn's exactly: its brute-force
/// `kneighbors` path (used when `k >= count / 2`) computes the
/// Euclidean distance as `sqrt(-2ab + a^2 + b^2)` from the dot product
/// and row norms, its KD-tree path uses `sqrt((a-b)^2)`, and
/// `query_radius` compares squared loop distances against `radius^2`.
fn discrete_continuous_mi(
    continuous: &[f64],
    discrete: &[f64],
    harmonics: &[f64],
) -> Result<f64, SeriesError> {
    let rows = continuous.len();
    let labels = sorted_unique_labels(discrete);
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); labels.len()];
    for (row, &value) in discrete.iter().enumerate() {
        let position = label_position(&labels, value)?;
        groups[position].push(row);
    }
    let mut radius = vec![0.0_f64; rows];
    let mut label_count = vec![0_usize; rows];
    let mut k_all = vec![0_usize; rows];
    for group in &groups {
        let count = group.len();
        for &row in group {
            label_count[row] = count;
        }
        if count <= 1 {
            continue;
        }
        let k = MI_N_NEIGHBORS.min(count - 1);
        // scikit-learn's `algorithm="auto"` picks brute force when
        // `n_neighbors >= n_samples // 2`, so the k-th distance there
        // comes from the pairwise dot-product formula; larger groups
        // use the KD-tree's squared-difference loop.
        let brute = k >= count / 2;
        for &row in group {
            let mut differences: Vec<f64> = Vec::with_capacity(count - 1);
            for &other in group {
                if other == row {
                    continue;
                }
                let distance = if brute {
                    // Euclidean from the dot product and row norms,
                    // in scikit-learn's `-2xy + x^2 + y^2` order. The
                    // sum can round to a tiny negative value for points
                    // that are equal to within one ulp; scikit-learn's
                    // `sqrt` of that would be NaN, but its distance
                    // matrices never surface a negative squared norm,
                    // so clamp at zero (the exact distance is 0).
                    let (a, b) = (continuous[row], continuous[other]);
                    let squared = finite_checked(-2.0 * a * b + a * a + b * b)?;
                    if squared > 0.0 {
                        squared.sqrt()
                    } else {
                        0.0
                    }
                } else {
                    let difference = finite_checked(continuous[other] - continuous[row])?;
                    finite_checked(difference * difference)?.sqrt()
                };
                differences.push(distance);
            }
            // `differences.len() == count - 1 >= k`, so index `k - 1`
            // selects the k-th nearest other point.
            let (_, kth, _) = differences.select_nth_unstable_by(k - 1, f64::total_cmp);
            radius[row] = if *kth > 0.0 { kth.next_down() } else { *kth };
            k_all[row] = k;
        }
    }
    // scikit-learn ignores points with a unique label (no neighbour
    // evidence); a column with no repeated label leaves nothing to
    // estimate and is an explicit error here instead of its NaN.
    let masked: Vec<usize> = (0..rows).filter(|&row| label_count[row] > 1).collect();
    if masked.is_empty() {
        return Err(SeriesError::NoRepeatedLabel {
            rows,
            distinct_labels: labels.len(),
        });
    }
    let mut k_sum = 0.0_f64;
    let mut label_sum = 0.0_f64;
    let mut m_sum = 0.0_f64;
    for &row in &masked {
        let squared_radius = finite_checked(radius[row] * radius[row])?;
        let mut m = 0_usize;
        for &other in &masked {
            let difference = finite_checked(continuous[other] - continuous[row])?;
            if finite_checked(difference * difference)? <= squared_radius {
                m += 1;
            }
        }
        k_sum += harmonics[k_all[row] - 1];
        label_sum += harmonics[label_count[row] - 1];
        m_sum += harmonics[m - 1];
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = masked.len() as f64;
    let last_harmonic = *harmonics
        .get(masked.len() - 1)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let raw = finite_checked(last_harmonic + k_sum / count - label_sum / count - m_sum / count)?;
    Ok(if raw > 0.0 { raw } else { 0.0 })
}

/// Mutual information between two discrete variables, exactly
/// scikit-learn `mutual_info_score` on the contingency table: unique
/// labels sorted ascending (row-major nonzero cells), natural-log
/// terms `p_ij (log n_ij - log N) + p_ij (-log(n_i n_j) + 2 log N)`
/// summed in that order, per-cell terms below machine epsilon zeroed,
/// and the total clipped at 0.
fn discrete_mutual_info(x: &[f64], y: &[f64]) -> Result<f64, SeriesError> {
    let x_labels = sorted_unique_labels(x);
    let y_labels = sorted_unique_labels(y);
    let mut x_counts = vec![0_usize; x_labels.len()];
    let mut y_counts = vec![0_usize; y_labels.len()];
    let mut table: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for (&x_value, &y_value) in x.iter().zip(y) {
        let x_index = label_position(&x_labels, x_value)?;
        let y_index = label_position(&y_labels, y_value)?;
        x_counts[x_index] += 1;
        y_counts[y_index] += 1;
        *table.entry((x_index, y_index)).or_insert(0) += 1;
    }
    if x_labels.len() == 1 || y_labels.len() == 1 {
        return Ok(0.0);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let total = x.len() as f64;
    let log_total = total.ln();
    let mut sum = 0.0_f64;
    for (&(x_index, y_index), &count) in &table {
        #[allow(
            clippy::cast_precision_loss,
            reason = "contingency counts are at most the row count, far below 2^53"
        )]
        let cell = count as f64;
        #[allow(
            clippy::cast_precision_loss,
            reason = "contingency counts are at most the row count, far below 2^53"
        )]
        let row_total = x_counts[x_index] as f64;
        #[allow(
            clippy::cast_precision_loss,
            reason = "contingency counts are at most the row count, far below 2^53"
        )]
        let column_total = y_counts[y_index] as f64;
        let probability = cell / total;
        let mut term = probability * (cell.ln() - log_total);
        term += probability * (-(row_total * column_total).ln() + log_total + log_total);
        if term.abs() < f64::EPSILON {
            term = 0.0;
        }
        sum += term;
    }
    let clipped = if sum > 0.0 { sum } else { 0.0 };
    finite_checked(clipped)
}

/// Univariate feature selection over a flat row-major feature matrix
/// (`rows x n_features`, one row per sample) against an aligned
/// target. Scores follow the named library statistic (see
/// `SelectionMethod`); the ranking is criterion-descending with
/// ties broken by the lower feature index (absolute correlation is
/// the criterion for Pearson/Spearman, the score itself for
/// F/MI). Validation order: matrix shape, finiteness, method string,
/// sample-count domain (`>= 3` rows, `>= 4` for MI), the mutual-info
/// work budget (`n_features * rows^2` pair visits, `TooMuchWork`),
/// then per-column computation (constant columns/targets are
/// `ZeroVariance`). The other methods are linear in the entry count
/// and carry no work budget beyond the input itself.
pub(crate) fn compute_feature_selection(
    features: &[f64],
    target: &[f64],
    n_features: u32,
    method: &str,
) -> Result<FeatureSelection, SeriesError> {
    compute_feature_selection_for(
        features,
        target,
        n_features,
        method,
        "feature_selection_series (mutual_info)",
        &FeatureSelectionOptions::default(),
    )
}

/// Explicit options of the extended `feature_selection_series` call:
/// an optional SelectKBest-style `k`, an optional score threshold
/// (inclusive, direction per [`SelectionThresholdMode`]), and the
/// mutual-information discreteness mode. Defaults reproduce the
/// historical export exactly (no support mask, continuous Kraskov MI).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FeatureSelectionOptions {
    pub(crate) k: Option<u32>,
    pub(crate) threshold: Option<f64>,
    pub(crate) threshold_mode: SelectionThresholdMode,
    pub(crate) mutual_info_mode: MutualInfoMode,
}

impl Default for FeatureSelectionOptions {
    fn default() -> Self {
        Self {
            k: None,
            threshold: None,
            threshold_mode: SelectionThresholdMode::AtLeast,
            mutual_info_mode: MutualInfoMode::Continuous,
        }
    }
}

/// The extended `feature_selection_series` computation: the same scores
/// and full ranking as [`compute_feature_selection`], plus the optional
/// support mask. `threshold_mode` defaults to `"at_least"` and
/// `mutual_info_mode` to `"continuous"` when omitted; the modes are
/// parsed before any matrix work, and a non-finite threshold is an
/// `InvalidSelectionThreshold` error. `k` is clamped by the ranking
/// length (`k > n_features` keeps everything, `k = 0` keeps nothing),
/// and threshold filtering happens before the `k` prefix, so the mask is
/// always `ranking` filtered by the threshold and truncated to `k` —
/// never a truncation inconsistent with the ranking.
#[allow(
    clippy::too_many_arguments,
    reason = "the flat boundary's explicit optional selection options (k/threshold/modes) over the existing matrix/target/method; grouping them into a struct would only hide the same fields"
)]
pub(crate) fn compute_feature_selection_options(
    features: &[f64],
    target: &[f64],
    n_features: u32,
    method: &str,
    k: Option<u32>,
    threshold: Option<f64>,
    threshold_mode: Option<&str>,
    mutual_info_mode: Option<&str>,
) -> Result<FeatureSelection, SeriesError> {
    let threshold_mode = match threshold_mode {
        Some(mode) => parse_selection_threshold_mode(mode)?,
        None => SelectionThresholdMode::AtLeast,
    };
    let mutual_info_mode = match mutual_info_mode {
        Some(mode) => parse_mutual_info_mode(mode)?,
        None => MutualInfoMode::Continuous,
    };
    // Defaults take the historical path unchanged (and keep it the
    // single production caller of the base entry point).
    if k.is_none()
        && threshold.is_none()
        && threshold_mode == SelectionThresholdMode::AtLeast
        && mutual_info_mode == MutualInfoMode::Continuous
    {
        return compute_feature_selection(features, target, n_features, method);
    }
    let options = FeatureSelectionOptions {
        k,
        threshold,
        threshold_mode,
        mutual_info_mode,
    };
    compute_feature_selection_for(
        features,
        target,
        n_features,
        method,
        "feature_selection_series (mutual_info)",
        &options,
    )
}

/// [`compute_feature_selection`] with the operation name carried
/// into a mutual-info `TooMuchWork` error, so a caller delegating
/// to the same scoring under its own export name (the multi-series
/// selection below) names itself in that error.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive selection pipeline: shape checks, scoring dispatch, ranking and optional support mask; splitting it would scatter the shared validation"
)]
fn compute_feature_selection_for(
    features: &[f64],
    target: &[f64],
    n_features: u32,
    method: &str,
    mutual_info_operation: &'static str,
    options: &FeatureSelectionOptions,
) -> Result<FeatureSelection, SeriesError> {
    if n_features == 0 {
        return Err(SeriesError::InvalidFeatureShape {
            entries: features.len(),
            rows: target.len(),
            n_features,
        });
    }
    if target.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    let rows = target.len();
    let ncols = usize::try_from(n_features).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if features.len() as u128 != rows as u128 * ncols as u128 {
        return Err(SeriesError::InvalidFeatureShape {
            entries: features.len(),
            rows,
            n_features,
        });
    }
    validate_values(features)?;
    validate_values(target)?;
    let method = parse_selection_method(method)?;
    if let Some(threshold) = options.threshold {
        if !threshold.is_finite() {
            return Err(SeriesError::InvalidSelectionThreshold { threshold });
        }
    }
    let required = if method == SelectionMethod::MutualInfo {
        MI_N_NEIGHBORS + 1
    } else {
        3
    };
    if rows < required {
        return Err(SeriesError::InsufficientSamples {
            required,
            actual: rows,
        });
    }
    if method == SelectionMethod::MutualInfo {
        // Brute-force Kraskov estimation visits every ordered pair
        // per column; bound that product before copying any column.
        checked_work(
            mutual_info_operation,
            rows as u128 * rows as u128 * ncols as u128,
            MAX_MUTUAL_INFO_PAIR_VISITS,
        )?;
    }
    let mut columns: Vec<Vec<f64>> = Vec::with_capacity(ncols);
    for column_index in 0..ncols {
        let mut column = Vec::with_capacity(rows);
        for row in 0..rows {
            column.push(features[row * ncols + column_index]);
        }
        columns.push(column);
    }
    let scores = match method {
        SelectionMethod::Pearson => columns
            .iter()
            .map(|column| pearson_correlation(column, target))
            .collect::<Result<Vec<f64>, SeriesError>>()?,
        SelectionMethod::Spearman => {
            let target_ranks = average_ranks(target);
            columns
                .iter()
                .map(|column| pearson_correlation(&average_ranks(column), &target_ranks))
                .collect::<Result<Vec<f64>, SeriesError>>()?
        }
        SelectionMethod::FRegression => {
            #[allow(
                clippy::cast_precision_loss,
                reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
            )]
            let degrees_of_freedom = (rows - 2) as f64;
            let mut f_scores = Vec::with_capacity(ncols);
            for column in &columns {
                let correlation = pearson_correlation(column, target)?;
                let squared = correlation * correlation;
                if squared >= 1.0 {
                    // Perfect (anti-)correlation: the F-statistic
                    // diverges (scikit-learn caps it at f64::MAX with
                    // force_finite; this contract errors instead).
                    return Err(SeriesError::NonFiniteResult);
                }
                f_scores.push(finite_checked(
                    squared / (1.0 - squared) * degrees_of_freedom,
                )?);
            }
            f_scores
        }
        SelectionMethod::MutualInfo => {
            mutual_info_scores(&columns, target, options.mutual_info_mode)?
        }
    };
    let criterion: Vec<f64> = match method {
        SelectionMethod::Pearson | SelectionMethod::Spearman => {
            scores.iter().map(|score| score.abs()).collect()
        }
        SelectionMethod::FRegression | SelectionMethod::MutualInfo => scores.clone(),
    };
    let mut ranking: Vec<usize> = (0..ncols).collect();
    ranking.sort_by(|&a, &b| {
        criterion[b]
            .total_cmp(&criterion[a])
            .then_with(|| a.cmp(&b))
    });
    let support = if options.k.is_some() || options.threshold.is_some() {
        let mut support = vec![false; ncols];
        let mut remaining = match options.k {
            Some(k) => Some(usize::try_from(k).map_err(|_| SeriesError::ArithmeticOverflow)?),
            None => None,
        };
        for &index in &ranking {
            if let Some(threshold) = options.threshold {
                let keep = match options.threshold_mode {
                    SelectionThresholdMode::AtLeast => criterion[index] >= threshold,
                    SelectionThresholdMode::AtMost => criterion[index] <= threshold,
                };
                if !keep {
                    continue;
                }
            }
            if let Some(remaining) = remaining.as_mut() {
                if *remaining == 0 {
                    break;
                }
                *remaining -= 1;
            }
            support[index] = true;
        }
        Some(support)
    } else {
        None
    };
    Ok(FeatureSelection {
        scores,
        ranking,
        support,
    })
}

/// Recursive feature elimination result computed internally; never
/// exposed as a struct. `ranking` is scikit-learn's `ranking_` in
/// feature order (`1` = kept, larger = eliminated earlier: the first
/// eliminated feature carries the largest rank), and `support` is the
/// optional mask in feature order (`true` = kept), present exactly
/// when the caller requested a feature count `k`. The flat export
/// concatenates `[ranking(as f64), support?(0/1)]`.
#[derive(Debug, PartialEq)]
pub(crate) struct RecursiveFeatureElimination {
    pub(crate) ranking: Vec<usize>,
    pub(crate) support: Option<Vec<bool>>,
}

/// Position of the smallest absolute coefficient, ties resolved to the
/// earliest position (the lowest feature index in elimination order).
/// This is scikit-learn's stable ascending argsort of the squared
/// coefficients: the first minimum is eliminated.
pub(crate) fn weakest_coefficient(coefficients: &[f64]) -> usize {
    let mut weakest = 0_usize;
    for (position, &coefficient) in coefficients.iter().enumerate().skip(1) {
        if coefficient.abs() < coefficients[weakest].abs() {
            weakest = position;
        }
    }
    weakest
}

/// Whether one column of a flat row-major matrix is exactly constant.
/// Callers guarantee `rows >= 1` and a shape-valid `column`.
#[allow(
    clippy::float_cmp,
    reason = "exact equality defines a constant column: any differing entry is real variation, and an epsilon margin would hide it"
)]
fn column_is_constant(features: &[f64], rows: usize, ncols: usize, column: usize) -> bool {
    let first = features[column];
    (1..rows).all(|row| features[row * ncols + column] == first)
}

/// Recursive feature elimination (RFE) over an ordinary least-squares
/// base estimator with an intercept, matching scikit-learn's
/// `RFE(estimator=LinearRegression(), step=1)`:
/// `features` is the flat row-major `rows x n_features` matrix,
/// `target` the aligned response (`rows = target.len()`), and `k` the
/// optional number of features to keep.
///
/// Each iteration fits OLS of the target on `[1, remaining features]`
/// (Householder QR, [`least_squares_qr`]) and eliminates exactly one
/// feature: the smallest absolute fitted coefficient (scikit-learn
/// squares the coefficients, and `LinearRegression` does not
/// standardise, so this is the raw `coef_` magnitude). Exact
/// coefficient-magnitude ties eliminate the lower feature index, the
/// stable-argsort order scikit-learn uses. Elimination repeats until
/// `k` features remain (`k` clamped to `0..=n_features`: `k = 0`
/// eliminates everything, `k >= n_features` keeps everything).
///
/// Without `k` the elimination runs to one feature and only the
/// ranking is returned: it is scikit-learn's `ranking_` for
/// `n_features_to_select = 1`, i.e. the complete elimination order
/// (`n_features` = first eliminated, ..., `2` = last eliminated,
/// `1` = survivor). With `k` the ranking is exactly scikit-learn's
/// `ranking_` for that count (each elimination round increments every
/// already-eliminated feature) and the support mask `ranking == 1` is
/// appended.
///
/// Validation order: matrix shape (`n_features = 0` or a length that
/// is not `rows x n_features` is `InvalidFeatureShape`; an empty
/// target is `EmptyInput`), the `MAX_FEATURE_ENTRIES` matrix cap,
/// finiteness, the row domain (`rows > n_features`, else
/// `InsufficientObservations` for the `n_features + 1` parameters of
/// the intercept-plus-features design), constant columns then a
/// constant target (`ZeroVariance`), and the QR work budget
/// (`rows * Σ (m + 1)^2` over fitted sizes `m`, `MAX_QR_WORK`,
/// `TooMuchWork`). A singular reduced design during elimination is
/// `SingularDesign`; every emitted value is finite.
pub(crate) fn compute_recursive_feature_elimination(
    features: &[f64],
    target: &[f64],
    n_features: u32,
    k: Option<u32>,
) -> Result<RecursiveFeatureElimination, SeriesError> {
    if n_features == 0 {
        return Err(SeriesError::InvalidFeatureShape {
            entries: features.len(),
            rows: target.len(),
            n_features,
        });
    }
    if target.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    let rows = target.len();
    let ncols = usize::try_from(n_features).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if features.len() as u128 != rows as u128 * ncols as u128 {
        return Err(SeriesError::InvalidFeatureShape {
            entries: features.len(),
            rows,
            n_features,
        });
    }
    checked_feature_entries(rows, ncols)?;
    validate_values(features)?;
    validate_values(target)?;
    // The first fit is on every feature plus the intercept, so the
    // parameters of the largest design bound the row domain.
    if rows <= ncols {
        return Err(SeriesError::InsufficientObservations {
            observations: rows,
            parameters: ncols + 1,
        });
    }
    for column in 0..ncols {
        if column_is_constant(features, rows, ncols, column) {
            return Err(SeriesError::ZeroVariance);
        }
    }
    #[allow(
        clippy::float_cmp,
        reason = "exact equality defines a constant target, as in the univariate selection's ZeroVariance rule"
    )]
    let target_is_constant = target.iter().all(|&value| value == target[0]);
    if target_is_constant {
        return Err(SeriesError::ZeroVariance);
    }
    let target_k = match k {
        Some(value) => usize::try_from(value)
            .map_err(|_| SeriesError::ArithmeticOverflow)?
            .min(ncols),
        None => 1,
    };
    // Each fit of `m` features costs the Householder sweep's
    // `rows * (m + 1)^2`; charge every fitted size up front.
    let mut total_work: u128 = 0;
    for remaining in (target_k + 1)..=ncols {
        let parameters = remaining as u128 + 1;
        total_work += rows as u128 * parameters * parameters;
    }
    checked_work("rfe_series", total_work, MAX_QR_WORK)?;
    let mut support = vec![true; ncols];
    let mut ranking = vec![1_usize; ncols];
    let mut remaining: Vec<usize> = (0..ncols).collect();
    while remaining.len() > target_k {
        let parameters = remaining.len() + 1;
        let stride = parameters + 1;
        let mut augmented = vec![0.0_f64; rows * stride];
        for row in 0..rows {
            let base = row * stride;
            augmented[base] = 1.0;
            for (position, &column) in remaining.iter().enumerate() {
                augmented[base + 1 + position] = features[row * ncols + column];
            }
            augmented[base + parameters] = target[row];
        }
        let (coefficients, _, _) = least_squares_qr(&mut augmented, rows, parameters, false)?;
        // Ties keep the earlier (lower-index) feature: `remaining` is
        // ascending and `weakest_coefficient` keeps the first minimum.
        // Entry 0 is the intercept.
        let worst = weakest_coefficient(&coefficients[1..]);
        let eliminated = remaining.remove(worst);
        support[eliminated] = false;
        for (index, selected) in support.iter().enumerate() {
            if !selected {
                ranking[index] += 1;
            }
        }
    }
    Ok(RecursiveFeatureElimination {
        support: k.map(|_| support),
        ranking,
    })
}

/// Multi-entry feature-selection result computed internally; never
/// exposed as a struct. `scores` are the per-candidate method scores
/// in candidate order (every series column except the target, in
/// ascending column order; signed correlations for
/// Pearson/Spearman), and `ranking` lists *original series column
/// indices* best-first (criterion descending, ties by lower column
/// index) — never the target index. The flat export concatenates
/// `[scores, ranking(as f64)]`, each of length `n_series - 1`.
#[derive(Debug, PartialEq)]
pub(crate) struct MultiFeatureSelection {
    pub(crate) scores: Vec<f64>,
    pub(crate) ranking: Vec<usize>,
}

/// Univariate feature selection of every other entry against one
/// chosen entry of a flat row-major multi-series matrix
/// (`rows x n_series`, one row per aligned sample — the shape a
/// multi-column CSV cleans to, where every column shares the row
/// timestamps): the target column (`target_index`) is scored
/// against each remaining column as a candidate feature, e.g.
/// temperature (target) against wind and humidity. Scoring,
/// ranking criterion/tie-breaks, sample minima, and the
/// mutual-info work budget are exactly [`compute_feature_selection`]'s
/// (the candidate matrix is that function's feature matrix and the
/// extracted target column its target; its ranking over candidate
/// positions is mapped back to original column indices here), so a
/// constant candidate or target is a `ZeroVariance` error for the
/// whole call just as there. Validation order: series count
/// (`>= 2`), non-empty values, matrix shape, finiteness, target
/// index, then the delegated method/sample/budget checks. Extra
/// candidate series — the calendar sines of `compute_calendar_sine`
/// appended as further columns — rank in the same table, which is
/// how date relevance is decided.
pub(crate) fn compute_multi_feature_selection(
    values: &[f64],
    n_series: u32,
    target_index: u32,
    method: &str,
) -> Result<MultiFeatureSelection, SeriesError> {
    if n_series < 2 {
        return Err(SeriesError::TooFewSeries { n_series });
    }
    if values.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    let ncols = usize::try_from(n_series).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if !values.len().is_multiple_of(ncols) {
        return Err(SeriesError::InvalidFeatureShape {
            entries: values.len(),
            rows: values.len() / ncols,
            n_features: n_series,
        });
    }
    validate_values(values)?;
    if target_index >= n_series {
        return Err(SeriesError::InvalidTargetIndex {
            target_index,
            n_series,
        });
    }
    let target_column =
        usize::try_from(target_index).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let rows = values.len() / ncols;
    let candidates: Vec<usize> = (0..ncols)
        .filter(|&column| column != target_column)
        .collect();
    let mut matrix = Vec::with_capacity(rows * candidates.len());
    let mut target = Vec::with_capacity(rows);
    for row in 0..rows {
        target.push(values[row * ncols + target_column]);
        for &column in &candidates {
            matrix.push(values[row * ncols + column]);
        }
    }
    let n_candidates = n_series - 1;
    let selection = compute_feature_selection_for(
        &matrix,
        &target,
        n_candidates,
        method,
        "multi_series_feature_selection_series (mutual_info)",
        &FeatureSelectionOptions::default(),
    )?;
    let ranking = selection
        .ranking
        .iter()
        .map(|&position| candidates[position])
        .collect();
    Ok(MultiFeatureSelection {
        scores: selection.scores,
        ranking,
    })
}
