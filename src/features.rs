//! Feature extraction and selection: past-only lag features,
//! differencing, time-windowed rolling features, the dominant FFT
//! period (direct DFT / Bluestein), and univariate feature selection
//! (Pearson/Spearman/F scores and Kraskov mutual information with
//! its MT19937 jitter replication).

use crate::error::SeriesError;
use crate::limits::{
    FFT_DIRECT_MAX_POINTS, MAX_FEATURE_ENTRIES, MAX_FFT_POINTS, MAX_MUTUAL_INFO_PAIR_VISITS,
    MAX_ROLLING_WINDOW_SAMPLES, MI_N_NEIGHBORS, MI_RANDOM_STATE_SEED,
};
use crate::resampling::trailing_window_total_samples;
use crate::stats::{centred_scaled_values, centred_scaled_with_scale, compute_population_moments};
use crate::validation::{
    checked_work, finite_checked, max_value, mean_from_sum, min_value, parse_selection_method,
    validate_series, validate_values, SelectionMethod,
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
/// index). The flat export concatenates `[scores, ranking(as f64)]`.
#[derive(Debug, PartialEq)]
pub(crate) struct FeatureSelection {
    pub(crate) scores: Vec<f64>,
    pub(crate) ranking: Vec<usize>,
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
    let entries = checked_feature_entries(values.len(), 7)?;
    checked_work(
        "rolling_features_series",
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
        // `params` carries this window's raw sum/min/max from its
        // first pass; `mean_from_sum` finite-checks the sum exactly
        // as the rolling-mean overflow path always has.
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

/// Kraskov mutual-information scores exactly as scikit-learn
/// `mutual_info_regression(n_neighbors=3, random_state=42)` computes
/// them for dense continuous data: per-column population-std scaling
/// (`scale(with_mean=False)`), `1e-10` MT19937 jitter in row-major
/// then target order, Chebyshev joint-space radii to the 3rd nearest
/// other point, marginal counts strictly inside the radius, and
/// `MI = psi(n) + psi(3) - mean psi(nx+1) - mean psi(ny+1)` clamped
/// at 0. For positive-integer arguments `psi(m) = H_{m-1} - gamma`,
/// and the Euler constant cancels, leaving
/// `H_{n-1} + 3/2 - mean H_{nx} - mean H_{ny}` (harmonic numbers).
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive Kraskov estimator (scaling and jitter, neighbour counts, digamma identity) reproducing scikit-learn bit-for-bit; splitting it would thread the jittered columns and target through helpers"
)]
pub(crate) fn mutual_info_scores(
    columns: &[Vec<f64>],
    target: &[f64],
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
    // rejecting constant columns like every other method here.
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
        let std = compute_population_moments(column)?.std;
        let scaled: Vec<f64> = column
            .iter()
            .map(|&value| finite_checked(value / std))
            .collect::<Result<Vec<f64>, SeriesError>>()?;
        #[allow(
            clippy::cast_precision_loss,
            reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
        )]
        let count = rows as f64;
        let mean_abs = finite_checked(scaled.iter().map(|value| value.abs()).sum::<f64>() / count)?;
        amplitudes.push(1e-10 * mean_abs.max(1.0));
        jittered_columns.push(scaled);
    }
    let target_std = compute_population_moments(target)?.std;
    let mut jittered_target: Vec<f64> = target
        .iter()
        .map(|&value| finite_checked(value / target_std))
        .collect::<Result<Vec<f64>, SeriesError>>()?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let target_count = rows as f64;
    let target_mean_abs = finite_checked(
        jittered_target.iter().map(|value| value.abs()).sum::<f64>() / target_count,
    )?;
    let target_amplitude = 1e-10 * target_mean_abs.max(1.0);
    // Jitter draws: feature matrix row-major, then the target
    // (scikit-learn's draw order on its single RandomState).
    let mut rng = Mt19937::new(MI_RANDOM_STATE_SEED);
    for row in 0..rows {
        for (column_index, column) in jittered_columns.iter_mut().enumerate() {
            let noise = rng.next_standard_normal();
            let entry = *column.get(row).ok_or(SeriesError::ArithmeticOverflow)?
                + amplitudes[column_index] * noise;
            *column.get_mut(row).ok_or(SeriesError::ArithmeticOverflow)? = finite_checked(entry)?;
        }
    }
    for entry in &mut jittered_target {
        let noise = rng.next_standard_normal();
        *entry = finite_checked(*entry + target_amplitude * noise)?;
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
    // Reused per-point scratch: the marginal differences `(dx, dy)`
    // are computed once, the Chebyshev radius is selected from their
    // maxima, and the strict-`< radius` counts read the stored pairs
    // back — identical differences/counts to recomputing them, without
    // the second subtraction pass over every pair.
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(rows - 1);
    let mut distances: Vec<f64> = Vec::with_capacity(rows - 1);
    for column in &jittered_columns {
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
                let dy = finite_checked(jittered_target[j] - jittered_target[i])?.abs();
                pairs.push((dx, dy));
                distances.push(dx.max(dy));
            }
            // Radius: distance to the 3rd nearest *other* point
            // (scikit-learn's `kneighbors` excludes the point itself).
            let (_, kth, _) = distances.select_nth_unstable_by(MI_N_NEIGHBORS - 1, f64::total_cmp);
            let radius = *kth;
            let mut nx = 0_usize;
            let mut ny = 0_usize;
            for &(dx, dy) in &pairs {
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
        scores.push(if raw > 0.0 { raw } else { 0.0 });
    }
    Ok(scores)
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
    )
}

/// [`compute_feature_selection`] with the operation name carried
/// into a mutual-info `TooMuchWork` error, so a caller delegating
/// to the same scoring under its own export name (the multi-series
/// selection below) names itself in that error.
fn compute_feature_selection_for(
    features: &[f64],
    target: &[f64],
    n_features: u32,
    method: &str,
    mutual_info_operation: &'static str,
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
        SelectionMethod::MutualInfo => mutual_info_scores(&columns, target)?,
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
    Ok(FeatureSelection { scores, ranking })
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
