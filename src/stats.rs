//! Descriptive statistics and classical analytics: population
//! moments, rolling standard deviation, autocorrelation/PACF, the
//! Augmented Dickey-Fuller test (Householder-QR least squares), and
//! seasonal decomposition.

use crate::error::SeriesError;
use crate::features::{
    fft_pow2, rolling_window_std_and_autocorrelation, window_centred_params, Complex,
};
use crate::limits::{
    MAX_AUTOCORRELATION_PAIR_VISITS, MAX_DESIGN_ENTRIES, MAX_FFT_POINTS, MAX_PACF_LEVINSON_VISITS,
    MAX_QR_WORK, MAX_ROLLING_WINDOW_SAMPLES, MAX_SEASONAL_FILTER_VISITS,
};
use crate::resampling::trailing_window_total_samples;
use crate::special_functions::{
    mackinnon_critical_values, mackinnon_p_value, mackinnon_tables, normal_ppf,
};
use crate::validation::{
    checked_work, finite_checked, finite_sum, max_value, mean_from_sum, min_value,
    parse_adf_regression, parse_confint_alpha, parse_pacf_method, parse_seasonal_model,
    validate_series, AdfRegression, PacfMethod, SeasonalModel,
};

/// Descriptive statistics computed internally; never exposed as a struct.
///
/// `std`, `skew`, and `kurtosis_excess` carry the caller's explicit
/// `SciPy` options: the defaults (`ddof=0`, `bias_corrected=false`) are
/// the *population* (biased) moments matching `SciPy`'s defaults
/// (`scipy.stats.skew` / `kurtosis` with `bias=True`, Fisher excess
/// kurtosis); `ddof=1` / `bias_corrected=true` select the sample /
/// `bias=False` variants.
#[derive(Debug, PartialEq)]
pub(crate) struct DescriptiveStats {
    pub(crate) count: usize,
    pub(crate) sum: f64,
    pub(crate) min: f64,
    pub(crate) max: f64,
    pub(crate) mean: f64,
    pub(crate) std: f64,
    pub(crate) skew: f64,
    pub(crate) kurtosis_excess: f64,
}

/// Population moments of a slice, before any zero-variance rejection.
///
/// `zero_variance` is true exactly when every value is equal; in that
/// case `std` is `0.0` and `skew`/`kurtosis_excess` carry the placeholder
/// `0.0` (callers that need them must reject `zero_variance`, never emit
/// the placeholders). Rolling std uses only `std`, which is defined.
#[derive(Debug, PartialEq)]
pub(crate) struct PopulationMoments {
    pub(crate) std: f64,
    pub(crate) skew: f64,
    pub(crate) kurtosis_excess: f64,
    pub(crate) zero_variance: bool,
}

/// ADF result computed internally; never exposed as a struct.
///
/// `observations` is the regression sample size (`n - maxlag - 1`) that
/// statsmodels feeds to `MacKinnon`'s critical-value surface; it is kept
/// for native tests even though the flat export omits it.
#[derive(Debug, PartialEq)]
pub(crate) struct AdfResult {
    pub(crate) statistic: f64,
    pub(crate) p_value: f64,
    pub(crate) critical_1pct: f64,
    pub(crate) critical_5pct: f64,
    pub(crate) critical_10pct: f64,
    pub(crate) observations: usize,
}

/// Seasonal decomposition computed internally; never exposed as a struct.
///
/// `trend`/`resid` hold only the indices where the centred moving
/// average is defined (`trend_start_index..trend_start_index+trend.len()`);
/// statsmodels reports NaN at the edges, which this contract omits
/// instead of emitting non-finite values. `seasonal` has one value per
/// input sample. The flat export concatenates
/// `[seasonal, trend, resid]` in that order.
#[derive(Debug, PartialEq)]
pub(crate) struct SeasonalDecomposition {
    pub(crate) seasonal: Vec<f64>,
    pub(crate) trend: Vec<f64>,
    pub(crate) resid: Vec<f64>,
    pub(crate) trend_start_index: usize,
}

/// Shift-and-scale a non-empty finite slice to `u_i = (x_i - x_0) / M`
/// with `M = max |x_i - x_0|`, returned with `M`.
///
/// Shift/scale invariance is what makes the population moments and the
/// centred series for ACF/PACF overflow-safe for ordinary extremes:
/// every `u_i` lies in `[-1, 1]` and at least one attains `+-1`, so all
/// downstream sums are bounded by the sample size. `M == 0` exactly
/// when the slice is constant. A difference overflowing to infinity
/// (opposite-sign extremes around the shift) is a `NonFiniteResult`.
pub(crate) fn shifted_scaled_values(values: &[f64]) -> Result<(Vec<f64>, f64), SeriesError> {
    let shift = *values.first().ok_or(SeriesError::EmptyInput)?;
    let mut scale = 0.0_f64;
    for &value in values {
        let diff = value - shift;
        if !diff.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        if diff.abs() > scale {
            scale = diff.abs();
        }
    }
    if scale == 0.0 {
        return Ok((vec![0.0; values.len()], scale));
    }
    let scaled = values
        .iter()
        .map(|&value| (value - shift) / scale)
        .collect();
    Ok((scaled, scale))
}

/// Population (biased, `ddof=0`) standard deviation, skewness, and
/// Fisher excess kurtosis of a non-empty finite slice — `SciPy`'s
/// `scipy.stats.skew` / `kurtosis` defaults (`bias=True`).
pub(crate) fn compute_population_moments(values: &[f64]) -> Result<PopulationMoments, SeriesError> {
    compute_moments(values, 0, false)
}

/// Standard deviation, skewness, and Fisher excess kurtosis of a
/// non-empty finite slice under the explicit `SciPy` options:
/// `ddof = 0` (population, the default) or `ddof = 1` (sample
/// standard deviation, `std(ddof=1)`), and `bias_corrected = false`
/// (the `SciPy` `bias=True` defaults) or `true` (`bias=False`).
///
/// The bias correction applies `SciPy`'s adjusted Fisher-Pearson
/// formulas exactly — skewness factor `sqrt(n(n-1)) / (n-2)` gated
/// on `n > 2`, kurtosis factor gated on `n > 3`, with the biased
/// values returned below those thresholds, mirroring `SciPy`'s
/// `can_correct` gates. `ddof = 1` with fewer than two samples is an
/// `InsufficientSamples` error (never a NaN standard deviation).
///
/// Moments are taken of the shifted/scaled slice, which leaves
/// skewness/kurtosis unchanged and rescales the standard deviation by
/// `M`. A constant slice reports `zero_variance` (see
/// [`PopulationMoments`]); its standard deviation is `0.0`.
pub(crate) fn compute_moments(
    values: &[f64],
    ddof: u32,
    bias_corrected: bool,
) -> Result<PopulationMoments, SeriesError> {
    if values.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    if ddof > 1 {
        return Err(SeriesError::InvalidDdof { ddof });
    }
    if ddof == 1 && values.len() < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: values.len(),
        });
    }
    let (scaled, scale) = shifted_scaled_values(values)?;
    if scale == 0.0 {
        return Ok(PopulationMoments {
            std: 0.0,
            skew: 0.0,
            kurtosis_excess: 0.0,
            zero_variance: true,
        });
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = values.len() as f64;
    let mean_scaled = finite_checked(scaled.iter().sum::<f64>() / count)?;
    let (mut m2_raw, mut m3_raw, mut m4_raw) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &u in &scaled {
        let v = u - mean_scaled;
        let v2 = v * v;
        m2_raw += v2;
        m3_raw += v2 * v;
        m4_raw += v2 * v2;
    }
    let m2 = finite_checked(m2_raw / count)?;
    let m3 = finite_checked(m3_raw / count)?;
    let m4 = finite_checked(m4_raw / count)?;
    if m2 == 0.0 {
        // Defensive: a positive scale means some |u| attains 1, so the
        // centred slice cannot be identically zero.
        return Ok(PopulationMoments {
            std: 0.0,
            skew: 0.0,
            kurtosis_excess: 0.0,
            zero_variance: true,
        });
    }
    if !m2.is_finite() || m2 < 0.0 {
        return Err(SeriesError::NonFiniteResult);
    }
    // The variance divisor is `n - ddof` exactly (`ddof=1` with a
    // single sample was rejected above, so it cannot be zero here).
    #[allow(
        clippy::cast_precision_loss,
        reason = "ddof is 0 or 1 after the check above, so its f64 image is exact"
    )]
    let variance = finite_checked(m2_raw / (count - f64::from(ddof)))?;
    let std = finite_checked(scale * variance.sqrt())?;
    // m2 * sqrt(m2) == m2^(3/2); m2 > 0 here, so the divisors are safe.
    let mut skew = finite_checked(m3 / (m2 * m2.sqrt()))?;
    let mut kurtosis_excess = finite_checked(m4 / (m2 * m2) - 3.0)?;
    if bias_corrected {
        // SciPy `bias=False` gates: skewness corrects only for
        // n > 2 and kurtosis only for n > 3; below them SciPy keeps
        // the biased value, and so does this contract (the biased
        // values are always defined for a non-constant slice).
        if values.len() > 2 {
            let factor = finite_checked((count * (count - 1.0)).sqrt() / (count - 2.0))?;
            skew = finite_checked(skew * factor)?;
        }
        if values.len() > 3 {
            let factor = (count - 1.0) / ((count - 2.0) * (count - 3.0));
            let corrected = finite_checked(factor * ((count + 1.0) * kurtosis_excess + 6.0))?;
            kurtosis_excess = corrected;
        }
    }
    Ok(PopulationMoments {
        std,
        skew,
        kurtosis_excess,
        zero_variance: false,
    })
}

/// Centred, scaled copy of a validated series for ACF/PACF.
///
/// Returns `x_i - mean(x)` rescaled by a positive constant (shift/scale
/// invariance of every autocorrelation), so all entries are bounded.
/// A constant series is a `ZeroVariance` error.
pub(crate) fn centred_scaled_values(values: &[f64]) -> Result<Vec<f64>, SeriesError> {
    Ok(centred_scaled_with_scale(values)?.0)
}

/// [`centred_scaled_values`] plus its positive scale `M`, where the
/// returned entries are `(x_i - mean(x)) / M`. Callers that need raw
/// magnitudes back (FFT power) multiply by `M` again.
pub(crate) fn centred_scaled_with_scale(values: &[f64]) -> Result<(Vec<f64>, f64), SeriesError> {
    let (scaled, scale) = shifted_scaled_values(values)?;
    if scale == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = values.len() as f64;
    let mean_scaled = finite_checked(scaled.iter().sum::<f64>() / count)?;
    let centred = scaled
        .iter()
        .map(|&u| finite_checked(u - mean_scaled))
        .collect::<Result<Vec<f64>, SeriesError>>()?;
    Ok((centred, scale))
}

/// Trailing rolling population standard deviation per sample: output
/// `i` is the population (`ddof=0`) standard deviation of the samples
/// in `(t_i - window_ms, t_i]`, mirroring `compute_rolling_mean`'s
/// window. A window holding only its anchor (e.g. after a large gap)
/// has standard deviation `0.0` — defined, unlike the sample (`ddof=1`)
/// standard deviation pandas uses by default. Atomic: either every
/// output is finite or the whole call errors. Work budget: the same
/// shared `MAX_ROLLING_WINDOW_SAMPLES` pre-scan as the rolling mean,
/// checked before any window statistic is evaluated.
pub(crate) fn compute_rolling_std(
    timestamps_ms: &[i64],
    values: &[f64],
    window_ms: i64,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    if window_ms <= 0 {
        return Err(SeriesError::InvalidRollingWindow { window_ms });
    }
    checked_work(
        "rolling_std_series",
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
        // Allocation-free population std via the shared window
        // params (identical shifted/scaled arithmetic to
        // `compute_population_moments`' std, without materialising
        // scaled copies or the unused skew/kurtosis terms).
        let params = window_centred_params(window_values)?;
        let (std, _) = rolling_window_std_and_autocorrelation(window_values, &params)?;
        output.push(std);
    }
    Ok(output)
}

/// Descriptive statistics over a validated series: count, sum, min,
/// max, mean, standard deviation, skewness, and Fisher excess
/// kurtosis under the explicit `SciPy` options `ddof` (`0` population —
/// the default — or `1` sample) and `bias_corrected` (`false` keeps
/// `SciPy`'s `bias=True` defaults, `true` applies `bias=False`). The
/// default pair `(0, false)` reproduces the historical population
/// moments exactly.
///
/// A constant series (including a single point under `ddof=0`) has no
/// defined skewness/kurtosis — `SciPy` returns NaN — so the whole call
/// errors with `ZeroVariance` instead of emitting non-finite values;
/// `ddof=1` with a single sample errors earlier with
/// `InsufficientSamples`. The sum follows the crate rule: an
/// overflowing sum is an error, never an infinite result.
pub(crate) fn compute_descriptive_stats(
    timestamps_ms: &[i64],
    values: &[f64],
    ddof: u32,
    bias_corrected: bool,
) -> Result<DescriptiveStats, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let moments = compute_moments(values, ddof, bias_corrected)?;
    if moments.zero_variance {
        return Err(SeriesError::ZeroVariance);
    }
    let sum = finite_sum(values)?;
    Ok(DescriptiveStats {
        count: values.len(),
        sum,
        min: min_value(values)?,
        max: max_value(values)?,
        mean: mean_from_sum(sum, values.len())?,
        std: moments.std,
        skew: moments.skew,
        kurtosis_excess: moments.kurtosis_excess,
    })
}

/// Direct autocovariance sums `r_k = sum_t c_t c_{t+k}` for
/// `k = 0..=max_lag` of the centred series, in the historical
/// sequential summation order. Callers guarantee `max_lag < n`.
/// This is the bit-identical path used whenever the pair-visit
/// count fits `MAX_AUTOCORRELATION_PAIR_VISITS`.
pub(crate) fn autocovariance_sums_direct(
    centred: &[f64],
    max_lag: usize,
) -> Result<Vec<f64>, SeriesError> {
    let n = centred.len();
    let mut sums = Vec::with_capacity(max_lag + 1);
    for k in 0..=max_lag {
        let mut sum = 0.0_f64;
        for index in 0..(n - k) {
            // Both indices are in range by the loop bound.
            sum += centred[index] * centred[index + k];
        }
        sums.push(finite_checked(sum)?);
    }
    Ok(sums)
}

/// FFT autocovariance sums `r_k = sum_t c_t c_{t+k}` for
/// `k = 0..=max_lag`, computed in `O(n log n)`: zero-pad the centred
/// series to the next power of two `>= 2n`, invert the DFT of its
/// power spectrum (`|FFT(c)|^2` via `fft_pow2`), and read the real
/// parts at lags `0..=max_lag` — the circular autocorrelation of the
/// padded series, which no wrap-around term contaminates because
/// the padding is at least `n` long and `max_lag < n`. The same
/// mathematical sums as [`autocovariance_sums_direct`] (which the
/// unit tests cross-check), at FFT rounding level rather than
/// bit-identical. Callers guarantee `max_lag < n` and bound `n` by
/// `MAX_FFT_POINTS` before choosing this path.
pub(crate) fn autocovariance_sums_fft(
    centred: &[f64],
    max_lag: usize,
) -> Result<Vec<f64>, SeriesError> {
    let n = centred.len();
    if n == 0 || max_lag >= n {
        return Err(SeriesError::ArithmeticOverflow);
    }
    let needed = 2_usize
        .checked_mul(n)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let mut size = 1_usize;
    while size < needed {
        size = size.checked_shl(1).ok_or(SeriesError::ArithmeticOverflow)?;
    }
    let mut spectrum = vec![Complex::ZERO; size];
    for (slot, &value) in spectrum.iter_mut().zip(centred.iter()) {
        *slot = Complex { re: value, im: 0.0 };
    }
    fft_pow2(&mut spectrum, false)?;
    for entry in &mut spectrum {
        let power = finite_checked(entry.re * entry.re + entry.im * entry.im)?;
        *entry = Complex { re: power, im: 0.0 };
    }
    fft_pow2(&mut spectrum, true)?;
    let mut sums = Vec::with_capacity(max_lag + 1);
    for entry in spectrum.iter().take(max_lag + 1) {
        // The inverse transform of a real power spectrum is real up
        // to rounding; both parts are finite-checked regardless.
        finite_checked(entry.im)?;
        sums.push(finite_checked(entry.re)?);
    }
    Ok(sums)
}

/// Pair visits of the direct autocovariance sums for lags
/// `0..=max_lag` (`include_lag_zero`) or `1..=max_lag`:
/// `sum_k (n - k)` in `u128`, so the budget check itself cannot
/// overflow on any target. Both ACF and PACF pass
/// `include_lag_zero = true`: the ACF lag-0 sum is its denominator
/// pass and is real work the budget must count.
pub(crate) fn autocovariance_direct_work(n: usize, max_lag: usize, include_lag_zero: bool) -> u128 {
    let n128 = n as u128;
    let lag = max_lag as u128;
    let terms = lag + u128::from(include_lag_zero);
    terms * n128 - lag * (lag + 1) / 2
}

/// Which autocovariance algorithm a call may use, decided from
/// shape counts alone *before* the centred copy is allocated: the
/// direct sums when their pair visits fit
/// `MAX_AUTOCORRELATION_PAIR_VISITS` (bit-identical historical
/// arithmetic), the FFT sums when they do not but
/// `n <= MAX_FFT_POINTS` (the same input cap as the dominant-FFT
/// convolution buffers), and otherwise `TooMuchWork` naming the
/// export with the direct pair-visit count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AutocovariancePath {
    Direct,
    Fft,
}

pub(crate) const fn autocovariance_path(
    operation: &'static str,
    n: usize,
    direct_work: u128,
) -> Result<AutocovariancePath, SeriesError> {
    if direct_work <= MAX_AUTOCORRELATION_PAIR_VISITS as u128 {
        Ok(AutocovariancePath::Direct)
    } else if n <= MAX_FFT_POINTS {
        Ok(AutocovariancePath::Fft)
    } else {
        Err(SeriesError::TooMuchWork {
            operation,
            work: direct_work,
            limit: MAX_AUTOCORRELATION_PAIR_VISITS,
        })
    }
}

/// Autocovariance sums `r_0..=r_max_lag` of `centred` by the chosen
/// path (see [`autocovariance_path`]).
pub(crate) fn autocovariance_sums(
    centred: &[f64],
    max_lag: usize,
    path: AutocovariancePath,
) -> Result<Vec<f64>, SeriesError> {
    match path {
        AutocovariancePath::Direct => autocovariance_sums_direct(centred, max_lag),
        AutocovariancePath::Fft => autocovariance_sums_fft(centred, max_lag),
    }
}

/// Autocovariance algorithm under the caller's explicit `fft` option
/// (statsmodels `acf(fft=...)`): `fft = true` forces the FFT sums
/// whenever the series fits the FFT cap (`n <= MAX_FFT_POINTS`),
/// falling back to the direct sums only when the FFT cap excludes
/// the series but the direct pair visits fit the budget (the sums
/// are mathematically identical; only rounding differs); `fft =
/// false` keeps the historical budget-driven selection (direct up
/// to `MAX_AUTOCORRELATION_PAIR_VISITS`, FFT above it), so the
/// default reproduces the pre-option behaviour exactly, including
/// for over-budget series the FFT path serves.
pub(crate) const fn autocovariance_path_for_fft(
    operation: &'static str,
    n: usize,
    direct_work: u128,
    fft: bool,
) -> Result<AutocovariancePath, SeriesError> {
    if fft && n <= MAX_FFT_POINTS {
        return Ok(AutocovariancePath::Fft);
    }
    autocovariance_path(operation, n, direct_work)
}

/// statsmodels `acf(alpha=..., bartlett_confint=...)` confidence
/// bands, centred on the ACF values: `(lower, upper)`, each aligned
/// with `acf_values` (lag 0 first, same length).
///
/// With Bartlett's formula the lag-0 variance is `0` (band `[1, 1]`),
/// lag 1 has variance `1/n`, and lag `k >= 2` has variance
/// `(1 + 2 * sum_{j<k} rho_j^2) / n`. Without it every lag —
/// including lag 0, replicating statsmodels' scalar-variance
/// behaviour — has variance `1/n`. The half-width is
/// `z_{1-alpha/2} / sqrt(var)`'s `Phi^{-1}(1 - alpha/2) * sqrt(var)`.
pub(crate) fn acf_confint_bands(
    acf_values: &[f64],
    n: usize,
    alpha: f64,
    bartlett_confint: bool,
) -> Result<(Vec<f64>, Vec<f64>), SeriesError> {
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let n_f = n as f64;
    let z = finite_checked(normal_ppf(1.0 - alpha / 2.0))?;
    let mut lower = Vec::with_capacity(acf_values.len());
    let mut upper = Vec::with_capacity(acf_values.len());
    let mut cumulative_sq = 0.0_f64;
    for (lag, &rho) in acf_values.iter().enumerate() {
        let variance = if bartlett_confint && lag == 0 {
            0.0
        } else if bartlett_confint {
            finite_checked((1.0 + 2.0 * cumulative_sq) / n_f)?
        } else {
            finite_checked(1.0 / n_f)?
        };
        let half_width = finite_checked(z * variance.sqrt())?;
        lower.push(finite_checked(rho - half_width)?);
        upper.push(finite_checked(rho + half_width)?);
        if bartlett_confint && lag >= 1 {
            cumulative_sq = finite_checked(cumulative_sq + rho * rho)?;
        }
    }
    Ok((lower, upper))
}

/// statsmodels `pacf(alpha=...)` confidence bands, centred on the
/// PACF values: `(lower, upper)`, each aligned with `pacf_values`.
///
/// Every lag `>= 1` has variance `1/n` (no Bartlett variant exists
/// for PACF in statsmodels); the lag-0 band is `[1.0, 1.0]`
/// (statsmodels pins `confint[0]` to the lag-0 value).
pub(crate) fn pacf_confint_bands(
    pacf_values: &[f64],
    n: usize,
    alpha: f64,
) -> Result<(Vec<f64>, Vec<f64>), SeriesError> {
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let n_f = n as f64;
    let z = finite_checked(normal_ppf(1.0 - alpha / 2.0))?;
    let half_width = finite_checked(z / n_f.sqrt())?;
    let mut lower = Vec::with_capacity(pacf_values.len());
    let mut upper = Vec::with_capacity(pacf_values.len());
    for (lag, &value) in pacf_values.iter().enumerate() {
        if lag == 0 {
            lower.push(value);
            upper.push(value);
        } else {
            lower.push(finite_checked(value - half_width)?);
            upper.push(finite_checked(value + half_width)?);
        }
    }
    Ok((lower, upper))
}

/// Sample autocorrelation function (ACF) at observation lags
/// `0..=max_lag` under the explicit statsmodels `acf` options:
/// `adjusted = false` (the default) keeps every autocovariance
/// denominator at `n`; `adjusted = true` divides lag `k` by `n - k`
/// (lag 0 by `n`, so `rho_0` stays exactly `1.0`). `fft = true`
/// forces the FFT autocovariance sums (see
/// [`autocovariance_path_for_fft`]); `fft = false` keeps the
/// historical budget-driven direct/FFT selection. `alpha = 0.0`
/// (the default) returns just the ACF; a finite `0 < alpha < 1`
/// appends the confidence bands as flat `[acf (lag+1), lower
/// (lag+1), upper (lag+1)]` (centred on the ACF values, Bartlett or
/// white-noise variance per `bartlett_confint` — see
/// [`acf_confint_bands`]).
///
/// Lags count observations, not milliseconds (see the crate docs).
/// `max_lag = 0` returns `[1.0]` (plus its length-1 bands when
/// `alpha > 0`) for any valid series, even a constant one;
/// `max_lag >= 1` requires `max_lag < n` and a non-constant series
/// (statsmodels silently truncates oversized `nlags` and returns NaN
/// for constant input — both are errors here).
///
/// Work: the direct sums cost `sum_{k=0..max_lag} (n-k)` pair visits
/// (lag-0 denominator pass included); once that exceeds
/// `MAX_AUTOCORRELATION_PAIR_VISITS` the sums come
/// from the `O(n log n)` FFT path (`n <= MAX_FFT_POINTS`), and a
/// longer series is rejected with `TooMuchWork` before the centred
/// copy is allocated. Lag 0 is always reported as exactly `1.0`.
pub(crate) fn compute_autocorrelation(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
    adjusted: bool,
    fft: bool,
    alpha: f64,
    bartlett_confint: bool,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let alpha = parse_confint_alpha(alpha)?;
    let lag = usize::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let n = values.len();
    if lag == 0 {
        let mut output = vec![1.0];
        if let Some(alpha) = alpha {
            let (lower, upper) = acf_confint_bands(&output, n, alpha, bartlett_confint)?;
            output.extend(lower);
            output.extend(upper);
        }
        return Ok(output);
    }
    if lag >= n {
        return Err(SeriesError::LagTooLarge {
            max_lag,
            max_allowed: i64::try_from(n - 1).map_err(|_| SeriesError::ArithmeticOverflow)?,
        });
    }
    let path = autocovariance_path_for_fft(
        "autocorrelation_series",
        n,
        autocovariance_direct_work(n, lag, true),
        fft,
    )?;
    let centred = centred_scaled_values(values)?;
    let sums = autocovariance_sums(&centred, lag, path)?;
    let denominator = *sums.first().ok_or(SeriesError::ArithmeticOverflow)?;
    if denominator == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    if !denominator.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let mut output = Vec::with_capacity(lag + 1);
    output.push(1.0);
    for (k, &numerator) in sums.iter().enumerate().skip(1) {
        let rho = if adjusted {
            #[allow(
                clippy::cast_precision_loss,
                reason = "lag counts of an in-memory slice are far below 2^53, so f64 is exact here"
            )]
            let (n_f, k_f) = (n as f64, k as f64);
            // (sum_k / (n-k)) / (sum_0 / n): each autocovariance at
            // its own denominator, exactly as statsmodels forms it.
            finite_checked((numerator / (n_f - k_f)) / (denominator / n_f))?
        } else {
            finite_checked(numerator / denominator)?
        };
        output.push(rho);
    }
    if let Some(alpha) = alpha {
        let (lower, upper) = acf_confint_bands(&output, n, alpha, bartlett_confint)?;
        output.extend(lower);
        output.extend(upper);
    }
    Ok(output)
}

/// Partial autocorrelation function (PACF) at observation lags
/// `0..=max_lag` under the explicit statsmodels `pacf(method=...)`
/// options: `"ywadjusted"` (the default, also `""`) runs the
/// Levinson-Durbin recursion on the *adjusted* (per-lag `n - k`
/// denominator) autocovariances and matches statsmodels'
/// Yule-Walker solver, which solves the same Toeplitz systems;
/// `"ld"` routes through statsmodels' adjusted Levinson-Durbin —
/// the same autocovariances and recursion, hence the same values
/// to rounding; `"ols"` takes, per lag `k`, the coefficient on the
/// `k`-th lag from the OLS regression of `x_t` on a constant and
/// lags `1..=k` over its maximal sample `t = k..n-1`.
/// `alpha = 0.0` (the default) returns just the PACF; a finite
/// `0 < alpha < 1` appends the statsmodels `pacf(alpha=...)` bands
/// as flat `[pacf (lag+1), lower (lag+1), upper (lag+1)]` (variance
/// `1/n` at lags `>= 1`, degenerate `[1.0, 1.0]` at lag 0 — see
/// [`pacf_confint_bands`]).
///
/// `max_lag = 0` returns `[1.0]` (plus its length-1 bands when
/// `alpha > 0`); otherwise statsmodels' domain `max_lag <= n / 2`
/// applies and is an error here when exceeded (statsmodels also
/// coerces `nlags=0` to 1 lag — this contract does not). A constant
/// series is a `ZeroVariance` error for `max_lag >= 1` under every
/// method. The `"ols"` method additionally requires at least as
/// many regression rows as parameters at the largest lag
/// (`n - max_lag >= max_lag + 1`); statsmodels' SVD solve returns a
/// minimum-norm coefficient below that, which this contract reports
/// as `InsufficientObservations` instead.
///
/// Work: for `"ywadjusted"`/`"ld"` the adjusted autocovariances
/// follow the ACF path selection (direct up to
/// `MAX_AUTOCORRELATION_PAIR_VISITS` pair visits, FFT `O(n log n)`
/// above it for `n <= MAX_FFT_POINTS`, `TooMuchWork` otherwise),
/// and the Levinson-Durbin recursion itself is budgeted at
/// `MAX_PACF_LEVINSON_VISITS` (`max_lag * (max_lag - 1)` visits)
/// before any autocovariance is computed — the recursion is
/// inherently quadratic in `max_lag` even with FFT autocovariances.
/// For `"ols"` each lag's QR fit is budgeted by total work
/// `sum_k (n-k)(k+1)^2 <= MAX_QR_WORK` and per-lag design entries
/// `<= MAX_DESIGN_ENTRIES`, both checked before any design is
/// allocated.
pub(crate) fn compute_partial_autocorrelation(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
    method: &str,
    alpha: f64,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let method = parse_pacf_method(method)?;
    let alpha = parse_confint_alpha(alpha)?;
    let lag = usize::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let n = values.len();
    if lag == 0 {
        let mut output = vec![1.0];
        if let Some(alpha) = alpha {
            let (lower, upper) = pacf_confint_bands(&output, n, alpha)?;
            output.extend(lower);
            output.extend(upper);
        }
        return Ok(output);
    }
    if lag > n / 2 {
        return Err(SeriesError::LagTooLarge {
            max_lag,
            max_allowed: i64::try_from(n / 2).map_err(|_| SeriesError::ArithmeticOverflow)?,
        });
    }
    let mut output = match method {
        PacfMethod::YwAdjusted | PacfMethod::Ld => pacf_levinson_values(values, lag)?,
        PacfMethod::Ols => pacf_ols_values(values, lag)?,
    };
    if let Some(alpha) = alpha {
        let (lower, upper) = pacf_confint_bands(&output, n, alpha)?;
        output.extend(lower);
        output.extend(upper);
    }
    Ok(output)
}

/// Levinson-Durbin PACF values on the adjusted autocovariances
/// (statsmodels `"ywadjusted"` and `"ld"`; see
/// [`compute_partial_autocorrelation`]). Callers have already
/// checked `1 <= lag <= n / 2`.
fn pacf_levinson_values(values: &[f64], lag: usize) -> Result<Vec<f64>, SeriesError> {
    let n = values.len();
    // Levinson-Durbin coefficient visits: the numerator and update
    // loops together visit `2 * sum_{k=2..lag} (k-1) = lag * (lag - 1)`
    // coefficients (computed in `u128` so the product cannot wrap).
    let lag128 = lag as u128;
    checked_work(
        "partial_autocorrelation_series",
        lag128 * (lag128 - 1),
        MAX_PACF_LEVINSON_VISITS,
    )?;
    let path = autocovariance_path(
        "partial_autocorrelation_series",
        n,
        autocovariance_direct_work(n, lag, true),
    )?;
    let centred = centred_scaled_values(values)?;
    let sums = autocovariance_sums(&centred, lag, path)?;
    // Adjusted autocovariances gamma_k (any common scale cancels in the
    // recursion, so the centred-scaled series is safe to use directly).
    let mut gamma = Vec::with_capacity(lag + 1);
    for (k, &sum) in sums.iter().enumerate() {
        #[allow(
            clippy::cast_precision_loss,
            reason = "n - k is a slice-derived count far below 2^53"
        )]
        let divisor = (n - k) as f64;
        gamma.push(finite_checked(sum / divisor)?);
    }
    let gamma0 = *gamma.first().ok_or(SeriesError::ArithmeticOverflow)?;
    if gamma0 == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    if !gamma0.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let mut pacf = Vec::with_capacity(lag + 1);
    pacf.push(1.0);
    // AR coefficients of the current order, a_1..a_{k-1} for order k-1.
    let gamma1 = *gamma.get(1).ok_or(SeriesError::ArithmeticOverflow)?;
    let mut coefficients = vec![finite_checked(gamma1 / gamma0)?];
    pacf.push(coefficients[0]);
    let mut sigma = gamma0 - coefficients[0] * gamma1;
    for k in 2..=lag {
        if sigma == 0.0 || !sigma.is_finite() {
            return Err(SeriesError::SingularDesign);
        }
        let gamma_k = *gamma.get(k).ok_or(SeriesError::ArithmeticOverflow)?;
        let mut numerator = gamma_k;
        for j in 1..k {
            let coefficient = *coefficients
                .get(j - 1)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            let gamma_term = *gamma.get(k - j).ok_or(SeriesError::ArithmeticOverflow)?;
            numerator -= coefficient * gamma_term;
        }
        let phi_kk = finite_checked(numerator / sigma)?;
        let mut next = Vec::with_capacity(k);
        for j in 1..k {
            let forward = *coefficients
                .get(j - 1)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            let mirrored = *coefficients
                .get(k - j - 1)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            next.push(finite_checked(forward - phi_kk * mirrored)?);
        }
        next.push(phi_kk);
        coefficients = next;
        sigma = finite_checked(sigma * (1.0 - phi_kk * phi_kk))?;
        pacf.push(phi_kk);
    }
    Ok(pacf)
}

/// OLS PACF values (statsmodels `pacf(method="ols")`, efficient
/// variant): for each lag `k = 1..=lag`, regress `x_t` on
/// `[1, x_{t-1}, ..., x_{t-k}]` over `t = k..n-1` (the maximal
/// sample per lag, constant re-estimated each time) and take the
/// coefficient on the last lag. Callers have already checked
/// `1 <= lag <= n / 2`; a constant series is `ZeroVariance`, and a
/// largest-lag regression with fewer rows than parameters is
/// `InsufficientObservations` (see the entry-point docs).
fn pacf_ols_values(values: &[f64], lag: usize) -> Result<Vec<f64>, SeriesError> {
    let n = values.len();
    #[allow(
        clippy::float_cmp,
        reason = "exact equality: a series is constant iff min and max are the identical value; an epsilon margin would misclassify near-constant series"
    )]
    if min_value(values)? == max_value(values)? {
        return Err(SeriesError::ZeroVariance);
    }
    // Rows/params of the largest-lag regression bound the domain:
    // every smaller lag has more rows and fewer parameters.
    let largest_rows = n - lag;
    let largest_params = lag + 1;
    if largest_rows < largest_params {
        return Err(SeriesError::InsufficientObservations {
            observations: largest_rows,
            parameters: largest_params,
        });
    }
    // Total QR work and per-lag design size, in u128 from shape
    // counts alone, checked before any design is allocated.
    let mut total_work: u128 = 0;
    for k in 1..=lag {
        let rows = (n - k) as u128;
        let params = (k + 1) as u128;
        total_work += rows * params * params;
        let entries = rows * params;
        if entries > MAX_DESIGN_ENTRIES as u128 {
            return Err(SeriesError::DesignTooLarge {
                entries,
                limit: MAX_DESIGN_ENTRIES,
            });
        }
    }
    checked_work("partial_autocorrelation_series", total_work, MAX_QR_WORK)?;
    let mut pacf = Vec::with_capacity(lag + 1);
    pacf.push(1.0);
    for k in 1..=lag {
        let rows = n - k;
        let params = k + 1;
        let stride = params + 1;
        let mut augmented = vec![0.0_f64; rows * stride];
        for (row_index, t) in (k..n).enumerate() {
            let base = row_index * stride;
            augmented[base] = 1.0;
            for j in 1..=k {
                augmented[base + j] = finite_checked(values[t - j])?;
            }
            augmented[base + params] = finite_checked(values[t])?;
        }
        let (beta, _, _) = least_squares_qr(&mut augmented, rows, params, false)?;
        let last = *beta.last().ok_or(SeriesError::ArithmeticOverflow)?;
        pacf.push(finite_checked(last)?);
    }
    Ok(pacf)
}

/// Least squares via Householder QR on an `rows x (params + 1)`
/// row-major augmented matrix `[X | y]`, destroyed in place.
///
/// Returns `(beta, ssr, xtx_inv_00)`: the coefficients, the residual
/// sum of squares (squared tail of the transformed response), and the
/// `(0, 0)` entry of `(X^T X)^-1` recovered from the R factor as the
/// squared norm of the first row of `R^-1`. A zero pivot is a
/// `SingularDesign` error (statsmodels would pseudo-invert instead).
/// The Householder sweep costs `O(rows * params^2)`; both callers
/// (ADF, AR) check that product against `MAX_QR_WORK` before
/// allocating the design, so this helper never runs unbounded.
/// A mathematically perfect fit is a `ZeroResidualVariance` error only
/// when `reject_perfect_fit` is set (the ADF t-statistic needs a
/// positive residual variance; an AR forecast does not).
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive QR sweep (column norms, Householder elimination, back-substitution over the shared augmented matrix); splitting it would thread that state through helpers for no reuse"
)]
pub(crate) fn least_squares_qr(
    augmented: &mut [f64],
    rows: usize,
    params: usize,
    reject_perfect_fit: bool,
) -> Result<(Vec<f64>, f64, f64), SeriesError> {
    let stride = params + 1;
    // Original column norms and response energy, for rank/perfect-fit
    // detection relative to each column's own scale (the analogue of
    // the pseudo-inverse cut-off statsmodels applies, as an error).
    let mut column_norms = Vec::with_capacity(params);
    for col in 0..params {
        let mut norm_sq = 0.0_f64;
        for row in 0..rows {
            let entry = augmented[row * stride + col];
            norm_sq += entry * entry;
            if !norm_sq.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
        }
        column_norms.push(norm_sq.sqrt());
    }
    let response_energy: f64 = (0..rows)
        .map(|row| augmented[row * stride + params].powi(2))
        .sum();
    if !response_energy.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    for col in 0..params {
        let mut norm_sq = 0.0_f64;
        for row in col..rows {
            let entry = augmented[row * stride + col];
            norm_sq += entry * entry;
            if !norm_sq.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
        }
        let norm = norm_sq.sqrt();
        if norm == 0.0 || norm <= 1e-12 * column_norms[col] {
            return Err(SeriesError::SingularDesign);
        }
        let mut reflector = vec![0.0_f64; rows - col];
        for (offset, row) in (col..rows).enumerate() {
            reflector[offset] = augmented[row * stride + col];
        }
        reflector[0] += if augmented[col * stride + col] >= 0.0 {
            norm
        } else {
            -norm
        };
        let reflector_sq: f64 = reflector.iter().map(|&v| v * v).sum();
        if reflector_sq == 0.0 {
            return Err(SeriesError::SingularDesign);
        }
        if !reflector_sq.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        for target_col in col..stride {
            let mut dot = 0.0_f64;
            for (offset, row) in (col..rows).enumerate() {
                dot += reflector[offset] * augmented[row * stride + target_col];
            }
            let factor = 2.0 * dot / reflector_sq;
            for (offset, row) in (col..rows).enumerate() {
                augmented[row * stride + target_col] -= factor * reflector[offset];
            }
        }
    }
    for diag in 0..params {
        let pivot = augmented[diag * stride + diag];
        if !pivot.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        if pivot == 0.0 {
            return Err(SeriesError::SingularDesign);
        }
    }
    // Back substitution R * beta = (Q^T y)[0..params].
    let mut beta = vec![0.0_f64; params];
    for i in (0..params).rev() {
        let mut sum = augmented[i * stride + params];
        for j in (i + 1)..params {
            sum -= augmented[i * stride + j] * beta[j];
        }
        beta[i] = finite_checked(sum / augmented[i * stride + i])?;
    }
    // First row of R^-1 via the forward solve R^T v = e_0.
    let mut inv_row = vec![0.0_f64; params];
    for i in 0..params {
        let mut sum = 0.0_f64;
        for j in 0..i {
            sum += augmented[j * stride + i] * inv_row[j];
        }
        let rhs = if i == 0 { 1.0 } else { 0.0 };
        inv_row[i] = finite_checked((rhs - sum) / augmented[i * stride + i])?;
    }
    let xtx_inv_00 = finite_checked(inv_row.iter().map(|&v| v * v).sum())?;
    if xtx_inv_00 <= 0.0 {
        return Err(SeriesError::SingularDesign);
    }
    let mut ssr = 0.0_f64;
    for row in params..rows {
        let entry = augmented[row * stride + params];
        ssr += entry * entry;
        if !ssr.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
    }
    // A mathematically perfect fit leaves only rounding-level residuals
    // after the orthogonal transformations; treat that as zero residual
    // variance rather than emitting an enormous, meaningless t-statistic.
    if reject_perfect_fit && response_energy > 0.0 && ssr <= 1e-24 * response_energy {
        return Err(SeriesError::ZeroResidualVariance);
    }
    Ok((beta, ssr, xtx_inv_00))
}

/// Augmented Dickey-Fuller test with an *explicit* lag length and
/// regression type (statsmodels `adfuller(x, maxlag, regression,
/// autolag=None)`): OLS of `Delta y_t` on the lagged level
/// `y_{t-1}`, `max_lag` lagged differences, and the deterministic
/// regressors, with the t-statistic on the level plus `MacKinnon`'s
/// approximate p-value and finite-sample critical values.
///
/// Deviations from statsmodels defaults, per this contract: the lag
/// is always caller-supplied (no `autolag` search, no inferred
/// `maxlag`), the domain matches statsmodels
/// (`max_lag <= n/2 - ntrend - 1`, more observations than parameters,
/// non-constant series), and singular/perfect-fit regressions error
/// instead of falling back to a pseudo-inverse. Lags count
/// observations, not milliseconds.
///
/// Work: besides the `MAX_DESIGN_ENTRIES` design-size cap, the QR
/// cost `observations * parameters^2` is checked against
/// `MAX_QR_WORK` (`TooMuchWork`) before the design is allocated —
/// entry count alone would admit a ~1,000 x 1,000 design needing
/// ~1e9 QR operations.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive ADF pipeline (validation, design-matrix build, QR solve, MacKinnon surface) over shared locals; the steps are not reused separately"
)]
pub(crate) fn compute_augmented_dickey_fuller(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
    regression: &str,
) -> Result<AdfResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let regression = parse_adf_regression(regression)?;
    let lag = usize::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let n = values.len();
    let ntrend = regression.deterministic_count();
    // statsmodels domain: maxlag <= nobs // 2 - ntrend - 1 (signed).
    let max_allowed_signed = (n as i128) / 2 - ntrend as i128 - 1;
    if (lag as i128) > max_allowed_signed {
        let reported =
            i64::try_from(max_allowed_signed).map_err(|_| SeriesError::ArithmeticOverflow)?;
        return Err(SeriesError::LagTooLarge {
            max_lag,
            max_allowed: reported,
        });
    }
    #[allow(
        clippy::float_cmp,
        reason = "exact equality: a series is constant iff min and max are the identical value; an epsilon margin would misclassify near-constant series"
    )]
    if min_value(values)? == max_value(values)? {
        return Err(SeriesError::ZeroVariance);
    }
    let observations = n
        .checked_sub(lag + 1)
        .ok_or(SeriesError::InsufficientObservations {
            observations: 0,
            parameters: ntrend + lag + 1,
        })?;
    let parameters = (lag + 1) + ntrend;
    if observations <= parameters {
        return Err(SeriesError::InsufficientObservations {
            observations,
            parameters,
        });
    }
    let entries = (observations as u128) * (parameters as u128);
    if entries > MAX_DESIGN_ENTRIES as u128 {
        return Err(SeriesError::DesignTooLarge {
            entries,
            limit: MAX_DESIGN_ENTRIES,
        });
    }
    checked_work(
        "augmented_dickey_fuller_series",
        observations as u128 * parameters as u128 * parameters as u128,
        MAX_QR_WORK,
    )?;
    // Augmented design [X | y]: rows are t = lag+1..n (0-based series
    // indices); trend regressors use the 1-based regression row index,
    // matching statsmodels' add_trend.
    let stride = parameters + 1;
    let mut augmented = vec![0.0_f64; observations * stride];
    for (row_index, t) in (lag + 1..n).enumerate() {
        let base = row_index * stride;
        let mut check_entry = |slot: usize, value: f64| -> Result<(), SeriesError> {
            augmented[base + slot] = finite_checked(value)?;
            Ok(())
        };
        check_entry(0, values[t - 1])?;
        for j in 1..=lag {
            let difference = values[t - j] - values[t - j - 1];
            check_entry(j, difference)?;
        }
        // Deterministic regressors follow the lagged level/differences.
        #[allow(
            clippy::cast_precision_loss,
            reason = "regression row index is far below 2^53"
        )]
        let trend = (row_index + 1) as f64;
        let mut column = lag + 1;
        if regression != AdfRegression::None {
            check_entry(column, 1.0)?;
            column += 1;
        }
        if matches!(
            regression,
            AdfRegression::ConstantTrend | AdfRegression::ConstantTrendQuadratic
        ) {
            check_entry(column, trend)?;
            column += 1;
        }
        if regression == AdfRegression::ConstantTrendQuadratic {
            check_entry(column, finite_checked(trend * trend)?)?;
        }
        check_entry(parameters, values[t] - values[t - 1])?;
    }
    let (beta, ssr, xtx_inv_00) = least_squares_qr(&mut augmented, observations, parameters, true)?;
    let degrees_of_freedom = observations - parameters;
    #[allow(
        clippy::cast_precision_loss,
        reason = "degrees of freedom is a slice-derived count far below 2^53"
    )]
    let sigma_sq = ssr / degrees_of_freedom as f64;
    if sigma_sq == 0.0 {
        return Err(SeriesError::ZeroResidualVariance);
    }
    let standard_error = (sigma_sq * xtx_inv_00).sqrt();
    if standard_error == 0.0 {
        return Err(SeriesError::ZeroResidualVariance);
    }
    if !standard_error.is_finite() || !sigma_sq.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let beta0 = *beta.first().ok_or(SeriesError::ArithmeticOverflow)?;
    let statistic = finite_checked(beta0 / standard_error)?;
    let tables = mackinnon_tables(regression);
    let p_value = finite_checked(mackinnon_p_value(statistic, &tables))?;
    let [critical_one_pct, critical_five_pct, critical_ten_pct] =
        mackinnon_critical_values(&tables, observations)?;
    Ok(AdfResult {
        statistic,
        p_value,
        critical_1pct: critical_one_pct,
        critical_5pct: critical_five_pct,
        critical_10pct: critical_ten_pct,
        observations,
    })
}

/// Classical seasonal decomposition (statsmodels `seasonal_decompose`
/// defaults: centred two-sided moving-average trend), additive or
/// multiplicative.
///
/// Only the indices where the centred filter is defined are returned
/// for trend/resid (statsmodels puts NaN at the edges; this contract
/// omits them — see [`SeasonalDecomposition`]). The seasonal component
/// is the per-phase mean of the detrended series over those indices,
/// centred (additive: subtract the phase mean; multiplicative: divide
/// by it), tiled to full length. `period` counts observations and at
/// least two full cycles must be present. Multiplicative
/// decomposition requires strictly positive values.
///
/// Work: the centred trend filter costs `trend_count * filter_len`
/// weighted visits (`filter_len = period + 1` for even periods,
/// `period` for odd); above `MAX_SEASONAL_FILTER_VISITS` the call is
/// rejected with `TooMuchWork` before the trend loop (a period near
/// `n / 2` would otherwise make the filter quadratic in `n`).
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive decomposition (trend filter, seasonal tiling, residuals) over the shared trend window; the steps are not reused separately"
)]
pub(crate) fn compute_seasonal_decomposition(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    model: &str,
) -> Result<SeasonalDecomposition, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let model = parse_seasonal_model(model)?;
    let period_usize = usize::try_from(period).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let n = values.len();
    if period < 2 || (n as u128) < 2 * u128::from(period) {
        return Err(SeriesError::InvalidPeriod {
            period,
            observations: n,
        });
    }
    if model == SeasonalModel::Multiplicative {
        for (index, &value) in values.iter().enumerate() {
            if value <= 0.0 {
                return Err(SeriesError::NonPositiveValue { index });
            }
        }
    }
    // Centred moving-average filter: period+1 weights with halved ends
    // for even periods, period unit weights for odd periods.
    let even = period_usize % 2 == 0;
    let filter_len = if even { period_usize + 1 } else { period_usize };
    checked_work(
        "seasonal_decompose_series",
        (n - filter_len + 1) as u128 * filter_len as u128,
        MAX_SEASONAL_FILTER_VISITS,
    )?;
    #[allow(clippy::cast_precision_loss, reason = "period is far below 2^53")]
    let period_f = period_usize as f64;
    let weights: Vec<f64> = (0..filter_len)
        .map(|index| {
            if even && (index == 0 || index == filter_len - 1) {
                0.5 / period_f
            } else {
                1.0 / period_f
            }
        })
        .collect();
    let trend_start = filter_len / 2;
    let trend_count = n - filter_len + 1;
    let mut trend = Vec::with_capacity(trend_count);
    for start in trend_start..(trend_start + trend_count) {
        let window_start = start - trend_start;
        let mut sum = 0.0_f64;
        for (offset, &weight) in weights.iter().enumerate() {
            sum += weight * values[window_start + offset];
        }
        trend.push(finite_checked(sum)?);
    }
    // Per-phase means of the detrended series over trend-valid indices.
    let mut phase_sums = vec![0.0_f64; period_usize];
    let mut phase_counts = vec![0_usize; period_usize];
    for (offset, &trend_value) in trend.iter().enumerate() {
        let index = trend_start + offset;
        let detrended = if model == SeasonalModel::Multiplicative {
            if trend_value == 0.0 {
                return Err(SeriesError::ZeroDivisor);
            }
            finite_checked(values[index] / trend_value)?
        } else {
            finite_checked(values[index] - trend_value)?
        };
        phase_sums[index % period_usize] += detrended;
        phase_counts[index % period_usize] += 1;
    }
    let mut phases = Vec::with_capacity(period_usize);
    for phase in 0..period_usize {
        let count = phase_counts[phase];
        if count == 0 {
            return Err(SeriesError::ZeroDivisor);
        }
        #[allow(clippy::cast_precision_loss, reason = "phase count is far below 2^53")]
        let mean = finite_checked(phase_sums[phase] / count as f64)?;
        phases.push(mean);
    }
    #[allow(clippy::cast_precision_loss, reason = "period is far below 2^53")]
    let phase_mean = finite_checked(phases.iter().sum::<f64>() / period_usize as f64)?;
    if model == SeasonalModel::Multiplicative && phase_mean == 0.0 {
        return Err(SeriesError::ZeroDivisor);
    }
    for phase in &mut phases {
        *phase = finite_checked(if model == SeasonalModel::Multiplicative {
            *phase / phase_mean
        } else {
            *phase - phase_mean
        })?;
    }
    let seasonal: Vec<f64> = (0..n).map(|index| phases[index % period_usize]).collect();
    let mut resid = Vec::with_capacity(trend_count);
    for (offset, &trend_value) in trend.iter().enumerate() {
        let index = trend_start + offset;
        let seasonal_value = seasonal[index];
        let value = if model == SeasonalModel::Multiplicative {
            if trend_value == 0.0 || seasonal_value == 0.0 {
                return Err(SeriesError::ZeroDivisor);
            }
            finite_checked(values[index] / seasonal_value / trend_value)?
        } else {
            finite_checked(values[index] - trend_value - seasonal_value)?
        };
        resid.push(value);
    }
    Ok(SeasonalDecomposition {
        seasonal,
        trend,
        resid,
        trend_start_index: trend_start,
    })
}
