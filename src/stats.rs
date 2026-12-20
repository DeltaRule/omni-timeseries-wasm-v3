//! Descriptive statistics and classical analytics: population
//! moments, rolling standard deviation, autocorrelation/PACF, the
//! Augmented Dickey-Fuller and Phillips-Perron tests, KPSS, and
//! seasonal decomposition.

use crate::error::SeriesError;
use crate::features::{
    fft_pow2, rolling_window_std_and_autocorrelation, window_centred_params, Complex,
};
use crate::limits::{
    MAX_AUTOCORRELATION_PAIR_VISITS, MAX_DESIGN_ENTRIES, MAX_FFT_POINTS, MAX_KPSS_PAIR_VISITS,
    MAX_PACF_LEVINSON_VISITS, MAX_PP_PAIR_VISITS, MAX_QR_WORK, MAX_ROLLING_WINDOW_SAMPLES,
    MAX_SEASONAL_FILTER_VISITS, MAX_STL_VISITS, MAX_ZA_WORK,
};
use crate::resampling::trailing_window_total_samples;
use crate::special_functions::{
    chi2_sf, f_sf, mackinnon_critical_values, mackinnon_p_value, mackinnon_tables, normal_ppf,
    pp_mackinnon_critical_2p5, pp_mackinnon_critical_values, pp_mackinnon_p_value,
    za_critical_values, za_p_value,
};
use crate::validation::{
    checked_work, finite_checked, finite_sum, max_value, mean_from_sum, min_value,
    parse_adf_autolag, parse_adf_regression, parse_confint_alpha, parse_extrapolate_trend,
    parse_kpss_lags_mode, parse_kpss_regression, parse_pacf_method, parse_pp_lags_mode,
    parse_pp_regression, parse_seasonal_model, parse_za_regression, parse_za_trim,
    validate_exog_matrix, validate_series, validate_values, AdfAutolag, AdfRegression,
    ExtrapolateTrend, KpssLagsMode, KpssRegression, PacfMethod, PpLagsMode, PpRegression,
    SeasonalModel, ZaRegression,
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
    /// Lag actually used: the explicit `max_lag` in explicit mode, or
    /// the lag selected by the autolag search. The flat export returns
    /// it at index 5 (after the five historical outputs).
    pub(crate) used_lag: usize,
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
        // (third return: the (X^T X)^-1 diagonal, unused by PACF-OLS)
        let last = *beta.last().ok_or(SeriesError::ArithmeticOverflow)?;
        pacf.push(finite_checked(last)?);
    }
    Ok(pacf)
}

/// Least squares via Householder QR on an `rows x (params + 1)`
/// row-major augmented matrix `[X | y]`, destroyed in place.
///
/// Returns `(beta, ssr, xtx_inv_diag)`: the coefficients, the residual
/// sum of squares (squared tail of the transformed response), and the
/// diagonal of `(X^T X)^-1` recovered from the R factor as the squared
/// row norms of `R^-1` (entry `0` is the historical `xtx_inv_00`: the
/// squared norm of the first row of `R^-1`). The full diagonal backs
/// the ADF `"t-stat"` autolag search, which needs the standard error
/// of the last-lag coefficient, not only the level coefficient's. A
/// zero pivot is a `SingularDesign` error (statsmodels would
/// pseudo-invert instead).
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
) -> Result<(Vec<f64>, f64, Vec<f64>), SeriesError> {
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
    // Full R^-1 (upper triangular, column by column via back
    // substitution R * u = e_c), then diag_j = sum_{c>=j} (R^-1)_{j,c}^2.
    // Entry 0 is the historical xtx_inv_00 (squared norm of the first
    // row of R^-1, the quantity the forward solve R^T v = e_0 used to
    // produce); the remaining entries serve the ADF t-stat search.
    let mut inv_r = vec![0.0_f64; params * params];
    for col in 0..params {
        inv_r[col * params + col] = finite_checked(1.0 / augmented[col * stride + col])?;
        for i in (0..col).rev() {
            let mut sum = 0.0_f64;
            for k in (i + 1)..=col {
                sum += augmented[i * stride + k] * inv_r[k * params + col];
            }
            inv_r[i * params + col] = finite_checked(-sum / augmented[i * stride + i])?;
        }
    }
    let mut xtx_inv_diag = Vec::with_capacity(params);
    for row in 0..params {
        let mut norm_sq = 0.0_f64;
        for col in row..params {
            let entry = inv_r[row * params + col];
            norm_sq += entry * entry;
            if !norm_sq.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
        }
        let diag = finite_checked(norm_sq)?;
        if diag <= 0.0 {
            return Err(SeriesError::SingularDesign);
        }
        xtx_inv_diag.push(diag);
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
    Ok((beta, ssr, xtx_inv_diag))
}

/// One ADF regression fit: coefficients, residual sum of squares, and
/// the `(X^T X)^-1` diagonal from [`least_squares_qr`], over rows
/// `t = start_t..n` of the series.
struct AdfFit {
    beta: Vec<f64>,
    ssr: f64,
    xtx_inv_diag: Vec<f64>,
    observations: usize,
    parameters: usize,
}

/// Build and solve one ADF design `[X | Delta y]`: rows are series
/// indices `t = start_t..n` (so `start_t = lag + 1` is the final fit
/// for `lag`, and `start_t = search_maxlag + 1` is the common
/// autolag-search sample); columns are the lagged level `y_{t-1}`,
/// lagged differences `Delta y_{t-1}..Delta y_{t-lag}`, the
/// deterministic regressors (trend variable = 1-based row index
/// within this sample, matching statsmodels `add_trend`), then the
/// exogenous columns `exog[t]` when present. Entry/design caps are
/// the caller's (`DesignTooLarge`/`TooMuchWork` checked before any
/// candidate is built); this helper only allocates the one design.
#[allow(
    clippy::too_many_arguments,
    reason = "one cohesive design build threading values/lag/regression/exog/start_t/reject flag into the shared QR solve; a parameter struct would only hide the same fields"
)]
fn adf_fit(
    values: &[f64],
    lag: usize,
    regression: AdfRegression,
    exog: &[f64],
    n_exog: usize,
    start_t: usize,
    reject_perfect_fit: bool,
) -> Result<AdfFit, SeriesError> {
    let n = values.len();
    let observations = n
        .checked_sub(start_t)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let parameters = lag + 1 + regression.deterministic_count() + n_exog;
    let stride = parameters + 1;
    let mut augmented = vec![0.0_f64; observations * stride];
    for (row_index, t) in (start_t..n).enumerate() {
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
        for k in 0..n_exog {
            let entry = exog[t * n_exog + k];
            check_entry(lag + 1 + regression.deterministic_count() + k, entry)?;
        }
        check_entry(parameters, values[t] - values[t - 1])?;
    }
    let (beta, ssr, xtx_inv_diag) =
        least_squares_qr(&mut augmented, observations, parameters, reject_perfect_fit)?;
    Ok(AdfFit {
        beta,
        ssr,
        xtx_inv_diag,
        observations,
        parameters,
    })
}

/// ADF statistic (t-ratio on the lagged level) from a final
/// [`AdfFit`]: `beta_0 / sqrt(sigma^2 * (X^T X)^-1_00)` with
/// `sigma^2 = ssr / (observations - parameters)`.
fn adf_statistic(fit: &AdfFit) -> Result<f64, SeriesError> {
    let degrees_of_freedom = fit.observations - fit.parameters;
    #[allow(
        clippy::cast_precision_loss,
        reason = "degrees of freedom is a slice-derived count far below 2^53"
    )]
    let sigma_sq = fit.ssr / degrees_of_freedom as f64;
    if sigma_sq == 0.0 {
        return Err(SeriesError::ZeroResidualVariance);
    }
    let inv00 = *fit
        .xtx_inv_diag
        .first()
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let standard_error = (sigma_sq * inv00).sqrt();
    if standard_error == 0.0 {
        return Err(SeriesError::ZeroResidualVariance);
    }
    if !standard_error.is_finite() || !sigma_sq.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let beta0 = *fit.beta.first().ok_or(SeriesError::ArithmeticOverflow)?;
    finite_checked(beta0 / standard_error)
}

/// Augmented Dickey-Fuller test with an *explicit* lag length and
/// regression type (statsmodels `adfuller(x, maxlag, regression,
/// autolag=None)`): the default-preserving entry point. Prefer
/// [`compute_augmented_dickey_fuller_options`] for autolag search and
/// exogenous regressors; this wrapper keeps the historical call
/// (explicit lag, no exog) byte-identical.
#[cfg(test)]
pub(crate) fn compute_augmented_dickey_fuller(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
    regression: &str,
) -> Result<AdfResult, SeriesError> {
    compute_augmented_dickey_fuller_options(timestamps_ms, values, max_lag, regression, "", &[], 0)
}

/// Augmented Dickey-Fuller test under the explicit options
/// (statsmodels `adfuller(x, maxlag, regression, autolag=...)`, plus
/// the exogenous-regressor extension below): OLS of `Delta y_t` on
/// the lagged level `y_{t-1}`, the used lag's lagged differences, the
/// deterministic regressors, and any exogenous columns
/// `exog[t, ..]`, with the t-statistic on the level plus
/// `MacKinnon`'s approximate p-value and finite-sample critical
/// values.
///
/// Autolag (`"AIC"`/`"BIC"`/`"t-stat"`; `""`/`"none"` = explicit lag,
/// the default-preserving mode): candidates `0..=search_maxlag` are
/// all fit on the *common* search sample `t = search_maxlag+1..n`
/// (statsmodels `_autolag`), AIC/BIC choose the smallest information
/// criterion (ties to the smallest lag), and `"t-stat"` scans down
/// from `search_maxlag` for the first candidate whose last-lag
/// coefficient (the level coefficient when the candidate lag is 0)
/// has `|t| >= 1.6448536269514722`, falling back to lag 0. The
/// reported statistic/p-value/critical values then come from a
/// *rerun* at the used lag on its own sample `t = used_lag+1..n`
/// with the trend variable renumbered from 1 — exactly statsmodels'
/// two-stage procedure. `search_maxlag` is the caller's `max_lag`,
/// except that `max_lag = 0` in an autolag mode selects statsmodels'
/// inferred rule (Greene/Schwert): `ceil(12 * (n/100)^(1/4))`,
/// capped at `n/2 - ntrend - nexog - 1` (integer `n/2`; the
/// `nexog` term is this contract's extension, statsmodels having no
/// exog parameter — see below).
///
/// Exogenous regressors: `exog` is a flat row-major
/// `n x n_exog` matrix (one row per series sample; regression row
/// `t` uses `exog[t, ..]`, appended after the deterministic
/// regressors), validated finite and shape-exact. Statsmodels 0.15
/// `adfuller` exposes *no* `exog` parameter, so this is a documented
/// extension beyond the reference, not a verified statsmodels mode:
/// the `MacKinnon` surfaces are the regression-only (`N = 1`) tables
/// applied unchanged at the final regression sample size — exog and
/// autolag do not adjust them, exactly as statsmodels applies them
/// after an autolag search — so p-values/critical values with exog
/// present are nominal (the tables do not account for the extra
/// regressors). The lag domain generalises statsmodels'
/// `maxlag <= n/2 - ntrend - 1` to `ntrend + n_exog` deterministic/
/// exogenous columns.
///
/// Deviations shared with the explicit mode: singular designs and
/// perfect final fits error (`SingularDesign`/
/// `ZeroResidualVariance`) where statsmodels pseudo-inverts (a
/// singular *search* candidate also errors the whole call);
/// the returned lag is the used lag (flat index 5 at the boundary).
/// Lags count observations, not milliseconds.
///
/// Work: explicit mode keeps the historical
/// `observations * parameters^2` charge. Autolag mode charges the
/// search fits `sum_L rows_search * parameters_L^2` plus the
/// largest single final-fit product `rows_L * parameters_L^2` over
/// candidate lags, checked against `MAX_QR_WORK` before any design
/// is allocated, on top of the `MAX_DESIGN_ENTRIES` cap applied to
/// the largest candidate/final design.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive ADF pipeline (validation, inferred-maxlag resolution, autolag search over shared fit locals, final rerun, MacKinnon surface); splitting it would thread that state through helpers for no reuse"
)]
pub(crate) fn compute_augmented_dickey_fuller_options(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
    regression: &str,
    autolag: &str,
    exog: &[f64],
    n_exog: u32,
) -> Result<AdfResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let regression = parse_adf_regression(regression)?;
    let autolag = parse_adf_autolag(autolag)?;
    let n = values.len();
    // Shared shape/finiteness validation (§10.13 plumbing): wrong
    // entry counts are `InvalidExogShape`, non-finite entries
    // `NonFiniteValue` at the flat index — identical to the checks
    // this export previously spelled out inline.
    let n_exog = validate_exog_matrix(exog, n, n_exog)?;
    let ntrend = regression.deterministic_count();
    // statsmodels domain, generalised by the exog column count:
    // search/explicit lag <= nobs // 2 - (ntrend + nexog) - 1 (signed).
    let max_allowed_signed = (n as i128) / 2 - (ntrend + n_exog) as i128 - 1;
    let lag_arg = usize::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    // Resolve the search cap. Explicit mode: the caller's lag.
    // Autolag mode with max_lag = 0: statsmodels' inferred rule
    // ceil(12 * (n/100)^(1/4)) capped at the domain bound above.
    let search_maxlag = if autolag != AdfAutolag::None && lag_arg == 0 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "n is a slice-derived count far below 2^53, so its f64 image is exact"
        )]
        let inferred = (12.0 * (n as f64 / 100.0).powf(0.25)).ceil();
        if !inferred.is_finite() || inferred > 9.0e18 {
            return Err(SeriesError::ArithmeticOverflow);
        }
        #[allow(
            clippy::cast_possible_truncation,
            reason = "inferred is finite, >= 0 and <= 9e18 (< i128::MAX) after the check above"
        )]
        let inferred_i = inferred as i128;
        let capped = inferred_i.min(max_allowed_signed);
        if capped < 0 {
            return Err(SeriesError::LagTooLarge {
                max_lag: u32::try_from(inferred_i).map_err(|_| SeriesError::ArithmeticOverflow)?,
                max_allowed: i64::try_from(capped).map_err(|_| SeriesError::ArithmeticOverflow)?,
            });
        }
        usize::try_from(capped).map_err(|_| SeriesError::ArithmeticOverflow)?
    } else {
        lag_arg
    };
    if (search_maxlag as i128) > max_allowed_signed {
        let reported =
            i64::try_from(max_allowed_signed).map_err(|_| SeriesError::ArithmeticOverflow)?;
        return Err(SeriesError::LagTooLarge {
            max_lag: u32::try_from(search_maxlag).map_err(|_| SeriesError::ArithmeticOverflow)?,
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
    let offset = ntrend + n_exog;
    if autolag == AdfAutolag::None {
        // Explicit mode: identical charges/order to the historical
        // export (design entries, then QR work), now with `offset`
        // columns beyond level+lags.
        let used_lag = search_maxlag;
        let observations =
            n.checked_sub(used_lag + 1)
                .ok_or(SeriesError::InsufficientObservations {
                    observations: 0,
                    parameters: offset + used_lag + 1,
                })?;
        let parameters = used_lag + 1 + offset;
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
        let fit = adf_fit(
            values,
            used_lag,
            regression,
            exog,
            n_exog,
            used_lag + 1,
            true,
        )?;
        return adf_result_from_fit(&fit, regression, used_lag);
    }
    // Autolag mode: common search sample at the search cap.
    let search_rows = n - search_maxlag - 1;
    let search_params_max = search_maxlag + 1 + offset;
    if search_rows <= search_params_max {
        return Err(SeriesError::InsufficientObservations {
            observations: search_rows,
            parameters: search_params_max,
        });
    }
    // Design-entry and QR-work charges over every candidate fit plus
    // the final rerun allowance, from shape counts alone.
    let mut max_entries: u128 = 0;
    let mut total_work: u128 = 0;
    let mut final_work_max: u128 = 0;
    for candidate in 0..=search_maxlag {
        let params = (candidate + 1 + offset) as u128;
        let rows_search = search_rows as u128;
        total_work += rows_search * params * params;
        max_entries = max_entries.max(rows_search * params);
        let rows_final = (n - candidate - 1) as u128;
        max_entries = max_entries.max(rows_final * params);
        final_work_max = final_work_max.max(rows_final * params * params);
    }
    if max_entries > MAX_DESIGN_ENTRIES as u128 {
        return Err(SeriesError::DesignTooLarge {
            entries: max_entries,
            limit: MAX_DESIGN_ENTRIES,
        });
    }
    checked_work(
        "augmented_dickey_fuller_series",
        total_work + final_work_max,
        MAX_QR_WORK,
    )?;
    // Search. AIC/BIC scan ascending (ties keep the smallest lag);
    // t-stat scans descending (first significant last-lag wins,
    // else lag 0) — statsmodels `_autolag` exactly.
    let start_t = search_maxlag + 1;
    let mut used_lag = 0_usize;
    match autolag {
        AdfAutolag::Aic | AdfAutolag::Bic => {
            let mut best_ic = f64::INFINITY;
            for candidate in 0..=search_maxlag {
                let fit = adf_fit(values, candidate, regression, exog, n_exog, start_t, false)?;
                let ic = adf_information_criterion(&fit, autolag)?;
                if ic < best_ic {
                    best_ic = ic;
                    used_lag = candidate;
                }
            }
        }
        AdfAutolag::TStat => {
            // statsmodels: stop = norm.ppf(0.95) = 1.6448536269514722.
            const STOP: f64 = 1.644_853_626_951_472_2;
            for candidate in (0..=search_maxlag).rev() {
                let fit = adf_fit(values, candidate, regression, exog, n_exog, start_t, false)?;
                used_lag = candidate;
                let t_last = adf_last_lag_tstat(&fit, candidate)?;
                if t_last.abs() >= STOP {
                    break;
                }
            }
        }
        // Explicit mode returned above, so this arm is unreachable in
        // practice; keep the lag-0 initialisation rather than panic.
        AdfAutolag::None => {}
    }
    // Final rerun at the used lag on its own sample (statsmodels).
    let fit = adf_fit(
        values,
        used_lag,
        regression,
        exog,
        n_exog,
        used_lag + 1,
        true,
    )?;
    adf_result_from_fit(&fit, regression, used_lag)
}

/// Ordering-equivalent AIC/BIC for one search fit: statsmodels'
/// `OLS.aic`/`bic` are `-2 * loglikelihood + penalty * (df + 1)`;
/// the log-likelihood's constant terms and any penalty offset common
/// to every candidate cannot change the argmin, so the search uses
/// `rows * ln(ssr/rows) + penalty * parameters` with penalty 2 (AIC)
/// or `ln(rows)` (BIC). A perfect search fit (`ssr == 0`) scores
/// `-inf` and wins, as its `-2 * loglikelihood` diverges in
/// statsmodels too.
fn adf_information_criterion(fit: &AdfFit, autolag: AdfAutolag) -> Result<f64, SeriesError> {
    if fit.ssr == 0.0 {
        return Ok(f64::NEG_INFINITY);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "row/parameter counts are slice-derived and far below 2^53"
    )]
    let (rows, params) = (fit.observations as f64, fit.parameters as f64);
    let base = finite_checked(rows * (fit.ssr / rows).ln())?;
    let penalty = match autolag {
        AdfAutolag::Bic => finite_checked(rows.ln())?,
        _ => 2.0,
    };
    finite_checked(base + penalty * params)
}

/// t-statistic of the last included lag coefficient in a search fit
/// (column `candidate`: the level for candidate 0, else the
/// `candidate`-th lagged difference). `|t| = inf` for a perfect fit
/// with a non-zero coefficient (significant by construction);
/// `0.0` when both coefficient and standard error are zero.
fn adf_last_lag_tstat(fit: &AdfFit, candidate: usize) -> Result<f64, SeriesError> {
    let beta = *fit
        .beta
        .get(candidate)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let inv_diag = *fit
        .xtx_inv_diag
        .get(candidate)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let degrees_of_freedom = fit.observations - fit.parameters;
    #[allow(
        clippy::cast_precision_loss,
        reason = "degrees of freedom is a slice-derived count far below 2^53"
    )]
    let sigma_sq = fit.ssr / degrees_of_freedom as f64;
    let standard_error = (sigma_sq * inv_diag).sqrt();
    if standard_error == 0.0 {
        return Ok(if beta == 0.0 { 0.0 } else { f64::INFINITY });
    }
    if !standard_error.is_finite() || !sigma_sq.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    finite_checked(beta / standard_error)
}

/// Assemble the public result from a final fit: statistic, `MacKinnon`
/// p-value/critical values (regression-only tables at the final
/// sample size — see the options docs on exog/autolag), used lag.
fn adf_result_from_fit(
    fit: &AdfFit,
    regression: AdfRegression,
    used_lag: usize,
) -> Result<AdfResult, SeriesError> {
    let statistic = adf_statistic(fit)?;
    let tables = mackinnon_tables(regression);
    let p_value = finite_checked(mackinnon_p_value(statistic, &tables))?;
    let [critical_one_pct, critical_five_pct, critical_ten_pct] =
        mackinnon_critical_values(&tables, fit.observations)?;
    Ok(AdfResult {
        statistic,
        p_value,
        critical_1pct: critical_one_pct,
        critical_5pct: critical_five_pct,
        critical_10pct: critical_ten_pct,
        observations: fit.observations,
        used_lag,
    })
}

/// Zivot-Andrews structural-break unit-root test result, computed
/// internally; never exposed as a struct.
#[derive(Debug, PartialEq)]
pub(crate) struct ZivotAndrewsResult {
    pub(crate) statistic: f64,
    pub(crate) p_value: f64,
    pub(crate) critical_1pct: f64,
    pub(crate) critical_5pct: f64,
    pub(crate) critical_10pct: f64,
    /// Lag used in every break regression (statsmodels `baselag`).
    pub(crate) used_lag: usize,
    /// Selected break index in the input series (statsmodels `bpidx`,
    /// the minimising candidate period minus one).
    pub(crate) break_index: usize,
}

/// One Zivot-Andrews auxiliary-regression fit at a candidate break
/// period, sharing [`AdfFit`] and [`least_squares_qr`] with the ADF
/// test: rows `t = start_t..n` (`start_t = used_lag + 1`), columns the
/// lagged level, the lagged differences, then the surface's
/// deterministic block.
///
/// The break dummy turns on at row `break_period - start_t` for
/// `"c"`/`"ct"` (the `"ct"` trend dummy starts at the same row), while
/// the trend-only `"t"` surface's trend dummy starts one row earlier,
/// mirroring statsmodels `_update_regression_exog`. The trend columns
/// span the same affine space as statsmodels' normalised ones, which
/// leaves the level t-ratio unchanged. Only interior candidates are
/// passed here (see the caller), so the dummy always has observations
/// on both sides.
fn za_fit(
    values: &[f64],
    lag: usize,
    regression: ZaRegression,
    start_t: usize,
    break_period: usize,
) -> Result<AdfFit, SeriesError> {
    let n = values.len();
    let observations = n
        .checked_sub(start_t)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let parameters = lag + 1 + regression.deterministic_count();
    let stride = parameters + 1;
    let mut augmented = vec![0.0_f64; observations * stride];
    let cutoff = break_period - start_t;
    for (row_index, t) in (start_t..n).enumerate() {
        let base = row_index * stride;
        let mut check_entry = |slot: usize, value: f64| -> Result<(), SeriesError> {
            augmented[base + slot] = finite_checked(value)?;
            Ok(())
        };
        check_entry(0, values[t - 1])?;
        for j in 1..=lag {
            check_entry(j, values[t - j] - values[t - j - 1])?;
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "series index is a slice-derived count far below 2^53"
        )]
        let t_f = t as f64;
        #[allow(
            clippy::cast_precision_loss,
            reason = "break period is a slice-derived count far below 2^53"
        )]
        let break_f = break_period as f64;
        let mut column = lag + 1;
        check_entry(column, 1.0)?;
        column += 1;
        match regression {
            ZaRegression::Constant => {
                check_entry(column, if row_index >= cutoff { 1.0 } else { 0.0 })?;
                column += 1;
                check_entry(column, t_f)?;
            }
            ZaRegression::Trend => {
                check_entry(column, t_f)?;
                column += 1;
                let trend_dummy = if row_index + 1 >= cutoff {
                    t_f - break_f + 2.0
                } else {
                    0.0
                };
                check_entry(column, trend_dummy)?;
            }
            ZaRegression::ConstantTrend => {
                check_entry(column, if row_index >= cutoff { 1.0 } else { 0.0 })?;
                column += 1;
                check_entry(column, t_f)?;
                column += 1;
                let trend_dummy = if row_index >= cutoff {
                    t_f - break_f + 1.0
                } else {
                    0.0
                };
                check_entry(column, trend_dummy)?;
            }
        }
        check_entry(parameters, values[t] - values[t - 1])?;
    }
    let (beta, ssr, xtx_inv_diag) =
        least_squares_qr(&mut augmented, observations, parameters, true)?;
    Ok(AdfFit {
        beta,
        ssr,
        xtx_inv_diag,
        observations,
        parameters,
    })
}

/// Zivot-Andrews structural-break unit-root test (statsmodels
/// `zivot_andrews`): sequential ADF regressions over trimmed candidate
/// break points for the three surfaces, selecting the break that
/// minimises the unit-root t-statistic.
///
/// The null is a unit root with one structural break. `max_lag` and
/// `autolag` reuse the ADF lag-selection machinery: with an autolag
/// method the base lag comes from `adfuller(x, maxlag, regression="ct",
/// autolag=...)`, so `max_lag = 0` selects the inferred
/// `ceil(12 * (n/100)^(1/4))` cap (the ADF export's flat-boundary
/// sentinel; statsmodels' own `maxlag=0` searches only lag 0), and
/// `""`/`"none"` skips the search (the caller's `max_lag`, or the
/// statsmodels floor rule `int(12 * (n/100)^(1/4))` at 0). `trim` (the
/// default 0.15) excludes that fraction at each end from the search.
///
/// `regression` is the break surface: `"c"` intercept break, `"t"`
/// trend break, `"ct"` both (each auxiliary regression keeps the
/// deterministic columns statsmodels uses, including the full trend in
/// `"c"`). The returned break index is statsmodels' `bpidx`
/// (minimising period minus one); ties keep the earliest period.
///
/// Deviations from statsmodels, all typed errors instead of `NumPy`'s
/// silent fallbacks: candidates whose break leaves no observation on
/// one side of the auxiliary regression are skipped, and a call with no
/// admissible candidate is `NoAdmissibleBreak` (statsmodels rank-checks
/// only its first candidate and otherwise relies on negative Python
/// slicing); rank-deficient designs are `SingularDesign` (statsmodels
/// pseudo-inverts) and perfect fits `ZeroResidualVariance`.
///
/// Work: the break loop's `candidates * rows * parameters^2` QR work is
/// charged against `MAX_ZA_WORK` (separately from the up-front ADF
/// search, which charges its own `MAX_QR_WORK`) and the largest design
/// against `MAX_DESIGN_ENTRIES`, both before any auxiliary design is
/// allocated.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive Zivot-Andrews pipeline (validation, base-lag resolution, candidate admissibility, break loop over the shared QR fit, table interpolation); splitting it would thread the loop state through helpers for no reuse"
)]
pub(crate) fn compute_zivot_andrews(
    timestamps_ms: &[i64],
    values: &[f64],
    max_lag: u32,
    regression: &str,
    autolag: &str,
    trim: f64,
) -> Result<ZivotAndrewsResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let regression = parse_za_regression(regression)?;
    let autolag_kind = parse_adf_autolag(autolag)?;
    let trim = parse_za_trim(trim)?;
    let n = values.len();
    // Base lag: statsmodels runs one up-front ADF regression on the
    // constant+trend model and reuses its lag for every break period.
    let used_lag = match autolag_kind {
        AdfAutolag::None => {
            #[allow(
                clippy::float_cmp,
                reason = "exact equality: a series is constant iff min and max are the identical value"
            )]
            if min_value(values)? == max_value(values)? {
                return Err(SeriesError::ZeroVariance);
            }
            if max_lag == 0 {
                // statsmodels' no-autolag fallback: int(12 * (n/100)^(1/4))
                // (truncated, not the ceil rule of the autolag path).
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "n is a slice-derived count far below 2^53, so its f64 image is exact"
                )]
                let inferred = 12.0 * (n as f64 / 100.0).powf(0.25);
                if !inferred.is_finite() || inferred > 9.0e18 {
                    return Err(SeriesError::ArithmeticOverflow);
                }
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "inferred is finite, >= 0 and <= 9e18 after the check above"
                )]
                let inferred = inferred as usize;
                inferred
            } else {
                usize::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?
            }
        }
        AdfAutolag::Aic | AdfAutolag::Bic | AdfAutolag::TStat => {
            // The ADF export revalidates the series and applies its own
            // lag domain, design-entry and QR-work budgets.
            compute_augmented_dickey_fuller_options(
                timestamps_ms,
                values,
                max_lag,
                "ct",
                autolag,
                &[],
                0,
            )?
            .used_lag
        }
    };
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "n is far below 2^53 and trim is validated to [0, 1/3], so n * trim is a small non-negative count"
    )]
    let trim_count = (n as f64 * trim) as usize;
    let start_period = trim_count;
    let end_period = n - trim_count;
    if start_period + 1 > end_period {
        return Err(SeriesError::NoAdmissibleBreak {
            trim,
            observations: n,
        });
    }
    let start_t = used_lag
        .checked_add(1)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let rows = n.saturating_sub(start_t);
    let parameters = start_t
        .checked_add(regression.deterministic_count())
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if rows == 0 {
        return Err(SeriesError::InsufficientObservations {
            observations: 0,
            parameters,
        });
    }
    // Row where the break term starts (the trend dummy starts one row
    // earlier on the trend-only surface), non-decreasing in the period.
    let transition_for = |break_period: usize| -> Option<usize> {
        let cutoff = break_period.saturating_sub(start_t);
        match regression {
            ZaRegression::Trend => cutoff.checked_sub(1),
            ZaRegression::Constant | ZaRegression::ConstantTrend => Some(cutoff),
        }
    };
    let has_admissible = ((start_period + 1)..=end_period)
        .any(|period| transition_for(period).is_some_and(|row| row > 0 && row < rows));
    if !has_admissible {
        return Err(SeriesError::NoAdmissibleBreak {
            trim,
            observations: n,
        });
    }
    if rows <= parameters {
        return Err(SeriesError::InsufficientObservations {
            observations: rows,
            parameters,
        });
    }
    let entries = rows as u128 * parameters as u128;
    if entries > MAX_DESIGN_ENTRIES as u128 {
        return Err(SeriesError::DesignTooLarge {
            entries,
            limit: MAX_DESIGN_ENTRIES,
        });
    }
    let candidates = (end_period - start_period) as u128;
    checked_work(
        "zivot_andrews_test_series",
        candidates * rows as u128 * parameters as u128 * parameters as u128,
        MAX_ZA_WORK,
    )?;
    let mut best: Option<(f64, usize)> = None;
    for break_period in (start_period + 1)..=end_period {
        let Some(transition) = transition_for(break_period) else {
            continue;
        };
        if transition == 0 || transition >= rows {
            continue;
        }
        let fit = za_fit(values, used_lag, regression, start_t, break_period)?;
        let statistic = adf_statistic(&fit)?;
        match best {
            // Strict improvement only: ties keep the earliest period.
            Some((best_statistic, _)) if best_statistic <= statistic => {}
            _ => best = Some((statistic, break_period - 1)),
        }
    }
    let Some((best_statistic, best_break_index)) = best else {
        return Err(SeriesError::NoAdmissibleBreak {
            trim,
            observations: n,
        });
    };
    let p_value = finite_checked(za_p_value(best_statistic, regression))?;
    let [critical_one_pct, critical_five_pct, critical_ten_pct] = za_critical_values(regression);
    Ok(ZivotAndrewsResult {
        statistic: best_statistic,
        p_value,
        critical_1pct: critical_one_pct,
        critical_5pct: critical_five_pct,
        critical_10pct: critical_ten_pct,
        used_lag,
        break_index: best_break_index,
    })
}

/// KPSS result computed internally; never exposed as a struct.
///
/// Critical values are in statsmodels' dict order
/// `[10%, 5%, 2.5%, 1%]`; `lags` is the resolved truncation lag.
#[derive(Debug, PartialEq)]
pub(crate) struct KpssResult {
    pub(crate) statistic: f64,
    pub(crate) p_value: f64,
    pub(crate) lags: usize,
    pub(crate) critical_values: [f64; 4],
}

/// KPSS stationarity test (statsmodels `kpss(x, regression, nlags)`):
/// the null is level (`"c"`) or trend (`"ct"`) stationarity. The
/// statistic is `eta / s_hat` with
/// `eta = sum(cumsum(residuals)^2) / n^2` (Kwiatkowski et al. eq. 11)
/// and `s_hat` the Bartlett/Newey-West long-run variance of the
/// residuals at the truncation lag `L` (eq. 10):
/// `s_hat = (sum r^2 + 2 * sum_{i=1..L} (1 - i/(L+1)) *
/// sum_t r_t r_{t-i}) / n`. Residuals are `x - mean(x)` for `"c"` and
/// the OLS residuals on `[1, t]` (`t = 1..=n`) for `"ct"`, computed
/// on a shifted/scaled copy of the series — the statistic is
/// invariant to that common positive scale, and the scaling keeps
/// every product bounded for extreme values.
///
/// Truncation lag: `"auto"`/`""` (the statsmodels default) is the
/// Hobijn et al. (1998) rule — with `covlags = int(n^(2/9))`,
/// `s0 = gamma_0 + 2 * sum_{i<=covlags} gamma_i` and
/// `s1 = 2 * sum i * gamma_i` (the `gamma_i` are the residual
/// autocovariances `sum_t r_t r_{t-i} / n`),
/// `lags = int(1.1447 * (s1/s0)^(2/3) * n^(1/3))`, capped at `n - 1`;
/// `"legacy"` is `ceil(12 * (n/100)^(1/4))` capped at `n - 1`
/// (Schwert 1989); `"explicit"` takes the caller's `nlags`
/// (`< n`, else `LagTooLarge`). The p-value is statsmodels'
/// piecewise-linear interpolation of the statistic in the
/// Kwiatkowski et al. (1992) Table 1 critical values
/// (`"c"`: `[0.347, 0.463, 0.574, 0.739]`,
/// `"ct"`: `[0.119, 0.146, 0.176, 0.216]` at
/// `[10%, 5%, 2.5%, 1%]`), clamped to `[0.01, 0.10]` outside the
/// table — statsmodels warns there and reports the boundary value;
/// this contract returns the same boundary value as a finite output.
///
/// Errors (never NaN): a constant series (or an exactly affine
/// series under `"ct"` — constant first differences — whose trend
/// residuals vanish) is `ZeroVariance`; a
/// non-positive long-run-variance estimate is `ZeroVariance` at
/// exactly zero and `NonFiniteResult` below (the Bartlett estimator
/// is mathematically non-negative, so a negative value is a rounding
/// artefact at degenerate scale) — statsmodels returns NaN/negative
/// statistics there.
///
/// Work: autocovariance pair visits ([`MAX_KPSS_PAIR_VISITS`]) are
/// charged as `sum_{i=1..covlags} (n-i)` for the automatic-lag scan
/// plus `sum_{i=1..L} (n-i)` for the sigma estimator, each checked
/// (`TooMuchWork`, operation `kpss_test_series`) before its loop.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive KPSS pipeline (residuals, lag selection, eta/sigma statistic, table interpolation) over shared locals; the steps are not reused separately"
)]
#[allow(
    clippy::float_cmp,
    reason = "exact equality: an exactly affine series is one whose first differences are bit-identical; an epsilon margin would misclassify near-linear series"
)]
pub(crate) fn compute_kpss_test(
    timestamps_ms: &[i64],
    values: &[f64],
    regression: &str,
    nlags_mode: &str,
    nlags: u32,
) -> Result<KpssResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let regression = parse_kpss_regression(regression)?;
    let mode = parse_kpss_lags_mode(nlags_mode)?;
    let n = values.len();
    let lags_explicit = usize::try_from(nlags).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if mode == KpssLagsMode::Explicit && lags_explicit >= n {
        return Err(SeriesError::LagTooLarge {
            max_lag: nlags,
            max_allowed: i64::try_from(n - 1).map_err(|_| SeriesError::ArithmeticOverflow)?,
        });
    }
    // Residuals on the centred/scaled copy (constant -> ZeroVariance).
    let centred = centred_scaled_values(values)?;
    let residuals: Vec<f64> = match regression {
        KpssRegression::Level => centred,
        KpssRegression::Trend => {
            // An exactly affine series (constant first differences)
            // has identically zero trend residuals in exact
            // arithmetic; detect it directly instead of relying on
            // rounding-level residuals from the closed-form fit.
            let first_diff = values[1] - values[0];
            let exactly_affine = first_diff.is_finite()
                && values.windows(2).all(
                    |pair| matches!(pair, [previous, current] if current - previous == first_diff),
                );
            if exactly_affine {
                return Err(SeriesError::ZeroVariance);
            }
            // OLS of the centred series on [1, t], t = 1..=n, in
            // centred coordinates: slope = sum(u*y)/sum(u^2) with
            // u_t = t - (n+1)/2; the intercept vanishes because both
            // sides are centred. n >= 2 here (a single sample is
            // constant, rejected above), so sum(u^2) > 0.
            #[allow(
                clippy::cast_precision_loss,
                reason = "counts of an in-memory slice are far below 2^53, so f64 is exact here"
            )]
            let (n_f, half) = (n as f64, f64::midpoint(n as f64, 1.0));
            let u_sq_sum = finite_checked(n_f * (n_f * n_f - 1.0) / 12.0)?;
            let mut slope_num = 0.0_f64;
            for (index, &y) in centred.iter().enumerate() {
                #[allow(clippy::cast_precision_loss, reason = "sample index is far below 2^53")]
                let u = (index as f64 + 1.0) - half;
                slope_num += u * y;
            }
            if u_sq_sum == 0.0 {
                return Err(SeriesError::ZeroDivisor);
            }
            let slope = finite_checked(slope_num / u_sq_sum)?;
            let mut out = Vec::with_capacity(n);
            for (index, &y) in centred.iter().enumerate() {
                #[allow(clippy::cast_precision_loss, reason = "sample index is far below 2^53")]
                let u = (index as f64 + 1.0) - half;
                out.push(finite_checked(y - slope * u)?);
            }
            out
        }
    };
    // Resolve the truncation lag.
    let lags: usize = match mode {
        KpssLagsMode::Explicit => lags_explicit,
        KpssLagsMode::Legacy => {
            #[allow(
                clippy::cast_precision_loss,
                reason = "n is a slice-derived count far below 2^53"
            )]
            let raw = (12.0 * (n as f64 / 100.0).powf(0.25)).ceil();
            if !raw.is_finite() || raw < 0.0 {
                return Err(SeriesError::NonFiniteResult);
            }
            #[allow(
                clippy::cast_possible_truncation,
                reason = "raw is a finite non-negative f64; the min with n - 1 below bounds the cast"
            )]
            let legacy = (raw as usize).min(n - 1);
            legacy
        }
        KpssLagsMode::Auto => {
            #[allow(
                clippy::cast_precision_loss,
                reason = "n is a slice-derived count far below 2^53"
            )]
            let covlags_f = (n as f64).powf(2.0 / 9.0);
            if !covlags_f.is_finite() || covlags_f < 0.0 {
                return Err(SeriesError::NonFiniteResult);
            }
            #[allow(
                clippy::cast_possible_truncation,
                reason = "covlags_f <= n^(2/9) for every in-memory n here, so the cast cannot overflow usize on any supported target"
            )]
            let covlags = covlags_f as usize;
            // Pair-visit charge: sum_{i=1..covlags} (n-i).
            let mut visits: u128 = 0;
            for i in 1..=covlags {
                visits += (n - i) as u128;
            }
            checked_work("kpss_test_series", visits, MAX_KPSS_PAIR_VISITS)?;
            #[allow(
                clippy::cast_precision_loss,
                reason = "n is a slice-derived count far below 2^53"
            )]
            let n_f = n as f64;
            // s0/s1 in autocovariance units (gamma_i = dot_i / n);
            // statsmodels forms 2*dot_i/n directly, the same value.
            let mut s0 = finite_checked(residual_dot(&residuals, 0)? / n_f)?;
            let mut s1 = 0.0_f64;
            for i in 1..=covlags {
                #[allow(clippy::cast_precision_loss, reason = "lag count is far below 2^53")]
                let i_f = i as f64;
                let term = finite_checked(2.0 * residual_dot(&residuals, i)? / n_f)?;
                s0 = finite_checked(s0 + term)?;
                s1 = finite_checked(s1 + i_f * term)?;
            }
            if s0 == 0.0 {
                return Err(SeriesError::ZeroVariance);
            }
            let ratio = finite_checked(s1 / s0)?;
            let gamma_hat = finite_checked(1.1447 * (ratio * ratio).powf(1.0 / 3.0))?;
            let raw = finite_checked(gamma_hat * n_f.powf(1.0 / 3.0))?;
            if !raw.is_finite() || raw < 0.0 {
                return Err(SeriesError::NonFiniteResult);
            }
            #[allow(
                clippy::cast_possible_truncation,
                reason = "raw is finite and >= 0; the min with n - 1 below bounds the cast (statsmodels truncates, then caps)"
            )]
            let auto = (raw as usize).min(n - 1);
            auto
        }
    };
    // Sigma estimator (Bartlett/Newey-West) at the resolved lag.
    let mut sigma_visits: u128 = 0;
    for i in 1..=lags {
        sigma_visits += (n - i) as u128;
    }
    checked_work("kpss_test_series", sigma_visits, MAX_KPSS_PAIR_VISITS)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "counts of an in-memory slice are far below 2^53"
    )]
    let n_f = n as f64;
    let mut s_hat = finite_checked(residual_dot(&residuals, 0)?)?;
    for i in 1..=lags {
        #[allow(clippy::cast_precision_loss, reason = "lag count is far below 2^53")]
        let weight = 1.0 - (i as f64) / (lags as f64 + 1.0);
        let term = finite_checked(2.0 * weight * residual_dot(&residuals, i)?)?;
        s_hat = finite_checked(s_hat + term)?;
    }
    s_hat = finite_checked(s_hat / n_f)?;
    if s_hat == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    if s_hat < 0.0 {
        return Err(SeriesError::NonFiniteResult);
    }
    // eta = sum(cumsum(r)^2) / n^2.
    let mut cumsum = 0.0_f64;
    let mut eta_num = 0.0_f64;
    for &r in &residuals {
        cumsum = finite_checked(cumsum + r)?;
        eta_num = finite_checked(eta_num + cumsum * cumsum)?;
    }
    let eta = finite_checked(eta_num / (n_f * n_f))?;
    let statistic = finite_checked(eta / s_hat)?;
    let critical_values: [f64; 4] = match regression {
        KpssRegression::Level => [0.347, 0.463, 0.574, 0.739],
        KpssRegression::Trend => [0.119, 0.146, 0.176, 0.216],
    };
    let p_values: [f64; 4] = [0.10, 0.05, 0.025, 0.01];
    let p_value = kpss_p_value(statistic, &critical_values, &p_values)?;
    Ok(KpssResult {
        statistic,
        p_value,
        lags,
        critical_values,
    })
}

/// `sum_t r_t * r_{t+lag}` over a residual slice (`lag < n`; the
/// `lag == 0` sum is the energy), finite-checked.
fn residual_dot(residuals: &[f64], lag: usize) -> Result<f64, SeriesError> {
    let mut sum = 0.0_f64;
    for index in 0..(residuals.len() - lag) {
        sum += residuals[index] * residuals[index + lag];
        if !sum.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
    }
    Ok(sum)
}

/// KPSS p-value by statsmodels' `numpy.interp` over the Table 1
/// knots: linear between bracketing critical values, clamped to
/// the end p-values outside the table.
fn kpss_p_value(
    statistic: f64,
    critical: &[f64; 4],
    p_values: &[f64; 4],
) -> Result<f64, SeriesError> {
    if statistic <= critical[0] {
        return Ok(p_values[0]);
    }
    if statistic >= critical[3] {
        return Ok(p_values[3]);
    }
    for index in 0..3 {
        let (lo, hi) = (critical[index], critical[index + 1]);
        let (plo, phi) = (p_values[index], p_values[index + 1]);
        if statistic <= hi {
            let fraction = finite_checked((statistic - lo) / (hi - lo))?;
            let interpolated = finite_checked(plo + fraction * (phi - plo))?;
            return finite_checked(interpolated.clamp(0.0, 1.0));
        }
    }
    Ok(p_values[3])
}

/// Phillips-Perron result computed internally; never exposed as a
/// struct.
///
/// `critical_values` is in the documented output order
/// `[10%, 5%, 2.5%, 1%]`; `lags` is the resolved Newey-West
/// truncation lag.
#[derive(Debug, PartialEq)]
pub(crate) struct PpResult {
    pub(crate) statistic: f64,
    /// arch's Z-alpha (`test_type="rho"`) correction. The contract
    /// exposes only Z-tau (arch's default), but both corrections are
    /// implemented from the same components and the native test
    /// verifies this one against arch's rho statistic too.
    #[allow(
        dead_code,
        reason = "Z-alpha is computed and tested against arch's test_type=\"rho\" but the documented flat output has no slot for it"
    )]
    pub(crate) alpha_statistic: f64,
    pub(crate) p_value: f64,
    pub(crate) lags: usize,
    pub(crate) critical_values: [f64; 4],
}

/// Phillips-Perron unit-root test (arch `PhillipsPerron`, default
/// `test_type="tau"`): the null is a unit root. The test regression is
/// `y_t` on `[y_{t-1}, 1]` (`"c"`) or `[y_{t-1}, 1, t]` (`"ct"`),
/// `t = 1..=n-1`, fit on the mean-centred series (arch centres because
/// the statistic is level-invariant under a constant; the span is
/// unchanged, so the residuals are the same as the uncentred fit).
///
/// With `rho` the level coefficient, `sigma` its OLS standard error,
/// `u` the residuals (`m = n - 1` of them, `k = 2`/`3` regressors),
/// `s2 = sum u^2 / (m - k)`, `gamma0 = sum u^2 / m`, and the
/// Newey-West/Bartlett long-run variance at truncation lag `L`
/// `lam2 = (sum u^2 + 2 * sum_{i=1..L} (1 - i/(L+1)) * sum_t u_t u_{t-i}) / m`,
/// the reported Z-tau statistic is arch's correction
/// `sqrt(gamma0/lam2) * ((rho - 1)/sigma) - 0.5 * ((lam2 - gamma0)/sqrt(lam2)) * (m * sigma / sqrt(s2))`
/// (the Z-alpha form `m * (rho - 1) - 0.5 * (m^2 * sigma^2 / s2) * (lam2 - gamma0)`
/// shares the same components; arch's default tau surface is the one
/// exposed here). The p-value and critical values are arch's `MacKinnon`
/// ADF-t response surfaces at `m` observations.
///
/// Truncation lag: `"legacy"` is arch's default
/// `ceil(12 * (n/100)^(1/4))` (Schwert 1989), capped at `n - 1`;
/// `"explicit"` takes the caller's `lags` (`< n`, else `LagTooLarge`);
/// `"auto"`/`""` is the data-dependent Andrews (1991)/Newey-West (1994)
/// Bartlett bandwidth on the regression residuals (arch
/// `auto_bandwidth`), truncated to an integer and capped at `n - 1`.
///
/// Errors (never NaN): a constant series is `ZeroVariance`, as is an
/// exactly affine series under `"ct"` (constant first differences:
/// the trend regression fits exactly); a zero residual variance or
/// zero standard error is `ZeroResidualVariance`, a zero long-run
/// variance `ZeroVariance`, and a negative one (rounding-degenerate:
/// the estimator is mathematically non-negative) `NonFiniteResult`
/// (arch raises `InfeasibleTestException` for the first group and
/// reports NaN statistics for the degenerate ones).
///
/// Work: Newey-West pair visits are charged as
/// `sum_{i=0..n_init} (m-i)` for the automatic-bandwidth scan plus
/// `sum_{i=1..L} (m-i)` for the estimator, each checked
/// (`TooMuchWork`, operation `phillips_perron_series`) before its
/// loop ([`MAX_PP_PAIR_VISITS`]).
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive Phillips-Perron pipeline (centred regression, lag resolution, Newey-West correction, MacKinnon surface) over shared locals; the steps are not reused separately"
)]
#[allow(
    clippy::float_cmp,
    reason = "exact equality: an exactly affine series is one whose first differences are bit-identical, and the degenerate variance guards are exact zero/negative tests; an epsilon margin would misclassify near-degenerate inputs"
)]
pub(crate) fn compute_phillips_perron(
    timestamps_ms: &[i64],
    values: &[f64],
    regression: &str,
    lags_mode: &str,
    lags: u32,
) -> Result<PpResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let regression = parse_pp_regression(regression)?;
    let mode = parse_pp_lags_mode(lags_mode)?;
    let n = values.len();
    let lags_explicit = usize::try_from(lags).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if mode == PpLagsMode::Explicit && lags_explicit >= n {
        return Err(SeriesError::LagTooLarge {
            max_lag: lags,
            max_allowed: i64::try_from(n - 1).map_err(|_| SeriesError::ArithmeticOverflow)?,
        });
    }
    // Constant series: no variation (arch raises InfeasibleTestException).
    #[allow(
        clippy::float_cmp,
        reason = "exact equality: a series is constant iff min and max are the identical value; an epsilon margin would misclassify near-constant series"
    )]
    if min_value(values)? == max_value(values)? {
        return Err(SeriesError::ZeroVariance);
    }
    // Exactly affine series under "ct": the trend regression fits
    // exactly (arch raises for the exact fit; here the documented
    // ZeroVariance, as for KPSS). Bit-identical first differences, the
    // same exactness rule KPSS uses.
    if regression == PpRegression::Trend {
        let first_diff = values[1] - values[0];
        let exactly_affine = first_diff.is_finite()
            && values.windows(2).all(
                |pair| matches!(pair, [previous, current] if current - previous == first_diff),
            );
        if exactly_affine {
            return Err(SeriesError::ZeroVariance);
        }
    }
    let nobs = n - 1;
    let parameters = 1 + regression.deterministic_count();
    if nobs <= parameters {
        return Err(SeriesError::InsufficientObservations {
            observations: nobs,
            parameters,
        });
    }
    // Mean-centred series (arch centres for a constant/trend regression;
    // the residual span is unchanged, the arithmetic is better behaved).
    let mean = mean_from_sum(finite_sum(values)?, n)?;
    let centred: Vec<f64> = values
        .iter()
        .map(|&value| finite_checked(value - mean))
        .collect::<Result<Vec<f64>, SeriesError>>()?;
    // Regression design [y_{t-1}, 1, (t)] | y_t over rows t = 1..n,
    // trend variable 1-based within the regression sample
    // (statsmodels/arch `add_trend`).
    let stride = parameters + 1;
    let mut augmented = vec![0.0_f64; nobs * stride];
    for row in 0..nobs {
        let base = row * stride;
        augmented[base] = centred[row];
        augmented[base + 1] = 1.0;
        #[allow(
            clippy::cast_precision_loss,
            reason = "regression row index is far below 2^53"
        )]
        let trend = (row + 1) as f64;
        if regression == PpRegression::Trend {
            augmented[base + 2] = trend;
        }
        augmented[base + parameters] = centred[row + 1];
        for entry in &augmented[base..=base + parameters] {
            if !entry.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
        }
    }
    let (beta, ssr, xtx_inv_diag) = least_squares_qr(&mut augmented, nobs, parameters, true)?;
    let rho = *beta.first().ok_or(SeriesError::ArithmeticOverflow)?;
    let inv00 = *xtx_inv_diag
        .first()
        .ok_or(SeriesError::ArithmeticOverflow)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "regression sample size is far below 2^53"
    )]
    let nobs_f = nobs as f64;
    let dof = nobs - parameters;
    #[allow(
        clippy::cast_precision_loss,
        reason = "degrees of freedom is far below 2^53"
    )]
    let s2 = finite_checked(ssr / dof as f64)?;
    if s2 == 0.0 {
        return Err(SeriesError::ZeroResidualVariance);
    }
    let sigma2 = finite_checked(s2 * inv00)?;
    let sigma = finite_checked(sigma2.sqrt())?;
    if sigma == 0.0 {
        return Err(SeriesError::ZeroResidualVariance);
    }
    let gamma0 = finite_checked(ssr / nobs_f)?;
    // Residuals of the test regression (for the bandwidth scan and the
    // Newey-West dot products).
    let mut residuals = Vec::with_capacity(nobs);
    for row in 0..nobs {
        let mut fitted = beta[0] * centred[row] + beta[1];
        if regression == PpRegression::Trend {
            #[allow(
                clippy::cast_precision_loss,
                reason = "regression row index is far below 2^53"
            )]
            let trend = (row + 1) as f64;
            fitted += beta[2] * trend;
        }
        residuals.push(finite_checked(centred[row + 1] - fitted)?);
    }
    // Resolve the truncation lag.
    let lags: usize = match mode {
        PpLagsMode::Explicit => lags_explicit,
        PpLagsMode::Legacy => {
            #[allow(
                clippy::cast_precision_loss,
                reason = "n is a slice-derived count far below 2^53"
            )]
            let raw = (12.0 * (n as f64 / 100.0).powf(0.25)).ceil();
            if !raw.is_finite() || raw < 0.0 {
                return Err(SeriesError::NonFiniteResult);
            }
            #[allow(
                clippy::cast_possible_truncation,
                reason = "raw is a finite non-negative f64; the min with n - 1 below bounds the cast"
            )]
            let legacy = (raw as usize).min(n - 1);
            legacy
        }
        PpLagsMode::Auto => pp_automatic_lag(&residuals)?,
    };
    // Newey-West/Bartlett long-run variance at the resolved lag.
    let mut sigma_visits: u128 = 0;
    for i in 1..=lags {
        sigma_visits += (nobs - i) as u128;
    }
    checked_work("phillips_perron_series", sigma_visits, MAX_PP_PAIR_VISITS)?;
    let mut lam2 = ssr;
    for i in 1..=lags {
        #[allow(clippy::cast_precision_loss, reason = "lag count is far below 2^53")]
        let weight = 1.0 - (i as f64) / (lags as f64 + 1.0);
        let term = finite_checked(2.0 * weight * residual_dot(&residuals, i)?)?;
        lam2 = finite_checked(lam2 + term)?;
    }
    lam2 = finite_checked(lam2 / nobs_f)?;
    if lam2 == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    if lam2 < 0.0 {
        return Err(SeriesError::NonFiniteResult);
    }
    let lam = lam2.sqrt();
    let s = s2.sqrt();
    // arch's Z-tau: sqrt(gamma0/lam2) * ((rho-1)/sigma)
    //   - 0.5 * ((lam2-gamma0)/lam) * (nobs * sigma / s).
    let first = finite_checked((gamma0 / lam2).sqrt() * ((rho - 1.0) / sigma))?;
    let second =
        finite_checked(0.5 * ((lam2 - gamma0) / lam) * (finite_checked(nobs_f * sigma)? / s))?;
    let statistic = finite_checked(first - second)?;
    // arch's Z-alpha (test_type="rho"): n*(rho-1)
    //   - 0.5 * (n^2 * sigma^2 / s2) * (lam2 - gamma0).
    let alpha_statistic = finite_checked(
        nobs_f * (rho - 1.0) - 0.5 * (nobs_f * nobs_f * sigma2 / s2) * (lam2 - gamma0),
    )?;
    let p_value = finite_checked(pp_mackinnon_p_value(statistic, regression))?;
    let critical = pp_mackinnon_critical_values(nobs, regression)?;
    let critical_2p5pct = pp_mackinnon_critical_2p5(nobs, regression)?;
    Ok(PpResult {
        statistic,
        alpha_statistic,
        p_value,
        lags,
        critical_values: [critical[2], critical[1], critical_2p5pct, critical[0]],
    })
}

/// Data-dependent Newey-West truncation lag for one PP call: arch's
/// `auto_bandwidth(residuals, kernel="ba")` Bartlett plug-in
/// (Andrews 1991; Newey-West 1994), truncated to an integer and capped
/// at `n - 1` (`residuals.len()` here). With `m` residuals and
/// `n_init = int(4 * (m/100)^(2/9))`, the autocovariances
/// `sig_i = sum_t u_t u_{t-i}` (`i = 0..=n_init`) give
/// `s0 = sig_0 + 2 * sum sig_i`, `s1 = 2 * sum i * sig_i`,
/// `gamma = 1.1447 * ((s1/s0)^2)^(1/3)` and
/// `bandwidth = gamma * m^(1/3)`. Work: the scan's
/// `sum_{i=0..n_init} (m-i)` pair visits are checked
/// ([`MAX_PP_PAIR_VISITS`]) before any product is formed.
#[allow(
    clippy::float_cmp,
    reason = "exact equality: s0 == 0 is the degenerate zero-spectrum guard, mirrored from the reference"
)]
fn pp_automatic_lag(residuals: &[f64]) -> Result<usize, SeriesError> {
    let m = residuals.len();
    #[allow(
        clippy::cast_precision_loss,
        reason = "residual count is far below 2^53"
    )]
    let m_f = m as f64;
    let n_init_f = 4.0 * (m_f / 100.0).powf(2.0 / 9.0);
    if !n_init_f.is_finite() || n_init_f < 0.0 {
        return Err(SeriesError::NonFiniteResult);
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "n_init_f is finite and non-negative; it is far below usize::MAX for any in-memory slice"
    )]
    let n_init = n_init_f as usize;
    let mut visits: u128 = 0;
    for i in 0..=n_init {
        visits += (m - i) as u128;
    }
    checked_work("phillips_perron_series", visits, MAX_PP_PAIR_VISITS)?;
    let mut sig = Vec::with_capacity(n_init + 1);
    for i in 0..=n_init {
        sig.push(residual_dot(residuals, i)?);
    }
    let mut tail_sum = 0.0_f64;
    for &value in &sig[1..] {
        tail_sum = finite_checked(tail_sum + value)?;
    }
    let s0 = finite_checked(sig[0] + 2.0 * tail_sum)?;
    if s0 == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    let mut s1 = 0.0_f64;
    for (index, &value) in sig[1..].iter().enumerate() {
        #[allow(clippy::cast_precision_loss, reason = "lag count is far below 2^53")]
        let weight = (index + 1) as f64;
        s1 = finite_checked(s1 + weight * value)?;
    }
    let s1 = finite_checked(2.0 * s1)?;
    let ratio = finite_checked(s1 / s0)?;
    let gamma = finite_checked(1.1447 * ((ratio * ratio).powf(1.0 / 3.0)))?;
    let bandwidth = finite_checked(gamma * m_f.powf(1.0 / 3.0))?;
    if !bandwidth.is_finite() || bandwidth < 0.0 {
        return Err(SeriesError::NonFiniteResult);
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "bandwidth is finite and non-negative; the min with m below bounds the cast"
    )]
    let lag = (bandwidth as usize).min(m);
    Ok(lag)
}

/// Classical seasonal decomposition (statsmodels `seasonal_decompose`
/// defaults: centred two-sided moving-average trend), additive or
/// multiplicative: the default-preserving entry point. Prefer
/// [`compute_seasonal_decomposition_options`] for the one-sided
/// filter, trend extrapolation, and inferred period; this wrapper
/// keeps the historical call (centred filter, no extrapolation,
/// explicit period) byte-identical.
#[cfg(test)]
pub(crate) fn compute_seasonal_decomposition(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    model: &str,
) -> Result<SeasonalDecomposition, SeriesError> {
    compute_seasonal_decomposition_options(timestamps_ms, values, period, model, true, "0", "UTC")
}

/// Classical seasonal decomposition under the explicit options
/// (statsmodels `seasonal_decompose(x, model, period, two_sided,
/// extrapolate_trend)` plus period inference from the §10.4
/// frequency): additive or multiplicative.
///
/// Trend filter: the moving-average weights are statsmodels'
/// (`period + 1` weights with halved ends for even periods,
/// `period` unit weights for odd ones; symmetric, so orientation is
/// immaterial). `two_sided = true` (the default) centres the filter:
/// trend is defined at indices `filter_len/2 .. n-filter_len/2`.
/// `two_sided = false` uses the past-only (one-sided) filter: trend
/// is defined at indices `filter_len-1 .. n-1` (window
/// `[t-filter_len+1, t]`), so only the leading edge is undefined.
///
/// Extrapolation (`extrapolate_trend`): `""`/`"0"` (the default)
/// keeps the historical omission of the undefined edges.
/// A positive count `k` extrapolates each omitted edge by the
/// least-squares line through the `k + 1` closest defined trend
/// points (statsmodels `_extrapolate_trend(trend, k + 1)`, including
/// its asymmetric ranges: the front segment is
/// `[front, min(front+npoints, back))` and the back segment is
/// `[max(front, back-npoints), back)` in slice terms, i.e. the back
/// fit excludes the last defined point itself);
/// `"period"` (and the deprecated statsmodels-0.15 `"freq"` alias,
/// which 0.15 maps to `"period"`) uses `period` closest points.
/// With extrapolation the trend/resid are full-length
/// (`trend_start_index = 0`) and the seasonal phase means are taken
/// over the full detrended series, exactly as statsmodels computes
/// them after filling the trend. A one-point segment (only possible
/// when the defined trend holds two points) uses statsmodels'
/// minimum-norm `lstsq` line for a single `(index, value)` point.
///
/// Period inference: `period = 0` resolves the period from the
/// inferred frequency of the timestamp axis in `zone`
/// ([`crate::calendar::compute_inferred_period`], the statsmodels
/// `freq_to_period` table over the §10.4 lattice patterns), instead
/// of a caller-supplied count. `zone` is always validated/parsed
/// but only consulted when `period = 0`. An inferred period of 1
/// (yearly axes such as sunspots) then fails the same
/// `period >= 2` domain as an explicit period 1 — a documented
/// deviation from statsmodels, which decomposes trivially at
/// period 1.
///
/// Seasonal indices are per-phase means of the detrended series
/// over the trend-defined (or extrapolated full) indices, centred
/// (additive: subtract the phase mean; multiplicative: divide by
/// it), tiled to full length. At least two full cycles must be
/// present; multiplicative requires strictly positive values, and a
/// zero extrapolated trend under the multiplicative model is a
/// `ZeroDivisor` error.
///
/// Work: the trend filter costs `trend_count * filter_len` weighted
/// visits for the mode in use (`trend_count = n - filter_len + 1`
/// two-sided, `n - filter_len + 1` one-sided as well — both count
/// the defined windows); above `MAX_SEASONAL_FILTER_VISITS` the call
/// is rejected with `TooMuchWork` before the trend loop.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive decomposition (period resolution, trend filter, extrapolation, seasonal tiling, residuals) over the shared trend window; the steps are not reused separately"
)]
pub(crate) fn compute_seasonal_decomposition_options(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    model: &str,
    two_sided: bool,
    extrapolate_trend: &str,
    zone: &str,
) -> Result<SeasonalDecomposition, SeriesError> {
    compute_seasonal_decomposition_charged(
        "seasonal_decompose_series",
        timestamps_ms,
        values,
        period,
        model,
        two_sided,
        extrapolate_trend,
        zone,
    )
}

/// [`compute_seasonal_decomposition_options`] with the work-budget
/// error charged to `operation`: the Theta forecast reuses the classical
/// decomposition but must report its own export name when the filter
/// budget is exceeded (§10.3).
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the decomposition options plus the charging export name; a test-only budget path needs the same shape"
)]
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive decomposition (period resolution, trend filter, extrapolation, seasonal tiling, residuals) over the shared trend window; the steps are not reused separately"
)]
pub(crate) fn compute_seasonal_decomposition_charged(
    operation: &'static str,
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    model: &str,
    two_sided: bool,
    extrapolate_trend: &str,
    zone: &str,
) -> Result<SeasonalDecomposition, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let model = parse_seasonal_model(model)?;
    let extrapolate = parse_extrapolate_trend(extrapolate_trend)?;
    // The zone string is validated whenever inference could need it;
    // parse_zone runs here so an unknown zone errors even with an
    // explicit period (the caller's stated zone must be supported).
    let zone_parsed = crate::calendar::parse_zone(zone)?;
    let _ = zone_parsed;
    let n = values.len();
    let period = if period == 0 {
        crate::calendar::compute_inferred_period(timestamps_ms, zone)?
    } else {
        period
    };
    if period < 2 || (n as u128) < 2 * u128::from(period) {
        return Err(SeriesError::InvalidPeriod {
            period,
            observations: n,
        });
    }
    let period_usize = usize::try_from(period).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if model == SeasonalModel::Multiplicative {
        for (index, &value) in values.iter().enumerate() {
            if value <= 0.0 {
                return Err(SeriesError::NonPositiveValue { index });
            }
        }
    }
    // Moving-average filter: period+1 weights with halved ends for
    // even periods, period unit weights for odd periods.
    let even = period_usize % 2 == 0;
    let filter_len = if even { period_usize + 1 } else { period_usize };
    // Defined-trend window: centred filters start at filter_len/2;
    // the one-sided (past-only) filter first defines a full window
    // ending at t = filter_len - 1. Both define n - filter_len + 1
    // trend values.
    let trend_start = if two_sided {
        filter_len / 2
    } else {
        filter_len - 1
    };
    let trend_count = n - filter_len + 1;
    checked_work(
        operation,
        trend_count as u128 * filter_len as u128,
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
    let mut defined_trend = Vec::with_capacity(trend_count);
    for start in trend_start..(trend_start + trend_count) {
        let window_start = start - trend_start;
        let mut sum = 0.0_f64;
        for (offset, &weight) in weights.iter().enumerate() {
            sum += weight * values[window_start + offset];
        }
        defined_trend.push(finite_checked(sum)?);
    }
    // Full-length trend when extrapolating (statsmodels fills the
    // NaN edges before detrending/seasonal means); otherwise the
    // defined segment only, starting at trend_start.
    let (trend, out_start) = match extrapolate {
        ExtrapolateTrend::None => (defined_trend, trend_start),
        ExtrapolateTrend::Count(count) => {
            let npoints = usize::try_from(count)
                .map_err(|_| SeriesError::ArithmeticOverflow)?
                .checked_add(1)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            (
                extrapolated_trend(&defined_trend, trend_start, n, npoints)?,
                0,
            )
        }
        ExtrapolateTrend::Period => (
            extrapolated_trend(&defined_trend, trend_start, n, period_usize)?,
            0,
        ),
    };
    // Per-phase means of the detrended series over the indices the
    // trend covers (defined segment, or the full series when
    // extrapolated).
    let mut phase_sums = vec![0.0_f64; period_usize];
    let mut phase_counts = vec![0_usize; period_usize];
    for (offset, &trend_value) in trend.iter().enumerate() {
        let index = out_start + offset;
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
    let mut resid = Vec::with_capacity(trend.len());
    for (offset, &trend_value) in trend.iter().enumerate() {
        let index = out_start + offset;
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
        trend_start_index: out_start,
    })
}

/// Statsmodels `_extrapolate_trend`: fill the full-length trend by
/// least-squares lines fitted on the closest defined points at each
/// edge. `defined` covers absolute indices
/// `front ..= back` (`back = front + defined.len() - 1`); the front
/// segment is `[front, min(front + npoints, back))` and the back
/// segment is `[max(front, back - npoints), back)` (slice ranges,
/// replicating statsmodels including its exclusion of `back`
/// itself from the back fit). Segment fits use absolute-index
/// coordinates; a one-point segment uses the minimum-norm `lstsq`
/// line through that point (`y = y0 * (x0*x + 1) / (x0^2 + 1)`),
/// matching `numpy.linalg.lstsq` on the underdetermined system.
fn extrapolated_trend(
    defined: &[f64],
    front: usize,
    n: usize,
    npoints: usize,
) -> Result<Vec<f64>, SeriesError> {
    let back = front + defined.len() - 1;
    let mut trend = vec![0.0_f64; n];
    for (offset, &value) in defined.iter().enumerate() {
        trend[front + offset] = value;
    }
    let front_last = (front + npoints).min(back);
    let front_segment = &defined[..front_last - front];
    if front > 0 && front_segment.is_empty() {
        return Err(SeriesError::ZeroDivisor);
    }
    if front > 0 {
        let (slope, intercept) = segment_line(front_segment, front)?;
        for (index, slot) in trend.iter_mut().enumerate().take(front) {
            #[allow(clippy::cast_precision_loss, reason = "index is far below 2^53")]
            let x = index as f64;
            *slot = finite_checked(slope * x + intercept)?;
        }
    }
    let back_first = back.saturating_sub(npoints).max(front);
    let back_segment = &defined[back_first - front..back - front];
    if back + 1 < n && back_segment.is_empty() {
        return Err(SeriesError::ZeroDivisor);
    }
    if back + 1 < n {
        let (slope, intercept) = segment_line(back_segment, back_first)?;
        for (index, slot) in trend
            .iter_mut()
            .enumerate()
            .skip(back + 1)
            .take(n - back - 1)
        {
            #[allow(clippy::cast_precision_loss, reason = "index is far below 2^53")]
            let x = index as f64;
            *slot = finite_checked(slope * x + intercept)?;
        }
    }
    Ok(trend)
}

/// Least-squares line `(slope, intercept)` in absolute-index
/// coordinates for one trend segment starting at absolute index
/// `start_x`. One point: minimum-norm line (see
/// [`extrapolated_trend`]).
fn segment_line(segment: &[f64], start_x: usize) -> Result<(f64, f64), SeriesError> {
    #[allow(
        clippy::cast_precision_loss,
        reason = "segment indices are far below 2^53"
    )]
    let (start_f, count_f) = (start_x as f64, segment.len() as f64);
    if segment.len() == 1 {
        let y0 = *segment.first().ok_or(SeriesError::ArithmeticOverflow)?;
        let denom = finite_checked(start_f * start_f + 1.0)?;
        if denom == 0.0 {
            return Err(SeriesError::ZeroDivisor);
        }
        let slope = finite_checked(y0 * start_f / denom)?;
        let intercept = finite_checked(y0 / denom)?;
        return Ok((slope, intercept));
    }
    let mean_x = finite_checked(start_f + (count_f - 1.0) / 2.0)?;
    let mean_y = finite_checked(segment.iter().sum::<f64>() / count_f)?;
    let (mut sxy, mut sxx) = (0.0_f64, 0.0_f64);
    for (offset, &y) in segment.iter().enumerate() {
        #[allow(
            clippy::cast_precision_loss,
            reason = "segment offset is far below 2^53"
        )]
        let dx = (start_x + offset) as f64 - mean_x;
        sxy = finite_checked(sxy + dx * (y - mean_y))?;
        sxx = finite_checked(sxx + dx * dx)?;
    }
    if sxx == 0.0 {
        return Err(SeriesError::ZeroDivisor);
    }
    let slope = finite_checked(sxy / sxx)?;
    let intercept = finite_checked(mean_y - slope * mean_x)?;
    Ok((slope, intercept))
}

/// STL (seasonal-trend decomposition using LOESS) result: full-length
/// seasonal, trend, and residual components, one value per input sample.
///
/// Unlike the classical [`SeasonalDecomposition`], every component is
/// defined at every index (STL's LOESS smoothers handle the edges), so
/// the flat export is exactly `[seasonal (n), trend (n), resid (n)]`.
#[derive(Debug, PartialEq)]
pub(crate) struct StlDecomposition {
    pub(crate) seasonal: Vec<f64>,
    pub(crate) trend: Vec<f64>,
    pub(crate) resid: Vec<f64>,
}

/// Resolved STL options (zero sentinels already replaced by their
/// statsmodels-compatible defaults).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StlOptions {
    /// Seasonal period in observations (statsmodels `np`), >= 2.
    pub(crate) period: u32,
    /// Seasonal smoother length (statsmodels `ns`), odd and >= 3;
    /// `0` selects the statsmodels default 7.
    pub(crate) seasonal: u32,
    /// Trend smoother length (statsmodels `nt`), odd, >= 3 and
    /// `> period`; `0` selects the statsmodels default
    /// `ceil(1.5 * period / (1 - 1.5 / seasonal))` rounded up to odd.
    pub(crate) trend: u32,
    /// Low-pass smoother length (statsmodels `nl`), odd, >= 3 and
    /// `> period`; `0` selects the smallest odd integer `> period`.
    pub(crate) low_pass: u32,
    /// Robust (outlier-downweighting) outer iterations.
    pub(crate) robust: bool,
    /// Inner iterations per pass; `0` selects 2 when `robust`, else 5.
    pub(crate) inner_iter: u32,
    /// Robust outer iterations; `0` selects 15 when `robust`, else 0
    /// (a single pass).
    pub(crate) outer_iter: u32,
}

/// Resolve one STL window: `0` means the statsmodels default, otherwise
/// the caller's value must be odd, >= 3, and (for trend/low-pass)
/// greater than the period.
fn resolve_stl_window(
    parameter: &'static str,
    window: u32,
    period: u32,
    default: u32,
    must_exceed_period: bool,
) -> Result<usize, SeriesError> {
    let resolved = if window == 0 { default } else { window };
    if resolved < 3 || resolved % 2 == 0 || (must_exceed_period && resolved <= period) {
        return Err(SeriesError::InvalidStlWindow {
            parameter,
            window: resolved,
            period,
        });
    }
    usize::try_from(resolved).map_err(|_| SeriesError::ArithmeticOverflow)
}

/// One STL LOESS fit at target position `xs` (1-based) over the window
/// `[nleft, nright]` (1-based, inclusive), writing the tricube (times
/// robustness) weights into `weights` and returning the fitted value.
///
/// This is a direct port of statsmodels' `_stl.pyx` `STL._est` (itself
/// the NETLIB STL `est`): local linear least squares by weighted
/// moments, with the `h9`/`h1` cutoff band and the degenerate
/// near-zero-spread guard (`sqrt(c) <= 0.001 * (n - 1)` keeps the plain
/// weighted mean). Returns NaN when the total weight is non-positive;
/// callers substitute the original value, exactly as statsmodels does.
#[allow(
    clippy::cast_precision_loss,
    clippy::too_many_arguments,
    reason = "indices and window lengths are far below 2^53; the arguments mirror the reference est() call"
)]
fn stl_est(
    series: &[f64],
    n: usize,
    window: usize,
    xs: isize,
    nleft: isize,
    nright: isize,
    weights: &mut [f64],
    userw: bool,
    robustness: &[f64],
) -> f64 {
    let span = n as f64 - 1.0;
    let mut bandwidth = (xs - nleft).max(nright - xs) as f64;
    if window > n {
        // The reference uses Python floor division on doubles
        // (`(len_ - n) // 2.0`), i.e. floor of the half-difference.
        bandwidth += ((window - n) / 2) as f64;
    }
    let near = 0.999 * bandwidth;
    let close = 0.001 * bandwidth;
    let start = (nleft - 1) as usize;
    let end = nright as usize;
    let mut weight_sum = 0.0_f64;
    for (j, weight) in weights.iter_mut().enumerate().take(end).skip(start) {
        *weight = 0.0;
        let distance = ((j as f64 + 1.0) - xs as f64).abs();
        if distance <= near {
            if distance <= close {
                *weight = 1.0;
            } else {
                *weight = (1.0 - (distance / bandwidth).powi(3)).powi(3);
            }
            if userw {
                *weight *= robustness[j];
            }
            weight_sum += *weight;
        }
    }
    if weight_sum <= 0.0 {
        return f64::NAN;
    }
    for weight in weights.iter_mut().take(end).skip(start) {
        *weight /= weight_sum;
    }
    if bandwidth > 0.0 {
        let mut mean = 0.0_f64;
        for (j, &weight) in weights.iter().enumerate().take(end).skip(start) {
            mean += weight * (j as f64 + 1.0);
        }
        let mut offset = xs as f64 - mean;
        let mut spread = 0.0_f64;
        for (j, &weight) in weights.iter().enumerate().take(end).skip(start) {
            let centred = j as f64 + 1.0 - mean;
            spread += weight * centred * centred;
        }
        if spread.sqrt() > 0.001 * span {
            offset /= spread;
            for (j, weight) in weights.iter_mut().enumerate().take(end).skip(start) {
                *weight *= offset * (j as f64 + 1.0 - mean) + 1.0;
            }
        }
    }
    let mut fitted = 0.0_f64;
    for (j, &weight) in weights.iter().enumerate().take(end).skip(start) {
        fitted += weight * series[j];
    }
    fitted
}

/// LOESS smooth with edge handling: statsmodels' `STL._ess` (NETLIB
/// `ess`) at jump 1 (the only jump this export uses).
///
/// `fitted` receives `n` values; `weights` is the scratch buffer for
/// [`stl_est`]. At the series edges the window is shifted inwards, and
/// a NaN fit falls back to the original value, exactly as the
/// reference does.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    reason = "indices and window lengths are far below 2^53 and 2^63"
)]
fn stl_ess(
    series: &[f64],
    n: usize,
    window: usize,
    userw: bool,
    robustness: &[f64],
    fitted: &mut [f64],
    weights: &mut [f64],
) {
    if n < 2 {
        fitted[0] = series[0];
        return;
    }
    if window >= n {
        let nleft = 1_isize;
        let nright = n as isize;
        for i in 0..n {
            fitted[i] = stl_est(
                series,
                n,
                window,
                i as isize + 1,
                nleft,
                nright,
                weights,
                userw,
                robustness,
            );
            if fitted[i].is_nan() {
                fitted[i] = series[i];
            }
        }
    } else {
        // (window + 2) / 2 without the overflow-prone midpoint form.
        let half = window / 2 + 1;
        let mut nleft = 1_isize;
        let mut nright = window as isize;
        for i in 0..n {
            if i + 1 > half && nright != n as isize {
                nleft += 1;
                nright += 1;
            }
            fitted[i] = stl_est(
                series,
                n,
                window,
                i as isize + 1,
                nleft,
                nright,
                weights,
                userw,
                robustness,
            );
            if fitted[i].is_nan() {
                fitted[i] = series[i];
            }
        }
    }
}

/// Centred moving average: statsmodels' `STL._ma` (NETLIB `ma`).
///
/// The sum is carried incrementally (`v += x[k] - x[m]`), not
/// recomputed, so the accumulation order (and therefore the rounding)
/// is identical to the reference.
#[allow(
    clippy::cast_precision_loss,
    reason = "the window length is far below 2^53"
)]
fn stl_ma(series: &[f64], window: usize, average: &mut [f64]) {
    let length = window as f64;
    let mut sum = 0.0_f64;
    for &value in &series[..window] {
        sum += value;
    }
    average[0] = sum / length;
    for (slot, (&next, &first)) in average
        .iter_mut()
        .skip(1)
        .zip(series[window..].iter().zip(series.iter()))
    {
        sum += next - first;
        *slot = sum / length;
    }
}

/// Low-pass filter of the raw seasonal component: statsmodels'
/// `STL._fts` (NETLIB `fts`): period moving average, then period
/// moving average again, then a 3-term moving average.
fn stl_fts(seasonal: &[f64], work0: &mut [f64], work2: &mut [f64], n: usize, period: usize) {
    let big_n = n + 2 * period;
    stl_ma(&seasonal[..big_n], period, work2);
    stl_ma(&work2[..big_n - period + 1], period, work0);
    stl_ma(&work0[..big_n - 2 * period + 2], 3, work2);
}

/// Seasonal smoothing by phase: statsmodels' `STL._ss` (NETLIB `ss`),
/// writing the extended raw seasonal series into `seasonal`
/// (`n + 2 * period` long) and using `work1`..`work3`/`weights` as
/// scratch.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::too_many_arguments,
    reason = "indices and window lengths are far below 2^53 and 2^63; the arguments mirror the reference ss() call's buffers"
)]
fn stl_ss(
    series: &[f64],
    n: usize,
    period: usize,
    window: usize,
    userw: bool,
    robustness: &[f64],
    seasonal: &mut [f64],
    work1: &mut [f64],
    work2: &mut [f64],
    work3: &mut [f64],
    weights: &mut [f64],
) {
    for phase in 0..period {
        let points = (n - (phase + 1)) / period + 1;
        for i in 0..points {
            work1[i] = series[i * period + phase];
        }
        if userw {
            for i in 0..points {
                work3[i] = robustness[i * period + phase];
            }
        }
        stl_ess(
            &work1[..points],
            points,
            window,
            userw,
            &work3[..points],
            &mut work2[1..=points],
            weights,
        );
        let nright = window.min(points) as isize;
        work2[0] = stl_est(
            &work1[..points],
            points,
            window,
            0,
            1,
            nright,
            weights,
            userw,
            &work3[..points],
        );
        if work2[0].is_nan() {
            work2[0] = work2[1];
        }
        let nleft = (points as isize - window as isize + 1).max(1);
        work2[points + 1] = stl_est(
            &work1[..points],
            points,
            window,
            points as isize + 1,
            nleft,
            points as isize,
            weights,
            userw,
            &work3[..points],
        );
        if work2[points + 1].is_nan() {
            work2[points + 1] = work2[points];
        }
        for m in 0..points + 2 {
            seasonal[m * period + phase] = work2[m];
        }
    }
}

/// Robustness weights from the current residual magnitudes:
/// statsmodels' `STL._rwts` (NETLIB `rwts`).
///
/// `cmad` is `3 * (upper median + lower median)` of `|y - fit|` (the
/// two order statistics at `n/2` and `n - n/2 - 1`, so `6 * median` in
/// both parity cases), then the bisquare weights use the 0.001/0.999
/// cutoffs. A zero `cmad` leaves every weight at 1.
fn stl_rwts(y: &[f64], fit: &[f64], rw: &mut [f64]) {
    let n = y.len();
    for i in 0..n {
        rw[i] = (y[i] - fit[i]).abs();
    }
    let mut sorted = rw.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid_upper = n / 2;
    let mid_lower = n - mid_upper - 1;
    let cmad = 3.0 * (sorted[mid_upper] + sorted[mid_lower]);
    if cmad == 0.0 {
        rw.fill(1.0);
        return;
    }
    let high = 0.999 * cmad;
    let low = 0.001 * cmad;
    for weight in rw.iter_mut() {
        let magnitude = *weight;
        *weight = if magnitude <= low {
            1.0
        } else if magnitude <= high {
            (1.0 - (magnitude / cmad).powi(2)).powi(2)
        } else {
            0.0
        };
    }
}

/// The five `n + 2 * period` scratch rows of statsmodels' STL workspace
/// (`_work[0..5]`, named `w0`..`w4` in reference order). Kept as named
/// fields so disjoint borrows can be split by the compiler exactly like
/// the Cython code's independent row views.
struct StlWorkspace {
    w0: Vec<f64>,
    w1: Vec<f64>,
    w2: Vec<f64>,
    w3: Vec<f64>,
    w4: Vec<f64>,
}

/// One STL pass: statsmodels' `STL._onestp` (NETLIB `onestp`) at jump 1
/// and degree 1 for every smoother.
///
/// `season`/`trend` are the running components and `rw` the robustness
/// weights; `work` holds the five scratch rows.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the reference call: series, three windows, iteration/weight flags, components and workspace"
)]
fn stl_onestp(
    y: &[f64],
    n: usize,
    period: usize,
    seasonal_window: usize,
    trend_window: usize,
    low_pass_window: usize,
    inner_iter: usize,
    use_rw: bool,
    rw: &mut [f64],
    season: &mut [f64],
    trend: &mut [f64],
    work: &mut StlWorkspace,
) {
    for _ in 0..inner_iter {
        for i in 0..n {
            work.w0[i] = y[i] - trend[i];
        }
        stl_ss(
            &work.w0,
            n,
            period,
            seasonal_window,
            use_rw,
            rw,
            &mut work.w1,
            &mut work.w2,
            &mut work.w3,
            &mut work.w4,
            season,
        );
        stl_fts(&work.w1, &mut work.w0, &mut work.w2, n, period);
        stl_ess(
            &work.w2[..n],
            n,
            low_pass_window,
            false,
            &work.w3,
            &mut work.w0,
            &mut work.w4,
        );
        for i in 0..n {
            season[i] = work.w1[period + i] - work.w0[i];
            work.w0[i] = y[i] - season[i];
        }
        stl_ess(
            &work.w0[..n],
            n,
            trend_window,
            use_rw,
            rw,
            trend,
            &mut work.w2,
        );
    }
}

/// STL seasonal-trend decomposition (§10.9), statsmodels-compatible.
///
/// Validates the series, resolves the zero-sentinel defaults, enforces
/// the period/window domains, checks the deterministic LOESS work budget
/// (`MAX_STL_VISITS`), then runs the inner/outer iteration exactly as
/// statsmodels `STL(...).fit(inner_iter, outer_iter)` does (degrees 1,
/// jumps 1). Every returned component is full-length and checked finite.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive decomposition: resolution, validation, budget, the iteration driver and the final finite checks"
)]
pub(crate) fn compute_stl_decomposition(
    timestamps_ms: &[i64],
    values: &[f64],
    options: StlOptions,
) -> Result<StlDecomposition, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let n = values.len();
    if options.period < 2 {
        return Err(SeriesError::InvalidPeriod {
            period: options.period,
            observations: n,
        });
    }
    let period = usize::try_from(options.period).map_err(|_| SeriesError::ArithmeticOverflow)?;
    // u128 so a hostile u32 period cannot overflow the doubled value.
    if (n as u128) < 2 * u128::from(options.period) {
        return Err(SeriesError::InvalidPeriod {
            period: options.period,
            observations: n,
        });
    }
    let seasonal = resolve_stl_window("seasonal", options.seasonal, options.period, 7, false)?;

    #[allow(clippy::cast_precision_loss, reason = "period is far below 2^53")]
    let default_trend = {
        let period_f = period as f64;
        let seasonal_f = seasonal as f64;
        let mut trend = (1.5 * period_f / (1.0 - 1.5 / seasonal_f)).ceil() as u32;
        trend += u32::from(trend.is_multiple_of(2));
        trend
    };
    let trend = resolve_stl_window("trend", options.trend, options.period, default_trend, true)?;
    let default_low_pass = {
        let mut low_pass = options.period + 1;
        low_pass += u32::from(low_pass.is_multiple_of(2));
        low_pass
    };
    let low_pass = resolve_stl_window(
        "low_pass",
        options.low_pass,
        options.period,
        default_low_pass,
        true,
    )?;
    let inner_iter = if options.inner_iter == 0 {
        if options.robust {
            2
        } else {
            5
        }
    } else {
        options.inner_iter as usize
    };
    let outer_iter = if options.outer_iter == 0 {
        if options.robust {
            15
        } else {
            0
        }
    } else {
        options.outer_iter as usize
    };
    let passes = (outer_iter as u128 + 1) * inner_iter as u128;
    let per_pass = (n as u128 + 2 * period as u128) * (seasonal as u128 + 3)
        + n as u128 * (trend as u128 + low_pass as u128);
    checked_work("stl_decompose_series", passes * per_pass, MAX_STL_VISITS)?;

    stl_fit(
        values, period, seasonal, trend, low_pass, inner_iter, outer_iter,
    )
}

/// One resolved STL fit: the NETLIB inner/outer loop over `values` with
/// every window already validated. Shared by the STL export and every
/// per-period fit inside MSTL.
fn stl_fit(
    values: &[f64],
    period: usize,
    seasonal: usize,
    trend: usize,
    low_pass: usize,
    inner_iter: usize,
    outer_iter: usize,
) -> Result<StlDecomposition, SeriesError> {
    let n = values.len();
    let workspace_len = n + 2 * period;
    let mut work = StlWorkspace {
        w0: vec![0.0_f64; workspace_len],
        w1: vec![0.0_f64; workspace_len],
        w2: vec![0.0_f64; workspace_len],
        w3: vec![0.0_f64; workspace_len],
        w4: vec![0.0_f64; workspace_len],
    };
    let mut season = vec![0.0_f64; n];
    let mut trend_component = vec![0.0_f64; n];
    let mut rw: Vec<f64> = vec![1.0; n];
    let mut use_rw = false;
    let mut completed = 0_usize;
    loop {
        stl_onestp(
            values,
            n,
            period,
            seasonal,
            trend,
            low_pass,
            inner_iter,
            use_rw,
            &mut rw,
            &mut season,
            &mut trend_component,
            &mut work,
        );
        completed += 1;
        if completed > outer_iter {
            break;
        }
        for i in 0..n {
            work.w0[i] = trend_component[i] + season[i];
        }
        stl_rwts(values, &work.w0, &mut rw);
        use_rw = true;
    }
    let mut resid = Vec::with_capacity(n);
    for i in 0..n {
        resid.push(finite_checked(values[i] - season[i] - trend_component[i])?);
    }
    for &value in season.iter().chain(&trend_component) {
        finite_checked(value)?;
    }
    Ok(StlDecomposition {
        seasonal: season,
        trend: trend_component,
        resid,
    })
}

/// MSTL options: one or more strictly increasing seasonal periods plus
/// the STL smoothing options shared by every per-period fit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MstlOptions {
    /// Seasonal periods in observations, strictly increasing and each
    /// `>= 2`. The caller's order is the output order.
    pub(crate) periods: Vec<u32>,
    /// Per-period seasonal smoother lengths, either empty (all
    /// statsmodels defaults `7 + 4 * (i + 1)`) or exactly one entry per
    /// period; `0` selects that period's default. Odd and `>= 3`.
    pub(crate) seasonal: Vec<u32>,
    /// Shared trend smoother length; `0` selects each STL fit's
    /// statsmodels default. Odd, `>= 3` and greater than every period.
    pub(crate) trend: u32,
    /// Shared low-pass smoother length; `0` selects each STL fit's
    /// statsmodels default. Odd, `>= 3` and greater than every period.
    pub(crate) low_pass: u32,
    /// Seasonal-refinement iterations; `0` selects the statsmodels MSTL
    /// default 2 (statsmodels forces a single iteration for one period).
    pub(crate) iterate: u32,
    /// STL inner iterations per pass; `0` selects statsmodels' default 5.
    pub(crate) inner_iter: u32,
    /// STL robustness updates; `0` selects statsmodels' default 0.
    pub(crate) outer_iter: u32,
}

/// MSTL result: full-length trend, one full-length seasonal component
/// per requested period (in the caller's period order) and remainder.
///
/// The flat export layout is
/// `[trend (n), seasonal_1 (n), ..., seasonal_k (n), resid (n)]`.
#[derive(Debug, PartialEq)]
pub(crate) struct MstlDecomposition {
    pub(crate) trend: Vec<f64>,
    pub(crate) seasonal: Vec<Vec<f64>>,
    pub(crate) resid: Vec<f64>,
}

/// One resolved per-period STL configuration inside MSTL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MstlFit {
    period: usize,
    seasonal: usize,
    trend: usize,
    low_pass: usize,
}

/// statsmodels' default STL trend window for one period/seasonal pair,
/// rounded up to odd.
#[allow(clippy::cast_precision_loss, reason = "period is far below 2^53")]
fn default_trend_window(period: u32, seasonal: usize) -> u32 {
    let period_f = f64::from(period);
    let seasonal_f = seasonal as f64;
    let mut trend = (1.5 * period_f / (1.0 - 1.5 / seasonal_f)).ceil() as u32;
    trend += u32::from(trend.is_multiple_of(2));
    trend
}

/// statsmodels' default STL low-pass window: the smallest odd integer
/// greater than `period`.
fn default_low_pass_window(period: u32) -> u32 {
    let mut low_pass = period + 1;
    low_pass += u32::from(low_pass.is_multiple_of(2));
    low_pass
}

/// MSTL multiple seasonal-trend decomposition (§10.9), modelled on
/// statsmodels 0.15 `MSTL`: run one STL fit per period, iterating the
/// whole period cycle `iterate` times (statsmodels forces one pass for
/// a single period). Before each fit the period's current seasonal
/// component is added back to the deseasonalised series and afterwards
/// the freshly estimated component is subtracted again, so later
/// periods see the earlier ones removed. The returned trend is the last
/// fit's trend and the remainder is the final deseasonalised series
/// minus it.
///
/// Defaults are statsmodels MSTL's: `iterate = 2`, seasonal windows
/// `7 + 4 * (i + 1)` (11, 15, ...), and each STL fit's own default
/// trend/low-pass windows. Periods must be strictly increasing and
/// unique (statsmodels sorts silently; this contract rejects instead),
/// each `>= 2`, with `n > 2 * max(period)` (statsmodels drops too-long
/// periods with a warning). The summed STL LOESS work of every fit is
/// budgeted against [`MAX_STL_VISITS`] before any smoothing.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive decomposition: period/window validation, the summed work budget, the per-period iteration driver and the final finite checks"
)]
pub(crate) fn compute_mstl_decomposition(
    timestamps_ms: &[i64],
    values: &[f64],
    options: MstlOptions,
) -> Result<MstlDecomposition, SeriesError> {
    validate_series(timestamps_ms, values)?;
    // Destructure so the option bundle is genuinely consumed (the
    // fields are read once and the vectors are used in place).
    let MstlOptions {
        periods,
        seasonal: seasonal_windows,
        trend,
        low_pass,
        iterate,
        inner_iter,
        outer_iter,
    } = options;
    let n = values.len();
    if periods.is_empty() {
        return Err(SeriesError::InvalidPeriod {
            period: 0,
            observations: n,
        });
    }
    let mut previous: Option<u32> = None;
    for (index, &period) in periods.iter().enumerate() {
        if period < 2 {
            return Err(SeriesError::InvalidPeriod {
                period,
                observations: n,
            });
        }
        if let Some(prev) = previous {
            if period == prev {
                return Err(SeriesError::DuplicatePeriod { index, period });
            }
            if period < prev {
                return Err(SeriesError::UnsortedPeriod {
                    index,
                    previous: prev,
                    current: period,
                });
            }
        }
        previous = Some(period);
    }
    let max_period = periods.last().copied().unwrap_or(0);
    // Strict: statsmodels drops periods >= n / 2, so n == 2 * max_period
    // has no valid multi-seasonal content.
    if (n as u128) <= 2 * u128::from(max_period) {
        return Err(SeriesError::InvalidPeriod {
            period: max_period,
            observations: n,
        });
    }
    let n_periods = periods.len();
    if !seasonal_windows.is_empty() && seasonal_windows.len() != n_periods {
        return Err(SeriesError::MstlWindowCountMismatch {
            periods: n_periods,
            windows: seasonal_windows.len(),
        });
    }
    let inner_iter = if inner_iter == 0 {
        5_usize
    } else {
        inner_iter as usize
    };
    let outer_iter = outer_iter as usize;
    let requested_iterate = if iterate == 0 {
        2_usize
    } else {
        iterate as usize
    };
    // statsmodels MSTL: `iterate = 1 if num_seasons == 1 else self.iterate`.
    let iterate = if n_periods == 1 { 1 } else { requested_iterate };

    let mut fits = Vec::with_capacity(n_periods);
    let mut total_work: u128 = 0;
    // Every period is fit `iterate` times, each fit running
    // `(outer_iter + 1) * inner_iter` STL passes.
    let passes = (outer_iter as u128 + 1) * inner_iter as u128 * iterate as u128;
    for (index, &period_u32) in periods.iter().enumerate() {
        let period = period_u32 as usize;
        let default_seasonal =
            7 + 4 * u32::try_from(index + 1).map_err(|_| SeriesError::ArithmeticOverflow)?;
        let seasonal = resolve_stl_window(
            "seasonal",
            seasonal_windows.get(index).copied().unwrap_or(0),
            period_u32,
            default_seasonal,
            false,
        )?;
        let trend = resolve_stl_window(
            "trend",
            trend,
            period_u32,
            default_trend_window(period_u32, seasonal),
            true,
        )?;
        let low_pass = resolve_stl_window(
            "low_pass",
            low_pass,
            period_u32,
            default_low_pass_window(period_u32),
            true,
        )?;
        let per_pass = (n as u128 + 2 * period as u128) * (seasonal as u128 + 3)
            + n as u128 * (trend as u128 + low_pass as u128);
        total_work = total_work
            .checked_add(passes * per_pass)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        fits.push(MstlFit {
            period,
            seasonal,
            trend,
            low_pass,
        });
    }
    checked_work("mstl_decompose_series", total_work, MAX_STL_VISITS)?;

    let mut seasonal = vec![vec![0.0_f64; n]; n_periods];
    let mut deseas = values.to_vec();
    let mut trend = vec![0.0_f64; n];
    for _ in 0..iterate {
        for (index, fit) in fits.iter().enumerate() {
            for (deseasonalised, component) in deseas.iter_mut().zip(&seasonal[index]) {
                *deseasonalised = finite_checked(*deseasonalised + component)?;
            }
            let result = stl_fit(
                &deseas,
                fit.period,
                fit.seasonal,
                fit.trend,
                fit.low_pass,
                inner_iter,
                outer_iter,
            )?;
            seasonal[index] = result.seasonal;
            for (deseasonalised, component) in deseas.iter_mut().zip(&seasonal[index]) {
                *deseasonalised = finite_checked(*deseasonalised - component)?;
            }
            trend = result.trend;
        }
    }
    let mut resid = Vec::with_capacity(n);
    for (deseasonalised, trend_value) in deseas.iter().zip(&trend) {
        resid.push(finite_checked(deseasonalised - trend_value)?);
    }
    Ok(MstlDecomposition {
        trend,
        seasonal,
        resid,
    })
}

/// One lag's four Granger non-causality statistics and p-values,
/// lifted from statsmodels `grangercausalitytests`.
///
/// The restricted model regresses `y_t` on its own lags
/// `y_{t-1}..y_{t-L}` plus a constant; the joint model adds the
/// candidate cause's lags `x_{t-1}..x_{t-L}`. `ssr_f`/`params_f` are
/// the same nested-restriction F statistic (the parameter Wald form
/// reduces to the SSR form in least squares), `ssr_chi2` its
/// chi-square form, and `lr` the likelihood-ratio statistic; the
/// flat export writes `[lag, ssr_f, ssr_f_p, ssr_chi2, ssr_chi2_p,
/// lr, lr_p, params_f, params_f_p]` per lag.
#[derive(Debug, PartialEq)]
pub(crate) struct GrangerLagResult {
    pub(crate) lag: usize,
    pub(crate) ssr_f: f64,
    pub(crate) ssr_f_p: f64,
    pub(crate) ssr_chi2: f64,
    pub(crate) ssr_chi2_p: f64,
    pub(crate) lr: f64,
    pub(crate) lr_p: f64,
    pub(crate) params_f: f64,
    pub(crate) params_f_p: f64,
}

impl GrangerLagResult {
    /// The documented flat per-lag record:
    /// `[lag, ssr_f, ssr_f_p, ssr_chi2, ssr_chi2_p, lr, lr_p,
    /// params_f, params_f_p]`.
    #[allow(
        clippy::cast_precision_loss,
        reason = "lag is bounded by the series length, far below 2^53"
    )]
    pub(crate) const fn flat(&self) -> [f64; 9] {
        [
            self.lag as f64,
            self.ssr_f,
            self.ssr_f_p,
            self.ssr_chi2,
            self.ssr_chi2_p,
            self.lr,
            self.lr_p,
            self.params_f,
            self.params_f_p,
        ]
    }
}

/// Bivariate Granger causality of `x` on `y` for every lag
/// `1..=max_lag`, matching statsmodels `grangercausalitytests` with
/// `addconst=True` on the column pair `[y, x]`.
///
/// Each lag `L` uses rows `t = L..n-1` (statsmodels' `lagmat2ds`
/// `trim="both"` alignment): the target `y_t`, the own lags
/// `y_{t-1}..y_{t-L}`, the candidate lags `x_{t-1}..x_{t-L}`, and a
/// constant. The residual sums of squares of the restricted and joint
/// regressions give statsmodels' `ssr_ftest` (F with `L` and
/// `n - 3L - 1` degrees of freedom), `ssr_chi2test` (chi-square with
/// `L`), `lrtest` (likelihood ratio, chi-square with `L`), and
/// `params_ftest` (the Wald F of the zero restriction on the candidate
/// lags, numerically the same nested-restriction F).
///
/// Domain: equal-length finite `y`/`x` on one validated timestamp
/// axis, `max_lag >= 1` with `n > 3 * max_lag + 1` (statsmodels'
/// residual-degrees-of-freedom rule), and non-constant `y`/`x`.
/// QR work `sum_L (n-L) * ((2L+1)^2 + (L+1)^2)` and the joint design
/// entries `(n-L) * (2L+1)` are checked against [`MAX_QR_WORK`] and
/// [`MAX_DESIGN_ENTRIES`] before any design is allocated.
pub(crate) fn compute_granger_causality(
    timestamps_ms: &[i64],
    y: &[f64],
    x: &[f64],
    max_lag: u32,
) -> Result<Vec<GrangerLagResult>, SeriesError> {
    validate_series(timestamps_ms, y)?;
    if x.len() != y.len() {
        return Err(SeriesError::GrangerLengthMismatch {
            y: y.len(),
            x: x.len(),
        });
    }
    validate_values(x)?;
    let n = y.len();
    let max_lag = usize::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    // `3 * max_lag + 1` can overflow 32-bit `usize` for u32::MAX on WASM;
    // an overflowing bound means every series is too short, same error.
    let domain_bound = max_lag
        .checked_mul(3)
        .and_then(|product| product.checked_add(1));
    if max_lag == 0 || domain_bound.is_none_or(|bound| n <= bound) {
        return Err(SeriesError::InvalidGrangerLag {
            max_lag: u32::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?,
            observations: n,
        });
    }
    // Constant inputs make the regression infeasible (statsmodels raises
    // InfeasibleTestError for a zero total sum of squares or a constant
    // candidate column); the contract reports the same condition as
    // ZeroVariance instead of a NaN statistic.
    #[allow(
        clippy::float_cmp,
        reason = "constant detection is an exact comparison: min == max iff every value is identical"
    )]
    if min_value(y)? == max_value(y)? || min_value(x)? == max_value(x)? {
        return Err(SeriesError::ZeroVariance);
    }
    // Budget every lag's two QR sweeps before any design is allocated:
    // the dominant term is rows * parameters^2 (Householder QR).
    let mut total_work: u128 = 0;
    for lag in 1..=max_lag {
        let rows = n - lag;
        let joint_params = 2 * lag + 1;
        let restricted_params = lag + 1;
        let entries = rows as u128 * joint_params as u128;
        if entries > MAX_DESIGN_ENTRIES as u128 {
            return Err(SeriesError::DesignTooLarge {
                entries,
                limit: MAX_DESIGN_ENTRIES,
            });
        }
        total_work +=
            rows as u128 * ((joint_params as u128).pow(2) + (restricted_params as u128).pow(2));
    }
    checked_work("granger_causality_series", total_work, MAX_QR_WORK)?;

    let mut results = Vec::with_capacity(max_lag);
    for lag in 1..=max_lag {
        results.push(granger_lag(y, x, lag)?);
    }
    Ok(results)
}

/// One lag of [`compute_granger_causality`]: build both designs,
/// solve them by Householder QR, and derive the four statistics.
#[allow(
    clippy::cast_precision_loss,
    reason = "row/lag counts are bounded by the series length, far below 2^53, so f64 is exact"
)]
fn granger_lag(y: &[f64], x: &[f64], lag: usize) -> Result<GrangerLagResult, SeriesError> {
    let n = y.len();
    let rows = n - lag;
    let joint_params = 2 * lag + 1;
    let restricted_params = lag + 1;

    // Centred total sum of squares of the target over the regression
    // rows: statsmodels errors when it is zero (constant target there).
    let mut target_sum = 0.0_f64;
    for &value in &y[lag..] {
        target_sum += value;
    }
    let target_mean = mean_from_sum(target_sum, rows)?;
    let mut tss = 0.0_f64;
    for &value in &y[lag..] {
        let deviation = value - target_mean;
        tss += deviation * deviation;
    }
    if !tss.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    if tss == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }

    let joint_stride = joint_params + 1;
    let restricted_stride = restricted_params + 1;
    let mut joint = vec![0.0_f64; rows * joint_stride];
    let mut restricted = vec![0.0_f64; rows * restricted_stride];
    for (row, t) in (lag..n).enumerate() {
        let joint_row = row * joint_stride;
        let restricted_row = row * restricted_stride;
        // Predictors first, response in the last column (the
        // least-squares QR contract): [y lags, x lags, const | y_t].
        for offset in 1..=lag {
            joint[joint_row + offset - 1] = y[t - offset];
            joint[joint_row + lag + offset - 1] = x[t - offset];
            restricted[restricted_row + offset - 1] = y[t - offset];
        }
        joint[joint_row + 2 * lag] = 1.0;
        restricted[restricted_row + lag] = 1.0;
        joint[joint_row + joint_params] = y[t];
        restricted[restricted_row + restricted_params] = y[t];
    }
    let (_, joint_ssr, _) = least_squares_qr(&mut joint, rows, joint_params, false)?;
    let (_, restricted_ssr, _) = least_squares_qr(&mut restricted, rows, restricted_params, false)?;
    if joint_ssr == 0.0 || joint_ssr / tss < f64::EPSILON {
        return Err(SeriesError::ZeroResidualVariance);
    }

    let rows_f = rows as f64;
    let lag_f = lag as f64;
    let df_resid = rows_f - joint_params as f64;
    let ssr_difference = restricted_ssr - joint_ssr;
    let ssr_f = finite_checked(ssr_difference / joint_ssr / lag_f * df_resid)?;
    let ssr_chi2 = finite_checked(rows_f * ssr_difference / joint_ssr)?;
    let lr = finite_checked(rows_f * (restricted_ssr / joint_ssr).ln())?;
    Ok(GrangerLagResult {
        lag,
        ssr_f,
        ssr_f_p: finite_checked(f_sf(ssr_f, lag_f, df_resid))?,
        ssr_chi2,
        ssr_chi2_p: finite_checked(chi2_sf(ssr_chi2, lag_f))?,
        lr,
        lr_p: finite_checked(chi2_sf(lr, lag_f))?,
        // The Wald F for the L zero restrictions on the candidate lags
        // is algebraically the same nested-restriction statistic.
        params_f: ssr_f,
        params_f_p: finite_checked(f_sf(ssr_f, lag_f, df_resid))?,
    })
}
