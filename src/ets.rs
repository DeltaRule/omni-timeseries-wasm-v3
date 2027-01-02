//! ETS (error, trend, seasonal) exponential smoothing with the
//! innovations likelihood and AIC/AICc/BIC model selection (§10.13).
//!
//! The candidate grid is the documented product
//! `error {additive, multiplicative} x trend {none, additive} x
//! seasonal {none, additive, multiplicative}`, enumerated in that
//! order (code `error*6 + trend*3 + seasonal`, each index in the
//! listed order). Structural validity filters the grid before fitting:
//! a multiplicative error or seasonal component needs strictly
//! positive observations (statsmodels raises for non-positive data),
//! and the seasonal components need an explicit `period >= 2` with at
//! least two complete cycles. Candidates that fail the filter are
//! rejected, never fitted.
//!
//! Each candidate is fitted in the statsmodels parameterisation: the
//! smoothing coordinates are `alpha`, `beta* = beta/alpha` and
//! `gamma* = gamma/(1-alpha)` (so the traditional bounds give
//! `0 < beta < alpha` and `0 < gamma < 1 - alpha`), with initial
//! level/trend/seasonal fixed by the heuristic in
//! `_initialization_heuristic` (the same initial states statsmodels
//! uses for `initialization_method="heuristic"`). The likelihood is the
//! innovations (Ord-Koehler-Snyder) form
//! `-n/2 (log(2 pi s^2) + 1) - sum log|yhat_t|` for multiplicative error
//! (`s^2` the mean squared relative residual) and the same without the
//! last term for additive error; it is exactly statsmodels'
//! `ETSModel.loglike`. Selection uses `AIC = -2l + 2k`,
//! `AICc = AIC + 2k(k+1)/(n-k-1)` and `BIC = -2l + k log n` with
//! `k = fitted smoothing parameters + 1` (the variance), the statsmodels
//! `df_model + 1` count.

use crate::error::SeriesError;
use crate::forecast::validate_forecast_horizon;
use crate::limits::MAX_ETS_FIT_VISITS;
use crate::special_functions::normal_ppf;
use crate::statespace::optimise_bounded;
use crate::validation::{checked_work, finite_checked, validate_series};

/// Evaluations per Nelder-Mead start for each candidate (the worst-case
/// work is charged before any fit; actual runs converge far below).
const ETS_EVALS_PER_START: usize = 800;

/// Traditional smoothing bounds in the statsmodels internal
/// parameterisation (`1e-4 .. 1 - 1e-4` for alpha, beta* and gamma*).
const ETS_SMOOTHING_BOUNDS: (f64, f64) = (1e-4, 1.0 - 1e-4);

/// Fixed multi-start set in external `(alpha, beta, gamma)` coordinates;
/// absent components ignore their entry. Deterministic and documented.
const ETS_STARTS: &[[f64; 3]] = &[
    [0.1, 0.01, 0.01],
    [0.5, 0.1, 0.1],
    [0.9, 0.5, 0.5],
    [0.999, 0.9, 0.9],
    [0.2, 0.05, 0.05],
    [0.7, 0.3, 0.3],
];

/// Significance level used when the caller passes `alpha = 0`.
const ETS_DEFAULT_ALPHA: f64 = 0.05;

/// Error component of an ETS specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EtsError {
    /// Additive error (`A`).
    Add,
    /// Multiplicative error (`M`).
    Mul,
}

/// Trend component of an ETS specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EtsTrend {
    /// No trend (`N`).
    None,
    /// Additive trend (`A`).
    Add,
}

/// Seasonal component of an ETS specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EtsSeasonal {
    /// No seasonality (`N`).
    None,
    /// Additive seasonality (`A`).
    Add,
    /// Multiplicative seasonality (`M`).
    Mul,
}

/// One ETS model specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EtsSpec {
    /// Error component.
    pub(crate) error: EtsError,
    /// Trend component.
    pub(crate) trend: EtsTrend,
    /// Seasonal component.
    pub(crate) seasonal: EtsSeasonal,
}

impl EtsSpec {
    /// Stable selection code: `error*6 + trend*3 + seasonal`, each
    /// index in the documented enumeration order (`A` before `M`,
    /// `N` before `A`, `N` before `A` before `M`).
    pub(crate) const fn code(self) -> u32 {
        let error = match self.error {
            EtsError::Add => 0,
            EtsError::Mul => 1,
        };
        let trend = match self.trend {
            EtsTrend::None => 0,
            EtsTrend::Add => 1,
        };
        let seasonal = match self.seasonal {
            EtsSeasonal::None => 0,
            EtsSeasonal::Add => 1,
            EtsSeasonal::Mul => 2,
        };
        error * 6 + trend * 3 + seasonal
    }

    /// Three-letter statsmodels-style label (`A`/`M` error, `N`/`A`
    /// trend, `N`/`A`/`M` seasonality), e.g. `"MAM"`.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "asserted by the unit/golden tests; kept as the documented stable label mapping"
        )
    )]
    pub(crate) const fn label(self) -> &'static str {
        match (self.error, self.trend, self.seasonal) {
            (EtsError::Add, EtsTrend::None, EtsSeasonal::None) => "ANN",
            (EtsError::Add, EtsTrend::None, EtsSeasonal::Add) => "ANA",
            (EtsError::Add, EtsTrend::None, EtsSeasonal::Mul) => "ANM",
            (EtsError::Add, EtsTrend::Add, EtsSeasonal::None) => "AAN",
            (EtsError::Add, EtsTrend::Add, EtsSeasonal::Add) => "AAA",
            (EtsError::Add, EtsTrend::Add, EtsSeasonal::Mul) => "AAM",
            (EtsError::Mul, EtsTrend::None, EtsSeasonal::None) => "MNN",
            (EtsError::Mul, EtsTrend::None, EtsSeasonal::Add) => "MNA",
            (EtsError::Mul, EtsTrend::None, EtsSeasonal::Mul) => "MNM",
            (EtsError::Mul, EtsTrend::Add, EtsSeasonal::None) => "MAN",
            (EtsError::Mul, EtsTrend::Add, EtsSeasonal::Add) => "MAA",
            (EtsError::Mul, EtsTrend::Add, EtsSeasonal::Mul) => "MAM",
        }
    }

    /// Number of fitted smoothing parameters (the initial states are
    /// fixed by the heuristic, exactly as a statsmodels
    /// `initialization_method="heuristic"` fit).
    const fn n_smoothing(self) -> usize {
        1 + matches!(self.trend, EtsTrend::Add) as usize
            + (!matches!(self.seasonal, EtsSeasonal::None)) as usize
    }

    /// Whether the model has multiplicative components (needs
    /// strictly positive data).
    const fn has_multiplicative(self) -> bool {
        matches!(self.error, EtsError::Mul) || matches!(self.seasonal, EtsSeasonal::Mul)
    }
}

/// Criterion used to score the candidate grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EtsCriterion {
    /// Akaike information criterion.
    Aic,
    /// Small-sample-corrected AIC.
    Aicc,
    /// Bayesian information criterion.
    Bic,
}

/// Parse the ETS criterion (trimmed, case-sensitive): `""`/`"none"`/
/// `"AIC"` default to AIC, `"AICc"` and `"BIC"` are explicit.
pub(crate) fn parse_ets_criterion(criterion: &str) -> Result<EtsCriterion, SeriesError> {
    match criterion.trim() {
        "" | "none" | "AIC" => Ok(EtsCriterion::Aic),
        "AICc" => Ok(EtsCriterion::Aicc),
        "BIC" => Ok(EtsCriterion::Bic),
        other => Err(SeriesError::UnknownForecastCriterion(other.to_owned())),
    }
}

/// Smoothing state after one ETS pass: level, trend and the seasonal ring
/// buffer with the index of `s_{t-m}` for the next observation.
#[derive(Debug, Clone)]
pub(crate) struct EtsState {
    pub(crate) level: f64,
    pub(crate) trend: f64,
    pub(crate) seasonal: Vec<f64>,
    pub(crate) phase: usize,
}

/// Result of one smoothing pass over the training series.
#[derive(Debug, Clone)]
pub(crate) struct EtsPass {
    pub(crate) log_likelihood: f64,
    pub(crate) mean_squared_error: f64,
    pub(crate) state: EtsState,
}

/// One fitted candidate.
#[derive(Debug, Clone)]
pub(crate) struct EtsCandidate {
    pub(crate) spec: EtsSpec,
    /// Residual scale `mean(residual^2)` (relative residuals for
    /// multiplicative error), the ETS innovations variance estimate.
    pub(crate) mean_squared_error: f64,
    /// External smoothing parameters `[alpha, beta?, gamma?]`.
    pub(crate) parameters: Vec<f64>,
    pub(crate) aic: f64,
    pub(crate) aicc: f64,
    pub(crate) bic: f64,
    state: EtsState,
}

impl EtsCandidate {
    /// External `(alpha, beta, gamma)` with absent components zero.
    fn external_parameters(&self) -> (f64, f64, f64) {
        let alpha = self.parameters[0];
        let mut index = 1;
        let beta = if matches!(self.spec.trend, EtsTrend::Add) {
            let value = self.parameters[index];
            index += 1;
            value
        } else {
            0.0
        };
        let gamma = if matches!(self.spec.seasonal, EtsSeasonal::None) {
            0.0
        } else {
            self.parameters[index]
        };
        (alpha, beta, gamma)
    }
}

/// Selected-model result returned to the boundary.
#[derive(Debug, Clone)]
pub(crate) struct EtsForecastResult {
    pub(crate) forecasts: Vec<f64>,
    pub(crate) lower: Vec<f64>,
    pub(crate) upper: Vec<f64>,
    pub(crate) selected: u32,
    pub(crate) aic: f64,
    pub(crate) bic: f64,
}

impl EtsForecastResult {
    /// Flat boundary layout: `[forecasts, lower, upper, selected, aic, bic]`.
    #[must_use]
    pub fn into_flat(self) -> Vec<f64> {
        let mut output = self.forecasts;
        output.extend(self.lower);
        output.extend(self.upper);
        output.push(f64::from(self.selected));
        output.push(self.aic);
        output.push(self.bic);
        output
    }
}

/// Least-squares intercept/slope of the first ten entries on
/// `t = 1..=10` (the statsmodels heuristic's level/trend step,
/// `pinv([1, t]) y[:10]`).
pub(crate) fn first_ten_level_trend(values: &[f64]) -> Result<(f64, f64), SeriesError> {
    if values.len() < 10 {
        return Err(SeriesError::InsufficientSamples {
            required: 10,
            actual: values.len(),
        });
    }
    let sample = &values[..10];
    let mean_t = 5.5_f64;
    let mut sum = 0.0_f64;
    for &value in sample {
        sum = finite_checked(sum + value)?;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "fixed ten-sample window, exact in f64"
    )]
    let mean_y = sum / 10.0;
    let (mut numerator, mut denominator) = (0.0_f64, 0.0_f64);
    for (index, &value) in sample.iter().enumerate() {
        #[allow(clippy::cast_precision_loss, reason = "index below 10, exact in f64")]
        let centred_t = index as f64 + 1.0 - mean_t;
        numerator = finite_checked(numerator + centred_t * finite_checked(value - mean_y)?)?;
        denominator = finite_checked(denominator + centred_t * centred_t)?;
    }
    if denominator == 0.0 {
        return Err(SeriesError::ZeroDivisor);
    }
    let slope = finite_checked(numerator / denominator)?;
    let intercept = finite_checked(mean_y - slope * mean_t)?;
    Ok((intercept, slope))
}

/// Minimum observations the statsmodels heuristic needs for a seasonal
/// model: `max(2*period, 10 + 2*(period/2))`. Saturating arithmetic keeps
/// a huge `period` from overflowing `usize` (32-bit on wasm) before the
/// documented `InsufficientSamples` error is returned.
fn seasonal_minimum(period: usize) -> usize {
    period
        .saturating_mul(2)
        .max(10_usize.saturating_add(period.saturating_div(2).saturating_mul(2)))
}

/// Centred moving average exactly as pandas
/// `rolling(window, center=True).mean()` followed, for even windows, by
/// `.shift(-1).rolling(2).mean()` (NaN at the incomplete edges).
pub(crate) fn centred_moving_average(values: &[f64], window: usize) -> Vec<f64> {
    let n = values.len();
    let mut raw = vec![f64::NAN; n];
    let half = window / 2;
    for (index, slot) in raw.iter_mut().enumerate() {
        let Some(start) = index.checked_sub(half) else {
            continue;
        };
        let end = start + window;
        if end > n {
            continue;
        }
        let mut total = 0.0_f64;
        for &value in &values[start..end] {
            total += value;
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "window size is bounded by the series length, far below 2^53"
        )]
        let count = window as f64;
        *slot = total / count;
    }
    if window % 2 == 1 {
        return raw;
    }
    let mut smoothed = vec![f64::NAN; n];
    for (index, slot) in smoothed.iter_mut().enumerate() {
        let first = raw[index];
        let second = raw.get(index + 1).copied().unwrap_or(f64::NAN);
        if first.is_finite() && second.is_finite() {
            *slot = first.midpoint(second);
        }
    }
    smoothed
}

/// Heuristic initial state (`_initialization_heuristic`): moving-average
/// seasonal indices (normalised) and a level/trend from the first ten
/// trend values. Requires `n >= 10` (non-seasonal) or
/// `n >= max(2 period, 10 + 2 (period/2))` (seasonal).
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive heuristic-initialisation routine mirroring statsmodels _initialization_heuristic"
)]
pub(crate) fn initial_state(
    values: &[f64],
    spec: EtsSpec,
    period: usize,
) -> Result<EtsState, SeriesError> {
    let n = values.len();
    let mut seasonal = Vec::new();
    let level_source: Vec<f64> = match spec.seasonal {
        EtsSeasonal::None => {
            if n < 10 {
                return Err(SeriesError::InsufficientSamples {
                    required: 10,
                    actual: n,
                });
            }
            values.to_vec()
        }
        EtsSeasonal::Add | EtsSeasonal::Mul => {
            let minimum = seasonal_minimum(period);
            if n < minimum {
                return Err(SeriesError::InsufficientSamples {
                    required: minimum,
                    actual: n,
                });
            }
            let mut cycles = (n / period).min(5);
            let needed = minimum.div_ceil(period);
            if cycles < needed {
                cycles = needed;
            }
            // statsmodels slices `endog[:period * k_cycles]`; NumPy clamps
            // to the series length, and its later nanmean ignores the
            // missing trailing entries of the reshape.
            let used = period.saturating_mul(cycles).min(n);
            let series = &values[..used];
            let trend = centred_moving_average(series, period);
            let mut detrended = vec![f64::NAN; used];
            for index in 0..used {
                let trend_value = trend[index];
                if !trend_value.is_finite() {
                    continue;
                }
                detrended[index] = match spec.seasonal {
                    EtsSeasonal::Add => finite_checked(series[index] - trend_value)?,
                    EtsSeasonal::Mul => {
                        if trend_value == 0.0 {
                            return Err(SeriesError::ZeroDivisor);
                        }
                        finite_checked(series[index] / trend_value)?
                    }
                    EtsSeasonal::None => unreachable!(),
                };
            }
            seasonal = vec![0.0_f64; period];
            for (phase, slot) in seasonal.iter_mut().enumerate() {
                let (mut sum, mut count) = (0.0_f64, 0_usize);
                for cycle in 0..cycles {
                    let Some(index) = cycle
                        .checked_mul(period)
                        .and_then(|offset| offset.checked_add(phase))
                    else {
                        continue;
                    };
                    let Some(&value) = detrended.get(index) else {
                        continue;
                    };
                    if value.is_finite() {
                        sum += value;
                        count += 1;
                    }
                }
                if count == 0 {
                    return Err(SeriesError::NonFiniteResult);
                }
                #[allow(
                    clippy::cast_precision_loss,
                    reason = "cycle count is a small in-memory count, exact in f64"
                )]
                let mean = sum / count as f64;
                *slot = finite_checked(mean)?;
            }
            let mut seasonal_mean = 0.0_f64;
            for &value in &seasonal {
                seasonal_mean += value;
            }
            #[allow(
                clippy::cast_precision_loss,
                reason = "period is bounded by the series length, far below 2^53"
            )]
            let seasonal_mean = seasonal_mean / period as f64;
            match spec.seasonal {
                EtsSeasonal::Add => {
                    for value in &mut seasonal {
                        *value -= seasonal_mean;
                    }
                }
                EtsSeasonal::Mul => {
                    if seasonal_mean == 0.0 {
                        return Err(SeriesError::ZeroDivisor);
                    }
                    for value in &mut seasonal {
                        *value /= seasonal_mean;
                    }
                }
                EtsSeasonal::None => unreachable!(),
            }
            trend
                .into_iter()
                .filter(|value| value.is_finite())
                .collect()
        }
    };
    let (level, trend) = first_ten_level_trend(&level_source)?;
    Ok(EtsState {
        level,
        trend: if matches!(spec.trend, EtsTrend::Add) {
            trend
        } else {
            0.0
        },
        seasonal,
        phase: 0,
    })
}

/// One smoothing pass with the statsmodels `_ets_smooth_*` recursions
/// (ring-buffer form, so a pass is `O(n)`), returning the innovations
/// likelihood and the final state.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive ETS smoothing pass mirroring the statsmodels _ets_smooth_* recursions"
)]
pub(crate) fn smoothing_pass(
    values: &[f64],
    spec: EtsSpec,
    period: usize,
    alpha: f64,
    beta_star: f64,
    gamma_star: f64,
    initial: &EtsState,
) -> Result<EtsPass, SeriesError> {
    let n = values.len();
    let mut state = initial.clone();
    let mut sum_squared = 0.0_f64;
    let mut sum_log = 0.0_f64;
    let has_seasonal = !matches!(spec.seasonal, EtsSeasonal::None);
    let has_trend = matches!(spec.trend, EtsTrend::Add);
    let m = period.max(1);
    for &observation in values {
        let level = state.level;
        let trend = state.trend;
        let seasonal = if has_seasonal {
            state.seasonal[state.phase % m]
        } else {
            0.0
        };
        let fitted = match spec.seasonal {
            EtsSeasonal::None => level + trend,
            EtsSeasonal::Add => level + trend + seasonal,
            EtsSeasonal::Mul => (level + trend) * seasonal,
        };
        if !fitted.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        let level_new = match spec.seasonal {
            EtsSeasonal::None => alpha * observation + (1.0 - alpha) * (level + trend),
            EtsSeasonal::Add => alpha * (observation - seasonal) + (1.0 - alpha) * (level + trend),
            EtsSeasonal::Mul => {
                if seasonal == 0.0 {
                    return Err(SeriesError::ZeroDivisor);
                }
                alpha * (observation / seasonal) + (1.0 - alpha) * (level + trend)
            }
        };
        let trend_new = if has_trend {
            beta_star * (level_new - level) + (1.0 - beta_star) * trend
        } else {
            0.0
        };
        if has_seasonal {
            let seasonal_new = match spec.seasonal {
                EtsSeasonal::Add => {
                    gamma_star * (observation - level_new) + (1.0 - gamma_star) * seasonal
                }
                EtsSeasonal::Mul => {
                    if level_new == 0.0 {
                        return Err(SeriesError::ZeroDivisor);
                    }
                    gamma_star * (observation / level_new) + (1.0 - gamma_star) * seasonal
                }
                EtsSeasonal::None => unreachable!(),
            };
            if !seasonal_new.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            state.seasonal[state.phase % m] = seasonal_new;
            state.phase = (state.phase + 1) % m;
        }
        if !level_new.is_finite() || !trend_new.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        let residual = match spec.error {
            EtsError::Add => observation - fitted,
            EtsError::Mul => {
                if fitted == 0.0 {
                    return Err(SeriesError::ZeroDivisor);
                }
                (observation - fitted) / fitted
            }
        };
        if !residual.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        sum_squared += residual * residual;
        if matches!(spec.error, EtsError::Mul) {
            sum_log += fitted.abs().ln();
        }
        state.level = level_new;
        state.trend = trend_new;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "observation count is an in-memory length, far below 2^53"
    )]
    let count = n as f64;
    let mean_squared_error = sum_squared / count;
    if !mean_squared_error.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    if mean_squared_error <= 0.0 {
        return Err(SeriesError::ZeroResidualVariance);
    }
    let mut log_likelihood =
        -0.5 * count * ((2.0 * std::f64::consts::PI * mean_squared_error).ln() + 1.0);
    if matches!(spec.error, EtsError::Mul) {
        log_likelihood -= sum_log;
    }
    if !log_likelihood.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(EtsPass {
        log_likelihood,
        mean_squared_error,
        state,
    })
}

/// Nudge a value strictly inside a bound (the optimiser's start
/// contract), keeping starts that would otherwise sit exactly on a
/// bound (e.g. a clamped `gamma* = 1 - 1e-4`) usable.
fn interior(value: f64, (lower, upper): (f64, f64)) -> f64 {
    let margin = (upper - lower) * 1e-9;
    value.clamp(lower + margin, upper - margin)
}

/// Fit one candidate by bounded multi-start Nelder-Mead over the
/// internal `(alpha, beta*, gamma*)` coordinates.
pub(crate) fn fit_candidate(
    values: &[f64],
    spec: EtsSpec,
    period: usize,
    initial: &EtsState,
) -> Result<EtsCandidate, SeriesError> {
    let dimensions = spec.n_smoothing();
    let bounds = vec![ETS_SMOOTHING_BOUNDS; dimensions];
    let mut starts: Vec<Vec<f64>> = Vec::with_capacity(ETS_STARTS.len());
    for start in ETS_STARTS {
        let alpha = interior(start[0], ETS_SMOOTHING_BOUNDS);
        let mut coordinates = vec![alpha];
        if matches!(spec.trend, EtsTrend::Add) {
            coordinates.push(interior(start[1] / alpha, ETS_SMOOTHING_BOUNDS));
        }
        if !matches!(spec.seasonal, EtsSeasonal::None) {
            coordinates.push(interior(start[2] / (1.0 - alpha), ETS_SMOOTHING_BOUNDS));
        }
        starts.push(coordinates);
    }
    let start_refs: Vec<&[f64]> = starts.iter().map(Vec::as_slice).collect();
    let objective = |coordinates: &[f64]| {
        let alpha = coordinates[0];
        let beta_star = if matches!(spec.trend, EtsTrend::Add) {
            coordinates[1]
        } else {
            0.0
        };
        let gamma_star = if matches!(spec.seasonal, EtsSeasonal::None) {
            0.0
        } else {
            coordinates[dimensions - 1]
        };
        match smoothing_pass(values, spec, period, alpha, beta_star, gamma_star, initial) {
            Ok(pass) if pass.log_likelihood.is_finite() => -pass.log_likelihood,
            _ => f64::INFINITY,
        }
    };
    let optimised = optimise_bounded(&start_refs, &bounds, ETS_EVALS_PER_START, objective)?;
    let alpha = optimised.parameters[0];
    let beta_star = if matches!(spec.trend, EtsTrend::Add) {
        optimised.parameters[1]
    } else {
        0.0
    };
    let gamma_star = if matches!(spec.seasonal, EtsSeasonal::None) {
        0.0
    } else {
        optimised.parameters[dimensions - 1]
    };
    let pass = smoothing_pass(values, spec, period, alpha, beta_star, gamma_star, initial)?;
    let beta = alpha * beta_star;
    let gamma = (1.0 - alpha) * gamma_star;
    let mut parameters = vec![alpha];
    if matches!(spec.trend, EtsTrend::Add) {
        parameters.push(beta);
    }
    if !matches!(spec.seasonal, EtsSeasonal::None) {
        parameters.push(gamma);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "parameter count is at most four, exact in f64"
    )]
    let k = (parameters.len() + 1) as f64;
    let aic = finite_checked(-2.0 * pass.log_likelihood + 2.0 * k)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "observation count is an in-memory length, far below 2^53"
    )]
    let count = values.len() as f64;
    let aicc = finite_checked(aic + 2.0 * k * (k + 1.0) / (count - k - 1.0))?;
    let bic = finite_checked(-2.0 * pass.log_likelihood + k * count.ln())?;
    Ok(EtsCandidate {
        spec,
        mean_squared_error: pass.mean_squared_error,
        parameters,
        aic,
        aicc,
        bic,
        state: pass.state,
    })
}

/// Advance the state with no error and return the point forecasts.
fn forecast_path(state: &EtsState, spec: EtsSpec, period: usize, horizon: usize) -> Vec<f64> {
    let mut level = state.level;
    let trend = state.trend;
    let seasonal = state.seasonal.clone();
    let mut phase = state.phase;
    let has_seasonal = !matches!(spec.seasonal, EtsSeasonal::None);
    let m = period.max(1);
    let mut forecasts = Vec::with_capacity(horizon);
    for _ in 0..horizon {
        let seasonal_value = if has_seasonal {
            seasonal[phase % m]
        } else {
            0.0
        };
        forecasts.push(match spec.seasonal {
            EtsSeasonal::None => level + trend,
            EtsSeasonal::Add => level + trend + seasonal_value,
            EtsSeasonal::Mul => (level + trend) * seasonal_value,
        });
        level += trend;
        if has_seasonal {
            phase = (phase + 1) % m;
        }
    }
    forecasts
}

/// `out = A B` for two `dim x dim` row-major matrices.
fn multiply(dim: usize, left: &[f64], right: &[f64], out: &mut [f64]) {
    for row in 0..dim {
        for column in 0..dim {
            let mut total = 0.0_f64;
            for inner in 0..dim {
                total += left[row * dim + inner] * right[inner * dim + column];
            }
            out[row * dim + column] = total;
        }
    }
}

/// Linearised forecast-error variances: the state covariance propagates
/// through the deterministic transition with the error loadings of the
/// selected model. This is exactly statsmodels' closed-form relative
/// variance for the additive-error models it implements exactly (ANN,
/// AAN, ANA, AAA); for multiplicative-error (or multiplicative-seasonal
/// additive-error) models, which statsmodels verifies by simulation, it
/// is the documented delta-method approximation.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the selected model's spec, state, smoothing parameters and horizon are all needed; the matrix recursion is one cohesive derivation"
)]
fn forecast_variances(
    state: &EtsState,
    spec: EtsSpec,
    period: usize,
    horizon: usize,
    mean_squared_error: f64,
    alpha: f64,
    beta: f64,
    gamma: f64,
) -> Result<Vec<f64>, SeriesError> {
    let has_seasonal = !matches!(spec.seasonal, EtsSeasonal::None);
    let has_trend = matches!(spec.trend, EtsTrend::Add);
    let m = period.max(1);
    let dimension = 2 + if has_seasonal { m } else { 0 };
    let mut covariance = vec![0.0_f64; dimension * dimension];
    let mut next = vec![0.0_f64; dimension * dimension];
    let mut scratch = vec![0.0_f64; dimension * dimension];
    let mut transition = vec![0.0_f64; dimension * dimension];
    transition[0] = 1.0;
    transition[1] = 1.0;
    transition[dimension + 1] = 1.0;
    for slot in 2..dimension {
        transition[slot * dimension + slot] = 1.0;
    }
    let mut level = state.level;
    let trend = state.trend;
    let seasonal = state.seasonal.clone();
    let mut phase = state.phase;
    let mut variances = Vec::with_capacity(horizon);
    for _ in 0..horizon {
        let seasonal_value = if has_seasonal {
            seasonal[phase % m]
        } else {
            0.0
        };
        let level_sum = level + trend;
        let fitted = match spec.seasonal {
            EtsSeasonal::None => level_sum,
            EtsSeasonal::Add => level_sum + seasonal_value,
            EtsSeasonal::Mul => level_sum * seasonal_value,
        };
        let mut observation = vec![0.0_f64; dimension];
        observation[0] = match spec.seasonal {
            EtsSeasonal::Mul => seasonal_value,
            EtsSeasonal::None | EtsSeasonal::Add => 1.0,
        };
        if has_trend {
            observation[1] = observation[0];
        }
        if has_seasonal {
            observation[2 + phase % m] = match spec.seasonal {
                EtsSeasonal::Add => 1.0,
                EtsSeasonal::Mul => level_sum,
                EtsSeasonal::None => 0.0,
            };
        }
        let mut loading = vec![0.0_f64; dimension];
        match spec.error {
            EtsError::Add => {
                let kappa_level = if matches!(spec.seasonal, EtsSeasonal::Mul) {
                    1.0 / seasonal_value
                } else {
                    1.0
                };
                loading[0] = alpha * kappa_level;
                if has_trend {
                    loading[1] = beta * kappa_level;
                }
                if has_seasonal {
                    loading[2 + phase % m] = gamma
                        * if matches!(spec.seasonal, EtsSeasonal::Mul) {
                            1.0 / level_sum
                        } else {
                            1.0
                        };
                }
            }
            EtsError::Mul => {
                let kappa_level = if matches!(spec.seasonal, EtsSeasonal::Mul) {
                    0.0
                } else {
                    seasonal_value
                };
                let kappa_trend = kappa_level + level;
                let kappa_seasonal = if matches!(spec.seasonal, EtsSeasonal::Mul) {
                    0.0
                } else {
                    level_sum
                };
                loading[0] = alpha * (level_sum + kappa_level);
                if has_trend {
                    loading[1] = beta * (trend + kappa_trend);
                }
                if has_seasonal {
                    loading[2 + phase % m] = gamma * (seasonal_value + kappa_seasonal);
                }
            }
        }
        let mut variance = 0.0_f64;
        for row in 0..dimension {
            let mut product = 0.0_f64;
            for column in 0..dimension {
                product += covariance[row * dimension + column] * observation[column];
            }
            variance += observation[row] * product;
        }
        variance += match spec.error {
            EtsError::Add => mean_squared_error,
            EtsError::Mul => fitted * fitted * mean_squared_error,
        };
        variances.push(finite_checked(variance)?);
        multiply(dimension, &transition, &covariance, &mut scratch);
        for row in 0..dimension {
            for column in 0..dimension {
                let mut total = 0.0_f64;
                for inner in 0..dimension {
                    total +=
                        scratch[row * dimension + inner] * transition[column * dimension + inner];
                }
                next[row * dimension + column] =
                    total + loading[row] * loading[column] * mean_squared_error;
            }
        }
        covariance.clone_from_slice(&next);
        level = level_sum;
        if has_seasonal {
            phase = (phase + 1) % m;
        }
    }
    Ok(variances)
}

/// Enumerate the structurally valid candidate grid in documented order.
fn candidate_specs(values: &[f64], period: usize) -> Vec<EtsSpec> {
    let positive = values.iter().all(|&value| value > 0.0);
    let seasonal_options: &[EtsSeasonal] = if period >= 2 {
        &[EtsSeasonal::None, EtsSeasonal::Add, EtsSeasonal::Mul]
    } else {
        &[EtsSeasonal::None]
    };
    let mut specs = Vec::new();
    for error in [EtsError::Add, EtsError::Mul] {
        for trend in [EtsTrend::None, EtsTrend::Add] {
            for &seasonal in seasonal_options {
                let spec = EtsSpec {
                    error,
                    trend,
                    seasonal,
                };
                if spec.has_multiplicative() && !positive {
                    continue;
                }
                specs.push(spec);
            }
        }
    }
    specs
}

/// ETS forecast with AIC/AICc/BIC model selection (§10.13): fits every
/// structurally valid candidate over the documented grid, selects the
/// smallest criterion and returns flat
/// `[forecasts, lower, upper, selected_code, aic, bic]`.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive grid-fit/select/forecast routine whose stages share the fitted candidate state"
)]
#[allow(clippy::missing_errors_doc)]
pub(crate) fn compute_ets_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    criterion: &str,
    alpha: f64,
) -> Result<EtsForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let criterion = parse_ets_criterion(criterion)?;
    let significance = if alpha == 0.0 {
        ETS_DEFAULT_ALPHA
    } else if alpha.is_finite() && alpha > 0.0 && alpha < 1.0 {
        alpha
    } else {
        return Err(SeriesError::InvalidConfintAlpha { alpha });
    };
    let n = values.len();
    if n < 10 {
        return Err(SeriesError::InsufficientSamples {
            required: 10,
            actual: n,
        });
    }
    let first = values[0];
    #[allow(
        clippy::float_cmp,
        reason = "exact equality against the first sample detects the constant series, whose ETS likelihood is degenerate"
    )]
    let constant = values.iter().all(|&value| value == first);
    if constant {
        return Err(SeriesError::ZeroVariance);
    }
    let period_usize = usize::try_from(period).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if period_usize >= 2 {
        let minimum = seasonal_minimum(period_usize);
        if n < minimum {
            return Err(SeriesError::InsufficientSamples {
                required: minimum,
                actual: n,
            });
        }
    }
    let specs = candidate_specs(values, period_usize);
    if specs.is_empty() {
        return Err(SeriesError::NonFiniteResult);
    }
    // Worst-case smoothing visits: starts x evaluations x observations
    // x active state entries per candidate, plus the interval
    // propagation for the winner. Checked before any workspace is
    // allocated or any fit runs.
    let mut work = 0_u128;
    for _spec in &specs {
        // One pass touches the level, the trend and one seasonal slot;
        // the ring buffer makes the per-observation state work O(1).
        let active_states = 3_u128;
        work = work.saturating_add(
            (ETS_STARTS.len() as u128)
                .saturating_mul(ETS_EVALS_PER_START as u128)
                .saturating_mul(n as u128)
                .saturating_mul(active_states),
        );
    }
    let filter_dimension = 2_usize
        .checked_add(if period_usize >= 2 { period_usize } else { 0 })
        .ok_or(SeriesError::ArithmeticOverflow)?;
    // The interval propagation performs two dense d x d matrix products
    // per step (`T P` and `(T P) T'`), so it is charged at its real
    // O(horizon * d^3) cost rather than the O(d^2) of the observation
    // variance alone.
    let dimension = filter_dimension as u128;
    work = work.saturating_add(
        (horizon_usize as u128)
            .saturating_mul(dimension)
            .saturating_mul(dimension)
            .saturating_mul(dimension)
            .saturating_mul(2),
    );
    checked_work("ets_forecast_series", work, MAX_ETS_FIT_VISITS)?;

    let mut best: Option<EtsCandidate> = None;
    for spec in specs {
        let initial = initial_state(values, spec, period_usize)?;
        let candidate = match fit_candidate(values, spec, period_usize, &initial) {
            Ok(candidate) => candidate,
            Err(SeriesError::NonFiniteResult)
            | Err(SeriesError::ZeroResidualVariance)
            | Err(SeriesError::ZeroDivisor) => {
                // A structurally valid candidate can still be numerically
                // singular on this data (e.g. a multiplicative model whose
                // smoothing path leaves the positive domain): it is
                // dropped from the selection, never returned as NaN.
                continue;
            }
            Err(other) => return Err(other),
        };
        let criterion_value = match criterion {
            EtsCriterion::Aic => candidate.aic,
            EtsCriterion::Aicc => candidate.aicc,
            EtsCriterion::Bic => candidate.bic,
        };
        let best_value = best.as_ref().map(|current| match criterion {
            EtsCriterion::Aic => current.aic,
            EtsCriterion::Aicc => current.aicc,
            EtsCriterion::Bic => current.bic,
        });
        if best_value.is_none_or(|value| criterion_value < value) {
            best = Some(candidate);
        }
    }
    let winner = best.ok_or(SeriesError::NonFiniteResult)?;
    let forecasts = forecast_path(&winner.state, winner.spec, period_usize, horizon_usize);
    let (alpha_external, beta_external, gamma_external) = winner.external_parameters();
    let variances = forecast_variances(
        &winner.state,
        winner.spec,
        period_usize,
        horizon_usize,
        winner.mean_squared_error,
        alpha_external,
        beta_external,
        gamma_external,
    )?;
    let z = finite_checked(normal_ppf(1.0 - significance / 2.0))?;
    let mut lower = Vec::with_capacity(horizon_usize);
    let mut upper = Vec::with_capacity(horizon_usize);
    for (&forecast, &variance) in forecasts.iter().zip(&variances) {
        if !(variance.is_finite() && variance >= 0.0) {
            return Err(SeriesError::NonFiniteResult);
        }
        let half = finite_checked(z * variance.sqrt())?;
        lower.push(finite_checked(forecast - half)?);
        upper.push(finite_checked(forecast + half)?);
    }
    Ok(EtsForecastResult {
        forecasts,
        lower,
        upper,
        selected: winner.spec.code(),
        aic: winner.aic,
        bic: winner.bic,
    })
}

/// Public flat wrapper used by the Node workflow core: runs the
/// selected-model ETS fit and returns the boundary-flat vector.
#[allow(clippy::too_many_arguments, clippy::missing_errors_doc)]
pub fn compute_ets_forecast_flat(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    criterion: &str,
    alpha: f64,
) -> Result<Vec<f64>, String> {
    compute_ets_forecast(timestamps_ms, values, period, horizon, criterion, alpha)
        .map(EtsForecastResult::into_flat)
        .map_err(|e| e.boundary_message())
}
