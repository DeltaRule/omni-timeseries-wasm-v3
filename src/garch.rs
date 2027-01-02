//! Conditional heteroskedasticity: Engle's ARCH-LM test and GARCH(1,1)/
//! GJR-GARCH(1,1)/EGARCH(1,1) volatility fitting/forecasting with a
//! constant mean (§10.17).
//!
//! # ARCH-LM test
//!
//! `arch_lm_test_series` is the Engle (1982) Lagrange-multiplier test for
//! autoregressive conditional heteroskedasticity, exactly statsmodels
//! `het_arch(resid, nlags)` (which delegates to `acorr_lm(resid**2)`):
//! regress the squared series on its first `lags` squared lags plus a
//! constant over the `rows = n - lags` complete rows, then
//! `LM = rows * R^2` (chi-square, `lags` degrees of freedom) and the
//! auxiliary `F = (R^2/lags) / ((1 - R^2)/(rows - lags - 1))`.
//! `lags = 0` selects statsmodels' default `min(10, n // 5)`.
//!
//! # GARCH(1,1)
//!
//! `garch_volatility_series` fits the Gaussian quasi-maximum-likelihood
//! GARCH(1,1) with constant mean, arch
//! `arch_model(y, mean="Constant", vol="GARCH", p=1, q=1)`:
//!
//! `y_t = mu + eps_t`, `eps_t = sqrt(sigma2_t) z_t`,
//! `sigma2_t = omega + alpha eps_{t-1}^2 + beta sigma2_{t-1}`.
//!
//! The recursion is initialised with arch's EWMA backcast (decay `0.94`
//! over the first `min(75, n)` residuals around the sample mean), and the
//! likelihood is arch's Gaussian
//! `-0.5 sum(log(2 pi) + log(sigma2_t) + eps_t^2/sigma2_t)`. The fit uses
//! the existing bounded multi-start Nelder-Mead optimiser
//! ([`crate::statespace::optimise_bounded`]) in coordinates that enforce
//! `omega > 0` (log scale) and `alpha + beta < 1` (beta is
//! `(1 - alpha) * fraction`), so the process is strictly stationary by
//! construction. Starts are arch's own starting-value grid winner plus
//! four fixed interior points. The deterministic work budget is
//! [`MAX_GARCH_FIT_VISITS`] sample visits, charged for the starting grid,
//! every optimiser evaluation, the returned variance path and the
//! forecast horizon; the per-start evaluation count is derived from it.
//!
//! The flat result is `[mu, omega, alpha, beta, persistence,
//! log_likelihood, aic, bic, sigma2_0..sigma2_{n-1}, forecast_1..
//! forecast_h]` with `persistence = alpha + beta`,
//! `AIC = -2 l + 2 k` and `BIC = -2 l + k log n` for the `k = 4` fitted
//! parameters (mu, omega, alpha, beta), arch's convention.
//!
//! # GJR-GARCH(1,1)
//!
//! `gjr_garch_volatility_series` extends the same core to the GJR
//! (threshold) asymmetric model, arch
//! `arch_model(y, mean="Constant", vol="GARCH", p=1, o=1, q=1)`:
//!
//! `sigma2_t = omega + (alpha + gamma I(eps_{t-1} < 0)) eps_{t-1}^2`
//! `+ beta sigma2_{t-1}`.
//!
//! It shares the constant mean, the EWMA backcast and the Gaussian
//! likelihood above (the first recursion step uses arch's
//! `0.5 * backcast` weight on the asymmetric term). The optimiser
//! coordinates enforce `omega > 0`, `alpha >= 0`, `alpha + gamma >= 0`,
//! `beta >= 0` and `alpha + beta + gamma/2 < 1`: arch's effective
//! `p = o = 1` constraint set, whose asymmetric row is
//! `alpha + gamma >= 0` (so `gamma` may be negative, inverse leverage,
//! exactly as arch permits). The flat result is `[mu, omega, alpha,
//! gamma, beta, persistence, log_likelihood, aic, bic, sigma2_0..
//! sigma2_{n-1}, forecast_1..forecast_h]` with
//! `persistence = alpha + beta + gamma/2`, the `k = 5` criteria
//! `AIC = -2 l + 10` and `BIC = -2 l + 5 log n`, and the same
//! forecast recursion (`E[sigma2_{T+h}]`, the first step from the last
//! residual's sign, later steps at the persistence rate).
//!
//! # EGARCH(1,1)
//!
//! `egarch_volatility_series` adds the exponential (log-variance)
//! asymmetric model, arch `arch_model(y, mean="Constant", vol="EGARCH",
//! p=1, o=1, q=1)`:
//!
//! `ln sigma2_t = omega + alpha (|z_{t-1}| - E|z|) + gamma z_{t-1} +
//! beta ln sigma2_{t-1}` with `z_t = eps_t / sigma_t`, a constant mean,
//! normal innovations (`E|z| = sqrt(2/pi)`), the same EWMA backcast (in
//! logs, arch's `backcast_transform`) and Gaussian likelihood. The
//! variance is `exp(ln sigma2)`, strictly positive by construction, and
//! stationarity is enforced as `0 <= beta < 1` (arch's `sum beta <= 1`
//! constraint, interior in the optimiser box). The flat result is
//! `[mu, omega, alpha, gamma, beta, persistence, log_likelihood, aic,
//! bic, sigma2 (n), forecasts (h)]` with `persistence = beta` and the
//! `k = 5` criteria. The first forecast is the exact one-step
//! `exp(ln sigma2_{T+1})` (arch's analytic EGARCH forecast); later steps
//! are the exact normal expectation `E[sigma2_{T+h}]` of the
//! log-variance recursion, which arch only exposes by simulation.
//!
//! Every degenerate case is a stable `Result` error, never NaN: a
//! constant series `ZERO_VARIANCE`, fewer than ten observations
//! `INSUFFICIENT_SAMPLES`, a non-positive conditional variance
//! `NON_POSITIVE_VARIANCE`, an overflowing variance or likelihood
//! `NON_FINITE_RESULT`, and no finite likelihood at any start (or a
//! residual scale with unrepresentable optimiser bounds)
//! `GARCH_NON_CONVERGENCE`.

use crate::error::SeriesError;
use crate::forecast::validate_forecast_horizon;
use crate::limits::{MAX_DESIGN_ENTRIES, MAX_GARCH_FIT_VISITS, MAX_QR_WORK};
use crate::special_functions::{chi2_sf, f_sf};
use crate::statespace::optimise_bounded;
use crate::stats::least_squares_qr;
use crate::validation::{
    checked_work, finite_checked, finite_sum, max_value, mean_from_sum, min_value, validate_series,
};

/// Minimum observations accepted by the GARCH fit (enough to identify
/// the four parameters and run the likelihood recursion meaningfully).
const GARCH_MIN_OBSERVATIONS: usize = 10;

/// Fitted parameter count: `mu`, `omega`, `alpha`, `beta`.
const GARCH_PARAMETER_COUNT: usize = 4;

/// Fitted GJR-GARCH parameter count: `mu`, `omega`, `alpha`, `gamma`,
/// `beta`.
const GJR_GARCH_PARAMETER_COUNT: usize = 5;

/// Number of deterministic optimiser starts.
const GARCH_START_COUNT: usize = 5;

/// Likelihood evaluations in arch's starting-value grid
/// (`4` persistence candidates times `4` alpha candidates).
const GARCH_STARTING_GRID_EVALUATIONS: usize = 16;

/// Likelihood evaluations in arch's GJR starting-value grid
/// (`4` persistence candidates times `4` alpha times `4` gamma
/// candidates).
const GJR_GARCH_STARTING_GRID_EVALUATIONS: usize = 64;

/// Evaluation ceiling per optimiser start.
const GARCH_MAX_EVALS_PER_START: usize = 2_000;

/// Evaluation floor per start: below it the search is too short to be
/// meaningful, so the call errors `TooMuchWork`.
const GARCH_MIN_EVALS_PER_START: usize = 100;

/// Backcast EWMA decay (arch's `0.94`).
const GARCH_BACKCAST_DECAY: f64 = 0.94;

/// Backcast maximum number of residuals (arch's `75`).
const GARCH_BACKCAST_POINTS: usize = 75;

/// ARCH-LM result: the LM statistic and its chi-square p-value, the
/// auxiliary F statistic and its p-value, and the resolved lag count.
#[derive(Debug, PartialEq)]
pub(crate) struct ArchLmResult {
    pub(crate) statistic: f64,
    pub(crate) p_value: f64,
    pub(crate) f_statistic: f64,
    pub(crate) f_p_value: f64,
    pub(crate) lags: usize,
}

/// GARCH(1,1) constant-mean fit: parameters, persistence,
/// log-likelihood, information criteria, the in-sample
/// conditional-variance path and the multi-step variance forecasts.
#[derive(Debug, PartialEq)]
pub(crate) struct GarchResult {
    pub(crate) mu: f64,
    pub(crate) omega: f64,
    pub(crate) alpha: f64,
    pub(crate) beta: f64,
    pub(crate) persistence: f64,
    pub(crate) log_likelihood: f64,
    pub(crate) aic: f64,
    pub(crate) bic: f64,
    pub(crate) conditional_variance: Vec<f64>,
    pub(crate) forecasts: Vec<f64>,
}

/// GJR-GARCH(1,1) constant-mean fit: the asymmetric parameters,
/// persistence, log-likelihood, information criteria, the in-sample
/// conditional-variance path and the multi-step variance forecasts.
#[derive(Debug, PartialEq)]
pub(crate) struct GjrGarchResult {
    pub(crate) mu: f64,
    pub(crate) omega: f64,
    pub(crate) alpha: f64,
    pub(crate) gamma: f64,
    pub(crate) beta: f64,
    pub(crate) persistence: f64,
    pub(crate) log_likelihood: f64,
    pub(crate) aic: f64,
    pub(crate) bic: f64,
    pub(crate) conditional_variance: Vec<f64>,
    pub(crate) forecasts: Vec<f64>,
}

/// Engle's ARCH-LM test (statsmodels `het_arch`, contract §10.17).
///
/// `lags = 0` is statsmodels' default `min(10, n // 5)`; an explicit lag
/// must leave a positive residual degrees of freedom
/// (`n > 2 * lags + 1`). The squared-series auxiliary regression runs
/// through the shared Householder QR at [`MAX_QR_WORK`] and its design at
/// [`MAX_DESIGN_ENTRIES`], both checked before the design is allocated.
#[allow(
    clippy::float_cmp,
    reason = "exact equality: a series is constant iff min and max are the identical value; an epsilon margin would misclassify near-constant series"
)]
pub(crate) fn compute_arch_lm(
    timestamps_ms: &[i64],
    values: &[f64],
    lags: u32,
) -> Result<ArchLmResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let n = values.len();
    let lags_usize = usize::try_from(lags).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let maxlag = if lags == 0 {
        (n / 5).min(10)
    } else {
        lags_usize
    };
    if maxlag == 0 {
        // statsmodels' default resolves to zero lags below five samples,
        // leaving only the intercept: the F statistic is 0/0 there.
        return Err(SeriesError::InsufficientSamples {
            required: 5,
            actual: n,
        });
    }
    if maxlag >= n {
        return Err(SeriesError::LagTooLarge {
            max_lag: u32::try_from(maxlag).map_err(|_| SeriesError::ArithmeticOverflow)?,
            max_allowed: i64::try_from(n - 1).map_err(|_| SeriesError::ArithmeticOverflow)?,
        });
    }
    // A constant series has no variation to explain (statsmodels'
    // squared-regression R^2 is undefined); the contract errors.
    if min_value(values)? == max_value(values)? {
        return Err(SeriesError::ZeroVariance);
    }
    let rows = n - maxlag;
    let parameters = maxlag + 1;
    if rows <= parameters {
        return Err(SeriesError::InsufficientObservations {
            observations: rows,
            parameters,
        });
    }
    let entries = (rows as u128)
        .checked_mul(parameters as u128)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if entries > MAX_DESIGN_ENTRIES as u128 {
        return Err(SeriesError::DesignTooLarge {
            entries,
            limit: MAX_DESIGN_ENTRIES,
        });
    }
    let qr_work = (rows as u128)
        .checked_mul((parameters as u128).pow(2))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    checked_work("arch_lm_test_series", qr_work, MAX_QR_WORK)?;
    let mut response = Vec::with_capacity(rows);
    let mut augmented = vec![0.0_f64; rows * (parameters + 1)];
    for row in 0..rows {
        let index = row + maxlag;
        let base = row * (parameters + 1);
        augmented[base] = 1.0;
        for lag in 1..=maxlag {
            let value = values[index - lag];
            augmented[base + lag] = finite_checked(value * value)?;
        }
        let squared = finite_checked(values[index] * values[index])?;
        augmented[base + parameters] = squared;
        response.push(squared);
    }
    let (_, ssr, _) = least_squares_qr(&mut augmented, rows, parameters, false)?;
    let mean = mean_from_sum(finite_sum(&response)?, rows)?;
    let mut total = 0.0_f64;
    for &value in &response {
        let centred = value - mean;
        total += centred * centred;
        if !total.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
    }
    if total == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    let r_squared = 1.0 - ssr / total;
    #[allow(
        clippy::cast_precision_loss,
        reason = "rows and lag count are in-memory lengths far below 2^53"
    )]
    let rows_f = rows as f64;
    #[allow(
        clippy::cast_precision_loss,
        reason = "rows and lag count are in-memory lengths far below 2^53"
    )]
    let lags_f = maxlag as f64;
    #[allow(
        clippy::cast_precision_loss,
        reason = "rows and lag count are in-memory lengths far below 2^53"
    )]
    let residual_df = (rows - parameters) as f64;
    let statistic = finite_checked(rows_f * r_squared)?;
    let p_value = finite_checked(chi2_sf(statistic, lags_f))?;
    let f_statistic = finite_checked((r_squared / lags_f) / ((1.0 - r_squared) / residual_df))?;
    let f_p_value = finite_checked(f_sf(f_statistic, lags_f, residual_df))?;
    Ok(ArchLmResult {
        statistic,
        p_value,
        f_statistic,
        f_p_value,
        lags: maxlag,
    })
}

/// arch's EWMA backcast from the residuals around the sample mean:
/// `tau = min(75, n)` weights `0.94^j` (normalised) on the first `tau`
/// squared residuals.
fn garch_backcast(residuals: &[f64]) -> Result<f64, SeriesError> {
    let tau = residuals.len().min(GARCH_BACKCAST_POINTS);
    if tau == 0 {
        return Err(SeriesError::EmptyInput);
    }
    let mut numerator = 0.0_f64;
    let mut denominator = 0.0_f64;
    let mut weight = 1.0_f64;
    for &residual in residuals.iter().take(tau) {
        numerator += weight * residual * residual;
        denominator += weight;
        weight *= GARCH_BACKCAST_DECAY;
        if !(numerator.is_finite() && denominator.is_finite()) {
            return Err(SeriesError::NonFiniteResult);
        }
    }
    let backcast = numerator / denominator;
    if !backcast.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(backcast)
}

/// One GARCH(1,1) conditional-variance recursion step from the previous
/// variance and innovation (the backcast supplies both before sample 0).
fn garch_variance_step(omega: f64, alpha: f64, beta: f64, innovation: f64, previous: f64) -> f64 {
    omega + alpha * innovation + beta * previous
}

/// Gaussian negative log-likelihood of the constant-mean GARCH(1,1)
/// at `(mu, omega, alpha, beta)`, streamed over the series (no
/// per-evaluation allocation). Invalid states return `f64::INFINITY` so
/// the simplex avoids or shrinks away from them.
fn garch_negative_loglikelihood(
    values: &[f64],
    backcast: f64,
    mu: f64,
    omega: f64,
    alpha: f64,
    beta: f64,
) -> f64 {
    if !(mu.is_finite()
        && omega.is_finite()
        && alpha.is_finite()
        && beta.is_finite()
        && omega > 0.0
        && alpha >= 0.0
        && beta >= 0.0
        && alpha + beta < 1.0)
    {
        return f64::INFINITY;
    }
    let mut previous = backcast;
    let mut total = 0.0_f64;
    for (index, &value) in values.iter().enumerate() {
        let innovation = if index == 0 {
            backcast
        } else {
            let residual = values[index - 1] - mu;
            residual * residual
        };
        let variance = garch_variance_step(omega, alpha, beta, innovation, previous);
        if !(variance.is_finite() && variance > 0.0) {
            return f64::INFINITY;
        }
        let residual = value - mu;
        total += std::f64::consts::TAU.ln() + variance.ln() + residual * residual / variance;
        if !total.is_finite() {
            return f64::INFINITY;
        }
        previous = variance;
    }
    0.5 * total
}

/// The conditional-variance path and log-likelihood of one parameter
/// point, with the same guards as the objective but as stable errors for
/// the final (returned) fit.
fn garch_path_and_loglikelihood(
    values: &[f64],
    backcast: f64,
    mu: f64,
    omega: f64,
    alpha: f64,
    beta: f64,
) -> Result<(Vec<f64>, f64), SeriesError> {
    let mut path = Vec::with_capacity(values.len());
    let mut previous = backcast;
    let mut total = 0.0_f64;
    for (index, &value) in values.iter().enumerate() {
        let innovation = if index == 0 {
            backcast
        } else {
            let residual = values[index - 1] - mu;
            residual * residual
        };
        let variance = garch_variance_step(omega, alpha, beta, innovation, previous);
        if !variance.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        if variance <= 0.0 {
            return Err(SeriesError::NonPositiveVariance { index });
        }
        let residual = value - mu;
        total += std::f64::consts::TAU.ln() + variance.ln() + residual * residual / variance;
        if !total.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        path.push(variance);
        previous = variance;
    }
    Ok((path, -0.5 * total))
}

/// arch's volatility starting-value grid winner: for
/// `(alpha, abg)` in `{0.01, 0.05, 0.1, 0.2} x {0.5, 0.7, 0.9, 0.98}` the
/// candidate `(omega, alpha, beta) = ((1 - abg) * target, alpha,
/// abg - alpha)` with `target` the mean squared residual, keeping the
/// highest Gaussian likelihood at the fixed sample-mean location.
fn garch_starting_values(
    values: &[f64],
    mean: f64,
    backcast: f64,
    target: f64,
) -> Result<[f64; GARCH_PARAMETER_COUNT], SeriesError> {
    let mut best: Option<([f64; GARCH_PARAMETER_COUNT], f64)> = None;
    for abg in [0.5_f64, 0.7, 0.9, 0.98] {
        for alpha in [0.01_f64, 0.05, 0.1, 0.2] {
            let beta = abg - alpha;
            let omega = (1.0 - abg) * target;
            let candidate = [mean, omega, alpha, beta];
            let value = garch_negative_loglikelihood(values, backcast, mean, omega, alpha, beta);
            if best
                .as_ref()
                .is_none_or(|(_, best_value)| value < *best_value)
            {
                best = Some((candidate, value));
            }
        }
    }
    best.map(|(candidate, _)| candidate)
        .ok_or(SeriesError::GarchNonConvergence)
}

/// Decode optimiser coordinates `[mu, log omega, alpha, beta fraction]`
/// into `(mu, omega, alpha, beta)`; `None` when a value overflows.
fn garch_decode(coordinates: &[f64]) -> Option<[f64; GARCH_PARAMETER_COUNT]> {
    let &[mu, log_omega, alpha, beta_fraction] = coordinates else {
        return None;
    };
    let omega = log_omega.exp();
    let beta = (1.0 - alpha) * beta_fraction;
    if !(mu.is_finite()
        && omega.is_finite()
        && alpha.is_finite()
        && beta.is_finite()
        && omega > 0.0
        && alpha >= 0.0
        && beta >= 0.0
        && alpha + beta < 1.0)
    {
        return None;
    }
    Some([mu, omega, alpha, beta])
}

/// Multi-step variance forecasts `E[sigma2_{T+h}]`: the one-step
/// recursion from the last innovation/variance, then the persistence
/// recursion. Non-finite values (overflow) are `NonFiniteResult`; a
/// zero/negative variance is `NonPositiveVariance` at the flat index
/// `path_len + step` so it is never confused with an overflow.
fn garch_variance_forecasts(
    omega: f64,
    alpha: f64,
    beta: f64,
    last_innovation: f64,
    last_variance: f64,
    horizon: usize,
    path_len: usize,
) -> Result<Vec<f64>, SeriesError> {
    let persistence = alpha + beta;
    let mut forecasts = Vec::with_capacity(horizon);
    let mut previous = garch_variance_step(omega, alpha, beta, last_innovation, last_variance);
    for step in 0..horizon {
        if !previous.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        if previous <= 0.0 {
            return Err(SeriesError::NonPositiveVariance {
                index: path_len + step,
            });
        }
        forecasts.push(previous);
        previous = omega + persistence * previous;
    }
    Ok(forecasts)
}

/// Sample mean, arch's EWMA backcast and the mean squared residual
/// target shared by the GARCH-family fits.
fn garch_fit_scale(values: &[f64]) -> Result<(f64, f64, f64), SeriesError> {
    let sum = finite_sum(values)?;
    let mean = mean_from_sum(sum, values.len())?;
    let residuals: Vec<f64> = values
        .iter()
        .map(|&value| value - mean)
        .collect::<Vec<f64>>();
    for &residual in &residuals {
        if !residual.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
    }
    let backcast = garch_backcast(&residuals)?;
    let mut squares = 0.0_f64;
    for &residual in &residuals {
        squares += residual * residual;
        if !squares.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "observation count is an in-memory length far below 2^53"
    )]
    let count = values.len() as f64;
    let target = squares / count;
    if target <= 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    Ok((mean, backcast, target))
}

/// Evaluations per optimiser start for a GARCH-family fit, derived so
/// that the whole deterministic charge -- the starting grid, every
/// optimiser evaluation and the returned variance path, plus the
/// forecast horizon -- fits [`MAX_GARCH_FIT_VISITS`]:
/// `(starts * evaluations + starting_grid + 1) * n + horizon`.
fn garch_evaluations_per_start(
    observations: usize,
    horizon: usize,
    operation: &'static str,
    starting_grid_evaluations: usize,
) -> Result<usize, SeriesError> {
    let starts = u128::try_from(GARCH_START_COUNT).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let observations = u128::try_from(observations).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let fixed_passes = u128::try_from(starting_grid_evaluations + 1)
        .map_err(|_| SeriesError::ArithmeticOverflow)?;
    let horizon_work = u128::try_from(horizon).unwrap_or(u128::MAX);
    let budget =
        u128::try_from(MAX_GARCH_FIT_VISITS).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let affordable_passes = budget / observations;
    let per_start = affordable_passes
        .saturating_sub(fixed_passes)
        .checked_div(starts)
        .unwrap_or(0);
    let evaluations = per_start.min(GARCH_MAX_EVALS_PER_START as u128);
    if evaluations < GARCH_MIN_EVALS_PER_START as u128 {
        return Err(SeriesError::TooMuchWork {
            operation,
            work: starts
                .saturating_mul(GARCH_MIN_EVALS_PER_START as u128)
                .saturating_add(fixed_passes)
                .saturating_mul(observations)
                .saturating_add(horizon_work),
            limit: MAX_GARCH_FIT_VISITS,
        });
    }
    let evaluations = usize::try_from(evaluations).map_err(|_| SeriesError::ArithmeticOverflow)?;
    checked_work(
        operation,
        starts
            .saturating_mul(evaluations as u128)
            .saturating_add(fixed_passes)
            .saturating_mul(observations)
            .saturating_add(horizon_work),
        MAX_GARCH_FIT_VISITS,
    )?;
    Ok(evaluations)
}

/// Fit the constant-mean GARCH(1,1) and forecast `horizon` variance steps
/// (contract §10.17; see the module docs).
#[allow(
    clippy::float_cmp,
    reason = "exact equality: a series is constant iff min and max are the identical value; an epsilon margin would misclassify near-constant series"
)]
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive validate/budget/optimise/forecast pipeline sharing the backcast, bounds and fitted parameters; splitting it would thread that state through helpers without adding reuse"
)]
pub(crate) fn compute_garch_volatility(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<GarchResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon = validate_forecast_horizon(horizon)?;
    let n = values.len();
    if n < GARCH_MIN_OBSERVATIONS {
        return Err(SeriesError::InsufficientSamples {
            required: GARCH_MIN_OBSERVATIONS,
            actual: n,
        });
    }
    if min_value(values)? == max_value(values)? {
        return Err(SeriesError::ZeroVariance);
    }
    let (mean, backcast, target) = garch_fit_scale(values)?;
    let evaluations = garch_evaluations_per_start(
        n,
        horizon,
        "garch_volatility_series",
        GARCH_STARTING_GRID_EVALUATIONS,
    )?;

    let low = min_value(values)?;
    let high = max_value(values)?;
    let span = high - low;
    let bounds = [
        (low - span, high + span),
        ((target * 1e-8).ln(), (target * 1e4).ln()),
        (0.0, 0.999_999),
        (0.0, 1.0),
    ];
    let arch_start = garch_starting_values(values, mean, backcast, target)?;
    let fixed: [[f64; GARCH_PARAMETER_COUNT]; 4] = [
        [mean, 0.05 * target, 0.05, 0.90],
        [mean, 0.05 * target, 0.10, 0.80],
        [mean, 0.10 * target, 0.20, 0.70],
        [mean, 0.20 * target, 0.05, 0.50],
    ];
    // Optimiser coordinates are the mapped values inside the bounds:
    // `[mu, log omega, alpha, beta fraction]`.
    let to_coordinates = |parameters: &[f64; GARCH_PARAMETER_COUNT]| -> [f64; 4] {
        [
            parameters[0],
            parameters[1].ln(),
            parameters[2],
            parameters[3] / (1.0 - parameters[2]),
        ]
    };
    let mut starts: Vec<[f64; 4]> = Vec::with_capacity(GARCH_START_COUNT);
    starts.push(to_coordinates(&arch_start));
    starts.extend(fixed.iter().map(to_coordinates));
    let start_refs: Vec<&[f64]> = starts.iter().map(<[f64; 4]>::as_slice).collect();
    let objective = |coordinates: &[f64]| -> f64 {
        match garch_decode(coordinates) {
            Some([mu, omega, alpha, beta]) => {
                garch_negative_loglikelihood(values, backcast, mu, omega, alpha, beta)
            }
            None => f64::INFINITY,
        }
    };
    let optimised = optimise_bounded(&start_refs, &bounds, evaluations, objective).map_err(
        |error| match error {
            SeriesError::NonFiniteResult => SeriesError::GarchNonConvergence,
            other => other,
        },
    )?;
    let [mu, omega, alpha, beta] =
        garch_decode(&optimised.parameters).ok_or(SeriesError::GarchNonConvergence)?;
    let (conditional_variance, log_likelihood) =
        garch_path_and_loglikelihood(values, backcast, mu, omega, alpha, beta)?;
    if !log_likelihood.is_finite() {
        return Err(SeriesError::GarchNonConvergence);
    }
    let persistence = finite_checked(alpha + beta)?;
    if persistence >= 1.0 {
        // Enforced by the parameter transform; a rounding escape is a
        // failed fit, never an unstable forecast.
        return Err(SeriesError::GarchNonConvergence);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "parameter count is a small fixed constant"
    )]
    let parameters = GARCH_PARAMETER_COUNT as f64;
    #[allow(
        clippy::cast_precision_loss,
        reason = "observation count is an in-memory length far below 2^53"
    )]
    let observations_f = n as f64;
    let aic = finite_checked(-2.0 * log_likelihood + 2.0 * parameters)?;
    let bic = finite_checked(-2.0 * log_likelihood + parameters * observations_f.ln())?;

    // h-step variance forecasts: the one-step recursion from the last
    // innovation/variance, then the persistence recursion. arch's
    // forecast for step h is the expectation of sigma2 at T+h.
    let last_residual = values[n - 1] - mu;
    let last_variance = *conditional_variance
        .last()
        .ok_or(SeriesError::EmptyResult)?;
    let forecasts = garch_variance_forecasts(
        omega,
        alpha,
        beta,
        last_residual * last_residual,
        last_variance,
        horizon,
        conditional_variance.len(),
    )?;
    Ok(GarchResult {
        mu,
        omega,
        alpha,
        beta,
        persistence,
        log_likelihood,
        aic,
        bic,
        conditional_variance,
        forecasts,
    })
}

/// Public convenience wrapper used by the workflow/WASM layer: fit a
/// constant-mean GARCH(1,1) and return the variance forecasts together
/// with AIC/BIC.
/// Fit a constant-mean GARCH(1,1) and return variance forecasts with AIC/BIC.
///
/// # Errors
///
/// Returns an error for invalid inputs or a failed/non-converged fit.
pub(crate) fn compute_garch_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<(Vec<f64>, f64, f64), SeriesError> {
    let result = compute_garch_volatility(timestamps_ms, values, horizon)?;
    Ok((result.forecasts, result.aic, result.bic))
}

/// One GJR-GARCH(1,1) conditional-variance recursion step:
/// `omega + (alpha + gamma * asymmetric) * innovation + beta * previous`.
/// `asymmetric` is `1` for a negative lagged innovation, `0` otherwise
/// and `0.5` for arch's initial backcast.
fn gjr_garch_variance_step(
    omega: f64,
    alpha: f64,
    gamma: f64,
    beta: f64,
    innovation: f64,
    asymmetric: f64,
    previous: f64,
) -> f64 {
    omega + (alpha + gamma * asymmetric) * innovation + beta * previous
}

/// Gaussian negative log-likelihood of the constant-mean GJR-GARCH(1,1)
/// at `(mu, omega, alpha, gamma, beta)`, streamed over the series.
/// Invalid states return `f64::INFINITY` so the simplex avoids them.
fn gjr_garch_negative_loglikelihood(
    values: &[f64],
    backcast: f64,
    mu: f64,
    omega: f64,
    alpha: f64,
    gamma: f64,
    beta: f64,
) -> f64 {
    let persistence = alpha + beta + gamma / 2.0;
    if !(mu.is_finite()
        && omega.is_finite()
        && alpha.is_finite()
        && gamma.is_finite()
        && beta.is_finite()
        && omega > 0.0
        && alpha >= 0.0
        && alpha + gamma >= 0.0
        && beta >= 0.0
        && persistence < 1.0)
    {
        return f64::INFINITY;
    }
    let mut previous = backcast;
    let mut total = 0.0_f64;
    for (index, &value) in values.iter().enumerate() {
        let (innovation, asymmetric) = if index == 0 {
            (backcast, 0.5)
        } else {
            let residual = values[index - 1] - mu;
            (residual * residual, if residual < 0.0 { 1.0 } else { 0.0 })
        };
        let variance =
            gjr_garch_variance_step(omega, alpha, gamma, beta, innovation, asymmetric, previous);
        if !(variance.is_finite() && variance > 0.0) {
            return f64::INFINITY;
        }
        let residual = value - mu;
        total += std::f64::consts::TAU.ln() + variance.ln() + residual * residual / variance;
        if !total.is_finite() {
            return f64::INFINITY;
        }
        previous = variance;
    }
    0.5 * total
}

/// The GJR-GARCH(1,1) conditional-variance path and log-likelihood of
/// one parameter point, with the objective's guards as stable errors.
fn gjr_garch_path_and_loglikelihood(
    values: &[f64],
    backcast: f64,
    mu: f64,
    omega: f64,
    alpha: f64,
    gamma: f64,
    beta: f64,
) -> Result<(Vec<f64>, f64), SeriesError> {
    let mut path = Vec::with_capacity(values.len());
    let mut previous = backcast;
    let mut total = 0.0_f64;
    for (index, &value) in values.iter().enumerate() {
        let (innovation, asymmetric) = if index == 0 {
            (backcast, 0.5)
        } else {
            let residual = values[index - 1] - mu;
            (residual * residual, if residual < 0.0 { 1.0 } else { 0.0 })
        };
        let variance =
            gjr_garch_variance_step(omega, alpha, gamma, beta, innovation, asymmetric, previous);
        if !variance.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        if variance <= 0.0 {
            return Err(SeriesError::NonPositiveVariance { index });
        }
        let residual = value - mu;
        total += std::f64::consts::TAU.ln() + variance.ln() + residual * residual / variance;
        if !total.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        path.push(variance);
        previous = variance;
    }
    Ok((path, -0.5 * total))
}

/// arch's GJR starting-value grid winner: for `(alpha, gamma, abg)` in
/// `{0.01, 0.05, 0.1, 0.2}^2 x {0.5, 0.7, 0.9, 0.98}` the candidate
/// `(omega, alpha, gamma, beta) = ((1 - abg) * target, alpha, gamma,
/// abg - alpha - gamma/2)` with `target` the mean squared residual,
/// keeping the highest Gaussian likelihood at the fixed sample-mean
/// location. Candidates with a non-positive beta or a negative
/// `alpha + gamma` are outside arch's constraints and skipped.
fn gjr_garch_starting_values(
    values: &[f64],
    mean: f64,
    backcast: f64,
    target: f64,
) -> Result<[f64; GJR_GARCH_PARAMETER_COUNT], SeriesError> {
    let mut best: Option<([f64; GJR_GARCH_PARAMETER_COUNT], f64)> = None;
    for abg in [0.5_f64, 0.7, 0.9, 0.98] {
        for alpha in [0.01_f64, 0.05, 0.1, 0.2] {
            for gamma in [0.01_f64, 0.05, 0.1, 0.2] {
                let beta = abg - alpha - gamma / 2.0;
                let omega = (1.0 - abg) * target;
                if !(omega > 0.0 && beta > 0.0) {
                    continue;
                }
                let candidate = [mean, omega, alpha, gamma, beta];
                let value = gjr_garch_negative_loglikelihood(
                    values, backcast, mean, omega, alpha, gamma, beta,
                );
                if best
                    .as_ref()
                    .is_none_or(|(_, best_value)| value < *best_value)
                {
                    best = Some((candidate, value));
                }
            }
        }
    }
    best.map(|(candidate, _)| candidate)
        .ok_or(SeriesError::GarchNonConvergence)
}

/// Decode optimiser coordinates `[mu, log omega, alpha, gamma, beta
/// fraction]` into `(mu, omega, alpha, gamma, beta)` with
/// `beta = (1 - alpha - gamma/2) * fraction`; `None` when the point leaves
/// arch's constraints (`alpha + gamma < 0` or persistence `>= 1`) or a
/// value overflows.
fn gjr_garch_decode(coordinates: &[f64]) -> Option<[f64; GJR_GARCH_PARAMETER_COUNT]> {
    let &[mu, log_omega, alpha, gamma, beta_fraction] = coordinates else {
        return None;
    };
    let omega = log_omega.exp();
    let remaining = 1.0 - alpha - gamma / 2.0;
    let beta = remaining * beta_fraction;
    if !(mu.is_finite()
        && omega.is_finite()
        && alpha.is_finite()
        && gamma.is_finite()
        && beta.is_finite()
        && beta_fraction.is_finite()
        && omega > 0.0
        && alpha >= 0.0
        && alpha + gamma >= 0.0
        && beta >= 0.0
        && (0.0..=1.0).contains(&beta_fraction)
        && remaining > 0.0
        && alpha + beta + gamma / 2.0 < 1.0)
    {
        return None;
    }
    Some([mu, omega, alpha, gamma, beta])
}

/// Map fitted parameters to the optimiser coordinates of
/// [`gjr_garch_decode`]; `None` when a start is outside the interior.
fn gjr_garch_coordinates(
    parameters: &[f64; GJR_GARCH_PARAMETER_COUNT],
) -> Option<[f64; GJR_GARCH_PARAMETER_COUNT]> {
    let [mu, omega, alpha, gamma, beta] = *parameters;
    let remaining = 1.0 - alpha - gamma / 2.0;
    if !(mu.is_finite()
        && omega.is_finite()
        && omega > 0.0
        && alpha.is_finite()
        && alpha >= 0.0
        && gamma.is_finite()
        && alpha + gamma >= 0.0
        && beta.is_finite()
        && beta > 0.0
        && remaining > 0.0)
    {
        return None;
    }
    let fraction = beta / remaining;
    if !(fraction.is_finite() && fraction > 0.0 && fraction < 1.0) {
        return None;
    }
    Some([mu, omega.ln(), alpha, gamma, fraction])
}

/// Multi-step GJR-GARCH variance forecasts `E[sigma2_{T+h}]`: the
/// one-step recursion from the last innovation, its sign and variance,
/// then the persistence recursion. The error policy matches the
/// symmetric [`garch_variance_forecasts`].
#[allow(
    clippy::too_many_arguments,
    reason = "the recursion needs the four model parameters plus the last innovation/sign/variance, horizon and flat path offset"
)]
fn gjr_garch_variance_forecasts(
    omega: f64,
    alpha: f64,
    gamma: f64,
    beta: f64,
    last_innovation: f64,
    last_negative: bool,
    last_variance: f64,
    horizon: usize,
    path_len: usize,
) -> Result<Vec<f64>, SeriesError> {
    let persistence = alpha + beta + gamma / 2.0;
    let asymmetric = if last_negative { 1.0 } else { 0.0 };
    let mut forecasts = Vec::with_capacity(horizon);
    let mut previous = gjr_garch_variance_step(
        omega,
        alpha,
        gamma,
        beta,
        last_innovation,
        asymmetric,
        last_variance,
    );
    for step in 0..horizon {
        if !previous.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        if previous <= 0.0 {
            return Err(SeriesError::NonPositiveVariance {
                index: path_len + step,
            });
        }
        forecasts.push(previous);
        previous = omega + persistence * previous;
    }
    Ok(forecasts)
}

/// Fit the constant-mean GJR-GARCH(1,1) and forecast `horizon` variance
/// steps (contract §10.17; see the module docs).
#[allow(
    clippy::float_cmp,
    reason = "exact equality: a series is constant iff min and max are the identical value; an epsilon margin would misclassify near-constant series"
)]
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive validate/budget/optimise/forecast pipeline mirroring the symmetric GARCH fit; splitting it would thread the backcast, bounds and fitted parameters through helpers without adding reuse"
)]
pub(crate) fn compute_gjr_garch_volatility(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<GjrGarchResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon = validate_forecast_horizon(horizon)?;
    let n = values.len();
    if n < GARCH_MIN_OBSERVATIONS {
        return Err(SeriesError::InsufficientSamples {
            required: GARCH_MIN_OBSERVATIONS,
            actual: n,
        });
    }
    if min_value(values)? == max_value(values)? {
        return Err(SeriesError::ZeroVariance);
    }
    let (mean, backcast, target) = garch_fit_scale(values)?;
    let evaluations = garch_evaluations_per_start(
        n,
        horizon,
        "gjr_garch_volatility_series",
        GJR_GARCH_STARTING_GRID_EVALUATIONS,
    )?;

    let low = min_value(values)?;
    let high = max_value(values)?;
    let span = high - low;
    let bounds = [
        (low - span, high + span),
        ((target * 1e-8).ln(), (target * 1e4).ln()),
        (0.0, 0.999_999),
        (-0.999_999, 1.999_998),
        (0.0, 1.0),
    ];
    let arch_start = gjr_garch_starting_values(values, mean, backcast, target)?;
    let fixed: [[f64; GJR_GARCH_PARAMETER_COUNT]; 4] = [
        [mean, 0.05 * target, 0.05, 0.0, 0.90],
        [mean, 0.05 * target, 0.10, 0.05, 0.80],
        [mean, 0.10 * target, 0.20, 0.10, 0.70],
        [mean, 0.20 * target, 0.05, 0.20, 0.50],
    ];
    let mut starts: Vec<[f64; GJR_GARCH_PARAMETER_COUNT]> = Vec::with_capacity(GARCH_START_COUNT);
    if let Some(coordinates) = gjr_garch_coordinates(&arch_start) {
        starts.push(coordinates);
    }
    for parameters in &fixed {
        if let Some(coordinates) = gjr_garch_coordinates(parameters) {
            starts.push(coordinates);
        }
    }
    if starts.is_empty() {
        return Err(SeriesError::GarchNonConvergence);
    }
    let start_refs: Vec<&[f64]> = starts.iter().map(<[f64; 5]>::as_slice).collect();
    let objective = |coordinates: &[f64]| -> f64 {
        match gjr_garch_decode(coordinates) {
            Some([mu, omega, alpha, gamma, beta]) => {
                gjr_garch_negative_loglikelihood(values, backcast, mu, omega, alpha, gamma, beta)
            }
            None => f64::INFINITY,
        }
    };
    let optimised = optimise_bounded(&start_refs, &bounds, evaluations, objective).map_err(
        |error| match error {
            SeriesError::NonFiniteResult => SeriesError::GarchNonConvergence,
            other => other,
        },
    )?;
    let [mu, omega, alpha, gamma, beta] =
        gjr_garch_decode(&optimised.parameters).ok_or(SeriesError::GarchNonConvergence)?;
    let (conditional_variance, log_likelihood) =
        gjr_garch_path_and_loglikelihood(values, backcast, mu, omega, alpha, gamma, beta)?;
    if !log_likelihood.is_finite() {
        return Err(SeriesError::GarchNonConvergence);
    }
    let persistence = finite_checked(alpha + beta + gamma / 2.0)?;
    if persistence >= 1.0 {
        // Enforced by the parameter transform; a rounding escape is a
        // failed fit, never an unstable forecast.
        return Err(SeriesError::GarchNonConvergence);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "parameter count is a small fixed constant"
    )]
    let parameters = GJR_GARCH_PARAMETER_COUNT as f64;
    #[allow(
        clippy::cast_precision_loss,
        reason = "observation count is an in-memory length far below 2^53"
    )]
    let observations_f = n as f64;
    let aic = finite_checked(-2.0 * log_likelihood + 2.0 * parameters)?;
    let bic = finite_checked(-2.0 * log_likelihood + parameters * observations_f.ln())?;

    let last_residual = values[n - 1] - mu;
    let last_variance = *conditional_variance
        .last()
        .ok_or(SeriesError::EmptyResult)?;
    let forecasts = gjr_garch_variance_forecasts(
        omega,
        alpha,
        gamma,
        beta,
        last_residual * last_residual,
        last_residual < 0.0,
        last_variance,
        horizon,
        conditional_variance.len(),
    )?;
    Ok(GjrGarchResult {
        mu,
        omega,
        alpha,
        gamma,
        beta,
        persistence,
        log_likelihood,
        aic,
        bic,
        conditional_variance,
        forecasts,
    })
}

/// Fitted EGARCH parameter count: `mu`, `omega`, `alpha`, `gamma`,
/// `beta`.
const EGARCH_PARAMETER_COUNT: usize = 5;

/// Likelihood evaluations in arch's EGARCH starting-value grid
/// (`4` alpha times `3` gamma times `4` beta candidates).
const EGARCH_STARTING_GRID_EVALUATIONS: usize = 48;

/// `E|z| = sqrt(2/pi)` for standard normal innovations (arch's
/// `SQRT2_OV_PI`).
const EGARCH_ABS_NORMAL_MEAN: f64 = 0.797_884_560_802_865_4;

/// EGARCH(1,1) constant-mean fit: the log-variance parameters,
/// persistence (`beta`), log-likelihood, information criteria, the
/// in-sample conditional-variance path and the multi-step variance
/// forecasts.
#[derive(Debug, PartialEq)]
pub(crate) struct EgarchResult {
    pub(crate) mu: f64,
    pub(crate) omega: f64,
    pub(crate) alpha: f64,
    pub(crate) gamma: f64,
    pub(crate) beta: f64,
    pub(crate) persistence: f64,
    pub(crate) log_likelihood: f64,
    pub(crate) aic: f64,
    pub(crate) bic: f64,
    pub(crate) conditional_variance: Vec<f64>,
    pub(crate) forecasts: Vec<f64>,
}

/// One EGARCH(1,1) log-variance recursion step from the standardised
/// innovation `z` and the previous log variance.
fn egarch_log_variance_step(
    omega: f64,
    alpha: f64,
    gamma: f64,
    beta: f64,
    z: f64,
    previous: f64,
) -> f64 {
    omega + alpha * (z.abs() - EGARCH_ABS_NORMAL_MEAN) + gamma * z + beta * previous
}

/// Gaussian negative log-likelihood of the constant-mean EGARCH(1,1)
/// at `(mu, omega, alpha, gamma, beta)`, streamed over the series.
/// Invalid states (non-finite log variance, overflowed or underflowed
/// variance) return `f64::INFINITY` so the simplex avoids them.
fn egarch_negative_loglikelihood(
    values: &[f64],
    backcast: f64,
    mu: f64,
    omega: f64,
    alpha: f64,
    gamma: f64,
    beta: f64,
) -> f64 {
    if !(mu.is_finite()
        && omega.is_finite()
        && alpha.is_finite()
        && gamma.is_finite()
        && beta.is_finite()
        && (0.0..1.0).contains(&beta))
    {
        return f64::INFINITY;
    }
    let mut previous_log = backcast;
    let mut previous_variance = backcast.exp();
    if !(previous_variance.is_finite() && previous_variance > 0.0) {
        return f64::INFINITY;
    }
    let mut total = 0.0_f64;
    for (index, &value) in values.iter().enumerate() {
        let log_variance = if index == 0 {
            // arch omits the innovation terms before the first residual:
            // the initial log variance is omega + beta * backcast.
            omega + beta * previous_log
        } else {
            let z = (values[index - 1] - mu) / previous_variance.sqrt();
            egarch_log_variance_step(omega, alpha, gamma, beta, z, previous_log)
        };
        if !log_variance.is_finite() {
            return f64::INFINITY;
        }
        let variance = log_variance.exp();
        if !(variance.is_finite() && variance > 0.0) {
            return f64::INFINITY;
        }
        let residual = value - mu;
        total += std::f64::consts::TAU.ln() + log_variance + residual * residual / variance;
        if !total.is_finite() {
            return f64::INFINITY;
        }
        previous_log = log_variance;
        previous_variance = variance;
    }
    0.5 * total
}

/// The EGARCH(1,1) conditional-variance path and log-likelihood of one
/// parameter point, with the objective's guards as stable errors.
fn egarch_path_and_loglikelihood(
    values: &[f64],
    backcast: f64,
    mu: f64,
    omega: f64,
    alpha: f64,
    gamma: f64,
    beta: f64,
) -> Result<(Vec<f64>, f64), SeriesError> {
    let mut path = Vec::with_capacity(values.len());
    let mut previous_log = backcast;
    let mut previous_variance = backcast.exp();
    if !(previous_variance.is_finite() && previous_variance > 0.0) {
        return Err(SeriesError::NonFiniteResult);
    }
    let mut total = 0.0_f64;
    for (index, &value) in values.iter().enumerate() {
        let log_variance = if index == 0 {
            omega + beta * previous_log
        } else {
            let z = (values[index - 1] - mu) / previous_variance.sqrt();
            egarch_log_variance_step(omega, alpha, gamma, beta, z, previous_log)
        };
        if !log_variance.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        let variance = log_variance.exp();
        if !variance.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        if variance <= 0.0 {
            return Err(SeriesError::NonPositiveVariance { index });
        }
        let residual = value - mu;
        total += std::f64::consts::TAU.ln() + log_variance + residual * residual / variance;
        if !total.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        path.push(variance);
        previous_log = log_variance;
        previous_variance = variance;
    }
    Ok((path, -0.5 * total))
}

/// arch's EGARCH starting-value grid winner: for `(alpha, gamma, beta)`
/// in `{0.01, 0.05, 0.1, 0.2} x {-0.1, 0, 0.1} x {0.5, 0.7, 0.9, 0.98}`
/// the candidate `omega = (1 - beta) * ln(target)` (with `target` the
/// mean squared residual) keeping the highest Gaussian likelihood at
/// the fixed sample-mean location.
fn egarch_starting_values(
    values: &[f64],
    mean: f64,
    backcast: f64,
    target: f64,
) -> Result<[f64; EGARCH_PARAMETER_COUNT], SeriesError> {
    let log_target = target.ln();
    if !log_target.is_finite() {
        return Err(SeriesError::GarchNonConvergence);
    }
    let mut best: Option<([f64; EGARCH_PARAMETER_COUNT], f64)> = None;
    for alpha in [0.01_f64, 0.05, 0.1, 0.2] {
        for gamma in [-0.1_f64, 0.0, 0.1] {
            for beta in [0.5_f64, 0.7, 0.9, 0.98] {
                let omega = (1.0 - beta) * log_target;
                let candidate = [mean, omega, alpha, gamma, beta];
                let value = egarch_negative_loglikelihood(
                    values, backcast, mean, omega, alpha, gamma, beta,
                );
                if best
                    .as_ref()
                    .is_none_or(|(_, best_value)| value < *best_value)
                {
                    best = Some((candidate, value));
                }
            }
        }
    }
    best.map(|(candidate, _)| candidate)
        .ok_or(SeriesError::GarchNonConvergence)
}

/// Decode optimiser coordinates `[mu, omega, alpha, gamma, beta]` into
/// the fitted parameters; `None` when a value is non-finite or
/// persistence leaves `[0, 1)`.
fn egarch_decode(coordinates: &[f64]) -> Option<[f64; EGARCH_PARAMETER_COUNT]> {
    let &[mu, omega, alpha, gamma, beta] = coordinates else {
        return None;
    };
    if !(mu.is_finite()
        && omega.is_finite()
        && alpha.is_finite()
        && gamma.is_finite()
        && beta.is_finite()
        && (0.0..1.0).contains(&beta))
    {
        return None;
    }
    Some([mu, omega, alpha, gamma, beta])
}

/// `M(k) = E[exp(k alpha (|z| - E|z|) + k gamma z)]` for a standard
/// normal `z`: the moment-generating factor of one future log-variance
/// innovation, used by the exact multi-step EGARCH variance forecast.
fn egarch_normal_exp_factor(k: f64, alpha: f64, gamma: f64) -> f64 {
    let symmetric = k * alpha;
    let asymmetric = k * gamma;
    let positive = ((symmetric + asymmetric).powi(2) / 2.0).exp()
        * crate::special_functions::normal_cdf(symmetric + asymmetric);
    let negative = ((asymmetric - symmetric).powi(2) / 2.0).exp()
        * crate::special_functions::normal_cdf(symmetric - asymmetric);
    (-symmetric * EGARCH_ABS_NORMAL_MEAN).exp() * (positive + negative)
}

/// Multi-step EGARCH variance forecasts `E[sigma2_{T+h}]`.
///
/// The first forecast is the exact one-step `exp(ln sigma2_{T+1})`
/// (arch's analytic EGARCH forecast). For `h >= 2` the log variance is
/// an affine function of independent standard normals, so the normal
/// moment-generating factors give the exact expectation
/// `E[exp(beta^{h-1} x_{T+1} + omega sum_{j<h-1} beta^j)
/// prod_{j=0}^{h-2} M(beta^j))]`; arch itself only offers those steps
/// by simulation.
#[allow(
    clippy::too_many_arguments,
    reason = "the recursion needs the four model parameters plus the last standardised residual/log variance, horizon and flat path offset"
)]
fn egarch_variance_forecasts(
    omega: f64,
    alpha: f64,
    gamma: f64,
    beta: f64,
    last_z: f64,
    last_log_variance: f64,
    horizon: usize,
    path_len: usize,
) -> Result<Vec<f64>, SeriesError> {
    let first_log = egarch_log_variance_step(omega, alpha, gamma, beta, last_z, last_log_variance);
    if !first_log.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let first = first_log.exp();
    if !first.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    if first <= 0.0 {
        return Err(SeriesError::NonPositiveVariance { index: path_len });
    }
    let mut forecasts = Vec::with_capacity(horizon);
    forecasts.push(first);
    if horizon > 1 {
        // Linear predictor of E[ln sigma2] (the exponential's argument
        // without the innovation terms) and the product of the normal
        // moment factors, accumulated one step at a time.
        let mut predictor = beta * first_log + omega;
        let mut factor = egarch_normal_exp_factor(1.0, alpha, gamma);
        let mut beta_power = 1.0_f64;
        for step in 1..horizon {
            let forecast = predictor.exp() * factor;
            if !forecast.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            if forecast <= 0.0 {
                return Err(SeriesError::NonPositiveVariance {
                    index: path_len + step,
                });
            }
            forecasts.push(forecast);
            predictor = beta * predictor + omega;
            beta_power *= beta;
            factor *= egarch_normal_exp_factor(beta_power, alpha, gamma);
            if !factor.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
        }
    }
    Ok(forecasts)
}

/// Fit the constant-mean EGARCH(1,1) and forecast `horizon` variance
/// steps (contract §10.17; see the module docs).
#[allow(
    clippy::float_cmp,
    reason = "exact equality: a series is constant iff min and max are the identical value; an epsilon margin would misclassify near-constant series"
)]
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive validate/budget/optimise/forecast pipeline mirroring the GARCH fits; splitting it would thread the backcast, bounds and fitted parameters through helpers without adding reuse"
)]
pub(crate) fn compute_egarch_volatility(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<EgarchResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon = validate_forecast_horizon(horizon)?;
    let n = values.len();
    if n < GARCH_MIN_OBSERVATIONS {
        return Err(SeriesError::InsufficientSamples {
            required: GARCH_MIN_OBSERVATIONS,
            actual: n,
        });
    }
    if min_value(values)? == max_value(values)? {
        return Err(SeriesError::ZeroVariance);
    }
    let (mean, squared_backcast, target) = garch_fit_scale(values)?;
    // arch's EGARCH backcast is the log of the EWMA squared-residual
    // backcast (`backcast_transform`).
    let backcast = squared_backcast.ln();
    if !backcast.is_finite() {
        return Err(SeriesError::GarchNonConvergence);
    }
    let evaluations = garch_evaluations_per_start(
        n,
        horizon,
        "egarch_volatility_series",
        EGARCH_STARTING_GRID_EVALUATIONS,
    )?;

    let low = min_value(values)?;
    let high = max_value(values)?;
    let span = high - low;
    let log_target = target.ln();
    let log_const = 10_000.0_f64.ln();
    let lower_omega = log_target - log_const;
    let upper_omega = log_target + log_const;
    if !(lower_omega.is_finite() && upper_omega.is_finite()) {
        return Err(SeriesError::GarchNonConvergence);
    }
    let bounds = [
        (low - span, high + span),
        (lower_omega, upper_omega),
        (-5.0, 5.0),
        (-5.0, 5.0),
        (0.0, 0.999_999),
    ];
    let arch_start = egarch_starting_values(values, mean, backcast, target)?;
    let fixed: [[f64; EGARCH_PARAMETER_COUNT]; 4] = [
        [mean, 0.1 * log_target, 0.05, 0.0, 0.90],
        [mean, 0.2 * log_target, 0.10, -0.05, 0.80],
        [mean, 0.3 * log_target, 0.20, 0.10, 0.70],
        [mean, 0.5 * log_target, 0.05, 0.20, 0.50],
    ];
    let mut starts: Vec<[f64; EGARCH_PARAMETER_COUNT]> = Vec::with_capacity(GARCH_START_COUNT);
    for parameters in std::iter::once(&arch_start).chain(fixed.iter()) {
        // Only interior starts (all coordinates strictly inside their
        // bounds) are usable by the bounded optimiser.
        let interior = parameters
            .iter()
            .zip(bounds)
            .all(|(&value, (lower, upper))| value.is_finite() && value > lower && value < upper);
        if interior {
            starts.push(*parameters);
        }
    }
    if starts.is_empty() {
        return Err(SeriesError::GarchNonConvergence);
    }
    let start_refs: Vec<&[f64]> = starts
        .iter()
        .map(<[f64; EGARCH_PARAMETER_COUNT]>::as_slice)
        .collect();
    let objective = |coordinates: &[f64]| -> f64 {
        match egarch_decode(coordinates) {
            Some([mu, omega, alpha, gamma, beta]) => {
                egarch_negative_loglikelihood(values, backcast, mu, omega, alpha, gamma, beta)
            }
            None => f64::INFINITY,
        }
    };
    let optimised = optimise_bounded(&start_refs, &bounds, evaluations, objective).map_err(
        |error| match error {
            SeriesError::NonFiniteResult => SeriesError::GarchNonConvergence,
            other => other,
        },
    )?;
    let [mu, omega, alpha, gamma, beta] =
        egarch_decode(&optimised.parameters).ok_or(SeriesError::GarchNonConvergence)?;
    let (conditional_variance, log_likelihood) =
        egarch_path_and_loglikelihood(values, backcast, mu, omega, alpha, gamma, beta)?;
    if !log_likelihood.is_finite() {
        return Err(SeriesError::GarchNonConvergence);
    }
    let persistence = beta;
    if persistence >= 1.0 {
        // Enforced by the optimiser bounds; a rounding escape is a
        // failed fit, never an unstable forecast.
        return Err(SeriesError::GarchNonConvergence);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "parameter count is a small fixed constant"
    )]
    let parameters = EGARCH_PARAMETER_COUNT as f64;
    #[allow(
        clippy::cast_precision_loss,
        reason = "observation count is an in-memory length far below 2^53"
    )]
    let observations_f = n as f64;
    let aic = finite_checked(-2.0 * log_likelihood + 2.0 * parameters)?;
    let bic = finite_checked(-2.0 * log_likelihood + parameters * observations_f.ln())?;

    let last_residual = values[n - 1] - mu;
    let last_variance = *conditional_variance
        .last()
        .ok_or(SeriesError::EmptyResult)?;
    let last_z = last_residual / last_variance.sqrt();
    if !last_z.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let forecasts = egarch_variance_forecasts(
        omega,
        alpha,
        gamma,
        beta,
        last_z,
        last_variance.ln(),
        horizon,
        conditional_variance.len(),
    )?;
    Ok(EgarchResult {
        mu,
        omega,
        alpha,
        gamma,
        beta,
        persistence,
        log_likelihood,
        aic,
        bic,
        conditional_variance,
        forecasts,
    })
}

#[allow(clippy::too_many_arguments, clippy::missing_errors_doc)]
pub fn compute_garch_forecast_flat(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<(Vec<f64>, f64, f64), String> {
    compute_garch_forecast(timestamps_ms, values, horizon).map_err(|e| e.boundary_message())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backcast_matches_the_arch_ewma_definition() {
        let residuals = [1.0, -2.0, 0.5, 3.0];
        let tau = residuals.len();
        let weights: Vec<f64> = (0..tau)
            .map(|index| GARCH_BACKCAST_DECAY.powi(i32::try_from(index).unwrap()))
            .collect();
        let expected: f64 = weights
            .iter()
            .zip(&residuals)
            .map(|(weight, residual)| weight * residual * residual)
            .sum::<f64>()
            / weights.iter().sum::<f64>();
        assert!((garch_backcast(&residuals).unwrap() - expected).abs() <= 1e-15);
        assert_eq!(garch_backcast(&[]).unwrap_err(), SeriesError::EmptyInput);
    }

    #[test]
    fn decode_enforces_positivity_and_stationarity() {
        let decoded = garch_decode(&[0.0, 0.0, 0.1, 0.5]).unwrap();
        assert_eq!(decoded[0], 0.0);
        assert_eq!(decoded[1], 1.0);
        assert!((decoded[2] - 0.1).abs() <= f64::EPSILON);
        assert!((decoded[3] - 0.45).abs() <= 1e-15);
        assert!(decoded[2] + decoded[3] < 1.0);
        assert!(garch_decode(&[0.0, 0.0]).is_none());
        assert!(garch_decode(&[f64::INFINITY, 0.0, 0.1, 0.5]).is_none());
        assert!(garch_decode(&[0.0, f64::INFINITY, 0.1, 0.5]).is_none());
    }

    #[test]
    fn negative_loglikelihood_rejects_invalid_states() {
        let values = [1.0, 2.0, 3.0];
        let backcast = 1.0;
        assert!(garch_negative_loglikelihood(&values, backcast, 0.0, 0.0, 0.1, 0.1).is_infinite());
        assert!(garch_negative_loglikelihood(&values, backcast, 0.0, 1.0, 0.6, 0.6).is_infinite());
        assert!(garch_negative_loglikelihood(&values, backcast, 0.0, 1.0, -0.1, 0.1).is_infinite());
        assert!(garch_negative_loglikelihood(&values, backcast, 0.0, 1.0, 0.1, 0.1).is_finite());
    }

    fn assert_close_rel(actual: f64, expected: f64, relative: f64, context: &str) {
        assert!(
            (actual - expected).abs() <= relative * expected.abs() + 1e-12,
            "{context}: {actual} vs {expected} exceeds {relative} relative"
        );
    }

    // Sunspot first differences, sunspots[0..41]: arch
    // arch_model(diff, mean="Constant", vol="GARCH", p=1, q=1,
    // rescale=False).fit() and statsmodels het_arch(diff, nlags=3)
    // (both pinned in requirements-verification.txt).
    const SUNSPOTS_DIFF: [f64; 40] = [
        6.0, 5.0, 7.0, 13.0, 22.0, -29.0, -9.0, -10.0, -2.0, -5.0, -3.0, 0.0, 2.0, 9.0, 16.0, 20.0,
        16.0, -3.0, -21.0, -11.0, -2.0, -4.0, -11.0, 10.0, 19.0, 38.0, 44.0, -19.0, -30.0, -26.0,
        -12.0, -24.0, -6.0, 11.0, 18.0, 36.0, 11.0, 30.0, -10.0, -28.0,
    ];

    fn short_timestamps(n: usize) -> Vec<i64> {
        (0..n)
            .map(|index| i64::try_from(index).unwrap() * 60_000)
            .collect()
    }

    #[test]
    fn gjr_garch_matches_arch_on_a_short_series() {
        // arch 9.0.0 arch_model(SUNSPOTS_DIFF, mean="Constant",
        // vol="GARCH", p=1, o=1, q=1, rescale=False).fit(disp="off")
        // (pinned in requirements-verification.txt).
        let timestamps = short_timestamps(SUNSPOTS_DIFF.len());
        let result = compute_gjr_garch_volatility(&timestamps, &SUNSPOTS_DIFF, 5).unwrap();
        for (actual, expected, label) in [
            (result.mu, 0.670_016_469_213_131_1, "mu"),
            (result.omega, 24.134_199_760_814_36, "omega"),
            (result.alpha, 1.0, "alpha"),
            (result.gamma, -1.0, "gamma"),
            (result.beta, 0.468_550_688_834_236_6, "beta"),
            (result.persistence, 0.968_550_688_834_236_6, "persistence"),
            (result.log_likelihood, -165.746_852_410_291_72, "loglik"),
            (result.aic, 341.493_704_820_583_45, "aic"),
            (result.bic, 349.938_102_091_153_16, "bic"),
        ] {
            assert_close_rel(actual, expected, 0.02, label);
        }
        let expected_path = [
            252.044_996_229_335,
            170.638_780_799_751_12,
            122.835_875_423_257_58,
            121.757_725_303_971_18,
            233.212_359_692_355_22,
            588.374_208_962_964_2,
            299.817_340_662_710_3,
            164.613_821_252_776_26,
            101.264_119_100_438_59,
            71.581_572_519_517_04,
            57.673_794_872_671_934,
            51.157_296_076_089_26,
            48.103_986_076_162_975,
            48.442_211_764_637_36,
            116.220_457_074_969_63,
            313.597_770_034_117_8,
            544.718_914_227_672_4,
            514.371_017_297_424_1,
            265.143_094_231_889_45,
            148.367_179_202_807_05,
            93.651_743_776_682_25,
            68.014_788_817_906_25,
            56.002_575_912_359_475,
            50.374_245_281_042_02,
            134.785_679_771_505_6,
            423.276_419_101_661_93,
            1_615.988_327_907_006,
            2_658.794_116_727_99,
            1_269.914_014_622_129_8,
            619.153_286_072_264_1,
            314.238_898_443_954_84,
            171.371_052_085_241_13,
            104.430_224_261_601_9,
            73.065_053_273_701_75,
            165.077_440_548_245_48,
            401.809_677_418_031_7,
            1_460.610_137_180_967,
            815.212_645_401_553_2,
            1_266.350_580_226_321_2,
            617.483_636_431_492_5,
        ];
        assert_eq!(result.conditional_variance.len(), expected_path.len());
        for (index, (actual, expected)) in result
            .conditional_variance
            .iter()
            .zip(expected_path)
            .enumerate()
        {
            assert_close_rel(*actual, expected, 0.05, &format!("path[{index}]"));
        }
        let expected_forecasts = [
            313.456_582_954_659_5,
            327.732_789_101_175_85,
            341.560_018_398_323_9,
            354.952_390_858_745_5,
            367.923_582_430_411_44,
        ];
        assert_eq!(result.forecasts.len(), expected_forecasts.len());
        for (index, (actual, expected)) in
            result.forecasts.iter().zip(expected_forecasts).enumerate()
        {
            assert_close_rel(*actual, expected, 0.05, &format!("forecast[{index}]"));
        }
    }

    #[test]
    fn egarch_matches_arch_on_a_short_series() {
        // arch 9.0.0 arch_model(SUNSPOTS_DIFF, mean="Constant",
        // vol="EGARCH", p=1, o=1, q=1, rescale=False).fit(disp="off")
        // (pinned in requirements-verification.txt); the h >= 2
        // forecasts are arch's seeded simulation mean (200,000 paths),
        // which the exact normal expectation reproduces at 5%.
        let timestamps = short_timestamps(SUNSPOTS_DIFF.len());
        let result = compute_egarch_volatility(&timestamps, &SUNSPOTS_DIFF, 5).unwrap();
        for (actual, expected, label) in [
            (result.mu, -1.031_300_361_105_105, "mu"),
            (result.omega, 1.187_168_350_502_254, "omega"),
            (result.alpha, 1.123_144_288_913_782_7, "alpha"),
            (result.gamma, 0.510_468_268_566_232_5, "gamma"),
            (result.beta, 0.760_037_093_147_278_3, "beta"),
            (result.persistence, 0.760_037_093_147_278_3, "persistence"),
            (result.log_likelihood, -165.123_598_869_706_63, "loglik"),
            (result.aic, 340.247_197_739_413_25, "aic"),
            (result.bic, 348.691_595_009_982_96, "bic"),
        ] {
            assert_close_rel(actual, expected, 0.02, label);
        }
        let expected_forecasts = [
            282.308_852_69,
            434.659_700_48,
            523.482_989_34,
            563.167_704_81,
            556.624_791_85,
        ];
        assert_eq!(result.forecasts.len(), expected_forecasts.len());
        for (index, (actual, expected)) in
            result.forecasts.iter().zip(expected_forecasts).enumerate()
        {
            assert_close_rel(*actual, expected, 0.05, &format!("forecast[{index}]"));
        }
        assert!(result.persistence < 1.0);
        assert_eq!(result.conditional_variance.len(), SUNSPOTS_DIFF.len());
    }

    #[test]
    fn egarch_decode_enforces_stationarity_and_finiteness() {
        let decoded = egarch_decode(&[0.0, 1.0, 0.1, -0.05, 0.5]).unwrap();
        assert_eq!(decoded, [0.0, 1.0, 0.1, -0.05, 0.5]);
        assert!(egarch_decode(&[0.0, 1.0, 0.1, 0.0]).is_none());
        assert!(egarch_decode(&[0.0, 1.0, 0.1, 0.0, 1.0]).is_none());
        assert!(egarch_decode(&[0.0, 1.0, 0.1, 0.0, -0.1]).is_none());
        assert!(egarch_decode(&[f64::INFINITY, 1.0, 0.1, 0.0, 0.5]).is_none());
        assert!(egarch_decode(&[0.0, f64::NAN, 0.1, 0.0, 0.5]).is_none());
    }

    #[test]
    fn egarch_normal_exp_factor_matches_the_moment_definition() {
        // k = 0 is the trivial factor 1; a normalising check for the
        // alpha = gamma = 0 limit as well.
        assert!((egarch_normal_exp_factor(0.0, 0.3, -0.2) - 1.0).abs() <= 1e-15);
        assert!((egarch_normal_exp_factor(0.5, 0.0, 0.0) - 1.0).abs() <= 1e-15);
        // E[exp(a|z| + g z)] > 1 whenever the exponent has positive
        // mean (a > 0): the factor is not accidentally the log-normal
        // exp(a^2/2 + g^2/2).
        let factor = egarch_normal_exp_factor(1.0, 0.4, 0.2);
        assert!(factor > 1.0);
    }

    #[test]
    fn egarch_forecasts_are_exact_expectations() {
        // h = 1 is deterministic: exp(omega + alpha(|z|-c) + gamma z +
        // beta ln sigma2).
        let forecasts = egarch_variance_forecasts(1.0, 0.1, 0.2, 0.8, -0.5, 2.0, 1, 0).unwrap();
        let first_log = 1.0 + 0.1 * (0.5 - EGARCH_ABS_NORMAL_MEAN) + 0.2 * -0.5 + 0.8 * 2.0;
        assert!((forecasts[0] - first_log.exp()).abs() <= 1e-12);
        // A two-step forecast multiplies exp(beta x1 + omega) by M(1).
        let two = egarch_variance_forecasts(1.0, 0.1, 0.2, 0.8, -0.5, 2.0, 2, 0).unwrap();
        let expected = (0.8 * first_log + 1.0).exp() * egarch_normal_exp_factor(1.0, 0.1, 0.2);
        assert!((two[1] - expected).abs() <= 1e-12 * expected);
        // Overflow is a stable error, never a panic.
        assert_eq!(
            egarch_variance_forecasts(1e308, 1.0, 1.0, 1.0, 1.0, 1e308, 1, 0).unwrap_err(),
            SeriesError::NonFiniteResult
        );
        assert_eq!(
            egarch_variance_forecasts(0.0, 0.0, 0.0, 1.0, 0.0, -1e308, 1, 7).unwrap_err(),
            SeriesError::NonPositiveVariance { index: 7 }
        );
    }

    #[test]
    fn egarch_negative_loglikelihood_rejects_invalid_states() {
        let values = [1.0, 2.0];
        let backcast = 1.0;
        // Non-finite parameter or beta outside [0, 1).
        assert!(
            egarch_negative_loglikelihood(&values, backcast, 0.0, 0.0, 0.0, 0.0, 1.0).is_infinite()
        );
        assert!(
            egarch_negative_loglikelihood(&values, backcast, f64::NAN, 0.0, 0.0, 0.0, 0.5)
                .is_infinite()
        );
        // The backcast log underflows exp to zero.
        assert!(
            egarch_negative_loglikelihood(&values, -1e308, 0.0, 0.0, 0.0, 0.0, 0.5).is_infinite()
        );
        // The accumulated log variance overflows after the first step.
        assert!(
            egarch_negative_loglikelihood(&values, 700.0, 0.0, 1e308, 0.0, 0.0, 0.9).is_infinite()
        );
        // A huge residual over a unit variance overflows the total.
        assert!(
            egarch_negative_loglikelihood(&[1e200], 1.0, 0.0, 0.0, 0.0, 0.0, 0.0).is_infinite()
        );
        assert!(
            egarch_negative_loglikelihood(&values, backcast, 0.0, 0.0, 0.0, 0.0, 0.5).is_finite()
        );
    }

    #[test]
    fn egarch_path_reports_non_positive_variance_and_overflow() {
        // The backcast log underflows exp to zero.
        assert_eq!(
            egarch_path_and_loglikelihood(&[1.0], -1e308, 0.0, 0.0, 0.0, 0.0, 0.0).unwrap_err(),
            SeriesError::NonFiniteResult
        );
        // The accumulated log variance overflows.
        assert_eq!(
            egarch_path_and_loglikelihood(&[1.0, 2.0], 700.0, 0.0, 1e308, 0.0, 0.0, 0.9)
                .unwrap_err(),
            SeriesError::NonFiniteResult
        );
        // exp(log variance) overflows to infinity.
        assert_eq!(
            egarch_path_and_loglikelihood(&[1.0], 1.0, 0.0, f64::MAX, 0.0, 0.0, 0.0).unwrap_err(),
            SeriesError::NonFiniteResult
        );
        // exp(log variance) underflows to zero.
        assert_eq!(
            egarch_path_and_loglikelihood(&[1.0], 1.0, 0.0, -1e308, 0.0, 0.0, 0.0).unwrap_err(),
            SeriesError::NonPositiveVariance { index: 0 }
        );
        // A huge residual over a unit variance overflows the total.
        assert_eq!(
            egarch_path_and_loglikelihood(&[1e200], 1.0, 0.0, 0.0, 0.0, 0.0, 0.0).unwrap_err(),
            SeriesError::NonFiniteResult
        );
    }

    #[test]
    fn egarch_forecast_errors_are_typed() {
        // The first log variance overflows.
        assert_eq!(
            egarch_variance_forecasts(1e308, 0.0, 0.0, 1.0, 1.0, 1e308, 1, 0).unwrap_err(),
            SeriesError::NonFiniteResult
        );
        // A later step's exponential overflows.
        assert_eq!(
            egarch_variance_forecasts(700.0, 0.0, 0.0, 0.9, 0.0, 0.0, 2, 0).unwrap_err(),
            SeriesError::NonFiniteResult
        );
        // A later step's exponential underflows to zero.
        assert_eq!(
            egarch_variance_forecasts(-700.0, 0.0, 0.0, 0.9, 0.0, 0.0, 2, 0).unwrap_err(),
            SeriesError::NonPositiveVariance { index: 1 }
        );
    }

    #[test]
    fn egarch_rejects_unrepresentable_scale() {
        // A subnormal residual scale leaves every starting omega outside
        // arch's log(target) +/- log(10000) optimiser box.
        let timestamps = short_timestamps(12);
        let values: Vec<f64> = (0..12_usize)
            .map(|index| {
                if index.is_multiple_of(2) {
                    1e-160
                } else {
                    2e-160
                }
            })
            .collect();
        assert_eq!(
            compute_egarch_volatility(&timestamps, &values, 1).unwrap_err(),
            SeriesError::GarchNonConvergence
        );
    }

    #[test]
    fn egarch_rejects_degenerate_inputs() {
        let timestamps = short_timestamps(12);
        assert_eq!(
            compute_egarch_volatility(&timestamps, &[1.0; 12], 1).unwrap_err(),
            SeriesError::ZeroVariance
        );
        assert_eq!(
            compute_egarch_volatility(&timestamps[..5], &[1.0, 2.0, 3.0, 4.0, 5.0], 1).unwrap_err(),
            SeriesError::InsufficientSamples {
                required: GARCH_MIN_OBSERVATIONS,
                actual: 5
            }
        );
        assert_eq!(
            compute_egarch_volatility(&timestamps, &SUNSPOTS_DIFF[..12], 0).unwrap_err(),
            SeriesError::InvalidHorizon { horizon: 0 }
        );
        assert_eq!(
            compute_egarch_volatility(
                &timestamps,
                &[
                    1.0,
                    f64::NAN,
                    3.0,
                    4.0,
                    5.0,
                    6.0,
                    7.0,
                    8.0,
                    9.0,
                    10.0,
                    11.0,
                    12.0
                ],
                1
            )
            .unwrap_err(),
            SeriesError::NonFiniteValue { index: 1 }
        );
    }

    #[test]
    fn gjr_decode_enforces_the_arch_constraints() {
        let decoded = gjr_garch_decode(&[0.0, 0.0, 0.1, -0.05, 0.5]).unwrap();
        assert_eq!(decoded[0], 0.0);
        assert_eq!(decoded[1], 1.0);
        assert!((decoded[2] - 0.1).abs() <= f64::EPSILON);
        assert!((decoded[3] + 0.05).abs() <= f64::EPSILON);
        // remaining = 1 - 0.1 + 0.025 = 0.925, beta = 0.5 * remaining.
        assert!((decoded[4] - 0.4625).abs() <= 1e-15);
        assert!(decoded[2] + decoded[3] >= 0.0);
        assert!(gjr_garch_decode(&[0.0, 0.0]).is_none());
        // alpha + gamma < 0 leaves arch's constraint set.
        assert!(gjr_garch_decode(&[0.0, 0.0, 0.05, -0.06, 0.5]).is_none());
        // A non-positive residual scale.
        assert!(gjr_garch_decode(&[f64::INFINITY, 0.0, 0.1, 0.0, 0.5]).is_none());
        assert!(gjr_garch_decode(&[0.0, f64::INFINITY, 0.1, 0.0, 0.5]).is_none());
        assert!(gjr_garch_coordinates(&[0.0, 1.0, 0.1, -0.05, 0.4]).is_some());
        assert!(gjr_garch_coordinates(&[0.0, 1.0, 0.1, -0.2, 0.4]).is_none());
    }

    #[test]
    fn gjr_negative_loglikelihood_rejects_invalid_states() {
        let values = [1.0, 2.0, 3.0];
        let backcast = 1.0;
        assert!(
            gjr_garch_negative_loglikelihood(&values, backcast, 0.0, 0.0, 0.1, 0.1, 0.1)
                .is_infinite()
        );
        assert!(
            gjr_garch_negative_loglikelihood(&values, backcast, 0.0, 1.0, 0.6, 0.1, 0.6)
                .is_infinite()
        );
        assert!(
            gjr_garch_negative_loglikelihood(&values, backcast, 0.0, 1.0, -0.1, 0.1, 0.1)
                .is_infinite()
        );
        // gamma below -alpha is outside arch's constraints.
        assert!(
            gjr_garch_negative_loglikelihood(&values, backcast, 0.0, 1.0, 0.1, -0.11, 0.1)
                .is_infinite()
        );
        assert!(
            gjr_garch_negative_loglikelihood(&values, backcast, 0.0, 1.0, 0.1, -0.1, 0.1)
                .is_finite()
        );
    }

    #[test]
    fn gjr_forecast_recursion_uses_the_last_residual_sign() {
        // h=1: omega + (alpha + gamma) * innovation + beta * variance,
        // then the persistence recursion.
        let forecasts =
            gjr_garch_variance_forecasts(1.0, 0.1, 0.2, 0.8, 2.0, true, 3.0, 2, 0).unwrap();
        assert!((forecasts[0] - (1.0 + 0.3 * 2.0 + 0.8 * 3.0)).abs() <= 1e-12);
        let persistence = 0.1 + 0.8 + 0.1;
        assert!((forecasts[1] - (1.0 + persistence * forecasts[0])).abs() <= 1e-12);
        // A positive last residual drops the asymmetric term.
        let positive =
            gjr_garch_variance_forecasts(1.0, 0.1, 0.2, 0.8, 2.0, false, 3.0, 1, 0).unwrap();
        assert!((positive[0] - (1.0 + 0.1 * 2.0 + 0.8 * 3.0)).abs() <= 1e-12);
        assert_eq!(
            gjr_garch_variance_forecasts(0.0, 0.0, 0.0, 0.0, 0.0, false, 0.0, 1, 7).unwrap_err(),
            SeriesError::NonPositiveVariance { index: 7 }
        );
        assert_eq!(
            gjr_garch_variance_forecasts(1e308, 0.5, 0.1, 0.499_999, 1e308, true, 1e308, 1, 0)
                .unwrap_err(),
            SeriesError::NonFiniteResult
        );
    }

    #[test]
    fn gjr_path_reports_non_positive_variance_and_overflow() {
        let values = [1.0, 2.0, 3.0];
        assert_eq!(
            gjr_garch_path_and_loglikelihood(&values, 0.0, 0.0, 0.0, 0.0, 0.1, 0.1).unwrap_err(),
            SeriesError::NonPositiveVariance { index: 0 }
        );
        assert_eq!(
            gjr_garch_path_and_loglikelihood(&[1.0], 1e308, 0.0, 1e308, 0.5, 0.1, 0.499_999)
                .unwrap_err(),
            SeriesError::NonFiniteResult
        );
    }

    #[test]
    fn gjr_starting_values_are_inside_the_constraints() {
        let values = [1.0, -2.0, 0.5, 3.0, -1.0, 2.0, -3.0, 1.5, -0.5, 2.5];
        let backcast = 3.0;
        let target = 3.0;
        let start = gjr_garch_starting_values(&values, 0.5, backcast, target).unwrap();
        assert!(start[1] > 0.0 && start[2] >= 0.0 && start[2] + start[3] >= 0.0 && start[4] > 0.0);
        assert!(start[2] + start[4] + start[3] / 2.0 < 1.0);
    }

    #[test]
    fn gjr_rejects_degenerate_inputs() {
        let timestamps = short_timestamps(12);
        assert_eq!(
            compute_gjr_garch_volatility(&timestamps, &[1.0; 12], 1).unwrap_err(),
            SeriesError::ZeroVariance
        );
        assert_eq!(
            compute_gjr_garch_volatility(&timestamps[..5], &[1.0, 2.0, 3.0, 4.0, 5.0], 1)
                .unwrap_err(),
            SeriesError::InsufficientSamples {
                required: GARCH_MIN_OBSERVATIONS,
                actual: 5
            }
        );
        assert_eq!(
            compute_gjr_garch_volatility(&timestamps, &SUNSPOTS_DIFF[..12], 0).unwrap_err(),
            SeriesError::InvalidHorizon { horizon: 0 }
        );
    }

    #[test]
    fn arch_lm_matches_statsmodels_on_a_short_series() {
        let timestamps = short_timestamps(SUNSPOTS_DIFF.len());
        let result = compute_arch_lm(&timestamps, &SUNSPOTS_DIFF, 3).unwrap();
        assert_eq!(result.lags, 3);
        assert_close_rel(result.statistic, 4.460_535_158_431_393_5, 1e-8, "lm");
        assert_close_rel(result.p_value, 0.215_837_589_752_076_23, 1e-8, "lm p");
        assert_close_rel(result.f_statistic, 1.507_888_558_759_101, 1e-8, "f");
        assert_close_rel(result.f_p_value, 0.230_639_676_210_538_4, 1e-8, "f p");
    }

    #[test]
    fn garch_matches_arch_on_a_short_series() {
        let timestamps = short_timestamps(SUNSPOTS_DIFF.len());
        let result = compute_garch_volatility(&timestamps, &SUNSPOTS_DIFF, 5).unwrap();
        for (actual, expected, label) in [
            (result.mu, -2.574_955_186_700_668, "mu"),
            (result.omega, 32.231_107_906_850_43, "omega"),
            (result.alpha, 0.796_101_332_285_248_4, "alpha"),
            (result.beta, 0.203_898_667_714_751_99, "beta"),
            (result.log_likelihood, -168.726_731_304_758_46, "loglik"),
            (result.aic, 345.453_462_609_516_9, "aic"),
            (result.bic, 352.208_980_425_972_64, "bic"),
        ] {
            assert_close_rel(actual, expected, 0.02, label);
        }
        assert!(result.persistence < 1.0);
        let expected_path = [
            267.542_278_603_386_6,
            145.319_838_757_162_47,
            107.541_880_943_118_81,
            127.145_138_669_526,
            251.273_479_733_525_7,
            564.253_657_356_700_6,
            703.185_698_240_890_4,
            208.473_753_931_567_9,
            118.628_722_388_327_8,
            56.682_516_331_802_816,
            48.470_343_896_640_81,
            42.257_972_580_332_35,
            46.125_917_883_263_73,
            58.298_693_125_294_825,
            150.779_461_931_401_2,
            337.652_854_196_021_7,
            506.794_083_796_847_36,
            410.243_761_281_357_37,
            116.023_090_399_688_94,
            326.150_353_970_543_96,
            155.241_101_826_052_5,
            64.147_731_721_021_87,
            46.927_429_887_553_42,
            98.307_919_610_113_42,
            178.163_065_730_787_6,
            439.126_525_946_139_45,
            1_432.411_530_350_079_8,
            2_051.221_977_949_913_3,
            665.246_423_341_113_8,
            766.648_116_769_355_2,
            625.396_490_569_155_4,
            230.467_470_530_442_34,
            444.659_538_936_910_4,
            132.235_606_055_481_75,
            205.898_854_283_046_72,
            411.226_216_475_994_53,
            1_300.699_996_223_242_4,
            444.147_186_710_383_2,
            967.557_307_552_466,
            273.404_847_655_808_45,
        ];
        assert_eq!(result.conditional_variance.len(), expected_path.len());
        for (index, (actual, expected)) in result
            .conditional_variance
            .iter()
            .zip(expected_path)
            .enumerate()
        {
            assert_close_rel(*actual, expected, 0.05, &format!("path[{index}]"));
        }
        let expected_forecasts = [
            602.604_088_005_612_4,
            634.835_195_912_463_2,
            667.066_303_819_313_8,
            699.297_411_726_164_3,
            731.528_519_633_015,
        ];
        assert_eq!(result.forecasts.len(), expected_forecasts.len());
        for (index, (actual, expected)) in
            result.forecasts.iter().zip(expected_forecasts).enumerate()
        {
            assert_close_rel(*actual, expected, 0.05, &format!("forecast[{index}]"));
        }
    }

    #[test]
    fn arch_lm_rejects_oversized_design() {
        let timestamps: Vec<i64> = (0..4_000).map(|index| index * 1_000).collect();
        let values: Vec<f64> = (0..4_000_usize)
            .map(|index| {
                ((index * 13) % 23) as f64 + if index.is_multiple_of(2) { 1.0 } else { -1.0 }
            })
            .collect();
        // rows = 3,000, parameters = 1,001 -> 3,003,000 entries over the
        // 1,000,000 cap (and rows > parameters, so the shape check passes).
        assert!(matches!(
            compute_arch_lm(&timestamps, &values, 1_000).unwrap_err(),
            SeriesError::DesignTooLarge { .. }
        ));
    }

    #[test]
    fn backcast_rejects_overflowing_residual_squares() {
        assert_eq!(
            garch_backcast(&[1e308, -1e308, 1e308, -1e308]).unwrap_err(),
            SeriesError::NonFiniteResult
        );
    }

    #[test]
    fn objective_and_path_guards_are_finite_or_error() {
        // omega + (alpha + beta) * backcast overflows to infinity.
        assert!(
            garch_negative_loglikelihood(&[1.0], 1e308, 0.0, 1e308, 0.5, 0.499_999).is_infinite()
        );
        // A huge residual over a tiny variance overflows the accumulated total.
        assert!(garch_negative_loglikelihood(&[1e154], 0.0, 0.0, 1e-300, 0.0, 0.0).is_infinite());
        // The same guards as stable errors on the returned path.
        assert_eq!(
            garch_path_and_loglikelihood(&[1.0], 1e308, 0.0, 1e308, 0.5, 0.499_999).unwrap_err(),
            SeriesError::NonFiniteResult
        );
        assert_eq!(
            garch_path_and_loglikelihood(&[1e154], 0.0, 0.0, 1e-300, 0.0, 0.0).unwrap_err(),
            SeriesError::NonFiniteResult
        );
    }

    #[test]
    fn garch_rejects_underflowed_variance_scale() {
        let timestamps: Vec<i64> = (0..12).map(|index| index * 1_000).collect();
        let values: Vec<f64> = (0..12_usize)
            .map(|index| {
                if index.is_multiple_of(2) {
                    1e-200
                } else {
                    2e-200
                }
            })
            .collect();
        assert_eq!(
            compute_garch_volatility(&timestamps, &values, 1).unwrap_err(),
            SeriesError::ZeroVariance
        );
    }

    #[test]
    fn path_reports_non_positive_variance() {
        let values = [1.0, 2.0, 3.0];
        assert_eq!(
            garch_path_and_loglikelihood(&values, 0.0, 0.0, 0.0, 0.1, 0.1).unwrap_err(),
            SeriesError::NonPositiveVariance { index: 0 }
        );
    }

    #[test]
    fn forecast_overflow_is_non_finite_not_non_positive() {
        // The one-step variance itself overflows.
        assert_eq!(
            garch_variance_forecasts(1e308, 0.5, 0.499_999, 1e308, 1e308, 1, 0).unwrap_err(),
            SeriesError::NonFiniteResult
        );
        // The overflow can also appear one step after a finite forecast.
        assert_eq!(
            garch_variance_forecasts(1.7e308, 0.0, 0.5, 0.0, 0.0, 2, 0).unwrap_err(),
            SeriesError::NonFiniteResult
        );
        // A genuinely non-positive variance keeps its own error, with the
        // flat index after the returned path.
        assert_eq!(
            garch_variance_forecasts(0.0, 0.0, 0.0, 0.0, 0.0, 1, 7).unwrap_err(),
            SeriesError::NonPositiveVariance { index: 7 }
        );
        let forecasts = garch_variance_forecasts(1.0, 0.1, 0.8, 2.0, 3.0, 2, 0).unwrap();
        assert_eq!(forecasts.len(), 2);
        assert!((forecasts[0] - 3.6).abs() <= 1e-12);
        assert!((forecasts[1] - 4.24).abs() <= 1e-12);
    }

    #[test]
    fn garch_reports_non_convergence_when_the_scale_is_unrepresentable() {
        // A subnormal residual scale: target * 1e-8 underflows to 0, so
        // the log-omega lower bound is -inf and no start is meaningful.
        let timestamps = short_timestamps(12);
        let values: Vec<f64> = (0..12_usize)
            .map(|index| {
                if index.is_multiple_of(2) {
                    1e-160
                } else {
                    2e-160
                }
            })
            .collect();
        let error = compute_garch_volatility(&timestamps, &values, 1).unwrap_err();
        assert_eq!(error.code(), "GARCH_NON_CONVERGENCE");
        assert!(error
            .to_string()
            .contains("GARCH optimisation did not converge"));
        // Residual squares near f64::MAX keep the target finite, but
        // target * 1e4 overflows, so the upper bound is +inf.
        let mut values = [0.0; 10];
        values[9] = 1e154;
        assert_eq!(
            compute_garch_volatility(&short_timestamps(10), &values, 1).unwrap_err(),
            SeriesError::GarchNonConvergence
        );
    }

    #[test]
    fn garch_work_budget_charges_the_starting_grid_and_final_path() {
        // MAX_GARCH_FIT_VISITS / (5 * 100 + 16 + 1) = 77,369.4..., so at
        // n = 77,500 the affordable pass count (516) leaves only
        // (516 - 17) / 5 = 99 evaluations per start: below the floor.
        // Charging only the optimiser loop would have allowed 103.
        let n = 77_500;
        let timestamps: Vec<i64> = (0..n).map(|index| index * 1_000).collect();
        let values: Vec<f64> = (0..n)
            .map(|t| {
                #[allow(clippy::cast_precision_loss)]
                let t = t as f64;
                (t % 7.0) - 3.0
                    + if (t as usize).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    }
            })
            .collect();
        assert!(matches!(
            compute_garch_volatility(&timestamps, &values, 1).unwrap_err(),
            SeriesError::TooMuchWork {
                operation: "garch_volatility_series",
                ..
            }
        ));
    }

    #[test]
    fn garch_rejects_degenerate_inputs() {
        let timestamps = short_timestamps(12);
        assert_eq!(
            compute_garch_volatility(&timestamps, &[1.0; 12], 1).unwrap_err(),
            SeriesError::ZeroVariance
        );
        assert_eq!(
            compute_garch_volatility(&timestamps[..5], &[1.0, 2.0, 3.0, 4.0, 5.0], 1).unwrap_err(),
            SeriesError::InsufficientSamples {
                required: GARCH_MIN_OBSERVATIONS,
                actual: 5
            }
        );
        assert_eq!(
            compute_garch_volatility(&timestamps, &SUNSPOTS_DIFF[..12], 0).unwrap_err(),
            SeriesError::InvalidHorizon { horizon: 0 }
        );
    }

    #[test]
    fn arch_lm_rejects_degenerate_inputs() {
        let timestamps = short_timestamps(SUNSPOTS_DIFF.len());
        assert_eq!(
            compute_arch_lm(&timestamps, &SUNSPOTS_DIFF, 40).unwrap_err(),
            SeriesError::LagTooLarge {
                max_lag: 40,
                max_allowed: 39
            }
        );
        assert!(matches!(
            compute_arch_lm(&timestamps, &[3.0; 40], 2).unwrap_err(),
            SeriesError::ZeroVariance
        ));
        assert_eq!(
            compute_arch_lm(&timestamps[..4], &[1.0, 2.0, 3.0, 4.0], 0).unwrap_err(),
            SeriesError::InsufficientSamples {
                required: 5,
                actual: 4
            }
        );
    }
}
