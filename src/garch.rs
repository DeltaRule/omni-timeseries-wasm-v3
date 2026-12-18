//! Conditional heteroskedasticity: Engle's ARCH-LM test and GARCH(1,1)
//! volatility fitting/forecasting with a constant mean (§10.17).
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

/// Number of deterministic optimiser starts.
const GARCH_START_COUNT: usize = 5;

/// Likelihood evaluations in arch's starting-value grid
/// (`4` persistence candidates times `4` alpha candidates).
const GARCH_STARTING_GRID_EVALUATIONS: usize = 16;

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
    let sum = finite_sum(values)?;
    let mean = mean_from_sum(sum, n)?;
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
    let count = n as f64;
    let target = squares / count;
    if target <= 0.0 {
        return Err(SeriesError::ZeroVariance);
    }

    // Deterministic budget, in n-sample likelihood passes: the starting
    // grid (16 candidates), every optimiser evaluation (at most
    // `starts * evaluations`), and the final returned variance path (1),
    // plus the horizon forecast steps. The evaluation count per start is
    // derived so that this whole charge, not just the optimiser loop,
    // fits MAX_GARCH_FIT_VISITS.
    let starts = u128::try_from(GARCH_START_COUNT).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let observations = u128::try_from(n).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let fixed_passes = u128::try_from(GARCH_STARTING_GRID_EVALUATIONS + 1)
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
            operation: "garch_volatility_series",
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
        "garch_volatility_series",
        starts
            .saturating_mul(evaluations as u128)
            .saturating_add(fixed_passes)
            .saturating_mul(observations)
            .saturating_add(horizon_work),
        MAX_GARCH_FIT_VISITS,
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
