//! Prediction: seasonal-naive, simple exponential smoothing, Holt,
//! Holt-Winters (additive/multiplicative), and OLS AR(p) forecasts,
//! fitted by streaming-SSE recursions and a deterministic
//! Nelder-Mead optimiser over the already-validated series.

use crate::error::SeriesError;
use crate::limits::{
    MAX_DESIGN_ENTRIES, MAX_FORECAST_FIT_SAMPLE_VISITS, MAX_FORECAST_POINTS, MAX_QR_WORK,
};
use crate::stats::least_squares_qr;
use crate::validation::{
    checked_work, compute_mean, finite_checked, parse_seasonal_model, validate_series,
    SeasonalModel,
};

/// Point-forecast result computed internally; never exposed as a struct.
///
/// `forecasts` has exactly `horizon` entries (steps 1..=horizon after
/// the last training observation). `fitted` holds the one-step training
/// predictions over the model's documented metric window
/// (`values[fitted_start_index..]`), and `mae`/`rmse`/`mape` summarize
/// `values - fitted` over that window (`mape` in percent). The flat
/// export is `[forecasts, mae, rmse, mape]`. `parameters` is internal
/// only and model-specific: seasonal-naive `[]`, SES `[alpha]`, Holt
/// `[alpha, beta]`, Holt-Winters `[alpha, beta, gamma]`, AR(p)
/// `[intercept, phi_1, .., phi_p]`.
#[derive(Debug, PartialEq)]
pub(crate) struct ForecastResult {
    pub(crate) forecasts: Vec<f64>,
    pub(crate) fitted: Vec<f64>,
    pub(crate) fitted_start_index: usize,
    pub(crate) mae: f64,
    pub(crate) rmse: f64,
    pub(crate) mape: f64,
    pub(crate) parameters: Vec<f64>,
}

impl ForecastResult {
    /// Flatten to the boundary layout `[forecasts, mae, rmse, mape]`.
    pub(crate) fn into_flat(self) -> Vec<f64> {
        let mut output = self.forecasts;
        output.push(self.mae);
        output.push(self.rmse);
        output.push(self.mape);
        output
    }
}

/// Validate a forecast horizon: at least one step, at most
/// `MAX_FORECAST_POINTS` steps (checked before allocating).
pub(crate) fn validate_forecast_horizon(horizon: u32) -> Result<usize, SeriesError> {
    if horizon == 0 {
        return Err(SeriesError::InvalidHorizon { horizon });
    }
    // One conversion, checked against the cap: on a 32-bit target a
    // horizon above `usize::MAX` also lands in the cap error, exactly
    // as the previous two-step check reported it.
    match usize::try_from(horizon) {
        Ok(value) if value <= MAX_FORECAST_POINTS => Ok(value),
        _ => Err(SeriesError::TooManyForecasts {
            horizon,
            limit: MAX_FORECAST_POINTS,
        }),
    }
}

/// Training metrics over one fitted window: MAE, RMSE, and MAPE
/// (percent, `100 * mean |error / actual|`) of `actual - fitted`.
///
/// `window_start_index` is the original series index of
/// `actual[0]` (used only for the zero-actual error). A zero actual
/// makes its MAPE term undefined: the whole call errors
/// (`ZeroActualValue`) instead of emitting NaN/infinity. Sums are
/// finite-checked per term.
pub(crate) fn compute_training_metrics(
    actual: &[f64],
    fitted: &[f64],
    window_start_index: usize,
) -> Result<(f64, f64, f64), SeriesError> {
    if actual.len() != fitted.len() {
        return Err(SeriesError::ArithmeticOverflow);
    }
    if actual.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    let (mut abs_sum, mut sq_sum, mut mape_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (offset, (&actual_value, &fitted_value)) in actual.iter().zip(fitted).enumerate() {
        if actual_value == 0.0 {
            return Err(SeriesError::ZeroActualValue {
                index: window_start_index + offset,
            });
        }
        let error = finite_checked(actual_value - fitted_value)?;
        let abs_error = error.abs();
        abs_sum = finite_checked(abs_sum + abs_error)?;
        sq_sum = finite_checked(sq_sum + error * error)?;
        mape_sum = finite_checked(mape_sum + finite_checked(abs_error / actual_value.abs())?)?;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = actual.len() as f64;
    let mae = finite_checked(abs_sum / count)?;
    let rmse = finite_checked((sq_sum / count).sqrt())?;
    let mean_abs_pct_error = finite_checked(100.0 * (mape_sum / count))?;
    Ok((mae, rmse, mean_abs_pct_error))
}

/// Logistic map `1 / (1 + exp(-x))`, evaluated stably in both tails.
/// Maps the unconstrained Nelder-Mead coordinates onto smoothing
/// parameters in `[0, 1]` (exactly `0`/`1` only after saturation).
pub(crate) fn smoothing_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Inverse logistic for the fixed interior multi-start values in
/// `(0, 1)` used by the optimiser drivers below.
pub(crate) fn smoothing_logit(parameter: f64) -> f64 {
    (parameter / (1.0 - parameter)).ln()
}

/// Deterministic Nelder-Mead simplex minimisation (standard
/// reflect/expand/contract/shrink coefficients 1/2/0.5/0.5), with a
/// fixed starting simplex (`start` plus `step` on each coordinate),
/// no randomness, and termination when the simplex values agree to
/// `1e-12` relative or `max_evals` objective evaluations are spent.
/// The objective must never return NaN (callers map invalid states to
/// `f64::INFINITY`, which the simplex simply avoids or shrinks away
/// from); this is not a global optimiser, so drivers run it from
/// several fixed starts and keep the best result.
#[allow(
    clippy::too_many_lines,
    reason = "single simplex state machine (ordering, reflect/expand/contract/shrink); splitting the iteration would obscure the loop without adding reuse"
)]
pub(crate) fn nelder_mead<F>(
    objective: &F,
    start: &[f64],
    step: f64,
    max_evals: usize,
) -> (Vec<f64>, f64)
where
    F: Fn(&[f64]) -> f64,
{
    let n = start.len();
    if n == 0 {
        return (Vec::new(), objective(start));
    }
    let mut simplex: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    simplex.push(start.to_vec());
    for dim in 0..n {
        let mut point = start.to_vec();
        point[dim] += step;
        simplex.push(point);
    }
    let mut values: Vec<f64> = simplex.iter().map(|point| objective(point)).collect();
    let mut evals = n + 1;
    while evals < max_evals {
        let mut order: Vec<usize> = (0..=n).collect();
        order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
        simplex = order.iter().map(|&index| simplex[index].clone()).collect();
        values = order.iter().map(|&index| values[index]).collect();
        let best_value = values[0];
        let converged = (1..=n)
            .all(|index| (values[index] - best_value).abs() <= 1e-12 * (1.0 + best_value.abs()));
        if converged {
            break;
        }
        let worst = simplex[n].clone();
        let mut centroid = vec![0.0_f64; n];
        for point in &simplex[..n] {
            for (slot, &coordinate) in centroid.iter_mut().zip(point) {
                *slot += coordinate;
            }
        }
        #[allow(
            clippy::cast_precision_loss,
            reason = "simplex dimension is a tiny fixed count far below 2^53"
        )]
        let divisor = n as f64;
        for slot in &mut centroid {
            *slot /= divisor;
        }
        let reflected: Vec<f64> = centroid
            .iter()
            .zip(&worst)
            .map(|(&centre, &endpoint)| centre + (centre - endpoint))
            .collect();
        let reflected_value = objective(&reflected);
        evals += 1;
        if reflected_value < values[0] {
            let expanded: Vec<f64> = centroid
                .iter()
                .zip(&worst)
                .map(|(&centre, &endpoint)| centre + 2.0 * (centre - endpoint))
                .collect();
            let expanded_value = objective(&expanded);
            evals += 1;
            if expanded_value < reflected_value {
                simplex[n] = expanded;
                values[n] = expanded_value;
            } else {
                simplex[n] = reflected;
                values[n] = reflected_value;
            }
        } else if reflected_value < values[n - 1] {
            simplex[n] = reflected;
            values[n] = reflected_value;
        } else {
            let outside = reflected_value < values[n];
            let contracted: Vec<f64> = if outside {
                centroid
                    .iter()
                    .zip(&reflected)
                    .map(|(&centre, &candidate)| centre + 0.5 * (candidate - centre))
                    .collect()
            } else {
                centroid
                    .iter()
                    .zip(&worst)
                    .map(|(&centre, &endpoint)| centre + 0.5 * (endpoint - centre))
                    .collect()
            };
            let contracted_value = objective(&contracted);
            evals += 1;
            let accept = if outside {
                contracted_value <= reflected_value
            } else {
                contracted_value < values[n]
            };
            if accept {
                simplex[n] = contracted;
                values[n] = contracted_value;
            } else {
                let best_point = simplex[0].clone();
                for index in 1..=n {
                    let shrunk: Vec<f64> = best_point
                        .iter()
                        .zip(&simplex[index])
                        .map(|(&best, &point)| best + 0.5 * (point - best))
                        .collect();
                    simplex[index] = shrunk;
                    values[index] = objective(&simplex[index]);
                    evals += 1;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..=n).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let best_index = order[0];
    (simplex[best_index].clone(), values[best_index])
}

/// Worst-case fit-work budget for one optimised smoother:
/// `starts * evaluations_per_start * observations` objective sample
/// visits. Checked against `MAX_FORECAST_FIT_SAMPLE_VISITS` before
/// any optimisation (actual Nelder-Mead runs usually converge far
/// below the per-start evaluation caps).
pub(crate) const fn checked_forecast_fit_work(
    operation: &'static str,
    starts: &[&[f64]],
    max_evals_per_start: usize,
    observations: usize,
) -> Result<(), SeriesError> {
    checked_work(
        operation,
        starts.len() as u128 * max_evals_per_start as u128 * observations as u128,
        MAX_FORECAST_FIT_SAMPLE_VISITS,
    )
}

/// Multi-start smoothing-parameter optimisation: run Nelder-Mead in
/// logit space from each fixed start (parameters in `(0, 1)`), keep
/// the lowest SSE (first start wins exact ties). Returns the fitted
/// parameters in `[0, 1]`; a non-finite best SSE is an error.
pub(crate) fn optimise_smoothing_parameters<F>(
    starts: &[&[f64]],
    max_evals_per_start: usize,
    objective: F,
) -> Result<(Vec<f64>, f64), SeriesError>
where
    F: Fn(&[f64]) -> f64,
{
    let mut best: Option<(Vec<f64>, f64)> = None;
    for start in starts {
        let x0: Vec<f64> = start
            .iter()
            .map(|&parameter| smoothing_logit(parameter))
            .collect();
        let transformed = |x: &[f64]| {
            let parameters: Vec<f64> = x.iter().map(|&value| smoothing_sigmoid(value)).collect();
            objective(&parameters)
        };
        let (x, fx) = nelder_mead(&transformed, &x0, 0.5, max_evals_per_start);
        let parameters: Vec<f64> = x.iter().map(|&value| smoothing_sigmoid(value)).collect();
        if best.as_ref().is_none_or(|(_, best_fx)| fx < *best_fx) {
            best = Some((parameters, fx));
        }
    }
    match best {
        Some((parameters, fx)) if fx.is_finite() => Ok((parameters, fx)),
        _ => Err(SeriesError::NonFiniteResult),
    }
}

/// Seasonal-naive forecast: step `h` repeats the last observed cycle,
/// `y_{n-m+((h-1) mod m)}`. Fitted values are `y_{t-m}` for
/// `t = m..n-1`, so the metric window starts at index `period`.
/// Requires `1 <= period < n` (at least one fitted observation).
pub(crate) fn compute_seasonal_naive_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let period_usize = usize::try_from(period).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let n = values.len();
    if period == 0 || period_usize >= n {
        return Err(SeriesError::InvalidForecastPeriod {
            period,
            observations: n,
        });
    }
    let mut forecasts = Vec::with_capacity(horizon_usize);
    for step in 0..horizon_usize {
        forecasts.push(values[n - period_usize + (step % period_usize)]);
    }
    // Both indices are in range: t - period < n - period + 1 <= n.
    let fitted: Vec<f64> = (period_usize..n)
        .map(|t| values[t - period_usize])
        .collect();
    let actual_window = &values[period_usize..];
    let (mae, rmse, mean_abs_pct_error) =
        compute_training_metrics(actual_window, &fitted, period_usize)?;
    Ok(ForecastResult {
        forecasts,
        fitted,
        fitted_start_index: period_usize,
        mae,
        rmse,
        mape: mean_abs_pct_error,
        parameters: Vec::new(),
    })
}

/// SES recursion shared by the collecting runner and the streaming
/// SSE objective: `on_fitted(index, value, prediction)` observes
/// each one-step fitted value (the level before `index`) without
/// necessarily storing it. Returns the final level.
pub(crate) fn ses_core<F: FnMut(usize, f64, f64)>(
    values: &[f64],
    alpha: f64,
    mut on_fitted: F,
) -> Result<f64, SeriesError> {
    let mut level = *values.first().ok_or(SeriesError::EmptyInput)?;
    for (index, &value) in values.iter().enumerate() {
        on_fitted(index, value, level);
        let error = finite_checked(value - level)?;
        level = finite_checked(level + alpha * error)?;
    }
    Ok(level)
}

/// Simple exponential smoothing recursion at a fixed `alpha`:
/// the level before the first observation is `y_0`, the one-step
/// fitted value at `t` is the level before `t`, and the level then
/// moves `alpha` of the way to `y_t`. Returns the fitted values and
/// the final level (the constant forecast at every horizon).
pub(crate) fn ses_run(values: &[f64], alpha: f64) -> Result<(Vec<f64>, f64), SeriesError> {
    let mut fitted = Vec::with_capacity(values.len());
    let level = ses_core(values, alpha, |_, _, prediction| {
        fitted.push(prediction);
    })?;
    Ok((fitted, level))
}

/// Streaming SES training SSE over `t = 1..n` (the `t = 0` fitted
/// value is the initial level itself): the same terms, in the same
/// order, as `sse_of_fitted(&values[1..], &fitted[1..])` on `ses_run`,
/// but with no fitted-vector allocation per objective evaluation.
/// Any invalid state/term maps to `f64::INFINITY`, as before.
pub(crate) fn ses_sse(values: &[f64], alpha: f64) -> f64 {
    let mut total = 0.0_f64;
    let mut invalid = false;
    let result = ses_core(values, alpha, |index, value, prediction| {
        if index == 0 || invalid {
            return;
        }
        let error = value - prediction;
        if !error.is_finite() {
            invalid = true;
            return;
        }
        total += error * error;
        if !total.is_finite() {
            invalid = true;
        }
    });
    match result {
        Ok(_) if !invalid => total,
        _ => f64::INFINITY,
    }
}

/// SES fit with `alpha` optimised for training SSE (deterministic
/// multi-start Nelder-Mead; level initialised at `y_0`). Metrics
/// start at `t = 1`: the fitted value at `t = 0` is the initial level
/// `y_0` itself, a trivially zero first error. Requires `n >= 2`.
pub(crate) fn compute_simple_exponential_smoothing_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    if values.len() < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: values.len(),
        });
    }
    let starts: &[&[f64]] = &[&[0.1], &[0.5], &[0.9]];
    let max_evals_per_start = 500_usize;
    checked_forecast_fit_work(
        "simple_exponential_smoothing_forecast_series",
        starts,
        max_evals_per_start,
        values.len(),
    )?;
    let objective = |parameters: &[f64]| ses_sse(values, parameters[0]);
    let (parameters, _) = optimise_smoothing_parameters(starts, max_evals_per_start, objective)?;
    let alpha = parameters[0];
    let (fitted_all, level) = ses_run(values, alpha)?;
    let fitted = fitted_all[1..].to_vec();
    let (mae, rmse, mean_abs_pct_error) = compute_training_metrics(&values[1..], &fitted, 1)?;
    Ok(ForecastResult {
        forecasts: vec![level; horizon_usize],
        fitted,
        fitted_start_index: 1,
        mae,
        rmse,
        mape: mean_abs_pct_error,
        parameters,
    })
}

/// Holt initial level/trend (the state before the first observation):
/// the OLS line of value on `u = 1..=k` over the first
/// `k = min(n, 10)` observations, intercept and slope respectively —
/// the Hyndman-style heuristic statsmodels uses for
/// `initialization_method="heuristic"`. Requires `n >= 2`.
pub(crate) fn holt_initial_state(values: &[f64]) -> Result<(f64, f64), SeriesError> {
    let n = values.len();
    if n < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: n,
        });
    }
    let k = n.min(10);
    let window = values.get(..k).ok_or(SeriesError::ArithmeticOverflow)?;
    let mean_y = compute_mean(window)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "the first-10 window count is far below 2^53, so f64 is exact here"
    )]
    let count = k as f64;
    let mean_u = f64::midpoint(count, 1.0);
    let (mut numerator, mut denominator) = (0.0_f64, 0.0_f64);
    for (index, &value) in window.iter().enumerate() {
        #[allow(
            clippy::cast_precision_loss,
            reason = "regressor positions in a window of at most 10 are far below 2^53"
        )]
        let u = (index + 1) as f64;
        let centred_u = u - mean_u;
        let centred_y = finite_checked(value - mean_y)?;
        numerator = finite_checked(numerator + centred_u * centred_y)?;
        denominator = finite_checked(denominator + centred_u * centred_u)?;
    }
    if denominator == 0.0 {
        return Err(SeriesError::ZeroDivisor);
    }
    let slope = finite_checked(numerator / denominator)?;
    let intercept = finite_checked(mean_y - slope * mean_u)?;
    Ok((intercept, slope))
}

/// Holt recursion shared by the collecting runner and the streaming
/// SSE objective (see `ses_core`): `on_fitted` observes each
/// prediction `l + b`; returns the final level/trend state.
pub(crate) fn holt_core<F: FnMut(usize, f64, f64)>(
    values: &[f64],
    alpha: f64,
    beta: f64,
    initial_level: f64,
    initial_trend: f64,
    mut on_fitted: F,
) -> Result<(f64, f64), SeriesError> {
    let (mut level, mut trend) = (initial_level, initial_trend);
    for (index, &value) in values.iter().enumerate() {
        let prediction = finite_checked(level + trend)?;
        on_fitted(index, value, prediction);
        let new_level = finite_checked(alpha * value + (1.0 - alpha) * prediction)?;
        let new_trend = finite_checked(beta * (new_level - level) + (1.0 - beta) * trend)?;
        level = new_level;
        trend = new_trend;
    }
    Ok((level, trend))
}

/// Holt linear-trend recursion at fixed `alpha`/`beta` from the given
/// initial level/trend state: fitted `l + b`, level moves `alpha`
/// toward the observation, trend moves `beta` of the level change.
/// Returns fitted values and the final level/trend state.
pub(crate) fn holt_run(
    values: &[f64],
    alpha: f64,
    beta: f64,
    initial_level: f64,
    initial_trend: f64,
) -> Result<(Vec<f64>, f64, f64), SeriesError> {
    let mut fitted = Vec::with_capacity(values.len());
    let (level, trend) = holt_core(
        values,
        alpha,
        beta,
        initial_level,
        initial_trend,
        |_, _, prediction| {
            fitted.push(prediction);
        },
    )?;
    Ok((fitted, level, trend))
}

/// Streaming Holt training SSE over `t = 1..n`: identical terms and
/// order to `sse_of_fitted` on `holt_run`'s fitted slice, without a
/// fitted-vector allocation per objective evaluation.
pub(crate) fn holt_sse(
    values: &[f64],
    alpha: f64,
    beta: f64,
    initial_level: f64,
    initial_trend: f64,
) -> f64 {
    let mut total = 0.0_f64;
    let mut invalid = false;
    let result = holt_core(
        values,
        alpha,
        beta,
        initial_level,
        initial_trend,
        |index, value, prediction| {
            if index == 0 || invalid {
                return;
            }
            let error = value - prediction;
            if !error.is_finite() {
                invalid = true;
                return;
            }
            total += error * error;
            if !total.is_finite() {
                invalid = true;
            }
        },
    );
    match result {
        Ok(_) if !invalid => total,
        _ => f64::INFINITY,
    }
}

/// Holt linear-trend fit with `alpha`/`beta` optimised for training
/// SSE (deterministic multi-start Nelder-Mead; initial state from
/// [`holt_initial_state`]). Forecast step `h` is `level + h * trend`
/// (undamped). Metrics start at `t = 1`, as for SES. Requires `n >= 2`.
pub(crate) fn compute_holt_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    if values.len() < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: values.len(),
        });
    }
    let starts: &[&[f64]] = &[&[0.5, 0.1], &[0.9, 0.5], &[0.1, 0.05], &[0.8, 0.1]];
    let max_evals_per_start = 1_000_usize;
    checked_forecast_fit_work(
        "holt_forecast_series",
        starts,
        max_evals_per_start,
        values.len(),
    )?;
    let (initial_level, initial_trend) = holt_initial_state(values)?;
    let objective = |parameters: &[f64]| {
        holt_sse(
            values,
            parameters[0],
            parameters[1],
            initial_level,
            initial_trend,
        )
    };
    let (parameters, _) = optimise_smoothing_parameters(starts, max_evals_per_start, objective)?;
    let (fitted_all, level, trend) = holt_run(
        values,
        parameters[0],
        parameters[1],
        initial_level,
        initial_trend,
    )?;
    let fitted = fitted_all[1..].to_vec();
    let (mae, rmse, mean_abs_pct_error) = compute_training_metrics(&values[1..], &fitted, 1)?;
    let mut forecasts = Vec::with_capacity(horizon_usize);
    for step in 1..=horizon_usize {
        #[allow(
            clippy::cast_precision_loss,
            reason = "horizon is capped at 1,000,000, far below 2^53"
        )]
        let step_f = step as f64;
        forecasts.push(finite_checked(level + step_f * trend)?);
    }
    Ok(ForecastResult {
        forecasts,
        fitted,
        fitted_start_index: 1,
        mae,
        rmse,
        mape: mean_abs_pct_error,
        parameters,
    })
}

/// Holt-Winters initial state: level/trend before the first
/// observation plus one seasonal index per phase (private).
#[derive(Debug, PartialEq)]
pub(crate) struct HoltWintersInitialState {
    pub(crate) level: f64,
    pub(crate) trend: f64,
    pub(crate) seasonal: Vec<f64>,
}

/// Holt-Winters initial state (level/trend before the first
/// observation plus one seasonal index per phase), from the first
/// two periods: trend is the per-step difference of the first two
/// period means, the level is placed so the deseasonalised first
/// period is centred on the first period mean, and each seasonal
/// index is the first period's deviation from that trend line,
/// centred (additive: mean 0; multiplicative: mean 1, with the level
/// rescaled so first-period fitted values are unchanged). Requires
/// at least two full periods.
pub(crate) fn holt_winters_initial_state(
    values: &[f64],
    period: usize,
    model: SeasonalModel,
) -> Result<HoltWintersInitialState, SeriesError> {
    let first = values
        .get(..period)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let second = values
        .get(period..2 * period)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let first_mean = compute_mean(first)?;
    let second_mean = compute_mean(second)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "period is far below 2^53 for any series that fits in memory here"
    )]
    let period_f = period as f64;
    let trend = finite_checked((second_mean - first_mean) / period_f)?;
    let mut level = finite_checked(first_mean - trend * f64::midpoint(period_f, 1.0))?;
    let mut seasonal = Vec::with_capacity(period);
    for (index, &index_value) in values.iter().enumerate().take(period) {
        #[allow(
            clippy::cast_precision_loss,
            reason = "phase index is far below 2^53 for any series that fits in memory here"
        )]
        let step = (index + 1) as f64;
        let base = finite_checked(level + trend * step)?;
        let index_value = finite_checked(index_value)?;
        let seasonal_value = match model {
            SeasonalModel::Additive => finite_checked(index_value - base)?,
            SeasonalModel::Multiplicative => {
                if base == 0.0 {
                    return Err(SeriesError::ZeroDivisor);
                }
                finite_checked(index_value / base)?
            }
        };
        seasonal.push(seasonal_value);
    }
    let seasonal_mean = compute_mean(&seasonal)?;
    match model {
        SeasonalModel::Additive => {
            for value in &mut seasonal {
                *value = finite_checked(*value - seasonal_mean)?;
            }
            level = finite_checked(level + seasonal_mean)?;
        }
        SeasonalModel::Multiplicative => {
            if seasonal_mean == 0.0 {
                return Err(SeriesError::ZeroDivisor);
            }
            for value in &mut seasonal {
                *value = finite_checked(*value / seasonal_mean)?;
            }
            level = finite_checked(level * seasonal_mean)?;
        }
    }
    Ok(HoltWintersInitialState {
        level,
        trend,
        seasonal,
    })
}

/// Holt-Winters recursion shared by the collecting runner and the
/// streaming SSE objective (see `ses_core`): additive trend always;
/// additive seasonal fitted `l + b + s`, multiplicative fitted
/// `(l + b) * s`, with the corresponding level/trend/seasonal
/// updates. `seasonal` is the caller's mutable seasonal-state buffer
/// (reset to the initial indices by the caller before each run);
/// `on_fitted(index, value, prediction)` observes each fitted value.
/// Multiplicative runs error (`NonFiniteResult`) when a base or
/// seasonal index leaves the positive domain. Returns the final
/// level/trend state.
#[allow(
    clippy::too_many_arguments,
    reason = "the recurrence state is flat scalars by design (mirrors the collecting runner's parameters plus the seasonal buffer/callback)"
)]
pub(crate) fn holt_winters_core<F: FnMut(usize, f64, f64)>(
    values: &[f64],
    period: usize,
    model: SeasonalModel,
    alpha: f64,
    beta: f64,
    gamma: f64,
    initial_level: f64,
    initial_trend: f64,
    seasonal: &mut [f64],
    mut on_fitted: F,
) -> Result<(f64, f64), SeriesError> {
    let (mut level, mut trend) = (initial_level, initial_trend);
    for (index, &value) in values.iter().enumerate() {
        let phase = index % period;
        let seasonal_value = *seasonal.get(phase).ok_or(SeriesError::ArithmeticOverflow)?;
        let base = finite_checked(level + trend)?;
        if model == SeasonalModel::Multiplicative && (base <= 0.0 || seasonal_value <= 0.0) {
            return Err(SeriesError::NonFiniteResult);
        }
        let prediction = match model {
            SeasonalModel::Additive => finite_checked(base + seasonal_value)?,
            SeasonalModel::Multiplicative => finite_checked(base * seasonal_value)?,
        };
        on_fitted(index, value, prediction);
        let new_level = match model {
            SeasonalModel::Additive => {
                finite_checked(alpha * (value - seasonal_value) + (1.0 - alpha) * base)?
            }
            SeasonalModel::Multiplicative => {
                if seasonal_value == 0.0 {
                    return Err(SeriesError::ZeroDivisor);
                }
                finite_checked(alpha * (value / seasonal_value) + (1.0 - alpha) * base)?
            }
        };
        let new_trend = finite_checked(beta * (new_level - level) + (1.0 - beta) * trend)?;
        let new_seasonal = match model {
            SeasonalModel::Additive => {
                finite_checked(gamma * (value - base) + (1.0 - gamma) * seasonal_value)?
            }
            SeasonalModel::Multiplicative => {
                if base == 0.0 {
                    return Err(SeriesError::ZeroDivisor);
                }
                finite_checked(gamma * (value / base) + (1.0 - gamma) * seasonal_value)?
            }
        };
        if model == SeasonalModel::Multiplicative {
            let new_base = finite_checked(new_level + new_trend)?;
            if new_seasonal <= 0.0 || new_base <= 0.0 {
                return Err(SeriesError::NonFiniteResult);
            }
        }
        if let Some(slot) = seasonal.get_mut(phase) {
            *slot = new_seasonal;
        } else {
            return Err(SeriesError::ArithmeticOverflow);
        }
        level = new_level;
        trend = new_trend;
    }
    Ok((level, trend))
}

/// Holt-Winters recursion at fixed smoothing parameters from the
/// given initial state. Returns fitted values and the final state.
pub(crate) fn holt_winters_run(
    values: &[f64],
    period: usize,
    model: SeasonalModel,
    alpha: f64,
    beta: f64,
    gamma: f64,
    initial: &HoltWintersInitialState,
) -> Result<(Vec<f64>, f64, f64, Vec<f64>), SeriesError> {
    let mut seasonal = initial.seasonal.clone();
    let mut fitted = Vec::with_capacity(values.len());
    let (level, trend) = holt_winters_core(
        values,
        period,
        model,
        alpha,
        beta,
        gamma,
        initial.level,
        initial.trend,
        &mut seasonal,
        |_, _, prediction| {
            fitted.push(prediction);
        },
    )?;
    Ok((fitted, level, trend, seasonal))
}

/// Streaming Holt-Winters training SSE over all observations:
/// identical terms and order to `sse_of_fitted` on `holt_winters_run`
/// output, without a fitted-vector allocation per objective
/// evaluation. `seasonal_scratch` is reset from `initial.seasonal`
/// in place (its allocation is reused across evaluations; callers
/// keep it behind a `RefCell` because objectives are `Fn`).
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the collecting runner's parameters plus the reused seasonal scratch buffer"
)]
pub(crate) fn holt_winters_sse(
    values: &[f64],
    period: usize,
    model: SeasonalModel,
    alpha: f64,
    beta: f64,
    gamma: f64,
    initial: &HoltWintersInitialState,
    seasonal_scratch: &mut Vec<f64>,
) -> f64 {
    if seasonal_scratch.len() != initial.seasonal.len() {
        seasonal_scratch.resize(initial.seasonal.len(), 0.0);
    }
    seasonal_scratch.copy_from_slice(&initial.seasonal);
    let mut total = 0.0_f64;
    let mut invalid = false;
    let result = holt_winters_core(
        values,
        period,
        model,
        alpha,
        beta,
        gamma,
        initial.level,
        initial.trend,
        seasonal_scratch,
        |_, value, prediction| {
            if invalid {
                return;
            }
            let error = value - prediction;
            if !error.is_finite() {
                invalid = true;
                return;
            }
            total += error * error;
            if !total.is_finite() {
                invalid = true;
            }
        },
    );
    match result {
        Ok(_) if !invalid => total,
        _ => f64::INFINITY,
    }
}

/// Holt-Winters fit (additive trend; additive or multiplicative
/// seasonal per `model`) with `alpha`/`beta`/`gamma` optimised for
/// training SSE (deterministic multi-start Nelder-Mead; initial
/// state from [`holt_winters_initial_state`]). Metrics cover all
/// observations from `t = 0`. Requires `period >= 2`, at least two
/// full periods, and (multiplicative) strictly positive values.
pub(crate) fn compute_holt_winters_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    model: &str,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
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
    let starts: &[&[f64]] = &[
        &[0.5, 0.1, 0.1],
        &[0.1, 0.1, 0.5],
        &[0.9, 0.3, 0.1],
        &[0.3, 0.05, 0.3],
    ];
    let max_evals_per_start = 2_000_usize;
    checked_forecast_fit_work(
        "holt_winters_forecast_series",
        starts,
        max_evals_per_start,
        values.len(),
    )?;
    let initial = holt_winters_initial_state(values, period_usize, model)?;
    // Reused seasonal scratch for the streaming objective: reset in
    // place per evaluation, so no fitted/seasonal allocation is made
    // per objective call.
    let seasonal_scratch = std::cell::RefCell::new(initial.seasonal.clone());
    let objective = |parameters: &[f64]| {
        let mut seasonal = seasonal_scratch.borrow_mut();
        holt_winters_sse(
            values,
            period_usize,
            model,
            parameters[0],
            parameters[1],
            parameters[2],
            &initial,
            &mut seasonal,
        )
    };
    let (parameters, _) = optimise_smoothing_parameters(starts, max_evals_per_start, objective)?;
    let (fitted, level, trend, seasonal) = holt_winters_run(
        values,
        period_usize,
        model,
        parameters[0],
        parameters[1],
        parameters[2],
        &initial,
    )?;
    let (mae, rmse, mean_abs_pct_error) = compute_training_metrics(values, &fitted, 0)?;
    let mut forecasts = Vec::with_capacity(horizon_usize);
    for step in 1..=horizon_usize {
        let phase = (n - 1 + step) % period_usize;
        let seasonal_value = *seasonal.get(phase).ok_or(SeriesError::ArithmeticOverflow)?;
        #[allow(
            clippy::cast_precision_loss,
            reason = "horizon is capped at 1,000,000, far below 2^53"
        )]
        let step_f = step as f64;
        let base = finite_checked(level + step_f * trend)?;
        let prediction = match model {
            SeasonalModel::Additive => finite_checked(base + seasonal_value)?,
            SeasonalModel::Multiplicative => finite_checked(base * seasonal_value)?,
        };
        forecasts.push(prediction);
    }
    Ok(ForecastResult {
        forecasts,
        fitted,
        fitted_start_index: 0,
        mae,
        rmse,
        mape: mean_abs_pct_error,
        parameters,
    })
}

/// AR(p) forecast by conditional OLS: regress `y_t` on
/// `[1, y_{t-1}, .., y_{t-p}]` for `t = p..n-1` (Householder QR via
/// [`least_squares_qr`], perfect fits allowed), then forecast
/// recursively, feeding predictions back as lags. Metrics cover the
/// regression window `t = p..n-1`. Requires `p >= 1` and more
/// regression observations than parameters (`n - p > p + 1`).
///
/// Work: `observations * parameters^2` QR units plus the
/// prediction loops `(observations + horizon) * p` are checked
/// together against `MAX_QR_WORK` (`TooMuchWork`) before the design
/// is allocated — the entry cap alone admits ~1,000 x 1,000 designs
/// (~1e9 QR operations), and a 1,000,000-step horizon at large `p`
/// would add another unbounded `horizon * p` term.
pub(crate) fn compute_ar_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    order: u32,
    horizon: u32,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    if order == 0 {
        return Err(SeriesError::InvalidOrder { order });
    }
    let n = values.len();
    // Domain-check the order in u64 space before converting to usize:
    // on wasm32 `usize` is 32-bit, so `order = u32::MAX` overflowed
    // `p + 1` into a misleading ArithmeticOverflow instead of the
    // insufficient-observations error every smaller oversized order
    // (and the native 64-bit build) already returned. An order at or
    // beyond the observation count leaves no regression rows at all.
    let order_wide = u64::from(order);
    let n_wide = u64::try_from(n).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if order_wide >= n_wide {
        return Err(SeriesError::InsufficientObservations {
            observations: 0,
            // Saturates at usize::MAX on 32-bit targets, where
            // u32::MAX + 1 parameters cannot be represented.
            parameters: usize::try_from(order_wide + 1).unwrap_or(usize::MAX),
        });
    }
    // Now order < n, so both conversions below are exact on every target.
    let p = usize::try_from(order).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let parameters = p.checked_add(1).ok_or(SeriesError::ArithmeticOverflow)?;
    let observations = n - p;
    if observations <= parameters {
        return Err(SeriesError::InsufficientObservations {
            observations,
            parameters,
        });
    }
    let entries = observations as u128 * parameters as u128;
    if entries > MAX_DESIGN_ENTRIES as u128 {
        return Err(SeriesError::DesignTooLarge {
            entries,
            limit: MAX_DESIGN_ENTRIES,
        });
    }
    let qr_work = observations as u128 * parameters as u128 * parameters as u128;
    let predict_work = (observations as u128 + horizon_usize as u128) * p as u128;
    checked_work("ar_forecast_series", qr_work + predict_work, MAX_QR_WORK)?;
    let stride = parameters + 1;
    let mut augmented = vec![0.0_f64; observations * stride];
    for (row, t) in (p..n).enumerate() {
        let base = row * stride;
        augmented[base] = 1.0;
        for lag in 1..=p {
            augmented[base + lag] = finite_checked(values[t - lag])?;
        }
        augmented[base + parameters] = finite_checked(values[t])?;
    }
    let (beta, _, _) = least_squares_qr(&mut augmented, observations, parameters, false)?;
    let predict = |history: &[f64]| -> Result<f64, SeriesError> {
        if history.len() < p {
            return Err(SeriesError::ArithmeticOverflow);
        }
        let mut total = *beta.first().ok_or(SeriesError::ArithmeticOverflow)?;
        for lag in 1..=p {
            let coefficient = *beta.get(lag).ok_or(SeriesError::ArithmeticOverflow)?;
            let lagged = *history
                .get(history.len() - lag)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            total = finite_checked(total + finite_checked(coefficient * lagged)?)?;
        }
        Ok(total)
    };
    let mut fitted = Vec::with_capacity(observations);
    for t in p..n {
        // The history slice is the series prefix ending at `t - 1`:
        // lag `k` reads index `t - k`, all inside the prefix.
        let window_end = t;
        let prediction = predict(&values[..window_end])?;
        fitted.push(prediction);
    }
    let (mae, rmse, mean_abs_pct_error) = compute_training_metrics(&values[p..], &fitted, p)?;
    let mut history = values.to_vec();
    let mut forecasts = Vec::with_capacity(horizon_usize);
    for _ in 0..horizon_usize {
        let prediction = predict(&history)?;
        forecasts.push(prediction);
        history.push(prediction);
    }
    Ok(ForecastResult {
        forecasts,
        fitted,
        fitted_start_index: p,
        mae,
        rmse,
        mape: mean_abs_pct_error,
        parameters: beta,
    })
}
