//! Prediction: seasonal-naive, simple exponential smoothing, Holt,
//! Holt-Winters (additive/multiplicative), and OLS AR(p) forecasts,
//! fitted by streaming-SSE recursions and a deterministic
//! Nelder-Mead optimiser over the already-validated series.

use crate::error::SeriesError;
use crate::limits::{
    MAX_BACKTEST_VISITS, MAX_DESIGN_ENTRIES, MAX_FORECAST_FIT_SAMPLE_VISITS, MAX_FORECAST_POINTS,
    MAX_QR_WORK,
};
use crate::stats::{compute_seasonal_decomposition_charged, least_squares_qr};
use crate::validation::{
    checked_work, compute_mean, finite_checked, mean_from_sum, parse_forecast_criterion,
    parse_forecast_scale, parse_forecast_transform, parse_seasonal_model, validate_series,
    ForecastCriterion, ForecastTransform, ScalerMethod, SeasonalModel,
};

/// Point-forecast result computed internally; never exposed as a struct.
///
/// `forecasts` has exactly `horizon` entries (steps 1..=horizon after
/// the last training observation). `fitted` holds the one-step training
/// predictions over the model's documented metric window
/// (`values[fitted_start_index..]`), and `mae`/`rmse`/`mape` summarize
/// `values - fitted` over that window (`mape` in percent). The flat
/// export is `[forecasts, mae, rmse, mape]`, plus the trailing
/// selected order/period (`selected`) for the §10.12 options exports
/// of the discrete-choice models. `parameters` is internal only and
/// model-specific: seasonal-naive `[]`, SES `[alpha]`, Holt
/// `[alpha, beta]` (plus the damping factor when damped),
/// Holt-Winters `[alpha, beta, gamma]` (plus damping when damped),
/// AR(p) `[intercept, phi_1, .., phi_p]`.
#[derive(Debug, PartialEq)]
pub(crate) struct ForecastResult {
    pub(crate) forecasts: Vec<f64>,
    pub(crate) fitted: Vec<f64>,
    pub(crate) fitted_start_index: usize,
    pub(crate) mae: f64,
    pub(crate) rmse: f64,
    pub(crate) mape: f64,
    pub(crate) parameters: Vec<f64>,
    /// Selected discrete choice (AR order / seasonal period) for the
    /// §10.12 options exports; `None` for the legacy exports and for
    /// models without a discrete choice (SES/Holt).
    pub(crate) selected: Option<f64>,
}

impl ForecastResult {
    /// Flatten to the boundary layout `[forecasts, mae, rmse, mape]`,
    /// plus the trailing selected order/period when present.
    #[must_use]
    pub fn into_flat(self) -> Vec<f64> {
        let mut output = self.forecasts;
        output.push(self.mae);
        output.push(self.rmse);
        output.push(self.mape);
        if let Some(selected) = self.selected {
            output.push(selected);
        }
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

/// Fill a core fit's training metrics on `values` (the series the
/// core fit ran on) over its fitted window. The internal `fit_*`
/// functions leave the metrics as placeholders because the §10.12
/// options path must score the *inverse-mapped* fitted values on
/// the raw scale instead (`finish_options_result`); the legacy
/// exports score the core series directly through this helper.
pub(crate) fn with_training_metrics(
    values: &[f64],
    mut result: ForecastResult,
) -> Result<ForecastResult, SeriesError> {
    let actual_window = values
        .get(result.fitted_start_index..)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let (mae, rmse, mean_abs_pct_error) =
        compute_training_metrics(actual_window, &result.fitted, result.fitted_start_index)?;
    result.mae = mae;
    result.rmse = rmse;
    result.mape = mean_abs_pct_error;
    Ok(result)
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
        return (
            Vec::new(),
            if max_evals == 0 {
                f64::INFINITY
            } else {
                objective(start)
            },
        );
    }
    let mut simplex: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    simplex.push(start.to_vec());
    for dim in 0..n {
        let mut point = start.to_vec();
        point[dim] += step;
        simplex.push(point);
    }
    // The cap is exact: if it cannot even cover the initial simplex the
    // remaining vertices are marked worst without being evaluated.
    let mut evals = 0_usize;
    let mut values: Vec<f64> = simplex
        .iter()
        .map(|point| {
            if evals >= max_evals {
                return f64::INFINITY;
            }
            evals += 1;
            objective(point)
        })
        .collect();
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
        let reflected_value = if evals < max_evals {
            evals += 1;
            objective(&reflected)
        } else {
            f64::INFINITY
        };
        if reflected_value < values[0] {
            let expanded: Vec<f64> = centroid
                .iter()
                .zip(&worst)
                .map(|(&centre, &endpoint)| centre + 2.0 * (centre - endpoint))
                .collect();
            let expanded_value = if evals < max_evals {
                evals += 1;
                objective(&expanded)
            } else {
                f64::INFINITY
            };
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
            let contracted_value = if evals < max_evals {
                evals += 1;
                objective(&contracted)
            } else {
                f64::INFINITY
            };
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
                    if evals >= max_evals {
                        break;
                    }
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

/// Damping-factor bounds (statsmodels `ExponentialSmoothing` bounds
/// its `phi` to `[0.8, 0.995]`; §10.12 mirrors them).
pub(crate) const DAMPING_BOUNDS: (f64, f64) = (0.8, 0.995);

/// Multi-start optimisation over per-parameter bounds: run
/// Nelder-Mead in logit space over the normalised parameters
/// `(value - lo) / (hi - lo)` from each fixed start (each start value
/// must lie strictly inside its bound), keep the lowest SSE (first
/// start wins exact ties). Returns the fitted parameters inside
/// their bounds; a non-finite best SSE is an error. This is the
/// bounded generalisation of [`optimise_smoothing_parameters`] (all
/// bounds `[0, 1]`) used when the damping factor joins the search.
pub(crate) fn optimise_bounded_parameters<F>(
    starts: &[&[f64]],
    bounds: &[(f64, f64)],
    max_evals_per_start: usize,
    objective: F,
) -> Result<(Vec<f64>, f64), SeriesError>
where
    F: Fn(&[f64]) -> f64,
{
    let to_parameters = |x: &[f64]| -> Vec<f64> {
        x.iter()
            .zip(bounds)
            .map(|(&value, &(lo, hi))| lo + (hi - lo) * smoothing_sigmoid(value))
            .collect()
    };
    let mut best: Option<(Vec<f64>, f64)> = None;
    for start in starts {
        let x0: Vec<f64> = start
            .iter()
            .zip(bounds)
            .map(|(&parameter, &(lo, hi))| smoothing_logit((parameter - lo) / (hi - lo)))
            .collect();
        let transformed = |x: &[f64]| objective(&to_parameters(x));
        let (x, fx) = nelder_mead(&transformed, &x0, 0.5, max_evals_per_start);
        let parameters = to_parameters(&x);
        if best.as_ref().is_none_or(|(_, best_fx)| fx < *best_fx) {
            best = Some((parameters, fx));
        }
    }
    match best {
        Some((parameters, fx)) if fx.is_finite() => Ok((parameters, fx)),
        _ => Err(SeriesError::NonFiniteResult),
    }
}

/// Cumulative damped-trend multipliers `S_h = phi + ... + phi^h` for
/// steps `1..=horizon` (forecast step `h` adds `trend * S_h`; at
/// `phi = 1` this is exactly `h`, the undamped case). Computed by
/// repeated multiplication, so no `powf` rounding enters.
pub(crate) fn damped_trend_sums(phi: f64, horizon: usize) -> Vec<f64> {
    let mut sums = Vec::with_capacity(horizon);
    let (mut term, mut total) = (1.0_f64, 0.0_f64);
    for _ in 0..horizon {
        term *= phi;
        total += term;
        sums.push(total);
    }
    sums
}

/// Seasonal-naive horizon forecasts on an already-validated series
/// whose period domain the caller has checked (`1 <= period < n`):
/// step `h` repeats the last observed cycle. Kept separate from the
/// fitted values so the §10.12 period search can score every
/// candidate from fitted values alone and generate horizon forecasts
/// only for the winner (see `compute_seasonal_naive_forecast_options`).
pub(crate) fn seasonal_naive_forecasts(
    values: &[f64],
    period_usize: usize,
    horizon_usize: usize,
) -> Vec<f64> {
    let n = values.len();
    let mut forecasts = Vec::with_capacity(horizon_usize);
    for step in 0..horizon_usize {
        forecasts.push(values[n - period_usize + (step % period_usize)]);
    }
    forecasts
}

/// Seasonal-naive fit on an already-validated series whose period
/// domain the caller has checked (`1 <= period < n`).
pub(crate) fn fit_seasonal_naive(
    values: &[f64],
    period_usize: usize,
    horizon_usize: usize,
) -> Result<ForecastResult, SeriesError> {
    let n = values.len();
    let forecasts = seasonal_naive_forecasts(values, period_usize, horizon_usize);
    // Both indices are in range: t - period < n - period + 1 <= n.
    let fitted: Vec<f64> = (period_usize..n)
        .map(|t| values[t - period_usize])
        .collect();
    // Metrics are the caller's step (raw scale for the options path;
    // see `with_training_metrics`): placeholders here.
    Ok(ForecastResult {
        forecasts,
        fitted,
        fitted_start_index: period_usize,
        mae: 0.0,
        rmse: 0.0,
        mape: 0.0,
        parameters: Vec::new(),
        selected: None,
    })
}

/// Seasonal-naive forecast: step `h` repeats the last observed cycle,
/// `y_{n-m+((h-1) mod m)}`. Fitted values are `y_{t-m}` for
/// `t = m..n-1`, so the metric window starts at index `period`.
/// Requires `1 <= period < n` (at least one fitted observation).
#[allow(clippy::missing_errors_doc)]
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
    with_training_metrics(
        values,
        fit_seasonal_naive(values, period_usize, horizon_usize)?,
    )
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

/// SES fit on an already-validated series with caller-chosen starts
/// (the work budget is the caller's check; see the compute wrappers).
/// Metrics start at `t = 1`, as documented for SES.
pub(crate) fn fit_simple_exponential_smoothing(
    values: &[f64],
    horizon_usize: usize,
    starts: &[&[f64]],
    max_evals_per_start: usize,
) -> Result<ForecastResult, SeriesError> {
    let objective = |parameters: &[f64]| ses_sse(values, parameters[0]);
    let (parameters, _) = optimise_smoothing_parameters(starts, max_evals_per_start, objective)?;
    let alpha = parameters[0];
    let (fitted_all, level) = ses_run(values, alpha)?;
    let fitted = fitted_all[1..].to_vec();
    // Metrics are the caller's step (see `with_training_metrics`).
    Ok(ForecastResult {
        forecasts: vec![level; horizon_usize],
        fitted,
        fitted_start_index: 1,
        mae: 0.0,
        rmse: 0.0,
        mape: 0.0,
        parameters,
        selected: None,
    })
}

/// SES fit with `alpha` optimised for training SSE (deterministic
/// multi-start Nelder-Mead; level initialised at `y_0`). Metrics
/// start at `t = 1`: the fitted value at `t = 0` is the initial level
/// `y_0` itself, a trivially zero first error. Requires `n >= 2`.
#[allow(clippy::missing_errors_doc)]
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
    with_training_metrics(
        values,
        fit_simple_exponential_smoothing(values, horizon_usize, starts, max_evals_per_start)?,
    )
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
/// prediction `l + phi * b`; returns the final level/trend state.
/// `phi = 1.0` is the undamped legacy recursion; `phi < 1.0` is the
/// damped recursion of §10.12 (statsmodels damped Holt: the trend
/// entering the prediction and the trend update is damped by `phi`
/// each step).
pub(crate) fn holt_core<F: FnMut(usize, f64, f64)>(
    values: &[f64],
    alpha: f64,
    beta: f64,
    phi: f64,
    initial_level: f64,
    initial_trend: f64,
    mut on_fitted: F,
) -> Result<(f64, f64), SeriesError> {
    let (mut level, mut trend) = (initial_level, initial_trend);
    for (index, &value) in values.iter().enumerate() {
        let prediction = finite_checked(level + phi * trend)?;
        on_fitted(index, value, prediction);
        let new_level = finite_checked(alpha * value + (1.0 - alpha) * prediction)?;
        let new_trend = finite_checked(beta * (new_level - level) + (1.0 - beta) * (phi * trend))?;
        level = new_level;
        trend = new_trend;
    }
    Ok((level, trend))
}

/// Holt linear-trend recursion at fixed `alpha`/`beta`/`phi` from the
/// given initial level/trend state: fitted `l + phi * b`, level moves
/// `alpha` toward the observation, trend moves `beta` of the level
/// change (damped by `phi`). Returns fitted values and the final
/// level/trend state.
pub(crate) fn holt_run_damped(
    values: &[f64],
    alpha: f64,
    beta: f64,
    phi: f64,
    initial_level: f64,
    initial_trend: f64,
) -> Result<(Vec<f64>, f64, f64), SeriesError> {
    let mut fitted = Vec::with_capacity(values.len());
    let (level, trend) = holt_core(
        values,
        alpha,
        beta,
        phi,
        initial_level,
        initial_trend,
        |_, _, prediction| {
            fitted.push(prediction);
        },
    )?;
    Ok((fitted, level, trend))
}

/// Undamped Holt recursion (the legacy `phi = 1.0` case).
pub(crate) fn holt_run(
    values: &[f64],
    alpha: f64,
    beta: f64,
    initial_level: f64,
    initial_trend: f64,
) -> Result<(Vec<f64>, f64, f64), SeriesError> {
    holt_run_damped(values, alpha, beta, 1.0, initial_level, initial_trend)
}

/// Streaming damped Holt training SSE over `t = 1..n`: identical terms
/// and order to `sse_of_fitted` on `holt_run_damped`'s fitted slice,
/// without a fitted-vector allocation per objective evaluation.
pub(crate) fn holt_sse_damped(
    values: &[f64],
    alpha: f64,
    beta: f64,
    phi: f64,
    initial_level: f64,
    initial_trend: f64,
) -> f64 {
    let mut total = 0.0_f64;
    let mut invalid = false;
    let result = holt_core(
        values,
        alpha,
        beta,
        phi,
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

/// Streaming undamped Holt training SSE (the legacy `phi = 1.0` case
/// of [`holt_sse_damped`]).
pub(crate) fn holt_sse(
    values: &[f64],
    alpha: f64,
    beta: f64,
    initial_level: f64,
    initial_trend: f64,
) -> f64 {
    holt_sse_damped(values, alpha, beta, 1.0, initial_level, initial_trend)
}

/// Holt fit on an already-validated series with caller-chosen starts
/// (the work budget is the caller's check). When `damped`, each start
/// is `[alpha, beta, phi]` with `phi` in [`DAMPING_BOUNDS`] and the
/// bounded optimiser searches it; otherwise each start is
/// `[alpha, beta]` and the trend is undamped. Forecast step `h` is
/// `level + S_h * trend` with `S_h` the damped sum (`S_h = h` when
/// undamped). Metrics start at `t = 1`, as for SES.
pub(crate) fn fit_holt(
    values: &[f64],
    horizon_usize: usize,
    starts: &[&[f64]],
    max_evals_per_start: usize,
    damped: bool,
) -> Result<ForecastResult, SeriesError> {
    let (initial_level, initial_trend) = holt_initial_state(values)?;
    let objective = |parameters: &[f64]| {
        if damped {
            holt_sse_damped(
                values,
                parameters[0],
                parameters[1],
                parameters[2],
                initial_level,
                initial_trend,
            )
        } else {
            holt_sse(
                values,
                parameters[0],
                parameters[1],
                initial_level,
                initial_trend,
            )
        }
    };
    let (parameters, _) = if damped {
        let bounds = [(0.0, 1.0), (0.0, 1.0), DAMPING_BOUNDS];
        optimise_bounded_parameters(starts, &bounds, max_evals_per_start, objective)?
    } else {
        optimise_smoothing_parameters(starts, max_evals_per_start, objective)?
    };
    let phi = if damped { parameters[2] } else { 1.0 };
    let (fitted_all, level, trend) = if damped {
        holt_run_damped(
            values,
            parameters[0],
            parameters[1],
            phi,
            initial_level,
            initial_trend,
        )?
    } else {
        holt_run(
            values,
            parameters[0],
            parameters[1],
            initial_level,
            initial_trend,
        )?
    };
    let fitted = fitted_all[1..].to_vec();
    // Metrics are the caller's step (see `with_training_metrics`).
    let mut forecasts = Vec::with_capacity(horizon_usize);
    if damped {
        for sum in damped_trend_sums(phi, horizon_usize) {
            forecasts.push(finite_checked(level + sum * trend)?);
        }
    } else {
        for step in 1..=horizon_usize {
            #[allow(
                clippy::cast_precision_loss,
                reason = "horizon is capped at 1,000,000, far below 2^53"
            )]
            let step_f = step as f64;
            forecasts.push(finite_checked(level + step_f * trend)?);
        }
    }
    Ok(ForecastResult {
        forecasts,
        fitted,
        fitted_start_index: 1,
        mae: 0.0,
        rmse: 0.0,
        mape: 0.0,
        parameters,
        selected: None,
    })
}

/// Holt linear-trend fit with `alpha`/`beta` optimised for training
/// SSE (deterministic multi-start Nelder-Mead; initial state from
/// `holt_initial_state`). Forecast step `h` is `level + h * trend`
/// (undamped). Metrics start at `t = 1`, as for SES. Requires `n >= 2`.
#[allow(clippy::missing_errors_doc)]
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
    with_training_metrics(
        values,
        fit_holt(values, horizon_usize, starts, max_evals_per_start, false)?,
    )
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
/// additive seasonal fitted `l + phi * b + s`, multiplicative fitted
/// `(l + phi * b) * s`, with the corresponding level/trend/seasonal
/// updates (`phi = 1.0` is the undamped legacy recursion; `phi < 1.0`
/// damps the trend entering the base and the trend update, §10.12).
/// `seasonal` is the caller's mutable seasonal-state buffer (reset
/// to the initial indices by the caller before each run);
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
    phi: f64,
    initial_level: f64,
    initial_trend: f64,
    seasonal: &mut [f64],
    mut on_fitted: F,
) -> Result<(f64, f64), SeriesError> {
    let (mut level, mut trend) = (initial_level, initial_trend);
    for (index, &value) in values.iter().enumerate() {
        let phase = index % period;
        let seasonal_value = *seasonal.get(phase).ok_or(SeriesError::ArithmeticOverflow)?;
        let base = finite_checked(level + phi * trend)?;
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
        let new_trend = finite_checked(beta * (new_level - level) + (1.0 - beta) * (phi * trend))?;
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
            let new_base = finite_checked(new_level + phi * new_trend)?;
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

/// Holt-Winters recursion at fixed smoothing/damping parameters
/// from the given initial state. Returns fitted values and the
/// final state.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the collecting runner's parameters plus the initial state"
)]
pub(crate) fn holt_winters_run_damped(
    values: &[f64],
    period: usize,
    model: SeasonalModel,
    alpha: f64,
    beta: f64,
    gamma: f64,
    phi: f64,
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
        phi,
        initial.level,
        initial.trend,
        &mut seasonal,
        |_, _, prediction| {
            fitted.push(prediction);
        },
    )?;
    Ok((fitted, level, trend, seasonal))
}

/// Undamped Holt-Winters recursion (the legacy `phi = 1.0` case).
pub(crate) fn holt_winters_run(
    values: &[f64],
    period: usize,
    model: SeasonalModel,
    alpha: f64,
    beta: f64,
    gamma: f64,
    initial: &HoltWintersInitialState,
) -> Result<(Vec<f64>, f64, f64, Vec<f64>), SeriesError> {
    holt_winters_run_damped(values, period, model, alpha, beta, gamma, 1.0, initial)
}

/// Streaming damped Holt-Winters training SSE over all
/// observations: identical terms and order to `sse_of_fitted` on
/// `holt_winters_run_damped` output, without a fitted-vector
/// allocation per objective evaluation. `seasonal_scratch` is reset
/// from `initial.seasonal` in place (its allocation is reused across
/// evaluations; callers keep it behind a `RefCell` because objectives
/// are `Fn`).
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the collecting runner's parameters plus the reused seasonal scratch buffer"
)]
pub(crate) fn holt_winters_sse_damped(
    values: &[f64],
    period: usize,
    model: SeasonalModel,
    alpha: f64,
    beta: f64,
    gamma: f64,
    phi: f64,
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
        phi,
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

/// Undamped streaming Holt-Winters SSE (the legacy `phi = 1.0` case
/// of [`holt_winters_sse_damped`]).
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the damped streaming objective's parameters minus the damping factor"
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
    holt_winters_sse_damped(
        values,
        period,
        model,
        alpha,
        beta,
        gamma,
        1.0,
        initial,
        seasonal_scratch,
    )
}

/// Final Holt-Winters state after optimisation and the collecting
/// run, before any horizon forecasts are generated. The §10.12
/// period search scores candidates from `fitted` alone and keeps
/// the winner's state, so horizon forecast generation happens once
/// (for the winner) instead of once per candidate.
#[derive(Debug, PartialEq)]
struct HoltWintersState {
    parameters: Vec<f64>,
    fitted: Vec<f64>,
    level: f64,
    trend: f64,
    seasonal: Vec<f64>,
    phi: f64,
}

/// Holt-Winters horizon forecasts from a final state: step `h`
/// combines `level + S_h * trend` (`S_h` the damped sum, or `h`
/// itself when undamped) with the seasonal index at the step's
/// phase. This is the exact loop `fit_holt_winters` used inline;
/// factoring it out lets the §10.12 search defer it to the winner.
#[allow(
    clippy::too_many_arguments,
    reason = "the final state is flat scalars plus the seasonal vector by design"
)]
fn holt_winters_forecasts(
    n: usize,
    period_usize: usize,
    model: SeasonalModel,
    level: f64,
    trend: f64,
    seasonal: &[f64],
    phi: f64,
    damped: bool,
    horizon_usize: usize,
) -> Result<Vec<f64>, SeriesError> {
    let mut forecasts = Vec::with_capacity(horizon_usize);
    if damped {
        for (step_index, &sum) in damped_trend_sums(phi, horizon_usize).iter().enumerate() {
            let step = step_index + 1;
            let phase = (n - 1 + step) % period_usize;
            let seasonal_value = *seasonal.get(phase).ok_or(SeriesError::ArithmeticOverflow)?;
            let base = finite_checked(level + sum * trend)?;
            let prediction = match model {
                SeasonalModel::Additive => finite_checked(base + seasonal_value)?,
                SeasonalModel::Multiplicative => finite_checked(base * seasonal_value)?,
            };
            forecasts.push(prediction);
        }
    } else {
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
    }
    Ok(forecasts)
}

/// Holt-Winters optimisation and collecting run on an
/// already-validated series, returning the final state without
/// generating horizon forecasts (the work budget and the
/// multiplicative positivity check are the caller's; see the
/// compute wrappers). When `damped`, each start is
/// `[alpha, beta, gamma, phi]` and the bounded optimiser searches
/// `phi` in [`DAMPING_BOUNDS`].
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the collecting runner's parameters plus the caller-chosen starts/damping flag"
)]
fn fit_holt_winters_state(
    values: &[f64],
    period_usize: usize,
    model: SeasonalModel,
    starts: &[&[f64]],
    max_evals_per_start: usize,
    damped: bool,
) -> Result<HoltWintersState, SeriesError> {
    let initial = holt_winters_initial_state(values, period_usize, model)?;
    // Reused seasonal scratch for the streaming objective: reset in
    // place per evaluation, so no fitted/seasonal allocation is made
    // per objective call.
    let seasonal_scratch = std::cell::RefCell::new(initial.seasonal.clone());
    let objective = |parameters: &[f64]| {
        let mut seasonal = seasonal_scratch.borrow_mut();
        if damped {
            holt_winters_sse_damped(
                values,
                period_usize,
                model,
                parameters[0],
                parameters[1],
                parameters[2],
                parameters[3],
                &initial,
                &mut seasonal,
            )
        } else {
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
        }
    };
    let (parameters, _) = if damped {
        let bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0), DAMPING_BOUNDS];
        optimise_bounded_parameters(starts, &bounds, max_evals_per_start, objective)?
    } else {
        optimise_smoothing_parameters(starts, max_evals_per_start, objective)?
    };
    let phi = if damped { parameters[3] } else { 1.0 };
    let (fitted, level, trend, seasonal) = if damped {
        holt_winters_run_damped(
            values,
            period_usize,
            model,
            parameters[0],
            parameters[1],
            parameters[2],
            phi,
            &initial,
        )?
    } else {
        holt_winters_run(
            values,
            period_usize,
            model,
            parameters[0],
            parameters[1],
            parameters[2],
            &initial,
        )?
    };
    Ok(HoltWintersState {
        parameters,
        fitted,
        level,
        trend,
        seasonal,
        phi,
    })
}

/// Holt-Winters fit on an already-validated series with
/// caller-chosen starts (the work budget and the multiplicative
/// positivity check are the caller's; see the compute wrappers).
/// When `damped`, each start is `[alpha, beta, gamma, phi]` and the
/// bounded optimiser searches `phi` in [`DAMPING_BOUNDS`]; forecast
/// step `h` combines `level + S_h * trend` (damped sum) with the
/// seasonal index. Metrics cover all observations from `t = 0`.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the collecting runner's parameters plus the caller-chosen starts/damping flag"
)]
pub(crate) fn fit_holt_winters(
    values: &[f64],
    period_usize: usize,
    horizon_usize: usize,
    model: SeasonalModel,
    starts: &[&[f64]],
    max_evals_per_start: usize,
    damped: bool,
) -> Result<ForecastResult, SeriesError> {
    let state = fit_holt_winters_state(
        values,
        period_usize,
        model,
        starts,
        max_evals_per_start,
        damped,
    )?;
    let forecasts = holt_winters_forecasts(
        values.len(),
        period_usize,
        model,
        state.level,
        state.trend,
        &state.seasonal,
        state.phi,
        damped,
        horizon_usize,
    )?;
    // Metrics are the caller's step (see `with_training_metrics`).
    Ok(ForecastResult {
        forecasts,
        fitted: state.fitted,
        fitted_start_index: 0,
        mae: 0.0,
        rmse: 0.0,
        mape: 0.0,
        parameters: state.parameters,
        selected: None,
    })
}

/// Holt-Winters fit (additive trend; additive or multiplicative
/// seasonal per `model`) with `alpha`/`beta`/`gamma` optimised for
/// training SSE (deterministic multi-start Nelder-Mead; initial
/// state from `holt_winters_initial_state`). Metrics cover all
/// observations from `t = 0`. Requires `period >= 2`, at least two
/// full periods, and (multiplicative) strictly positive values.
#[allow(clippy::missing_errors_doc)]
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
    with_training_metrics(
        values,
        fit_holt_winters(
            values,
            period_usize,
            horizon_usize,
            model,
            starts,
            max_evals_per_start,
            false,
        )?,
    )
}

/// AR(p) forecast by conditional OLS: regress `y_t` on
/// `[1, y_{t-1}, .., y_{t-p}]` for `t = p..n-1` (Householder QR via
/// `least_squares_qr`, perfect fits allowed), then forecast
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
#[allow(clippy::missing_errors_doc)]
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
    // Domain-check the order in u64 space (see `check_ar_domain`):
    // on wasm32 `usize` is 32-bit, so `order = u32::MAX` must report
    // insufficient observations rather than an overflow.
    let (p, observations, parameters) = check_ar_domain(order, values.len())?;
    check_ar_work(
        "ar_forecast_series",
        observations,
        parameters,
        p,
        horizon_usize,
        0,
    )?;
    with_training_metrics(values, fit_ar_forecast(values, p, horizon_usize)?)
}

/// AR domain check shared by the legacy and §10.12 options exports:
/// converts `order` and requires more regression observations than
/// parameters. Returns `(p, observations, parameters)`. The
/// `order >= n` case is decided in `u64` space so `u32::MAX` reports
/// insufficient observations (not an overflow) on 32-bit targets.
pub(crate) fn check_ar_domain(order: u32, n: usize) -> Result<(usize, usize, usize), SeriesError> {
    let order_wide = u64::from(order);
    let n_wide = u64::try_from(n).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if order_wide >= n_wide {
        return Err(SeriesError::InsufficientObservations {
            observations: 0,
            parameters: usize::try_from(order_wide + 1).unwrap_or(usize::MAX),
        });
    }
    let p = usize::try_from(order).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let parameters = p.checked_add(1).ok_or(SeriesError::ArithmeticOverflow)?;
    let observations = n - p;
    if observations <= parameters {
        return Err(SeriesError::InsufficientObservations {
            observations,
            parameters,
        });
    }
    Ok((p, observations, parameters))
}

/// AR work budget for one explicit-order fit: design entries under
/// the cap, then QR + prediction work plus any caller-charged extra
/// work (the §10.12 Box-Cox lambda-estimate visits on the options
/// path, `0` on the legacy export) under `MAX_QR_WORK` as one sum,
/// so the estimate cannot ride free past the cap.
pub(crate) const fn check_ar_work(
    operation: &'static str,
    observations: usize,
    parameters: usize,
    p: usize,
    horizon_usize: usize,
    extra_work: u128,
) -> Result<(), SeriesError> {
    let entries = observations as u128 * parameters as u128;
    if entries > MAX_DESIGN_ENTRIES as u128 {
        return Err(SeriesError::DesignTooLarge {
            entries,
            limit: MAX_DESIGN_ENTRIES,
        });
    }
    let qr_work = observations as u128 * parameters as u128 * parameters as u128;
    let predict_work = (observations as u128 + horizon_usize as u128) * p as u128;
    checked_work(operation, qr_work + predict_work + extra_work, MAX_QR_WORK)
}

/// One-step AR prediction from `beta = [intercept, phi_1, .., phi_p]`
/// over the last `p` entries of `history` (shared by the fitted-value
/// loop, the recursive forecast loop, and the §10.12 order search's
/// retained winner, so all three add the lag terms in the same order).
fn ar_predict(beta: &[f64], history: &[f64], p: usize) -> Result<f64, SeriesError> {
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
}

/// Recursive horizon forecasts from fitted coefficients `beta`,
/// feeding predictions back as lags over a copy of `values` (the
/// training series the fit ran on).
fn ar_forecasts_from_beta(
    beta: &[f64],
    values: &[f64],
    p: usize,
    horizon_usize: usize,
) -> Result<Vec<f64>, SeriesError> {
    let mut history = values.to_vec();
    let mut forecasts = Vec::with_capacity(horizon_usize);
    for _ in 0..horizon_usize {
        let prediction = ar_predict(beta, &history, p)?;
        forecasts.push(prediction);
        history.push(prediction);
    }
    Ok(forecasts)
}

/// Conditional-OLS AR fit at order `p` on an already-validated series
/// whose domain/budget the caller has checked: returns the
/// coefficients, the one-step fitted values over `t = p..n-1`, and
/// the residual SSE over that window (possibly infinite for extreme
/// scales; the §10.12 search maps that to an infinite criterion).
pub(crate) fn ar_least_squares(
    values: &[f64],
    p: usize,
) -> Result<(Vec<f64>, Vec<f64>, f64), SeriesError> {
    let n = values.len();
    let parameters = p + 1;
    let observations = n - p;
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
    let mut fitted = Vec::with_capacity(observations);
    let mut ssr = 0.0_f64;
    for t in p..n {
        let prediction = ar_predict(&beta, &values[..t], p)?;
        let error = values[t] - prediction;
        ssr += error * error;
        fitted.push(prediction);
    }
    Ok((beta, fitted, ssr))
}

/// AR forecast on an already-validated series at a checked order:
/// conditional OLS, recursive forecasts, regression-window metrics.
pub(crate) fn fit_ar_forecast(
    values: &[f64],
    p: usize,
    horizon_usize: usize,
) -> Result<ForecastResult, SeriesError> {
    let (beta, fitted, _) = ar_least_squares(values, p)?;
    // Metrics are the caller's step (see `with_training_metrics`).
    let forecasts = ar_forecasts_from_beta(&beta, values, p, horizon_usize)?;
    Ok(ForecastResult {
        forecasts,
        fitted,
        fitted_start_index: p,
        mae: 0.0,
        rmse: 0.0,
        mape: 0.0,
        parameters: beta,
        selected: None,
    })
}

// ---------------------------------------------------------------------
// Theta method (§10.3): classical deseasonalisation (optional) plus a
// deterministic SES/OLS trend combination.
// ---------------------------------------------------------------------

/// Fixed multi-start set for the Theta method's SES smoothing
/// parameter (the same three interior starts as the legacy SES
/// export), and the per-start Nelder-Mead evaluation cap. Work is
/// `starts * evaluations * observations`, checked against
/// `MAX_FORECAST_FIT_SAMPLE_VISITS` before optimisation.
const THETA_STARTS: &[&[f64]] = &[&[0.1], &[0.5], &[0.9]];
const THETA_EVALS: usize = 500;

/// Theta-method fit on an already-validated series whose period and
/// sample domain the caller has checked (see
/// [`compute_theta_forecast`]). `deseasonalized` is the series the
/// model actually fits (deseasonalised when requested), `seasonal`
/// its full-length classical seasonal component (empty when not
/// deseasonalising) and `seasonal_model` the decomposition model in
/// use. Returns the flat-export core with metrics left to the
/// caller.
fn fit_theta_forecast(
    deseasonalized: &[f64],
    seasonal: &[f64],
    seasonal_model: SeasonalModel,
    period_usize: usize,
    horizon_usize: usize,
    deseasonalize: bool,
    operation: &'static str,
) -> Result<ForecastResult, SeriesError> {
    let n = deseasonalized.len();
    // OLS slope of value on t = 0..n-1 (statsmodels' trend term).
    #[allow(
        clippy::cast_precision_loss,
        reason = "n is bounded by the fit-work budget, far below 2^53"
    )]
    let count = n as f64;
    let mean_t = (count - 1.0) / 2.0;
    let mean_y = compute_mean(deseasonalized)?;
    let (mut numerator, mut denominator) = (0.0_f64, 0.0_f64);
    for (index, &value) in deseasonalized.iter().enumerate() {
        #[allow(
            clippy::cast_precision_loss,
            reason = "index is bounded by the fit-work budget, far below 2^53"
        )]
        let centred_t = index as f64 - mean_t;
        numerator = finite_checked(numerator + centred_t * finite_checked(value - mean_y)?)?;
        denominator = finite_checked(denominator + centred_t * centred_t)?;
    }
    // n >= 2 keeps the t-variance strictly positive; a constant series
    // has zero y-variance but still a defined slope (zero), so it is
    // rejected earlier as an unidentifiable fit.
    let b0 = finite_checked(numerator / denominator)?;

    checked_forecast_fit_work(operation, THETA_STARTS, THETA_EVALS, n)?;
    let objective = |parameters: &[f64]| ses_sse(deseasonalized, parameters[0]);
    let (parameters, _) = optimise_smoothing_parameters(THETA_STARTS, THETA_EVALS, objective)?;
    let alpha = parameters[0];
    let (fitted_all, level) = ses_run(deseasonalized, alpha)?;

    // statsmodels' combination: trend weight (theta - 1) / theta with
    // theta = 2 (both weights 1/2), plus the SES one-step forecast.
    let trend_weight = 0.5_f64;
    let h_offset = if alpha > 0.0 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "n is bounded by the fit-work budget, far below 2^53"
        )]
        let count = n as f64;
        finite_checked(1.0 / alpha - (1.0 - alpha).powf(count) / alpha)?
    } else {
        0.0
    };
    let multiplicative = seasonal_model == SeasonalModel::Multiplicative;
    let mut forecasts = Vec::with_capacity(horizon_usize);
    for step in 0..horizon_usize {
        #[allow(
            clippy::cast_precision_loss,
            reason = "horizon is capped at 1,000,000, far below 2^53"
        )]
        let step_f = step as f64;
        let h = finite_checked(step_f + h_offset)?;
        let trend = finite_checked(b0 * h)?;
        let mut forecast = finite_checked(trend_weight * trend + level)?;
        if deseasonalize {
            let phase = (n + step) % period_usize;
            let seasonal_value = *seasonal.get(phase).ok_or(SeriesError::ArithmeticOverflow)?;
            forecast = if multiplicative {
                finite_checked(forecast * seasonal_value)?
            } else {
                finite_checked(forecast + seasonal_value)?
            };
        }
        forecasts.push(forecast);
    }

    // In-sample one-step fitted values on the raw scale: the SES
    // prediction re-seasonalised with the same in-sample indices.
    let mut fitted = Vec::with_capacity(n - 1);
    for index in 1..n {
        let base = *fitted_all
            .get(index)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let raw = if deseasonalize {
            let seasonal_value = *seasonal.get(index).ok_or(SeriesError::ArithmeticOverflow)?;
            if multiplicative {
                finite_checked(base * seasonal_value)?
            } else {
                finite_checked(base + seasonal_value)?
            }
        } else {
            base
        };
        fitted.push(raw);
    }
    Ok(ForecastResult {
        forecasts,
        fitted,
        fitted_start_index: 1,
        mae: 0.0,
        rmse: 0.0,
        mape: 0.0,
        parameters: vec![b0, alpha],
        selected: None,
    })
}

/// Theta-method forecast (§10.3): deseasonalise (optionally) with the
/// classical decomposition at `period`, fit an OLS linear trend and a
/// simple exponential smoothing level with `alpha` optimised
/// deterministically for training SSE, then combine them with the
/// Theta(2) weights (1/2 trend, 1/2 SES) and re-seasonalise.
/// Forecasts are steps `1..=horizon` after the last training
/// observation; metrics cover `t = 1..n-1` on the raw scale.
///
/// `deseasonalize = false` ignores `period` entirely (as statsmodels
/// does); `true` requires the classical-decomposition domain
/// (`period >= 2`, at least two complete cycles) and never infers the
/// period from the axis (`period = 0` is an `InvalidPeriod` error even
/// on a regular grid). A constant series is
/// rejected (`ZeroVariance`): the SES smoothing parameter is
/// unidentifiable when every alpha fits exactly.
#[allow(clippy::missing_errors_doc)]
pub(crate) fn compute_theta_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    deseasonalize: bool,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let (deseasonalized, seasonal, seasonal_model, period_usize) = theta_prepare_inputs(
        timestamps_ms,
        values,
        period,
        deseasonalize,
        "theta_forecast_series",
    )?;
    with_training_metrics(
        values,
        theta_fit(
            values,
            &deseasonalized,
            &seasonal,
            seasonal_model,
            period_usize,
            horizon_usize,
            deseasonalize,
            "theta_forecast_series",
        )?,
    )
}

/// The Theta fit's inputs: the series it actually fits
/// (deseasonalised when requested), the full-length classical seasonal
/// component (empty when not deseasonalising), the decomposition model
/// in use and the period as `usize`. `deseasonalize = false` ignores
/// `period` entirely; `true` requires the classical-decomposition
/// domain (`period >= 2`, at least two complete cycles).
fn theta_prepare_inputs(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    deseasonalize: bool,
    operation: &'static str,
) -> Result<(Vec<f64>, Vec<f64>, SeasonalModel, usize), SeriesError> {
    let n = values.len();
    if deseasonalize {
        // The classical decomposition treats `period = 0` as "infer the
        // period from the axis", but the Theta fit indexes the seasonal
        // phase by the period: the documented domain is an explicit
        // `period >= 2` with at least two complete cycles. Reject 0 here,
        // before the decomposition can infer a period the later phase
        // arithmetic would not use (which used to divide by zero), so
        // the call always returns a catchable error.
        if period < 2 {
            return Err(SeriesError::InvalidPeriod {
                period,
                observations: n,
            });
        }
        // statsmodels' "auto" decomposition model: multiplicative when
        // every value is positive, additive otherwise; a multiplicative
        // decomposition with a non-positive seasonal index falls back
        // to additive.
        let initial_model = if values.iter().all(|&value| value > 0.0) {
            SeasonalModel::Multiplicative
        } else {
            SeasonalModel::Additive
        };
        let initial_name = if initial_model == SeasonalModel::Multiplicative {
            "multiplicative"
        } else {
            "additive"
        };
        let mut decomposition = compute_seasonal_decomposition_charged(
            operation,
            timestamps_ms,
            values,
            period,
            initial_name,
            true,
            "0",
            "UTC",
        )?;
        let mut model = initial_model;
        if model == SeasonalModel::Multiplicative
            && decomposition.seasonal.iter().any(|&value| value <= 0.0)
        {
            model = SeasonalModel::Additive;
            decomposition = compute_seasonal_decomposition_charged(
                operation,
                timestamps_ms,
                values,
                period,
                "additive",
                true,
                "0",
                "UTC",
            )?;
        }
        let period_usize = usize::try_from(period).map_err(|_| SeriesError::ArithmeticOverflow)?;
        let adjusted: Vec<f64> = values
            .iter()
            .zip(&decomposition.seasonal)
            .map(|(&value, &seasonal_value)| {
                if model == SeasonalModel::Multiplicative {
                    finite_checked(value / seasonal_value)
                } else {
                    finite_checked(value - seasonal_value)
                }
            })
            .collect::<Result<_, _>>()?;
        Ok((adjusted, decomposition.seasonal, model, period_usize))
    } else {
        if n < 2 {
            return Err(SeriesError::InsufficientSamples {
                required: 2,
                actual: n,
            });
        }
        Ok((values.to_vec(), Vec::new(), SeasonalModel::Additive, 0))
    }
}

/// The Theta fit on prepared inputs, with the constant-series guard:
/// the SES smoothing parameter is unidentifiable when every alpha
/// fits exactly, so a constant series is rejected (`ZeroVariance`)
/// rather than returning an arbitrary start-dependent parameter.
#[allow(
    clippy::too_many_arguments,
    reason = "one argument per Theta core input plus the caller's operation label for work-budget attribution"
)]
fn theta_fit(
    values: &[f64],
    deseasonalized: &[f64],
    seasonal: &[f64],
    seasonal_model: SeasonalModel,
    period_usize: usize,
    horizon_usize: usize,
    deseasonalize: bool,
    operation: &'static str,
) -> Result<ForecastResult, SeriesError> {
    let first = values[0];
    #[allow(
        clippy::float_cmp,
        reason = "exact equality against the first sample detects the constant series, whose SES alpha is unidentified"
    )]
    let constant = values.iter().all(|&value| value == first);
    if constant {
        return Err(SeriesError::ZeroVariance);
    }
    fit_theta_forecast(
        deseasonalized,
        seasonal,
        seasonal_model,
        period_usize,
        horizon_usize,
        deseasonalize,
        operation,
    )
}

// ---------------------------------------------------------------------
// §10.14 Rolling-origin forecast backtest: expanding or sliding origins,
// per-fold one-step and h-step forecasts/errors, aggregate metrics.
// ---------------------------------------------------------------------

/// Model selectable through the backtest `model` string: the existing
/// §10.3 forecast cores (seasonal-naive, SES, Holt, Holt-Winters
/// additive/multiplicative, OLS AR, Theta).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BacktestModel {
    SeasonalNaive,
    Ses,
    Holt,
    HoltWintersAdditive,
    HoltWintersMultiplicative,
    Ar,
    Theta,
}

/// Parse the backtest model string (trimmed, case-sensitive).
pub(crate) fn parse_backtest_model(model: &str) -> Result<BacktestModel, SeriesError> {
    match model.trim() {
        "seasonal_naive" => Ok(BacktestModel::SeasonalNaive),
        "ses" => Ok(BacktestModel::Ses),
        "holt" => Ok(BacktestModel::Holt),
        "holt_winters_additive" => Ok(BacktestModel::HoltWintersAdditive),
        "holt_winters_multiplicative" => Ok(BacktestModel::HoltWintersMultiplicative),
        "ar" => Ok(BacktestModel::Ar),
        "theta" => Ok(BacktestModel::Theta),
        other => Err(SeriesError::UnknownOption(other.to_owned())),
    }
}

/// Origin-window mode: expanding (train `[0, origin)`) or sliding
/// (train `[origin - initial_train, origin)`, a fixed `initial_train`
/// observations).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BacktestMode {
    Expanding,
    Sliding,
}

/// Parse the backtest mode string (trimmed, case-sensitive).
pub(crate) fn parse_backtest_mode(mode: &str) -> Result<BacktestMode, SeriesError> {
    match mode.trim() {
        "expanding" => Ok(BacktestMode::Expanding),
        "sliding" => Ok(BacktestMode::Sliding),
        other => Err(SeriesError::UnknownOption(other.to_owned())),
    }
}

/// Flat-layout widths of `forecast_backtest_series`: each fold emits
/// `[origin, one_step_forecast, one_step_error, h_step_forecast,
/// h_step_error]`, followed by the three aggregate metrics.
pub(crate) const BACKTEST_FOLD_STRIDE: usize = 5;
pub(crate) const BACKTEST_AGGREGATE_COUNT: usize = 3;

/// Deterministic rolling-origin fold grid.
///
/// Every fold has a complete test block `[origin, origin + horizon)`
/// inside the series, so origins run from `n - horizon` backwards by
/// `step` while at least `initial_train` observations remain for
/// training; the returned list is ascending. Anchoring at the end of
/// the series (rather than starting at `initial_train` and truncating)
/// keeps non-dividing steps usable - `step = 1` with `horizon > 1`
/// yields every full origin - and never leaves a partial final block.
/// A series too short for even one complete fold
/// (`n < initial_train + horizon`) is `InsufficientSamples`.
///
/// With `step == horizon` this is exactly
/// `sklearn.model_selection.TimeSeriesSplit(n_splits =
/// (n - initial_train) / horizon, test_size = horizon, gap = 0)` (plus
/// `max_train_size = initial_train` for sliding mode), for every tail:
/// the splitter's first test start is `n - n_splits * horizon`, which
/// is where the backwards walk lands when the tail does not divide.
pub(crate) fn backtest_fold_origins(
    n: usize,
    initial_train: usize,
    step: usize,
    horizon: usize,
) -> Result<Vec<usize>, SeriesError> {
    if initial_train == 0 {
        return Err(SeriesError::InsufficientSamples {
            required: 1,
            actual: 0,
        });
    }
    if step == 0 {
        return Err(SeriesError::InvalidFoldStep { step });
    }
    // The grid is computed in `u64`: on wasm32 `usize` is 32 bits, and
    // `initial_train + horizon` or a large (but valid) `step` can
    // exceed it even though the series is far shorter. Widening keeps
    // the fold grid identical on 32-bit wasm and 64-bit native hosts;
    // an index is narrowed back only when it is known to be `< n`.
    let n64 = n as u64;
    let horizon64 = horizon as u64;
    // Saturating sums only matter when a caller passes a huge
    // `initial_train`/`horizon`/`step`; the series length `n` then
    // decides the outcome exactly as on a 64-bit host.
    let required = (initial_train as u64).saturating_add(horizon64);
    if n64 < required || horizon == 0 {
        // Too short for one fold; `horizon == 0` has no non-empty test
        // block (the export rejects it earlier as INVALID_HORIZON).
        return Err(SeriesError::InsufficientSamples {
            required: usize::try_from(required).unwrap_or(usize::MAX),
            actual: n,
        });
    }
    let initial64 = initial_train as u64;
    let mut origins = Vec::new();
    let mut origin = n64 - horizon64;
    loop {
        origins.push(usize::try_from(origin).map_err(|_| SeriesError::ArithmeticOverflow)?);
        match origin.checked_sub(step as u64) {
            Some(previous) if previous >= initial64 => origin = previous,
            _ => break,
        }
    }
    origins.reverse();
    Ok(origins)
}

/// Worst-case fit plus horizon-forecast visits of one fold, mirroring
/// the per-model budgets the single forecast exports charge.
const fn backtest_fold_work(
    model: BacktestModel,
    train_len: usize,
    horizon: usize,
    period: usize,
    order: usize,
) -> u128 {
    let train = train_len as u128;
    let horizon = horizon as u128;
    match model {
        BacktestModel::SeasonalNaive => train + horizon,
        BacktestModel::Ses => 3 * 500 * train + horizon,
        BacktestModel::Holt => 4 * 1_000 * train + horizon,
        BacktestModel::HoltWintersAdditive | BacktestModel::HoltWintersMultiplicative => {
            4 * 2_000 * train + horizon
        }
        BacktestModel::Ar => {
            if order >= train_len {
                return 0;
            }
            let p = order as u128;
            let parameters = p + 1;
            let observations = train - p;
            observations * parameters * parameters + (observations + horizon) * p
        }
        BacktestModel::Theta => {
            let filter = (period as u128).saturating_add(1);
            3 * 500 * train + filter * train + horizon
        }
    }
}

/// Fit one backtest model on a training slice and return its horizon
/// forecasts (the existing §10.3 cores, without the training-window
/// metrics: the backtest scores the held-out targets itself).
#[allow(
    clippy::too_many_lines,
    reason = "one match arm per forecast core; splitting the dispatch would obscure the shared fold plumbing"
)]
fn backtest_fit(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon_usize: usize,
    model: BacktestModel,
    period: u32,
    order: u32,
) -> Result<Vec<f64>, SeriesError> {
    let n = values.len();
    match model {
        BacktestModel::SeasonalNaive => {
            let period_usize =
                usize::try_from(period).map_err(|_| SeriesError::ArithmeticOverflow)?;
            if period == 0 || period_usize >= n {
                return Err(SeriesError::InvalidForecastPeriod {
                    period,
                    observations: n,
                });
            }
            Ok(fit_seasonal_naive(values, period_usize, horizon_usize)?.forecasts)
        }
        BacktestModel::Ses => {
            if n < 2 {
                return Err(SeriesError::InsufficientSamples {
                    required: 2,
                    actual: n,
                });
            }
            let starts: &[&[f64]] = &[&[0.1], &[0.5], &[0.9]];
            let max_evals_per_start = 500_usize;
            checked_forecast_fit_work("forecast_backtest_series", starts, max_evals_per_start, n)?;
            Ok(fit_simple_exponential_smoothing(
                values,
                horizon_usize,
                starts,
                max_evals_per_start,
            )?
            .forecasts)
        }
        BacktestModel::Holt => {
            if n < 2 {
                return Err(SeriesError::InsufficientSamples {
                    required: 2,
                    actual: n,
                });
            }
            let starts: &[&[f64]] = &[&[0.5, 0.1], &[0.9, 0.5], &[0.1, 0.05], &[0.8, 0.1]];
            let max_evals_per_start = 1_000_usize;
            checked_forecast_fit_work("forecast_backtest_series", starts, max_evals_per_start, n)?;
            Ok(fit_holt(values, horizon_usize, starts, max_evals_per_start, false)?.forecasts)
        }
        BacktestModel::HoltWintersAdditive | BacktestModel::HoltWintersMultiplicative => {
            let seasonal_model = if model == BacktestModel::HoltWintersMultiplicative {
                SeasonalModel::Multiplicative
            } else {
                SeasonalModel::Additive
            };
            let period_usize =
                usize::try_from(period).map_err(|_| SeriesError::ArithmeticOverflow)?;
            if period < 2 || (n as u128) < 2 * u128::from(period) {
                return Err(SeriesError::InvalidPeriod {
                    period,
                    observations: n,
                });
            }
            if seasonal_model == SeasonalModel::Multiplicative {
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
            checked_forecast_fit_work("forecast_backtest_series", starts, max_evals_per_start, n)?;
            Ok(fit_holt_winters(
                values,
                period_usize,
                horizon_usize,
                seasonal_model,
                starts,
                max_evals_per_start,
                false,
            )?
            .forecasts)
        }
        BacktestModel::Ar => {
            if order == 0 {
                return Err(SeriesError::InvalidOrder { order });
            }
            let (p, observations, parameters) = check_ar_domain(order, n)?;
            check_ar_work(
                "forecast_backtest_series",
                observations,
                parameters,
                p,
                horizon_usize,
                0,
            )?;
            Ok(fit_ar_forecast(values, p, horizon_usize)?.forecasts)
        }
        BacktestModel::Theta => {
            let (deseasonalized, seasonal, seasonal_model, period_usize) = theta_prepare_inputs(
                timestamps_ms,
                values,
                period,
                true,
                "forecast_backtest_series",
            )?;
            Ok(theta_fit(
                values,
                &deseasonalized,
                &seasonal,
                seasonal_model,
                period_usize,
                horizon_usize,
                true,
                "forecast_backtest_series",
            )?
            .forecasts)
        }
    }
}

/// Aggregate MAE/RMSE/MAPE over the pooled per-fold `(actual, forecast,
/// original series index)` entries. MAE and RMSE are well defined for
/// every actual, so they always score. MAPE divides by the actual and is
/// therefore *unavailable* when any scored actual is zero: that slot is
/// `NaN` (the documented unavailable marker) instead of failing the
/// whole run - callers still get the per-fold blocks and MAE/RMSE, and
/// can compute a zero-safe alternative such as sMAPE from them.
fn backtest_metrics(scored: &[(f64, f64, usize)]) -> Result<(f64, f64, f64), SeriesError> {
    if scored.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    let (mut abs_sum, mut sq_sum, mut mape_sum) = (0.0_f64, 0.0_f64, 0.0_f64);
    let mut mape_defined = true;
    for &(actual, forecast, _index) in scored {
        let error = finite_checked(actual - forecast)?;
        abs_sum = finite_checked(abs_sum + error.abs())?;
        sq_sum = finite_checked(sq_sum + error * error)?;
        if actual == 0.0 {
            mape_defined = false;
        } else {
            mape_sum = finite_checked(mape_sum + finite_checked(error.abs() / actual.abs())?)?;
        }
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let count = scored.len() as f64;
    let mae = finite_checked(abs_sum / count)?;
    let rmse = finite_checked((sq_sum / count).sqrt())?;
    let mean_abs_pct_error = if mape_defined {
        finite_checked(100.0 * (mape_sum / count))?
    } else {
        f64::NAN
    };
    Ok((mae, rmse, mean_abs_pct_error))
}

/// Rolling-origin forecast backtest (§10.14): refit `model` at every
/// origin of the deterministic fold grid and score the held-out
/// one-step and h-step targets. The flat layout is
/// `[fold blocks..., mae, rmse, mape]` with each fold block
/// `[origin, one_step_forecast, one_step_error, h_step_forecast,
/// h_step_error]` (errors are `actual - forecast`). MAE/RMSE always
/// score; MAPE is `NaN` when a scored actual is zero (it is undefined
/// there), never a whole-run error.
#[allow(
    clippy::too_many_arguments,
    reason = "boundary signature mirrored from ffi::forecast_backtest_series; every argument is a documented JS input"
)]
pub(crate) fn compute_forecast_backtest(
    timestamps_ms: &[i64],
    values: &[f64],
    model: &str,
    horizon: u32,
    mode: &str,
    initial_train: u32,
    step: u32,
    period: u32,
    order: u32,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let mode = parse_backtest_mode(mode)?;
    let model = parse_backtest_model(model)?;
    let initial_train_usize =
        usize::try_from(initial_train).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let step_usize = usize::try_from(step).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let period_usize = usize::try_from(period).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let order_usize = usize::try_from(order).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let origins =
        backtest_fold_origins(values.len(), initial_train_usize, step_usize, horizon_usize)?;
    let mut total_work = 0_u128;
    for &origin in &origins {
        let train_len = match mode {
            BacktestMode::Expanding => origin,
            BacktestMode::Sliding => initial_train_usize,
        };
        total_work = total_work.saturating_add(backtest_fold_work(
            model,
            train_len,
            horizon_usize,
            period_usize,
            order_usize,
        ));
    }
    checked_work("forecast_backtest_series", total_work, MAX_BACKTEST_VISITS)?;
    let mut output = Vec::with_capacity(
        origins
            .len()
            .saturating_mul(BACKTEST_FOLD_STRIDE)
            .saturating_add(BACKTEST_AGGREGATE_COUNT),
    );
    let mut scored: Vec<(f64, f64, usize)> = Vec::with_capacity(origins.len().saturating_mul(2));
    for &origin in &origins {
        let train_start = match mode {
            BacktestMode::Expanding => 0,
            BacktestMode::Sliding => origin - initial_train_usize,
        };
        let train_timestamps = timestamps_ms
            .get(train_start..origin)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let train_values = values
            .get(train_start..origin)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let forecasts = backtest_fit(
            train_timestamps,
            train_values,
            horizon_usize,
            model,
            period,
            order,
        )?;
        let one_step_forecast = *forecasts.first().ok_or(SeriesError::ArithmeticOverflow)?;
        let h_step_forecast = *forecasts
            .get(horizon_usize - 1)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let one_step_actual = *values.get(origin).ok_or(SeriesError::ArithmeticOverflow)?;
        let h_step_actual = *values
            .get(origin + horizon_usize - 1)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        let one_step_error = finite_checked(one_step_actual - one_step_forecast)?;
        let h_step_error = finite_checked(h_step_actual - h_step_forecast)?;
        #[allow(
            clippy::cast_precision_loss,
            reason = "an origin index is bounded by the in-memory series length, far below 2^53"
        )]
        let origin_f64 = origin as f64;
        for value in [
            origin_f64,
            one_step_forecast,
            one_step_error,
            h_step_forecast,
            h_step_error,
        ] {
            output.push(finite_checked(value)?);
        }
        scored.push((one_step_actual, one_step_forecast, origin));
        scored.push((h_step_actual, h_step_forecast, origin + horizon_usize - 1));
    }
    let (mae, rmse, mean_abs_pct_error) = backtest_metrics(&scored)?;
    output.push(mae);
    output.push(rmse);
    output.push(mean_abs_pct_error);
    Ok(output)
}

// ---------------------------------------------------------------------
// §10.12 forecast-options pipeline: transform, detrending,
// deseasonalising, scaling, damped trend, and AIC/BIC auto-selection
// (see `docs/data-contract.md` §10.12). The legacy exports above are
// unchanged; everything below is additive.
// ---------------------------------------------------------------------

/// Count of an in-memory slice/shape as `f64` (exact far below 2^53).
const fn count_f64(count: usize) -> f64 {
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let value = count as f64;
    value
}

/// Work units charged for a Box-Cox lambda estimate: the fixed
/// 201-point grid plus 100 golden-section refinements, each one pass
/// over the training series (301 visits per observation).
const BOXCOX_ESTIMATION_VISITS_PER_OBSERVATION: u128 = 301;

/// Expanded multi-start sets for the §10.12 options smoother paths
/// (the legacy exports keep their historical starts). SES: 7 starts;
/// Holt: 8 starts (undamped pairs, or damped triples cycling the
/// phi starts); Holt-Winters: 6 starts (triples, or damped
/// quadruples). Evaluation budgets match the legacy per-start caps.
const SES_EXPANDED_STARTS: &[&[f64]] = &[&[0.05], &[0.1], &[0.3], &[0.5], &[0.7], &[0.9], &[0.98]];
const SES_EXPANDED_EVALS: usize = 500;
const HOLT_EXPANDED_STARTS: &[&[f64]] = &[
    &[0.5, 0.1],
    &[0.9, 0.5],
    &[0.1, 0.05],
    &[0.8, 0.1],
    &[0.3, 0.02],
    &[0.95, 0.2],
    &[0.05, 0.01],
    &[0.6, 0.3],
];
const HOLT_DAMPED_STARTS: &[&[f64]] = &[
    &[0.5, 0.1, 0.99],
    &[0.9, 0.5, 0.9],
    &[0.1, 0.05, 0.85],
    &[0.8, 0.1, 0.95],
    &[0.3, 0.02, 0.99],
    &[0.95, 0.2, 0.85],
    &[0.05, 0.01, 0.9],
    &[0.6, 0.3, 0.95],
];
const HOLT_EXPANDED_EVALS: usize = 1_000;
const HW_EXPANDED_STARTS: &[&[f64]] = &[
    &[0.5, 0.1, 0.1],
    &[0.1, 0.1, 0.5],
    &[0.9, 0.3, 0.1],
    &[0.3, 0.05, 0.3],
    &[0.7, 0.05, 0.05],
    &[0.05, 0.02, 0.9],
];
const HW_DAMPED_STARTS: &[&[f64]] = &[
    &[0.5, 0.1, 0.1, 0.99],
    &[0.1, 0.1, 0.5, 0.9],
    &[0.9, 0.3, 0.1, 0.85],
    &[0.3, 0.05, 0.3, 0.95],
    &[0.7, 0.05, 0.05, 0.9],
    &[0.05, 0.02, 0.9, 0.99],
];
const HW_EXPANDED_EVALS: usize = 2_000;

/// Parsed §10.12 options shared by the five options exports.
#[derive(Debug, Clone, Copy)]
struct ForecastOptions {
    criterion: ForecastCriterion,
    transform: ForecastTransform,
    scale: Option<ScalerMethod>,
    detrend: bool,
    deseasonalise: bool,
}

fn parse_forecast_options(
    criterion: &str,
    transform: &str,
    boxcox_lambda: f64,
    scale: &str,
    detrend: bool,
    deseasonalise: bool,
) -> Result<ForecastOptions, SeriesError> {
    let criterion = parse_forecast_criterion(criterion)?;
    parse_forecast_options_after_criterion(
        criterion,
        transform,
        boxcox_lambda,
        scale,
        detrend,
        deseasonalise,
    )
}

/// Parse the transform/`lambda` and scale strings after an
/// already-parsed criterion. The split exists for the §10.12
/// validation order of the Holt-Winters and AR exports, where a
/// model-string / explicit-order-domain check sits between the
/// criterion parse and the transform/scale parses.
fn parse_forecast_options_after_criterion(
    criterion: ForecastCriterion,
    transform: &str,
    boxcox_lambda: f64,
    scale: &str,
    detrend: bool,
    deseasonalise: bool,
) -> Result<ForecastOptions, SeriesError> {
    Ok(ForecastOptions {
        criterion,
        transform: parse_forecast_transform(transform, boxcox_lambda)?,
        scale: parse_forecast_scale(scale)?,
        detrend,
        deseasonalise,
    })
}

/// Transform with its `lambda` resolved (estimated up front when the
/// caller asked for estimation, so candidate searches share one
/// `lambda`).
#[derive(Debug, Clone, Copy, PartialEq)]
enum ResolvedTransform {
    None,
    Log,
    BoxCox(f64),
}

/// Box-Cox profile log-likelihood at `lambda` (up to constants):
/// `-(n/2) * ln(var_population(transformed)) + (lambda - 1) * sum(ln x)`.
/// Non-finite transformed values/variance score `-inf` (the caller
/// maximises over a grid, so extreme `lambda` simply loses).
fn boxcox_profile_llf(values: &[f64], lambda: f64, sum_log: f64) -> f64 {
    let n = values.len();
    let mut transformed: Vec<f64> = Vec::with_capacity(n);
    for &value in values {
        match boxcox_value(value, lambda) {
            Ok(transformed_value) => transformed.push(transformed_value),
            Err(_) => return f64::NEG_INFINITY,
        }
    }
    let mean = match compute_mean(&transformed) {
        Ok(mean) => mean,
        Err(_) => return f64::NEG_INFINITY,
    };
    let mut var_sum = 0.0_f64;
    for &transformed_value in &transformed {
        let centred = transformed_value - mean;
        var_sum += centred * centred;
        if !var_sum.is_finite() {
            return f64::NEG_INFINITY;
        }
    }
    let variance = var_sum / count_f64(n);
    if !variance.is_finite() || variance <= 0.0 {
        return f64::NEG_INFINITY;
    }
    -0.5 * count_f64(n) * variance.ln() + (lambda - 1.0) * sum_log
}

/// Estimate the Box-Cox `lambda` maximising the normal profile
/// log-likelihood over `[-5, 5]`: a fixed 0.05 grid (201 points,
/// first maximum wins ties) refined by 100 golden-section iterations
/// on the neighbouring cell. This is the statsmodels
/// `boxcox_normmax(method="mle")` estimator (SciPy-backed) that
/// `ExponentialSmoothing(use_boxcox=True)` uses. A constant series
/// has no identified `lambda` (`ZeroVariance`).
pub(crate) fn estimate_boxcox_lambda(values: &[f64]) -> Result<f64, SeriesError> {
    let first = *values.first().ok_or(SeriesError::EmptyInput)?;
    #[allow(
        clippy::float_cmp,
        reason = "exact equality against the first sample detects the constant series, whose Box-Cox lambda is unidentified"
    )]
    let constant = values.iter().all(|&value| value == first);
    if constant {
        return Err(SeriesError::ZeroVariance);
    }
    let mut sum_log = 0.0_f64;
    for &value in values {
        sum_log += value.ln();
        if !sum_log.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
    }
    let (mut best_lambda, mut best_llf) = (-5.0_f64, f64::NEG_INFINITY);
    for step_index in 0..=200_usize {
        let lambda = -5.0 + 0.05 * count_f64(step_index);
        let llf = boxcox_profile_llf(values, lambda, sum_log);
        if llf > best_llf {
            best_llf = llf;
            best_lambda = lambda;
        }
    }
    if !best_llf.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    // Golden-section maximisation on the winning grid cell.
    let (mut lo, mut hi) = (
        (best_lambda - 0.05).max(-5.0),
        (best_lambda + 0.05).min(5.0),
    );
    let inv_phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut inner_lo = hi - inv_phi * (hi - lo);
    let mut inner_hi = lo + inv_phi * (hi - lo);
    let (mut llf_lo, mut llf_hi) = (
        boxcox_profile_llf(values, inner_lo, sum_log),
        boxcox_profile_llf(values, inner_hi, sum_log),
    );
    for _ in 0..100 {
        if llf_lo < llf_hi {
            lo = inner_lo;
            inner_lo = inner_hi;
            llf_lo = llf_hi;
            inner_hi = lo + inv_phi * (hi - lo);
            llf_hi = boxcox_profile_llf(values, inner_hi, sum_log);
        } else {
            hi = inner_hi;
            inner_hi = inner_lo;
            llf_hi = llf_lo;
            inner_lo = hi - inv_phi * (hi - lo);
            llf_lo = boxcox_profile_llf(values, inner_lo, sum_log);
        }
    }
    let refined = f64::midpoint(lo, hi);
    finite_checked(refined)
}

/// One Box-Cox transform value: `(x^lambda - 1) / lambda` via
/// `expm1(lambda * ln x) / lambda` (accurate near `lambda = 0`), or
/// `ln x` at `lambda = 0`. Callers guarantee `x > 0`.
pub(crate) fn boxcox_value(value: f64, lambda: f64) -> Result<f64, SeriesError> {
    #[allow(
        clippy::float_cmp,
        reason = "exact equality against the documented lambda = 0 (log) case; other lambdas take the power branch"
    )]
    let result = if lambda == 0.0 {
        value.ln()
    } else {
        (lambda * value.ln()).exp_m1() / lambda
    };
    finite_checked(result)
}

/// Inverse Box-Cox value: `(lambda * y + 1)^(1 / lambda)`, or
/// `exp(y)` at `lambda = 0`. A non-positive `lambda * y + 1` has no
/// real inverse power and is a `NonFiniteResult` error.
pub(crate) fn boxcox_inverse_value(value: f64, lambda: f64) -> Result<f64, SeriesError> {
    #[allow(
        clippy::float_cmp,
        reason = "exact equality against the documented lambda = 0 (log) case; other lambdas take the power branch"
    )]
    if lambda == 0.0 {
        return finite_checked(value.exp());
    }
    let base = finite_checked(lambda * value + 1.0)?;
    if base <= 0.0 {
        return Err(SeriesError::NonFiniteResult);
    }
    finite_checked(base.powf(1.0 / lambda))
}

fn transform_value(value: f64, transform: ResolvedTransform) -> Result<f64, SeriesError> {
    match transform {
        ResolvedTransform::None => finite_checked(value),
        ResolvedTransform::Log => finite_checked(value.ln()),
        ResolvedTransform::BoxCox(lambda) => boxcox_value(value, lambda),
    }
}

fn inverse_transform_value(value: f64, transform: ResolvedTransform) -> Result<f64, SeriesError> {
    match transform {
        ResolvedTransform::None => finite_checked(value),
        ResolvedTransform::Log => finite_checked(value.exp()),
        ResolvedTransform::BoxCox(lambda) => boxcox_inverse_value(value, lambda),
    }
}

/// Resolve the caller's transform (estimating `lambda` when asked),
/// validating positivity of the raw training values first.
fn resolve_transform(
    values: &[f64],
    transform: ForecastTransform,
) -> Result<ResolvedTransform, SeriesError> {
    match transform {
        ForecastTransform::None => Ok(ResolvedTransform::None),
        ForecastTransform::Log => {
            check_transform_positivity(values)?;
            Ok(ResolvedTransform::Log)
        }
        ForecastTransform::BoxCox(Some(lambda)) => {
            check_transform_positivity(values)?;
            Ok(ResolvedTransform::BoxCox(lambda))
        }
        ForecastTransform::BoxCox(None) => {
            check_transform_positivity(values)?;
            Ok(ResolvedTransform::BoxCox(estimate_boxcox_lambda(values)?))
        }
    }
}

fn check_transform_positivity(values: &[f64]) -> Result<(), SeriesError> {
    for (index, &value) in values.iter().enumerate() {
        if value <= 0.0 {
            return Err(SeriesError::NonPositiveTransformValue { index });
        }
    }
    Ok(())
}

/// Budget charged for the lambda estimate (0 unless estimating).
const fn estimation_work(transform: ForecastTransform, observations: usize) -> u128 {
    if matches!(transform, ForecastTransform::BoxCox(None)) {
        BOXCOX_ESTIMATION_VISITS_PER_OBSERVATION * observations as u128
    } else {
        0
    }
}

/// Fitted preprocessing pipeline (§10.12): transform, then detrend,
/// then deseasonalise, then scale — inverted in the reverse order
/// (`inverse_at`). All parameters are fit on the training series
/// only (the series handed to the export *is* the training slice).
/// Indices count observations, never milliseconds (§10.12 gap rule).
#[derive(Debug, Clone, PartialEq)]
struct ForecastPipeline {
    transform: ResolvedTransform,
    /// `(centre_t, centre_y, slope)`: trend at observation `t` is
    /// `centre_y + slope * (t - centre_t)`.
    trend: Option<(f64, f64, f64)>,
    /// `(period, indices)`: seasonal index per phase, mean 0.
    seasonal: Option<(usize, Vec<f64>)>,
    /// `(offset, divisor)`: scaled value is `(x - offset) / divisor`.
    scale: Option<(f64, f64)>,
}

impl ForecastPipeline {
    /// Map a core-scale value at observation index `t` (training
    /// indices `0..n`, forecast steps `n, n+1, ..`) back to the raw
    /// scale: unscale, re-seasonalise, re-trend, inverse-transform.
    fn inverse_at(&self, value: f64, t: usize) -> Result<f64, SeriesError> {
        let mut current = value;
        if let Some((offset, divisor)) = self.scale {
            current = finite_checked(current * divisor + offset)?;
        }
        if let Some((period, indices)) = &self.seasonal {
            let index = *indices
                .get(t % period)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            current = finite_checked(current + index)?;
        }
        if let Some((centre_t, centre_y, slope)) = self.trend {
            let trend_value = finite_checked(centre_y + slope * (count_f64(t) - centre_t))?;
            current = finite_checked(current + trend_value)?;
        }
        inverse_transform_value(current, self.transform)
    }
}

/// Build the pipeline and return the preprocessed series the core
/// model fits. `deseasonal_period` is `Some(period)` only when
/// deseasonalising (its domain is the caller's check).
fn build_pipeline(
    values: &[f64],
    transform: ResolvedTransform,
    detrend: bool,
    deseasonal_period: Option<usize>,
    scale: Option<ScalerMethod>,
) -> Result<(Vec<f64>, ForecastPipeline), SeriesError> {
    let mut current: Vec<f64> = values
        .iter()
        .map(|&value| transform_value(value, transform))
        .collect::<Result<Vec<f64>, SeriesError>>()?;
    let trend = if detrend {
        let fitted = fit_linear_trend(&current)?;
        for (t, slot) in current.iter_mut().enumerate() {
            let (centre_t, centre_y, slope) = fitted;
            let trend_value = finite_checked(centre_y + slope * (count_f64(t) - centre_t))?;
            *slot = finite_checked(*slot - trend_value)?;
        }
        Some(fitted)
    } else {
        None
    };
    let seasonal = match deseasonal_period {
        Some(period) => {
            let indices = seasonal_indices(&current, period)?;
            for (t, slot) in current.iter_mut().enumerate() {
                let index = *indices
                    .get(t % period)
                    .ok_or(SeriesError::ArithmeticOverflow)?;
                *slot = finite_checked(*slot - index)?;
            }
            Some((period, indices))
        }
        None => None,
    };
    let scale_params = match scale {
        Some(scaler) => {
            let params = fit_forecast_scaler(&current, scaler)?;
            for slot in &mut current {
                *slot = finite_checked((*slot - params.0) / params.1)?;
            }
            Some(params)
        }
        None => None,
    };
    Ok((
        current,
        ForecastPipeline {
            transform,
            trend,
            seasonal,
            scale: scale_params,
        },
    ))
}

/// OLS line of value on observation index, parametrised at the
/// centre index for conditioning: `(centre_t, centre_y, slope)`.
/// Requires `n >= 2`.
fn fit_linear_trend(values: &[f64]) -> Result<(f64, f64, f64), SeriesError> {
    let n = values.len();
    if n < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: n,
        });
    }
    let centre_t = f64::midpoint(0.0, count_f64(n - 1));
    let centre_y = compute_mean(values)?;
    let (mut numerator, mut denominator) = (0.0_f64, 0.0_f64);
    for (t, &value) in values.iter().enumerate() {
        let delta_t = count_f64(t) - centre_t;
        let delta_y = finite_checked(value - centre_y)?;
        numerator = finite_checked(numerator + delta_t * delta_y)?;
        denominator = finite_checked(denominator + delta_t * delta_t)?;
    }
    if denominator == 0.0 {
        return Err(SeriesError::ZeroDivisor);
    }
    let slope = finite_checked(numerator / denominator)?;
    Ok((centre_t, centre_y, slope))
}

/// Additive seasonal indices by phase: each phase's mean minus the
/// grand mean, centred to (unweighted) mean 0 over phases. At least
/// one observation per phase is the caller's domain check (every
/// pipeline caller requires at least two full cycles, so each phase
/// holds at least two observations).
///
/// Phase sums are accumulated streaming in observation order into a
/// single `period`-length buffer (reused as the index vector below):
/// each phase's terms are added in the same order a per-phase
/// collection would sum them, so the indices are bit-identical, but
/// no per-phase `Vec` is allocated. That matters inside the §10.12
/// period searches, which rebuild the pipeline per candidate under
/// the charged `candidates * n` visit budget — one buffer of
/// `period <= n` entries per candidate is covered by that charge,
/// whereas `period` separate collections per candidate were not.
fn seasonal_indices(values: &[f64], period: usize) -> Result<Vec<f64>, SeriesError> {
    let grand_mean = compute_mean(values)?;
    if period == 0 {
        return Err(SeriesError::EmptyInput);
    }
    let n = values.len();
    let mut indices = vec![0.0_f64; period];
    for (t, &value) in values.iter().enumerate() {
        indices[t % period] += value;
    }
    for (phase, sum) in indices.iter_mut().enumerate() {
        // Observations with index `phase, phase + period, .. < n`.
        let count = if phase < n {
            (n - 1 - phase) / period + 1
        } else {
            0
        };
        let phase_mean = mean_from_sum(*sum, count)?;
        *sum = finite_checked(phase_mean - grand_mean)?;
    }
    let index_mean = compute_mean(&indices)?;
    for index in &mut indices {
        *index = finite_checked(*index - index_mean)?;
    }
    Ok(indices)
}

/// Fit the internal scaler on the (already transformed/detrended/
/// deseasonalised) training series: `(offset, divisor)` with
/// population moments for `"standard"` and the fit range for
/// `"minmax"` (scikit-learn defaults, as in `scale_matrix_series`).
/// A constant series has no divisor (`ZeroVariance`).
fn fit_forecast_scaler(values: &[f64], scaler: ScalerMethod) -> Result<(f64, f64), SeriesError> {
    match scaler {
        ScalerMethod::Standard => {
            let mean = compute_mean(values)?;
            let mut var_sum = 0.0_f64;
            for &value in values {
                let centred = finite_checked(value - mean)?;
                var_sum = finite_checked(var_sum + centred * centred)?;
            }
            let variance = finite_checked(var_sum / count_f64(values.len()))?;
            let divisor = variance.sqrt();
            if divisor == 0.0 {
                return Err(SeriesError::ZeroVariance);
            }
            Ok((mean, finite_checked(divisor)?))
        }
        ScalerMethod::MinMax => {
            let min = crate::validation::min_value(values)?;
            let max = crate::validation::max_value(values)?;
            let divisor = finite_checked(max - min)?;
            if divisor == 0.0 {
                return Err(SeriesError::ZeroVariance);
            }
            Ok((min, divisor))
        }
    }
}

/// Deseasonalising-period domain for the models without a model
/// period (SES/Holt/AR): `None` when deseasonalising is off (the
/// `seasonal_period` argument is then ignored); otherwise the
/// period must be at least 2 with at least two full cycles.
fn check_deseasonal_period(
    deseasonalise: bool,
    seasonal_period: u32,
    observations: usize,
) -> Result<Option<usize>, SeriesError> {
    if !deseasonalise {
        return Ok(None);
    }
    if seasonal_period < 2 || (observations as u128) < 2 * u128::from(seasonal_period) {
        return Err(SeriesError::InvalidPeriod {
            period: seasonal_period,
            observations,
        });
    }
    Ok(Some(
        usize::try_from(seasonal_period).map_err(|_| SeriesError::ArithmeticOverflow)?,
    ))
}

/// Map a core result back through the pipeline: forecasts and fitted
/// values return to the raw scale and the training metrics are
/// recomputed on the raw scale over the core model's documented
/// fitted window. Parameters stay the core model's (internal only).
fn finish_options_result(
    raw_values: &[f64],
    mut core: ForecastResult,
    pipeline: &ForecastPipeline,
) -> Result<ForecastResult, SeriesError> {
    let n = raw_values.len();
    let mut fitted_raw = Vec::with_capacity(core.fitted.len());
    for (offset, &value) in core.fitted.iter().enumerate() {
        fitted_raw.push(pipeline.inverse_at(value, core.fitted_start_index + offset)?);
    }
    let actual_window = raw_values
        .get(core.fitted_start_index..)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let (mae, rmse, mean_abs_pct_error) =
        compute_training_metrics(actual_window, &fitted_raw, core.fitted_start_index)?;
    let mut forecasts_raw = Vec::with_capacity(core.forecasts.len());
    for (step_index, &value) in core.forecasts.iter().enumerate() {
        forecasts_raw.push(pipeline.inverse_at(value, n + step_index)?);
    }
    core.forecasts = forecasts_raw;
    core.fitted = fitted_raw;
    core.mae = mae;
    core.rmse = rmse;
    core.mape = mean_abs_pct_error;
    Ok(core)
}

/// Express a candidate's scaled SSE on the common pre-scale scale:
/// the scaled series is `(x - offset) / divisor`, so every scaled
/// error is the pre-scale error divided by `divisor` and the
/// pre-scale SSE is `divisor^2 * scaled_SSE` (the offset cancels).
/// Period-search candidates are scored with this correction because
/// the divisor is candidate-dependent whenever deseasonalising and
/// scaling are both on (the scaler is fit on each candidate's
/// deseasonalised series), which would make raw scaled SSEs
/// incomparable across candidates — a candidate whose deseasonalised
/// series happens to be more spread out would win on scaled SSE
/// alone. With no scaling the divisor is 1 and the correction is
/// exact; with scaling but no deseasonalising the divisor is common
/// to every candidate, so the correction scales every SSE by the
/// same factor and cannot change the ranking.
fn common_scale_sse(scaled_sse: f64, pipeline: &ForecastPipeline) -> f64 {
    let divisor = pipeline.scale.map_or(1.0, |(_, divisor)| divisor);
    scaled_sse * divisor * divisor
}

/// Residual SSE of `actual - fitted` (plain sum; may be infinite for
/// extreme scales, which the criteria below map to `+inf`).
fn fitted_sse(actual: &[f64], fitted: &[f64]) -> f64 {
    let mut total = 0.0_f64;
    for (actual_value, fitted_value) in actual.iter().zip(fitted) {
        let error = actual_value - fitted_value;
        total += error * error;
    }
    total
}

/// Information criterion `n * ln(SSE / n) + penalty * k` (`penalty`
/// 2 for `AIC`, `ln n` for `BIC`; `None` returns the base term).
/// A perfect fit (`SSE = 0`) scores `-inf` (ties go to the first,
/// smallest candidate — the callers keep the first strict minimum).
fn information_criterion(
    criterion: ForecastCriterion,
    sse: f64,
    nobs: usize,
    params: usize,
) -> f64 {
    let nobs_f = count_f64(nobs);
    let base = nobs_f * (sse / nobs_f).ln();
    match criterion {
        ForecastCriterion::None => base,
        ForecastCriterion::Aic => base + 2.0 * count_f64(params),
        ForecastCriterion::Bic => base + count_f64(params) * nobs_f.ln(),
    }
}

/// `AutoReg`-exact AR criterion: with `K = p + 2` (regression
/// coefficients plus the error-variance parameter) and
/// `llf = -(nobs/2) * (ln(2 * pi * SSR / nobs) + 1)`, `AIC = -2*llf +
/// 2K` and `BIC = -2*llf + K * ln(nobs)` over the order's own
/// conditional-OLS window `t = p..n-1` (statsmodels `AutoReg`
/// convention, §10.12). Callers pass the SSR on the common
/// pre-scale scale ([`common_scale_sse`]); `ssr` is that SSR. A
/// perfect fit scores `-inf`.
fn ar_information_criterion(
    criterion: ForecastCriterion,
    ssr: f64,
    nobs: usize,
    order: usize,
) -> f64 {
    let nobs_f = count_f64(nobs);
    let params = count_f64(order + 2);
    let llf = -0.5 * nobs_f * ((2.0 * core::f64::consts::PI * ssr / nobs_f).ln() + 1.0);
    match criterion {
        ForecastCriterion::Aic => -2.0 * llf + 2.0 * params,
        ForecastCriterion::Bic => -2.0 * llf + params * nobs_f.ln(),
        ForecastCriterion::None => -2.0 * llf,
    }
}

/// Validate a caller-supplied seasonal-period candidate list for the
/// period-searching exports: no duplicates (first repeat reported),
/// then each candidate in caller order against the model's domain
/// (`seasonal_naive` flag selects the error variant). Returns the
/// candidates as `usize` in caller order.
///
/// The duplicate scan is linear via a seen-set, not quadratic in the
/// list length: it runs before any work-budget check in the callers
/// (candidate domains precede budgets, §10.12), so a quadratic scan
/// could freeze the synchronous WASM call on a huge candidate list
/// before the budget ever got a chance to reject the call. Caller
/// order is preserved in the scan, so the reported repeat is still
/// the first value encountered twice (the `lag_lead_features_series`
/// precedent).
pub(crate) fn validate_period_candidates(
    candidates: &[u32],
    observations: usize,
    seasonal_naive: bool,
) -> Result<Vec<usize>, SeriesError> {
    let mut seen: std::collections::HashSet<u32> =
        std::collections::HashSet::with_capacity(candidates.len().min(1024)); // grown by inserts
    for &candidate in candidates {
        if !seen.insert(candidate) {
            return Err(SeriesError::DuplicatePeriodCandidate { period: candidate });
        }
    }
    let mut validated = Vec::with_capacity(candidates.len());
    for &candidate in candidates {
        let candidate_usize =
            usize::try_from(candidate).map_err(|_| SeriesError::ArithmeticOverflow)?;
        let valid = if seasonal_naive {
            candidate >= 1 && candidate_usize < observations
        } else {
            candidate >= 2 && (observations as u128) >= 2 * u128::from(candidate)
        };
        if !valid {
            return Err(if seasonal_naive {
                SeriesError::InvalidForecastPeriod {
                    period: candidate,
                    observations,
                }
            } else {
                SeriesError::InvalidPeriod {
                    period: candidate,
                    observations,
                }
            });
        }
        validated.push(candidate_usize);
    }
    Ok(validated)
}

/// Deseasonalising domain for the seasonal-naive options export:
/// the §10.12 pipeline deseasonalises at the model period, so when
/// `deseasonalise` is on every candidate (and the explicit period)
/// must also satisfy the documented pipeline domain — at least 2
/// with at least two full cycles — in addition to the
/// seasonal-naive model domain (`1 <= period < n`, already checked
/// and reported first). The pipeline domain error is
/// `InvalidPeriod`, as for SES/Holt/AR. Candidates are checked in
/// caller order; the first offender is reported.
fn check_seasonal_naive_deseason_period(
    candidates: &[usize],
    observations: usize,
) -> Result<(), SeriesError> {
    for &candidate in candidates {
        if candidate < 2 || (observations as u128) < 2 * candidate as u128 {
            let period = u32::try_from(candidate).map_err(|_| SeriesError::ArithmeticOverflow)?;
            return Err(SeriesError::InvalidPeriod {
                period,
                observations,
            });
        }
    }
    Ok(())
}

/// §10.12 seasonal-naive with auto-selection and preprocessing.
/// Validation order: series, horizon, criterion, transform, scale,
/// candidate domain (model domain, then the deseasonalising
/// pipeline domain when `deseasonalise` is on), work budget
/// (`candidates * n` pipeline/fit visits plus `horizon`
/// winner-forecast visits plus any Box-Cox estimate visits,
/// checked before the loop), then the per-candidate pipeline/fit.
/// Without a criterion the explicit `period` is used and
/// `period_candidates` is ignored; the returned flat array appends
/// the selected period. With a criterion, periods are scored by
/// `n_common * ln(SSE / n_common) + penalty * period` over the
/// common window `t = max(candidates)..n-1` (the per-candidate
/// fitted windows differ, so the common window is the comparable
/// one) on the common pre-scale scale (see `common_scale_sse`);
/// the first minimum wins. Per-candidate fits generate fitted
/// values only — horizon forecasts are generated once, for the
/// winner, after the loop, so the search never repeats
/// `candidates * horizon` forecast pushes.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary options (selection, transform, preprocessing) mirror the exported signature"
)]
pub(crate) fn compute_seasonal_naive_forecast_options(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    criterion: &str,
    period_candidates: &[u32],
    transform: &str,
    boxcox_lambda: f64,
    scale: &str,
    detrend: bool,
    deseasonalise: bool,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let options = parse_forecast_options(
        criterion,
        transform,
        boxcox_lambda,
        scale,
        detrend,
        deseasonalise,
    )?;
    let n = values.len();
    let candidates: Vec<usize> = if options.criterion == ForecastCriterion::None {
        let period_usize = usize::try_from(period).map_err(|_| SeriesError::ArithmeticOverflow)?;
        if period == 0 || period_usize >= n {
            return Err(SeriesError::InvalidForecastPeriod {
                period,
                observations: n,
            });
        }
        vec![period_usize]
    } else {
        if period_candidates.is_empty() {
            return Err(SeriesError::EmptyCandidateSelection);
        }
        validate_period_candidates(period_candidates, n, true)?
    };
    if options.deseasonalise {
        check_seasonal_naive_deseason_period(&candidates, n)?;
    }
    // Budget the whole search before the loop: one pipeline/fit
    // visit per observation per candidate (the documented
    // `candidates * n` work unit), plus `horizon` visits for the
    // winner's forecasts (deferred until after the loop; losing
    // candidates generate no horizon forecasts), plus the
    // estimate visits.
    checked_work(
        "seasonal_naive_forecast_options_series",
        candidates.len() as u128 * n as u128
            + horizon_usize as u128
            + estimation_work(options.transform, n),
        MAX_FORECAST_FIT_SAMPLE_VISITS,
    )?;
    let resolved = resolve_transform(values, options.transform)?;
    let common_start = candidates.iter().copied().max().unwrap_or(0);
    let mut best: Option<(usize, ForecastResult, ForecastPipeline, Vec<f64>)> = None;
    let mut best_score = f64::INFINITY;
    for &candidate in &candidates {
        let deseasonal_period = if options.deseasonalise {
            Some(candidate)
        } else {
            None
        };
        let (preprocessed, pipeline) = build_pipeline(
            values,
            resolved,
            options.detrend,
            deseasonal_period,
            options.scale,
        )?;
        // Fitted values only during the search: a zero horizon
        // keeps the per-candidate cost at the charged
        // pipeline/fit visits instead of repeating `horizon`
        // forecast pushes per candidate.
        let core = fit_seasonal_naive(&preprocessed, candidate, 0)?;
        let score = if options.criterion == ForecastCriterion::None {
            0.0
        } else {
            let offset = common_start - candidate;
            let sse = common_scale_sse(
                fitted_sse(
                    &preprocessed[common_start..],
                    core.fitted.get(offset..).unwrap_or(&[]),
                ),
                &pipeline,
            );
            information_criterion(options.criterion, sse, n - common_start, candidate)
        };
        if best.is_none() || score < best_score {
            best = Some((candidate, core, pipeline, preprocessed));
            best_score = score;
        }
    }
    let (selected, mut core, pipeline, preprocessed) =
        best.ok_or(SeriesError::EmptyCandidateSelection)?;
    core.forecasts = seasonal_naive_forecasts(&preprocessed, selected, horizon_usize);
    let mut result = finish_options_result(values, core, &pipeline)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "selected period is bounded by the in-memory series length, far below 2^53"
    )]
    let selected_f = selected as f64;
    result.selected = Some(selected_f);
    Ok(result)
}

/// §10.12 SES with transform/preprocessing and the expanded
/// multi-start search. `seasonal_period` is consulted only when
/// `deseasonalise` is true.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary options mirror the exported signature"
)]
pub(crate) fn compute_simple_exponential_smoothing_forecast_options(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
    transform: &str,
    boxcox_lambda: f64,
    scale: &str,
    detrend: bool,
    deseasonalise: bool,
    seasonal_period: u32,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let options =
        parse_forecast_options("", transform, boxcox_lambda, scale, detrend, deseasonalise)?;
    let n = values.len();
    if n < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: n,
        });
    }
    let deseasonal_period = check_deseasonal_period(options.deseasonalise, seasonal_period, n)?;
    let fit_work = SES_EXPANDED_STARTS.len() as u128 * SES_EXPANDED_EVALS as u128 * n as u128
        + estimation_work(options.transform, n);
    checked_work(
        "simple_exponential_smoothing_forecast_options_series",
        fit_work,
        MAX_FORECAST_FIT_SAMPLE_VISITS,
    )?;
    let resolved = resolve_transform(values, options.transform)?;
    let (preprocessed, pipeline) = build_pipeline(
        values,
        resolved,
        options.detrend,
        deseasonal_period,
        options.scale,
    )?;
    let core = fit_simple_exponential_smoothing(
        &preprocessed,
        horizon_usize,
        SES_EXPANDED_STARTS,
        SES_EXPANDED_EVALS,
    )?;
    finish_options_result(values, core, &pipeline)
}

/// §10.12 Holt with the damped-trend option, transform/
/// preprocessing, and the expanded multi-start search.
/// `seasonal_period` is consulted only when `deseasonalise` is true.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary options mirror the exported signature"
)]
pub(crate) fn compute_holt_forecast_options(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
    damped_trend: bool,
    transform: &str,
    boxcox_lambda: f64,
    scale: &str,
    detrend: bool,
    deseasonalise: bool,
    seasonal_period: u32,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let options =
        parse_forecast_options("", transform, boxcox_lambda, scale, detrend, deseasonalise)?;
    let n = values.len();
    if n < 2 {
        return Err(SeriesError::InsufficientSamples {
            required: 2,
            actual: n,
        });
    }
    let deseasonal_period = check_deseasonal_period(options.deseasonalise, seasonal_period, n)?;
    let starts = if damped_trend {
        HOLT_DAMPED_STARTS
    } else {
        HOLT_EXPANDED_STARTS
    };
    let fit_work = starts.len() as u128 * HOLT_EXPANDED_EVALS as u128 * n as u128
        + estimation_work(options.transform, n);
    checked_work(
        "holt_forecast_options_series",
        fit_work,
        MAX_FORECAST_FIT_SAMPLE_VISITS,
    )?;
    let resolved = resolve_transform(values, options.transform)?;
    let (preprocessed, pipeline) = build_pipeline(
        values,
        resolved,
        options.detrend,
        deseasonal_period,
        options.scale,
    )?;
    let core = fit_holt(
        &preprocessed,
        horizon_usize,
        starts,
        HOLT_EXPANDED_EVALS,
        damped_trend,
    )?;
    finish_options_result(values, core, &pipeline)
}

/// §10.12 Holt-Winters with damped trend, period auto-selection by
/// `AIC`/`BIC`, and transform/preprocessing. Validation order
/// (§10.12): series, horizon, criterion string, seasonal-model
/// string, transform, scale, candidate domain, aggregate fit
/// budget, then per-candidate pipeline (multiplicative positivity
/// on the core series) and fit.
/// Without a criterion the explicit `period` is used and
/// `period_candidates` is ignored; the returned flat array appends
/// the selected period. Scoring uses the statsmodels
/// `ExponentialSmoothing` count `k = period + 4 + (damped ? 1 : 0)`
/// over all `n` observations on the common pre-scale scale (see
/// `common_scale_sse`). Per-candidate fits return the final state
/// without horizon forecasts; forecasts are generated once, for
/// the winner, after the loop (the budget charges one `horizon`
/// term for them, not one per candidate).
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary options mirror the exported signature"
)]
#[allow(
    clippy::too_many_lines,
    reason = "single dispatch over the explicit-period and AIC/BIC-search paths; splitting would thread the shared pipeline state through helpers for no reuse"
)]
pub(crate) fn compute_holt_winters_forecast_options(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    model: &str,
    damped_trend: bool,
    criterion: &str,
    period_candidates: &[u32],
    transform: &str,
    boxcox_lambda: f64,
    scale: &str,
    detrend: bool,
    deseasonalise: bool,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let criterion = parse_forecast_criterion(criterion)?;
    let model = parse_seasonal_model(model)?;
    let options = parse_forecast_options_after_criterion(
        criterion,
        transform,
        boxcox_lambda,
        scale,
        detrend,
        deseasonalise,
    )?;
    let n = values.len();
    let candidates: Vec<usize> = if options.criterion == ForecastCriterion::None {
        let period_usize = usize::try_from(period).map_err(|_| SeriesError::ArithmeticOverflow)?;
        if period < 2 || (n as u128) < 2 * u128::from(period) {
            return Err(SeriesError::InvalidPeriod {
                period,
                observations: n,
            });
        }
        vec![period_usize]
    } else {
        if period_candidates.is_empty() {
            return Err(SeriesError::EmptyCandidateSelection);
        }
        validate_period_candidates(period_candidates, n, false)?
    };
    let starts = if damped_trend {
        HW_DAMPED_STARTS
    } else {
        HW_EXPANDED_STARTS
    };
    // One `horizon` term for the winner's deferred forecasts;
    // losing candidates generate fitted values only.
    let fit_work =
        candidates.len() as u128 * starts.len() as u128 * HW_EXPANDED_EVALS as u128 * n as u128
            + horizon_usize as u128
            + estimation_work(options.transform, n);
    checked_work(
        "holt_winters_forecast_options_series",
        fit_work,
        MAX_FORECAST_FIT_SAMPLE_VISITS,
    )?;
    let resolved = resolve_transform(values, options.transform)?;
    let mut best: Option<(usize, HoltWintersState, ForecastPipeline)> = None;
    let mut best_score = f64::INFINITY;
    for &candidate in &candidates {
        let deseasonal_period = if options.deseasonalise {
            Some(candidate)
        } else {
            None
        };
        let (preprocessed, pipeline) = build_pipeline(
            values,
            resolved,
            options.detrend,
            deseasonal_period,
            options.scale,
        )?;
        if model == SeasonalModel::Multiplicative {
            for (index, &value) in preprocessed.iter().enumerate() {
                if value <= 0.0 {
                    return Err(SeriesError::NonPositiveValue { index });
                }
            }
        }
        // State only during the search: no horizon forecasts are
        // generated per candidate (see the budget above).
        let state = fit_holt_winters_state(
            &preprocessed,
            candidate,
            model,
            starts,
            HW_EXPANDED_EVALS,
            damped_trend,
        )?;
        let score = if options.criterion == ForecastCriterion::None {
            0.0
        } else {
            let params = candidate + 4 + usize::from(damped_trend);
            let sse = common_scale_sse(fitted_sse(&preprocessed, &state.fitted), &pipeline);
            information_criterion(options.criterion, sse, n, params)
        };
        if best.is_none() || score < best_score {
            best = Some((candidate, state, pipeline));
            best_score = score;
        }
    }
    let (selected, state, pipeline) = best.ok_or(SeriesError::EmptyCandidateSelection)?;
    let forecasts = holt_winters_forecasts(
        n,
        selected,
        model,
        state.level,
        state.trend,
        &state.seasonal,
        state.phi,
        damped_trend,
        horizon_usize,
    )?;
    let core = ForecastResult {
        forecasts,
        fitted: state.fitted,
        fitted_start_index: 0,
        mae: 0.0,
        rmse: 0.0,
        mape: 0.0,
        parameters: state.parameters,
        selected: None,
    };
    let mut result = finish_options_result(values, core, &pipeline)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "selected period is bounded by the in-memory series length, far below 2^53"
    )]
    let selected_f = selected as f64;
    result.selected = Some(selected_f);
    Ok(result)
}

/// §10.12 AR with order auto-selection by `AIC`/`BIC` and
/// transform/preprocessing. Validation order (§10.12): series,
/// horizon, criterion, explicit-order domain (no-search path
/// only), transform, scale, `max_order`/feasible-cap domain
/// (search path only), deseasonalising period, aggregate QR
/// budget (including any Box-Cox estimate visits on both paths),
/// pipeline, then the fits. Without a criterion the explicit
/// `order` is used (`max_order` ignored); with one, orders
/// `1..=min(max_order, feasible_max)` are scored by the
/// `AutoReg`-exact criterion of [`ar_information_criterion`] over
/// each order's conditional-OLS window (statsmodels convention),
/// with the SSR expressed on the common pre-scale scale first
/// ([`common_scale_sse`], so internal scaling cannot change the
/// selected order through the order-varying `nobs` term), the first
/// minimum wins, and `order` is ignored. The search retains the
/// winner's fit and generates its horizon forecasts once after the
/// loop (no refit). The returned
/// flat array appends the selected order. `seasonal_period` is
/// consulted only when `deseasonalise` is true.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary options mirror the exported signature"
)]
#[allow(
    clippy::too_many_lines,
    reason = "single dispatch over the explicit-order and AIC/BIC-search paths; splitting would thread the shared pipeline state through helpers for no reuse"
)]
pub(crate) fn compute_ar_forecast_options(
    timestamps_ms: &[i64],
    values: &[f64],
    order: u32,
    horizon: u32,
    criterion: &str,
    max_order: u32,
    transform: &str,
    boxcox_lambda: f64,
    scale: &str,
    detrend: bool,
    deseasonalise: bool,
    seasonal_period: u32,
) -> Result<ForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let criterion = parse_forecast_criterion(criterion)?;
    let n = values.len();
    match criterion {
        ForecastCriterion::None => {
            if order == 0 {
                return Err(SeriesError::InvalidOrder { order });
            }
            let (p, observations, parameters) = check_ar_domain(order, n)?;
            let options = parse_forecast_options_after_criterion(
                criterion,
                transform,
                boxcox_lambda,
                scale,
                detrend,
                deseasonalise,
            )?;
            let deseasonal_period =
                check_deseasonal_period(options.deseasonalise, seasonal_period, n)?;
            check_ar_work(
                "ar_forecast_options_series",
                observations,
                parameters,
                p,
                horizon_usize,
                estimation_work(options.transform, n),
            )?;
            let resolved = resolve_transform(values, options.transform)?;
            let (preprocessed, pipeline) = build_pipeline(
                values,
                resolved,
                options.detrend,
                deseasonal_period,
                options.scale,
            )?;
            let mut result = fit_ar_forecast(&preprocessed, p, horizon_usize)?;
            result = finish_options_result(values, result, &pipeline)?;
            #[allow(
                clippy::cast_precision_loss,
                reason = "selected order is bounded by the in-memory series length, far below 2^53"
            )]
            let selected_f = p as f64;
            result.selected = Some(selected_f);
            Ok(result)
        }
        ForecastCriterion::Aic | ForecastCriterion::Bic => {
            let options = parse_forecast_options_after_criterion(
                criterion,
                transform,
                boxcox_lambda,
                scale,
                detrend,
                deseasonalise,
            )?;
            if max_order == 0 {
                return Err(SeriesError::InvalidMaxOrder { max_order });
            }
            // Feasible orders need n - p > p + 1, i.e. p <= (n - 2) / 2.
            let feasible_max = n.saturating_sub(2) / 2;
            let cap = usize::try_from(max_order)
                .map_err(|_| SeriesError::ArithmeticOverflow)?
                .min(feasible_max);
            if cap == 0 {
                return Err(SeriesError::InsufficientObservations {
                    observations: n.saturating_sub(1),
                    parameters: 2,
                });
            }
            let deseasonal_period =
                check_deseasonal_period(options.deseasonalise, seasonal_period, n)?;
            // Aggregate budget: every candidate charged as a full
            // fit-plus-forecast, plus the lambda-estimate visits.
            // The search below retains the winner's coefficients and
            // fitted values and generates only its horizon forecasts
            // after the loop, so the actual work is the per-candidate
            // QR-plus-fitted work plus one `horizon * winner` forecast
            // term — bounded by this charge, which includes a
            // `horizon * candidate` term for every candidate. No
            // winner refit repeats QR/fitted work.
            let mut total_work = estimation_work(options.transform, n);
            for candidate in 1..=cap {
                let observations = n - candidate;
                let parameters = candidate + 1;
                let entries = observations as u128 * parameters as u128;
                if entries > MAX_DESIGN_ENTRIES as u128 {
                    return Err(SeriesError::DesignTooLarge {
                        entries,
                        limit: MAX_DESIGN_ENTRIES,
                    });
                }
                total_work += observations as u128 * parameters as u128 * parameters as u128
                    + (observations as u128 + horizon_usize as u128) * candidate as u128;
            }
            checked_work("ar_forecast_options_series", total_work, MAX_QR_WORK)?;
            let resolved = resolve_transform(values, options.transform)?;
            let (preprocessed, pipeline) = build_pipeline(
                values,
                resolved,
                options.detrend,
                deseasonal_period,
                options.scale,
            )?;
            // Retained winner (order, coefficients, fitted values):
            // the search fits each candidate once, and the winner's
            // horizon forecasts are generated from these coefficients
            // after the loop — no refit (§10.12 budget note above).
            let mut best: Option<(usize, Vec<f64>, Vec<f64>)> = None;
            let mut best_score = f64::INFINITY;
            for candidate in 1..=cap {
                let (beta, fitted, ssr) = ar_least_squares(&preprocessed, candidate)?;
                // Score on the common pre-scale scale (§10.12): the
                // scaled SSR is the pre-scale SSR divided by
                // `divisor^2`, and because `nobs = n - candidate`
                // varies with the order, that common divisor would
                // otherwise shift each candidate's `AutoReg` criterion
                // by a different amount (`nobs * ln(divisor^2)`) and
                // internal scaling alone could change the selected
                // order. Expressing the SSR pre-scale first makes the
                // selection scaling-invariant (it is the `AutoReg`
                // search on the pre-scale series, up to rounding).
                let ssr_pre_scale = common_scale_sse(ssr, &pipeline);
                let score = ar_information_criterion(
                    options.criterion,
                    ssr_pre_scale,
                    n - candidate,
                    candidate,
                );
                if best.is_none() || score < best_score {
                    best_score = score;
                    best = Some((candidate, beta, fitted));
                }
            }
            let (best_order, beta, fitted) = best.ok_or(SeriesError::InsufficientObservations {
                observations: n.saturating_sub(1),
                parameters: 2,
            })?;
            let forecasts =
                ar_forecasts_from_beta(&beta, &preprocessed, best_order, horizon_usize)?;
            let core = ForecastResult {
                forecasts,
                fitted,
                fitted_start_index: best_order,
                mae: 0.0,
                rmse: 0.0,
                mape: 0.0,
                parameters: beta,
                selected: None,
            };
            let mut result = finish_options_result(values, core, &pipeline)?;
            #[allow(
                clippy::cast_precision_loss,
                reason = "selected order is bounded by the in-memory series length, far below 2^53"
            )]
            let selected_f = best_order as f64;
            result.selected = Some(selected_f);
            Ok(result)
        }
    }
}

// Public flat wrappers for the Node workflow core (error type erased to
// String so the crate's internal SeriesError stays pub(crate)).
#[allow(clippy::too_many_arguments, clippy::missing_errors_doc)]
pub fn compute_seasonal_naive_forecast_flat(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
) -> Result<Vec<f64>, String> {
    compute_seasonal_naive_forecast(timestamps_ms, values, period, horizon)
        .map(ForecastResult::into_flat)
        .map_err(|e| e.boundary_message())
}

#[allow(clippy::too_many_arguments, clippy::missing_errors_doc)]
pub fn compute_simple_exponential_smoothing_forecast_flat(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<Vec<f64>, String> {
    compute_simple_exponential_smoothing_forecast(timestamps_ms, values, horizon)
        .map(ForecastResult::into_flat)
        .map_err(|e| e.boundary_message())
}

#[allow(clippy::too_many_arguments, clippy::missing_errors_doc)]
pub fn compute_holt_forecast_flat(
    timestamps_ms: &[i64],
    values: &[f64],
    horizon: u32,
) -> Result<Vec<f64>, String> {
    compute_holt_forecast(timestamps_ms, values, horizon)
        .map(ForecastResult::into_flat)
        .map_err(|e| e.boundary_message())
}

#[allow(clippy::too_many_arguments, clippy::missing_errors_doc)]
pub fn compute_holt_winters_forecast_flat(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    model: &str,
) -> Result<Vec<f64>, String> {
    compute_holt_winters_forecast(timestamps_ms, values, period, horizon, model)
        .map(ForecastResult::into_flat)
        .map_err(|e| e.boundary_message())
}

#[allow(clippy::too_many_arguments, clippy::missing_errors_doc)]
pub fn compute_ar_forecast_flat(
    timestamps_ms: &[i64],
    values: &[f64],
    order: u32,
    horizon: u32,
) -> Result<Vec<f64>, String> {
    compute_ar_forecast(timestamps_ms, values, order, horizon)
        .map(ForecastResult::into_flat)
        .map_err(|e| e.boundary_message())
}

#[allow(clippy::too_many_arguments, clippy::missing_errors_doc)]
pub fn compute_theta_forecast_flat(
    timestamps_ms: &[i64],
    values: &[f64],
    period: u32,
    horizon: u32,
    deseasonalize: bool,
) -> Result<Vec<f64>, String> {
    compute_theta_forecast(timestamps_ms, values, period, horizon, deseasonalize)
        .map(ForecastResult::into_flat)
        .map_err(|e| e.boundary_message())
}
