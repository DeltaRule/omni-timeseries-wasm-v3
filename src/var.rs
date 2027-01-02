//! Vector autoregression, VAR(p), over a flat multi-column matrix
//! (contract §10.15): equation-wise OLS with an intercept and optional
//! exogenous columns, AIC/BIC/HQIC/FPE order selection, multi-step
//! forecasts, and orthogonalised impulse responses / forecast-error
//! variance decompositions.
//!
//! The layout, validation order and work budgets are the ones
//! documented on the `var_*_series` exports in `src/ffi.rs` and in
//! `docs/data-contract.md` §10.15. Every numerical step mirrors
//! `statsmodels.tsa.vector_ar.var_model.VAR` (`fit`, `select_order`,
//! `forecast`, `irf`, `fevd`); the crate's finite-or-error policy
//! replaces statsmodels' NaN/inf fallbacks (singular designs, singular
//! residual covariance) with catchable errors.

use crate::error::SeriesError;
use crate::limits::{
    MAX_DESIGN_ENTRIES, MAX_FORECAST_POINTS, MAX_MULTISERIES_ENTRIES, MAX_QR_WORK, MAX_VAR_VISITS,
};
use crate::stats::least_squares_qr;
use crate::validation::{checked_work, validate_exog_matrix, validate_future_exog};

/// Validated shape of a flat multi-column VAR input.
#[derive(Clone, Copy)]
struct VarShape {
    /// Number of endogenous series (columns of the flat matrix).
    n_series: usize,
    /// Number of observations (rows of the flat matrix).
    n_obs: usize,
    /// Number of caller-supplied exogenous columns.
    n_exog: usize,
}

impl VarShape {
    /// Total coefficients per equation: intercept + exog + `order`
    /// lags of every series.
    fn parameters(self, order: usize) -> Result<usize, SeriesError> {
        let lag_terms = self
            .n_series
            .checked_mul(order)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        (1 + self.n_exog)
            .checked_add(lag_terms)
            .ok_or(SeriesError::ArithmeticOverflow)
    }
}

/// Convert a `u32` count to the host `usize`, erroring instead of
/// truncating on a narrower host.
fn count_to_usize(value: u32) -> Result<usize, SeriesError> {
    usize::try_from(value).map_err(|_| SeriesError::ArithmeticOverflow)
}

/// Convert a `usize` to `u128` for a work counter without a lossy cast.
fn work(value: usize) -> u128 {
    u128::try_from(value).unwrap_or(u128::MAX)
}

/// A fitted VAR(p): the full coefficient matrix (including the
/// intercept and exogenous rows), residuals, white-noise covariance
/// and the four information criteria at this order.
#[derive(Debug)]
pub(crate) struct VarFit {
    /// Number of endogenous series.
    pub n_series: usize,
    /// Number of exogenous columns.
    pub n_exog: usize,
    /// Fitted lag order.
    pub order: usize,
    /// Coefficients, regressor-major `parameters x n_series`
    /// (statsmodels `params` layout: intercept, exog, then lag 1..p).
    pub params: Vec<f64>,
    /// Residuals, time-major `nobs x n_series`.
    pub residuals: Vec<f64>,
    /// Unbiased residual covariance `n_series x n_series`, row-major.
    pub sigma_u: Vec<f64>,
    /// Akaike information criterion (statsmodels `aic`).
    pub aic: f64,
    /// Bayesian / Schwarz information criterion.
    pub bic: f64,
    /// Hannan-Quinn information criterion.
    pub hqic: f64,
    /// Final prediction error.
    pub fpe: f64,
}

/// Order-selection result over `p = 1..=maxlags`.
#[derive(Debug)]
pub(crate) struct VarOrderSelection {
    /// `[aic, bic, hqic, fpe]` per order, in ascending order.
    pub criteria: Vec<[f64; 4]>,
    /// Selected order per criterion, same order (`1..=maxlags`).
    pub selected: [usize; 4],
}

/// Orthogonalised impulse responses and the forecast-error variance
/// decomposition of a fitted VAR(p).
#[derive(Debug)]
pub(crate) struct VarIrfs {
    /// `(periods + 1) x k x k`, h-major then response then shock.
    pub irfs: Vec<f64>,
    /// `k x periods x k`, response-major then horizon then shock.
    pub fevd: Vec<f64>,
}

/// Validate the flat multi-column inputs shared by every VAR export.
///
/// Order (documented per export): series count, non-empty matrix,
/// column count dividing the flat length, finite endogenous entries,
/// exogenous matrix shape/finiteness. Scalar parameters (order,
/// horizon, periods) and the observation/work budgets are checked by
/// the callers afterwards.
fn validate_var_inputs(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
) -> Result<VarShape, SeriesError> {
    let n_series = count_to_usize(n_series)?;
    if n_series == 0 {
        return Err(SeriesError::InvalidVarShape {
            entries: endog.len(),
            n_series: 0,
        });
    }
    if endog.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    if !endog.len().is_multiple_of(n_series) {
        return Err(SeriesError::InvalidVarShape {
            entries: endog.len(),
            n_series: u32::try_from(n_series).unwrap_or(u32::MAX),
        });
    }
    let n_obs = endog.len() / n_series;
    for (index, value) in endog.iter().enumerate() {
        if !value.is_finite() {
            return Err(SeriesError::NonFiniteValue { index });
        }
    }
    let n_exog = validate_exog_matrix(exog, n_obs, n_exog)?;
    Ok(VarShape {
        n_series,
        n_obs,
        n_exog,
    })
}

/// Require a positive lag order and return it as `usize`.
fn require_order(order: u32) -> Result<usize, SeriesError> {
    if order == 0 {
        return Err(SeriesError::InvalidVarOrder { order: 0 });
    }
    count_to_usize(order)
}

/// Build the `rows x parameters` VAR design matrix for target rows
/// `start..n_obs`: `[1, exog_t, y_{t-1}, ..., y_{t-order}]`
/// (statsmodels `get_var_endog` column order).
fn build_design(
    endog: &[f64],
    exog: &[f64],
    shape: VarShape,
    order: usize,
    start: usize,
) -> Result<Vec<f64>, SeriesError> {
    let parameters = shape.parameters(order)?;
    let rows = shape
        .n_obs
        .checked_sub(start)
        .ok_or(SeriesError::InsufficientObservations {
            observations: shape.n_obs,
            parameters,
        })?;
    let entries = rows
        .checked_mul(parameters)
        .ok_or(SeriesError::DesignTooLarge {
            entries: u128::MAX,
            limit: MAX_DESIGN_ENTRIES,
        })?;
    if entries > MAX_DESIGN_ENTRIES {
        return Err(SeriesError::DesignTooLarge {
            entries: work(entries),
            limit: MAX_DESIGN_ENTRIES,
        });
    }
    let mut design = vec![0.0_f64; entries];
    for row in 0..rows {
        let time = start + row;
        let base = row * parameters;
        design[base] = 1.0;
        for column in 0..shape.n_exog {
            design[base + 1 + column] = exog[time * shape.n_exog + column];
        }
        for lag in 1..=order {
            for series in 0..shape.n_series {
                design[base + 1 + shape.n_exog + (lag - 1) * shape.n_series + series] =
                    endog[(time - lag) * shape.n_series + series];
            }
        }
    }
    Ok(design)
}

/// Fit every equation of the VAR by Householder-QR least squares on
/// the shared design, returning `params` (regressor-major) and
/// time-major residuals.
fn fit_equations(
    design: &[f64],
    endog: &[f64],
    n_series: usize,
    start: usize,
    rows: usize,
    parameters: usize,
) -> Result<(Vec<f64>, Vec<f64>), SeriesError> {
    let mut params = vec![0.0_f64; parameters * n_series];
    let mut residuals = vec![0.0_f64; rows * n_series];
    let stride = parameters + 1;
    for equation in 0..n_series {
        let mut augmented = vec![0.0_f64; rows * stride];
        for row in 0..rows {
            let source = row * parameters;
            let target = row * stride;
            augmented[target..target + parameters]
                .copy_from_slice(&design[source..source + parameters]);
            augmented[target + parameters] = endog[(start + row) * n_series + equation];
        }
        let (beta, _, _) = least_squares_qr(&mut augmented, rows, parameters, false)?;
        for (regressor, &coefficient) in beta.iter().enumerate() {
            params[regressor * n_series + equation] = coefficient;
        }
        for row in 0..rows {
            let mut fitted = 0.0_f64;
            for (regressor, &coefficient) in beta.iter().enumerate() {
                fitted += design[row * parameters + regressor] * coefficient;
            }
            let residual = endog[(start + row) * n_series + equation] - fitted;
            if !residual.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            residuals[row * n_series + equation] = residual;
        }
    }
    Ok((params, residuals))
}

/// Residual sum-of-squares matrix `n_series x n_series` (row-major,
/// symmetric).
fn residual_sse(residuals: &[f64], n_series: usize, rows: usize) -> Result<Vec<f64>, SeriesError> {
    let mut sse = vec![0.0_f64; n_series * n_series];
    for row in 0..rows {
        for left in 0..n_series {
            let left_value = residuals[row * n_series + left];
            for right in 0..=left {
                let term = left_value * residuals[row * n_series + right];
                let slot = &mut sse[left * n_series + right];
                *slot += term;
                if !slot.is_finite() {
                    return Err(SeriesError::NonFiniteResult);
                }
            }
        }
    }
    for left in 0..n_series {
        for right in 0..left {
            sse[right * n_series + left] = sse[left * n_series + right];
        }
    }
    Ok(sse)
}

/// Lower-triangular Cholesky factor `L` of a symmetric positive
/// definite matrix (`A = L L'`), row-major. A non-positive pivot means
/// the residual covariance is singular (a perfect fit or collinear
/// residual series), which this contract reports instead of returning
/// statsmodels' `-inf` log-determinant / NaN factor.
pub(crate) fn cholesky_lower(matrix: &[f64], size: usize) -> Result<Vec<f64>, SeriesError> {
    let mut lower = vec![0.0_f64; size * size];
    for row in 0..size {
        for column in 0..=row {
            let mut sum = matrix[row * size + column];
            for inner in 0..column {
                sum -= lower[row * size + inner] * lower[column * size + inner];
            }
            if !sum.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            if row == column {
                if sum <= 0.0 {
                    return Err(SeriesError::SingularResidualCovariance);
                }
                lower[row * size + column] = sum.sqrt();
            } else {
                let pivot = lower[column * size + column];
                if pivot == 0.0 {
                    return Err(SeriesError::SingularResidualCovariance);
                }
                lower[row * size + column] = sum / pivot;
            }
        }
    }
    Ok(lower)
}

/// Log-determinant of a symmetric positive definite matrix via its
/// Cholesky factor (`2 * sum log L_ii`, the `slogdet` statsmodels uses).
pub(crate) fn log_determinant(matrix: &[f64], size: usize) -> Result<f64, SeriesError> {
    let lower = cholesky_lower(matrix, size)?;
    let mut total = 0.0_f64;
    for index in 0..size {
        total += 2.0 * lower[index * size + index].ln();
    }
    if !total.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(total)
}

/// The four information criteria of one fitted VAR, from the
/// maximum-likelihood covariance `sse / nobs` (statsmodels
/// `info_criteria`, Lütkepohl pp. 146-150).
fn information_criteria(
    sse: &[f64],
    shape: VarShape,
    order: usize,
    nobs: usize,
    df_resid: usize,
) -> Result<[f64; 4], SeriesError> {
    let n_series = shape.n_series;
    let mut sigma_u_mle = vec![0.0_f64; n_series * n_series];
    #[allow(
        clippy::cast_precision_loss,
        reason = "observation counts of an in-memory matrix are far below 2^53, so f64 is exact here"
    )]
    let observations = nobs as f64;
    for (index, &entry) in sse.iter().enumerate() {
        sigma_u_mle[index] = entry / observations;
    }
    let log_det = log_determinant(&sigma_u_mle, n_series)?;
    let free_params = order * n_series * n_series + n_series * (1 + shape.n_exog);
    #[allow(
        clippy::cast_precision_loss,
        reason = "parameter counts of an in-memory model are far below 2^53, so f64 is exact here"
    )]
    let free = free_params as f64;
    let df_model = n_series * order + 1 + shape.n_exog;
    #[allow(
        clippy::cast_precision_loss,
        reason = "degree counts of an in-memory model are far below 2^53, so f64 is exact here"
    )]
    let model_df = df_model as f64;
    #[allow(
        clippy::cast_precision_loss,
        reason = "residual degrees of freedom are far below 2^53, so f64 is exact here"
    )]
    let resid_df = df_resid as f64;
    #[allow(
        clippy::cast_precision_loss,
        reason = "equation counts of an in-memory model are far below 2^53, so f64 is exact here"
    )]
    let equations = n_series as f64;
    let aic = log_det + (2.0 / observations) * free;
    let bic = log_det + (observations.ln() / observations) * free;
    let hqic = log_det + (2.0 * observations.ln().ln() / observations) * free;
    let fpe = ((observations + model_df) / resid_df).powf(equations) * log_det.exp();
    for value in [aic, bic, hqic, fpe] {
        if !value.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
    }
    Ok([aic, bic, hqic, fpe])
}

/// Shared fit of the VAR(p) on target rows `start..n_obs`
/// (statsmodels `_estimate_var` with `offset = start - order`).
fn fit_at(
    endog: &[f64],
    exog: &[f64],
    shape: VarShape,
    order: usize,
    start: usize,
    operation: &'static str,
) -> Result<VarFit, SeriesError> {
    let parameters = shape.parameters(order)?;
    let rows = shape
        .n_obs
        .checked_sub(start)
        .ok_or(SeriesError::InsufficientObservations {
            observations: shape.n_obs,
            parameters,
        })?;
    if rows <= parameters {
        return Err(SeriesError::InsufficientObservations {
            observations: rows,
            parameters,
        });
    }
    // Householder QR dominates: `n_series` equations over
    // `rows x parameters`.
    let qr_work = work(shape.n_series)
        .checked_mul(work(rows))
        .and_then(|value| value.checked_mul(work(parameters).pow(2)))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    checked_work(operation, qr_work, MAX_QR_WORK)?;
    let design = build_design(endog, exog, shape, order, start)?;
    let (params, residuals) =
        fit_equations(&design, endog, shape.n_series, start, rows, parameters)?;
    let df_resid = rows - parameters;
    let sse = residual_sse(&residuals, shape.n_series, rows)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "residual degrees of freedom are far below 2^53, so f64 is exact here"
    )]
    let divisor = df_resid as f64;
    let sigma_u: Vec<f64> = sse.iter().map(|&entry| entry / divisor).collect();
    let [aic, bic, hqic, fpe] = information_criteria(&sse, shape, order, rows, df_resid)?;
    Ok(VarFit {
        n_series: shape.n_series,
        n_exog: shape.n_exog,
        order,
        params,
        residuals,
        sigma_u,
        aic,
        bic,
        hqic,
        fpe,
    })
}

/// Fit a VAR(p) with intercept and optional exogenous columns.
pub(crate) fn compute_var_fit(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    order: u32,
) -> Result<VarFit, SeriesError> {
    let shape = validate_var_inputs(endog, n_series, exog, n_exog)?;
    let order = require_order(order)?;
    let parameters = shape.parameters(order)?;
    let rows = shape
        .n_obs
        .checked_sub(order)
        .ok_or(SeriesError::InsufficientObservations {
            observations: shape.n_obs,
            parameters,
        })?;
    if rows <= parameters {
        return Err(SeriesError::InsufficientObservations {
            observations: rows,
            parameters,
        });
    }
    // Output entries from shape counts, before the fit allocates
    // anything: params + residuals + covariance + four criteria.
    let output_entries = parameters
        .checked_mul(shape.n_series)
        .and_then(|value| value.checked_add(rows.checked_mul(shape.n_series)?))
        .and_then(|value| value.checked_add(shape.n_series.checked_mul(shape.n_series)?))
        .and_then(|value| value.checked_add(4))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if output_entries > MAX_MULTISERIES_ENTRIES {
        return Err(SeriesError::TooManyEntries {
            count: work(output_entries),
            limit: MAX_MULTISERIES_ENTRIES,
        });
    }
    fit_at(endog, exog, shape, order, order, "var_fit_series")
}

/// Select the VAR order over `p = 1..=maxlags` by AIC/BIC/HQIC/FPE.
///
/// Every candidate is fitted on the same target window
/// `maxlags..n_obs` (statsmodels `select_order`'s `offset`), so the
/// criteria are comparable. statsmodels additionally considers
/// `p = 0` when a trend or exogenous term is present; this contract
/// starts at `1` because every fitted VAR here has order `>= 1`.
pub(crate) fn compute_var_select_order(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    maxlags: u32,
) -> Result<VarOrderSelection, SeriesError> {
    let shape = validate_var_inputs(endog, n_series, exog, n_exog)?;
    if maxlags == 0 {
        return Err(SeriesError::InvalidMaxOrder { max_order: 0 });
    }
    let max_order = count_to_usize(maxlags)?;
    let max_parameters = shape.parameters(max_order)?;
    let rows = shape
        .n_obs
        .checked_sub(max_order)
        .ok_or(SeriesError::InsufficientObservations {
            observations: shape.n_obs,
            parameters: max_parameters,
        })?;
    if rows <= max_parameters {
        return Err(SeriesError::InsufficientObservations {
            observations: rows,
            parameters: max_parameters,
        });
    }
    let mut total_work = 0_u128;
    for order in 1..=max_order {
        let parameters = shape.parameters(order)?;
        let qr = work(shape.n_series)
            .checked_mul(work(rows))
            .and_then(|value| value.checked_mul(work(parameters).pow(2)))
            .ok_or(SeriesError::ArithmeticOverflow)?;
        total_work = total_work
            .checked_add(qr)
            .ok_or(SeriesError::ArithmeticOverflow)?;
    }
    checked_work("var_select_order_series", total_work, MAX_QR_WORK)?;
    let output_entries = max_order
        .checked_mul(4)
        .and_then(|value| value.checked_add(4))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if output_entries > MAX_MULTISERIES_ENTRIES {
        return Err(SeriesError::TooManyEntries {
            count: work(output_entries),
            limit: MAX_MULTISERIES_ENTRIES,
        });
    }
    let mut criteria = Vec::with_capacity(max_order);
    for order in 1..=max_order {
        let fit = fit_at(
            endog,
            exog,
            shape,
            order,
            max_order,
            "var_select_order_series",
        )?;
        criteria.push([fit.aic, fit.bic, fit.hqic, fit.fpe]);
    }
    let mut selected = [0_usize; 4];
    for (criterion, slot) in selected.iter_mut().enumerate() {
        let mut best = 0_usize;
        for (index, row) in criteria.iter().enumerate() {
            if row[criterion] < criteria[best][criterion] {
                best = index;
            }
        }
        *slot = best + 1;
    }
    Ok(VarOrderSelection { criteria, selected })
}

/// The `order` coefficient matrices `A_1..A_p` (`p x k x k`, lag-major,
/// then response equation, then lagged series) extracted from the
/// regressor-major parameter matrix.
fn lag_coefficients(fit: &VarFit) -> Vec<f64> {
    let n_series = fit.n_series;
    let offset = 1 + fit.n_exog;
    let mut coefficients = vec![0.0_f64; fit.order * n_series * n_series];
    for lag in 1..=fit.order {
        for series in 0..n_series {
            let regressor = offset + (lag - 1) * n_series + series;
            for equation in 0..n_series {
                coefficients[((lag - 1) * n_series + equation) * n_series + series] =
                    fit.params[regressor * n_series + equation];
            }
        }
    }
    coefficients
}

/// Multi-step forecasts from the last `order` observed rows
/// (statsmodels `forecast`): each step adds the intercept, the future
/// exogenous row and `A_i` times the previous observations/forecasts.
/// Multi-step VAR forecast (flat horizon-major, series-minor).
///
/// # Errors
///
/// Returns an error for invalid inputs, insufficient observations, or
/// non-finite results.
pub(crate) fn compute_var_forecast(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    order: u32,
    steps: u32,
    exog_future: &[f64],
) -> Result<Vec<f64>, SeriesError> {
    let shape = validate_var_inputs(endog, n_series, exog, n_exog)?;
    let order = require_order(order)?;
    if steps == 0 {
        return Err(SeriesError::InvalidHorizon { horizon: 0 });
    }
    let steps = count_to_usize(steps)?;
    let parameters = shape.parameters(order)?;
    let rows = shape
        .n_obs
        .checked_sub(order)
        .ok_or(SeriesError::InsufficientObservations {
            observations: shape.n_obs,
            parameters,
        })?;
    if rows <= parameters {
        return Err(SeriesError::InsufficientObservations {
            observations: rows,
            parameters,
        });
    }
    let horizon_entries = steps
        .checked_mul(shape.n_series)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if horizon_entries > MAX_FORECAST_POINTS {
        return Err(SeriesError::TooManyForecasts {
            horizon: u32::try_from(steps).unwrap_or(u32::MAX),
            limit: MAX_FORECAST_POINTS / shape.n_series.max(1),
        });
    }
    validate_future_exog(exog_future, steps, n_exog)?;
    let prediction_work = work(steps)
        .checked_mul(work(shape.n_series))
        .and_then(|value| {
            value.checked_mul(1 + work(shape.n_exog) + work(order) * work(shape.n_series))
        })
        .ok_or(SeriesError::ArithmeticOverflow)?;
    checked_work("var_forecast_series", prediction_work, MAX_VAR_VISITS)?;
    let fit = fit_at(endog, exog, shape, order, order, "var_forecast_series")?;
    let coefficients = lag_coefficients(&fit);
    let n_series = shape.n_series;
    let mut forecasts = vec![0.0_f64; steps * n_series];
    for step in 0..steps {
        for equation in 0..n_series {
            let mut value = fit.params[equation];
            for column in 0..shape.n_exog {
                value += exog_future[step * shape.n_exog + column]
                    * fit.params[(1 + column) * n_series + equation];
            }
            for lag in 1..=order {
                for series in 0..n_series {
                    let prior = if step < lag {
                        // Still an observation: y[h-i-1] in statsmodels
                        // is row `n_obs + step - lag` of the flat input.
                        endog[(shape.n_obs + step - lag) * n_series + series]
                    } else {
                        forecasts[(step - lag) * n_series + series]
                    };
                    value +=
                        coefficients[((lag - 1) * n_series + equation) * n_series + series] * prior;
                }
            }
            if !value.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            forecasts[step * n_series + equation] = value;
        }
    }
    Ok(forecasts)
}

/// Orthogonalised impulse responses and the forecast-error variance
/// decomposition over `periods` horizons (statsmodels `irf`/`fevd`).
///
/// The MA representation is `Phi_0 = I`,
/// `Phi_h = sum_{j=1..min(h,p)} Phi_{h-j} A_j`; orthogonalised
/// responses right-multiply by the lower Cholesky factor `P` of
/// `sigma_u` (`sigma_u = P P'`), so shock `j` is the `j`-th column of
/// `P` in the current variable order (no reordering).
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive VAR IRF/FEVD pipeline: validation, MA recursion, orthogonalisation, forecast-error covariance and normalisation; splitting it would thread the same buffers through helpers for no reuse"
)]
pub(crate) fn compute_var_irf_fevd(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    order: u32,
    periods: u32,
) -> Result<VarIrfs, SeriesError> {
    let shape = validate_var_inputs(endog, n_series, exog, n_exog)?;
    let order = require_order(order)?;
    if periods == 0 {
        return Err(SeriesError::InvalidPeriods { periods: 0 });
    }
    let periods = count_to_usize(periods)?;
    let parameters = shape.parameters(order)?;
    let rows = shape
        .n_obs
        .checked_sub(order)
        .ok_or(SeriesError::InsufficientObservations {
            observations: shape.n_obs,
            parameters,
        })?;
    if rows <= parameters {
        return Err(SeriesError::InsufficientObservations {
            observations: rows,
            parameters,
        });
    }
    let n_series = shape.n_series;
    // Matrix multiply-add terms: the MA recursion (`sum_h min(h, p)`
    // products of k x k matrices), the orthogonalisation, and the two
    // k x k products per horizon in the forecast-error covariance
    // (`Phi_h sigma_u` and `scaled Phi_h'`), plus the FEVD squares.
    // The MA step count is the closed form of
    // `sum_{h=1..periods} min(h, order)`, so a huge `periods` is
    // rejected by the budget without looping over it.
    let periods_count = work(periods);
    let order_count = work(order);
    let ma_steps = if periods <= order {
        periods_count * (periods_count + 1) / 2
    } else {
        order_count * (order_count + 1) / 2 + order_count * (periods_count - order_count)
    };
    let cube = work(n_series).pow(3);
    let square = work(n_series).pow(2);
    let periods_plus_one = periods
        .checked_add(1)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let ma_work = ma_steps
        .checked_mul(cube)
        .and_then(|value| value.checked_add(work(periods_plus_one).checked_mul(cube)?))
        .and_then(|value| value.checked_add(work(periods).checked_mul(cube)?))
        .and_then(|value| value.checked_add(work(periods).checked_mul(cube)?))
        .and_then(|value| value.checked_add(work(periods).checked_mul(square)?))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    checked_work("var_irf_fevd_series", ma_work, MAX_VAR_VISITS)?;
    let block = n_series
        .checked_mul(n_series)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let output_entries = periods_plus_one
        .checked_mul(block)
        .and_then(|value| value.checked_add(periods.checked_mul(block)?))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if output_entries > MAX_MULTISERIES_ENTRIES {
        return Err(SeriesError::TooManyEntries {
            count: work(output_entries),
            limit: MAX_MULTISERIES_ENTRIES,
        });
    }
    let fit = fit_at(endog, exog, shape, order, order, "var_irf_fevd_series")?;
    let coefficients = lag_coefficients(&fit);
    let factor = cholesky_lower(&fit.sigma_u, n_series)?;
    // MA coefficients Phi_0..Phi_periods (not yet orthogonalised).
    let mut phi = vec![0.0_f64; (periods + 1) * n_series * n_series];
    for index in 0..n_series {
        phi[index * n_series + index] = 1.0;
    }
    for horizon in 1..=periods {
        for lag in 1..=horizon.min(order) {
            let earlier = horizon - lag;
            for response in 0..n_series {
                for shock in 0..n_series {
                    let slot = horizon * n_series * n_series + response * n_series + shock;
                    let mut sum = phi[slot];
                    for inner in 0..n_series {
                        sum += phi[earlier * n_series * n_series + response * n_series + inner]
                            * coefficients[((lag - 1) * n_series + inner) * n_series + shock];
                    }
                    phi[slot] = sum;
                }
            }
        }
        for entry in &phi[horizon * n_series * n_series..(horizon + 1) * n_series * n_series] {
            if !entry.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
        }
    }
    let mut irfs = vec![0.0_f64; (periods + 1) * n_series * n_series];
    for horizon in 0..=periods {
        for response in 0..n_series {
            for shock in 0..n_series {
                let mut sum = 0.0_f64;
                for inner in 0..n_series {
                    sum += phi[horizon * n_series * n_series + response * n_series + inner]
                        * factor[inner * n_series + shock];
                }
                if !sum.is_finite() {
                    return Err(SeriesError::NonFiniteResult);
                }
                irfs[horizon * n_series * n_series + response * n_series + shock] = sum;
            }
        }
    }
    // MSE(h) diagonal from Phi_h sigma_u Phi_h' (statsmodels
    // `forecast_cov`), accumulated horizon by horizon.
    let mut mse = vec![0.0_f64; periods * n_series];
    let mut covariance = vec![0.0_f64; n_series * n_series];
    let mut scaled = vec![0.0_f64; n_series * n_series];
    for horizon in 0..periods {
        // scaled = Phi_h sigma_u
        for left in 0..n_series {
            for right in 0..n_series {
                let mut sum = 0.0_f64;
                for inner in 0..n_series {
                    sum += phi[horizon * n_series * n_series + left * n_series + inner]
                        * fit.sigma_u[inner * n_series + right];
                }
                scaled[left * n_series + right] = sum;
            }
        }
        // covariance += scaled Phi_h'
        for left in 0..n_series {
            for right in 0..n_series {
                let mut sum = 0.0_f64;
                for inner in 0..n_series {
                    sum += scaled[left * n_series + inner]
                        * phi[horizon * n_series * n_series + right * n_series + inner];
                }
                covariance[left * n_series + right] += sum;
            }
        }
        for equation in 0..n_series {
            let value = covariance[equation * n_series + equation];
            if !value.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            mse[horizon * n_series + equation] = value;
        }
    }
    let mut cumulative = vec![0.0_f64; n_series * n_series];
    let mut fevd = vec![0.0_f64; n_series * periods * n_series];
    for horizon in 0..periods {
        for response in 0..n_series {
            for shock in 0..n_series {
                let squared = irfs[horizon * n_series * n_series + response * n_series + shock];
                cumulative[response * n_series + shock] += squared * squared;
            }
        }
        for response in 0..n_series {
            let total = mse[horizon * n_series + response];
            if total <= 0.0 {
                return Err(SeriesError::SingularResidualCovariance);
            }
            for shock in 0..n_series {
                let fraction = cumulative[response * n_series + shock] / total;
                if !fraction.is_finite() {
                    return Err(SeriesError::NonFiniteResult);
                }
                fevd[(response * periods + horizon) * n_series + shock] = fraction;
            }
        }
    }
    Ok(VarIrfs { irfs, fevd })
}

#[allow(clippy::too_many_arguments, clippy::missing_errors_doc)]
pub fn compute_var_forecast_flat(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    order: u32,
    steps: u32,
    exog_future: &[f64],
) -> Result<Vec<f64>, String> {
    compute_var_forecast(endog, n_series, exog, n_exog, order, steps, exog_future)
        .map_err(|e| e.boundary_message())
}
