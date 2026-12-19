//! Vector error-correction model (VECM) fitting and forecasting over a
//! flat multi-column matrix (contract §10.19): the two-step
//! reduced-rank maximum-likelihood estimator of statsmodels
//! `tsa.vector_ar.vecm.VECM`, its documented normalisation, and the
//! level forecast recursion of `VECMResults`.
//!
//! The layout, validation order, deterministic-term mapping and work
//! budget are documented on the `vecm_fit_series` / `vecm_forecast_series`
//! exports in `src/ffi.rs` and in `docs/data-contract.md` §10.19. Every
//! numerical step mirrors statsmodels 0.15.0: the auxiliary OLS of the
//! differenced series and the lagged levels (stacked with any
//! cointegration-relation deterministic terms) on the short-run
//! regressors, the residual moment matrices, the generalized
//! eigenproblem for the cointegration vectors, the `beta[:r]^-1`
//! normalisation, then `alpha` by OLS given `beta`. The crate's
//! finite-or-error policy replaces statsmodels' `LinAlgError` / NaN
//! fallbacks (singular designs, non-positive-definite moment matrices,
//! a singular normalisation block) with catchable errors.

use crate::error::SeriesError;
use crate::johansen::generalized_eigen_vectors;
use crate::limits::{
    MAX_DESIGN_ENTRIES, MAX_FORECAST_POINTS, MAX_MULTISERIES_ENTRIES, MAX_QR_WORK, MAX_VAR_VISITS,
    MAX_VECM_VISITS,
};
use crate::stats::least_squares_qr;
use crate::validation::{
    checked_work, finite_checked, parse_vecm_deterministic, validate_exog_matrix,
    validate_future_exog, VecmDeterministic,
};
use crate::var::log_determinant;

/// Validated shape of a flat multi-column VECM input.
#[derive(Clone, Copy)]
struct VecmShape {
    /// Number of endogenous series (columns of the flat matrix).
    n_series: usize,
    /// Number of observations (rows of the flat matrix).
    n_obs: usize,
    /// Number of caller-supplied exogenous columns.
    n_exog: usize,
}

/// Row layout of the VECM after the presample is dropped.
#[derive(Clone, Copy)]
struct VecmLayout {
    /// Number of lagged differences (`k_ar_diff`, statsmodels' name).
    k_ar_diff: usize,
    /// Lags in levels, `k_ar = k_ar_diff + 1`.
    n_lags: usize,
    /// Estimation rows `T = n_obs - k_ar`.
    n_rows: usize,
    /// Short-run regressor columns:
    /// `k_ar_diff * n_series + deterministic outside + n_exog`.
    n_short_run: usize,
}

/// A fitted VECM in statsmodels' `VECMResults` layout plus the
/// contracted information criteria.
#[derive(Debug)]
pub(crate) struct VecmFit {
    /// Cointegration matrix, `n_series x coint_rank`, normalised so its
    /// first `coint_rank` rows are the identity (statsmodels `beta`).
    pub beta: Vec<f64>,
    /// Deterministic coefficients inside the cointegration relation,
    /// `n_inside x coint_rank` (statsmodels `det_coef_coint`).
    pub det_coef_coint: Vec<f64>,
    /// Loading matrix, `n_series x coint_rank` (statsmodels `alpha`).
    pub alpha: Vec<f64>,
    /// Short-run matrices `Gamma_1..Gamma_{k_ar_diff}` flattened
    /// equation-major, `n_series x (n_series * k_ar_diff)`
    /// (statsmodels `gamma`).
    pub gamma: Vec<f64>,
    /// Deterministic coefficients outside the cointegration relation,
    /// `n_series x n_outside` (statsmodels `det_coef`).
    pub det_coef: Vec<f64>,
    /// Exogenous coefficients, `n_series x n_exog`
    /// (statsmodels `exog_coefs`).
    pub exog_coefs: Vec<f64>,
    /// Maximum-likelihood residual covariance (divisor `T`).
    pub sigma_u: Vec<f64>,
    /// Akaike information criterion.
    pub aic: f64,
    /// Bayesian (Schwarz) information criterion.
    pub bic: f64,
    /// Hannan-Quinn information criterion.
    pub hqic: f64,
}

impl VecmFit {
    /// Flatten into the documented export layout: `[beta,
    /// det_coef_coint, alpha, gamma, det_coef, exog_coefs, sigma_u,
    /// aic, bic, hqic]`.
    pub(crate) fn into_flat(self) -> Vec<f64> {
        let mut output = Vec::with_capacity(
            self.beta.len()
                + self.det_coef_coint.len()
                + self.alpha.len()
                + self.gamma.len()
                + self.det_coef.len()
                + self.exog_coefs.len()
                + self.sigma_u.len()
                + 3,
        );
        output.extend(self.beta);
        output.extend(self.det_coef_coint);
        output.extend(self.alpha);
        output.extend(self.gamma);
        output.extend(self.det_coef);
        output.extend(self.exog_coefs);
        output.extend(self.sigma_u);
        output.extend([self.aic, self.bic, self.hqic]);
        output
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

/// Convert a validated in-memory count to `f64`.
#[allow(
    clippy::cast_precision_loss,
    reason = "counts of an in-memory matrix are far below 2^53, so f64 is exact here"
)]
const fn count_as_f64(value: usize) -> f64 {
    value as f64
}

/// Validate the flat multi-column inputs shared by both VECM exports.
///
/// Order (documented per export): series count, non-empty matrix,
/// column count dividing the flat length, finite endogenous entries,
/// exogenous matrix shape/finiteness, deterministic-term string, and the
/// cointegration rank domain `0..=n_series`.
fn validate_vecm_inputs(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    coint_rank: u32,
    deterministic: &str,
) -> Result<(VecmShape, VecmDeterministic), SeriesError> {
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
    let deterministic = parse_vecm_deterministic(deterministic)?;
    let series = u32::try_from(n_series).unwrap_or(u32::MAX);
    if coint_rank > series {
        return Err(SeriesError::InvalidCointRank {
            rank: coint_rank,
            n_series: series,
        });
    }
    Ok((
        VecmShape {
            n_series,
            n_obs,
            n_exog,
        },
        deterministic,
    ))
}

/// Resolve the row layout and enforce observation sufficiency.
///
/// The arithmetic is done in `u64` first so a huge `k_ar_diff` gives the
/// same `INSUFFICIENT_OBSERVATIONS` error on 32-bit wasm and 64-bit
/// native (instead of overflowing `usize`). `T = n_obs - k_ar` must
/// exceed the short-run regressor count (at least one residual degree of
/// freedom), exactly the Johansen auxiliary-regression domain.
fn vecm_layout(
    shape: VecmShape,
    deterministic: VecmDeterministic,
    k_ar_diff: u32,
) -> Result<VecmLayout, SeriesError> {
    let lag_order = u64::from(k_ar_diff);
    let observations64 = u64::try_from(shape.n_obs).unwrap_or(u64::MAX);
    let series64 = u64::try_from(shape.n_series).unwrap_or(u64::MAX);
    let exog64 = u64::try_from(shape.n_exog).unwrap_or(u64::MAX);
    let outside64 = u64::try_from(deterministic.outside_columns()).unwrap_or(u64::MAX);
    let parameters64 = series64
        .saturating_mul(lag_order)
        .saturating_add(outside64)
        .saturating_add(exog64);
    let rows64 = observations64.saturating_sub(lag_order.saturating_add(1));
    if rows64 == 0 || rows64 <= parameters64 {
        return Err(SeriesError::InsufficientObservations {
            observations: usize::try_from(rows64).unwrap_or(usize::MAX),
            parameters: usize::try_from(parameters64).unwrap_or(usize::MAX),
        });
    }
    let k_ar_diff = usize::try_from(lag_order).unwrap_or(usize::MAX);
    let n_lags = k_ar_diff
        .checked_add(1)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let n_rows = usize::try_from(rows64).unwrap_or(usize::MAX);
    let lag_columns = shape
        .n_series
        .checked_mul(k_ar_diff)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let n_short_run = lag_columns
        .checked_add(deterministic.outside_columns())
        .and_then(|value| value.checked_add(shape.n_exog))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    Ok(VecmLayout {
        k_ar_diff,
        n_lags,
        n_rows,
        n_short_run,
    })
}

/// Cross product `left' right` for row-major `rows x left_cols` and
/// `rows x right_cols` matrices, checked finite.
fn cross_product(
    left: &[f64],
    right: &[f64],
    rows: usize,
    left_cols: usize,
    right_cols: usize,
) -> Result<Vec<f64>, SeriesError> {
    let mut product = vec![0.0_f64; left_cols * right_cols];
    for row in 0..rows {
        for left_index in 0..left_cols {
            let left_value = left[row * left_cols + left_index];
            for right_index in 0..right_cols {
                let slot = &mut product[left_index * right_cols + right_index];
                *slot += left_value * right[row * right_cols + right_index];
                if !slot.is_finite() {
                    return Err(SeriesError::NonFiniteResult);
                }
            }
        }
    }
    Ok(product)
}

/// Residuals of every column of `targets` (`rows x target_columns`) on
/// the shared `rows x parameters` design by Householder QR, one
/// factorisation per target column. An empty design returns the targets
/// unchanged (nothing to project out).
fn residualise_targets(
    design: &[f64],
    rows: usize,
    parameters: usize,
    targets: &[f64],
    target_columns: usize,
) -> Result<Vec<f64>, SeriesError> {
    if parameters == 0 {
        return Ok(targets.to_vec());
    }
    let stride = parameters + 1;
    let mut residuals = vec![0.0_f64; rows * target_columns];
    let mut augmented = vec![0.0_f64; rows * stride];
    for column in 0..target_columns {
        for row in 0..rows {
            augmented[row * stride..row * stride + parameters]
                .copy_from_slice(&design[row * parameters..(row + 1) * parameters]);
            augmented[row * stride + parameters] = targets[row * target_columns + column];
        }
        let (beta, _, _) = least_squares_qr(&mut augmented, rows, parameters, false)?;
        for row in 0..rows {
            let mut fitted = 0.0_f64;
            for regressor in 0..parameters {
                fitted += design[row * parameters + regressor] * beta[regressor];
            }
            residuals[row * target_columns + column] =
                finite_checked(targets[row * target_columns + column] - fitted)?;
        }
    }
    Ok(residuals)
}

/// Equation-wise least-squares coefficients of `targets`
/// (`rows x n_series`) on the shared `rows x parameters` design.
/// Returns the `n_series x parameters` coefficient matrix row-major
/// (statsmodels' `gamma` layout). An empty design has no coefficients.
fn fit_equations(
    design: &[f64],
    rows: usize,
    parameters: usize,
    targets: &[f64],
    n_series: usize,
) -> Result<Vec<f64>, SeriesError> {
    if parameters == 0 {
        return Ok(Vec::new());
    }
    let stride = parameters + 1;
    let mut coefficients = vec![0.0_f64; n_series * parameters];
    let mut augmented = vec![0.0_f64; rows * stride];
    for equation in 0..n_series {
        for row in 0..rows {
            augmented[row * stride..row * stride + parameters]
                .copy_from_slice(&design[row * parameters..(row + 1) * parameters]);
            augmented[row * stride + parameters] = targets[row * n_series + equation];
        }
        let (beta, _, _) = least_squares_qr(&mut augmented, rows, parameters, false)?;
        coefficients[equation * parameters..(equation + 1) * parameters].copy_from_slice(&beta);
    }
    Ok(coefficients)
}

/// Dense inverse by Gauss-Jordan elimination with partial pivoting.
/// A zero pivot column means the matrix is singular (`SINGULAR_DESIGN`);
/// statsmodels raises `LinAlgError` there.
fn invert_matrix(matrix: &[f64], size: usize) -> Result<Vec<f64>, SeriesError> {
    let stride = 2 * size;
    let mut augmented = vec![0.0_f64; size * stride];
    for row in 0..size {
        for column in 0..size {
            augmented[row * stride + column] = matrix[row * size + column];
        }
        augmented[row * stride + size + row] = 1.0;
    }
    for pivot in 0..size {
        let mut best = pivot;
        for row in pivot + 1..size {
            if augmented[row * stride + pivot].abs() > augmented[best * stride + pivot].abs() {
                best = row;
            }
        }
        if augmented[best * stride + pivot] == 0.0 {
            return Err(SeriesError::SingularDesign);
        }
        if best != pivot {
            for column in 0..stride {
                augmented.swap(pivot * stride + column, best * stride + column);
            }
        }
        let pivot_value = augmented[pivot * stride + pivot];
        for column in 0..stride {
            augmented[pivot * stride + column] =
                finite_checked(augmented[pivot * stride + column] / pivot_value)?;
        }
        for row in 0..size {
            if row == pivot {
                continue;
            }
            let factor = augmented[row * stride + pivot];
            if factor == 0.0 {
                continue;
            }
            for column in 0..stride {
                augmented[row * stride + column] = finite_checked(
                    augmented[row * stride + column] - factor * augmented[pivot * stride + column],
                )?;
            }
        }
    }
    let mut inverse = vec![0.0_f64; size * size];
    for row in 0..size {
        for column in 0..size {
            inverse[row * size + column] = augmented[row * stride + size + column];
        }
    }
    Ok(inverse)
}

/// Check the VECM's deterministic work budget and augmented-design cap
/// from shape counts, before any matrix is allocated.
///
/// This is the documented order of contract §10.19: the total
/// `MAX_VECM_VISITS` budget first, then the aggregate QR term against
/// `MAX_QR_WORK`, then the shared design against `MAX_DESIGN_ENTRIES`.
/// `vecm_fit_series` checks its flat-output cap after these.
fn check_fit_work(
    shape: VecmShape,
    deterministic: VecmDeterministic,
    layout: VecmLayout,
    rank: usize,
    operation: &'static str,
) -> Result<(), SeriesError> {
    let n_series = shape.n_series;
    let n_rows = layout.n_rows;
    let k_ar_diff = layout.k_ar_diff;
    let n_short_run = layout.n_short_run;
    let n_inside = deterministic.inside_columns();
    let coint_columns = n_series
        .checked_add(n_inside)
        .ok_or(SeriesError::ArithmeticOverflow)?;

    // Deterministic work: the data/lag layout, the (2*K + d + K)
    // augmented QR factorisations of the T x (q+1) design (two target
    // blocks, then the K short-run equations), the residual moment
    // products, the eigen/normalisation sweeps, and the
    // alpha/short-run/sigma products.
    let qr_parameters = n_short_run
        .checked_add(1)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let qr_targets = coint_columns
        .checked_add(n_series)
        .and_then(|value| value.checked_add(n_series))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let qr_work = work(qr_targets)
        .checked_mul(work(n_rows))
        .and_then(|value| value.checked_mul(work(qr_parameters).pow(2)))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let moment_columns = n_series
        .checked_mul(n_series)
        .and_then(|value| value.checked_add(n_series.checked_mul(coint_columns)?))
        .and_then(|value| value.checked_add(coint_columns.checked_mul(coint_columns)?))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let moment_work = work(n_rows)
        .checked_mul(work(moment_columns))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let layout_work = work(n_rows)
        .checked_mul(work(n_series))
        .and_then(|value| value.checked_mul(work(k_ar_diff + 1)))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let eigen_work = work(coint_columns)
        .pow(3)
        .checked_mul(128)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let normalise_work = work(rank)
        .pow(3)
        .checked_mul(4)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let total_work = layout_work
        .checked_add(qr_work)
        .and_then(|value| value.checked_add(moment_work))
        .and_then(|value| value.checked_add(eigen_work))
        .and_then(|value| value.checked_add(normalise_work))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    checked_work(operation, total_work, MAX_VECM_VISITS)?;
    checked_work(operation, qr_work, MAX_QR_WORK)?;
    let design_entries = n_rows
        .checked_mul(qr_parameters)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if design_entries > MAX_DESIGN_ENTRIES {
        return Err(SeriesError::DesignTooLarge {
            entries: work(design_entries),
            limit: MAX_DESIGN_ENTRIES,
        });
    }
    Ok(())
}

/// Entries in the flat `vecm_fit_series` output from shape counts:
/// `K*q + (2K + d)*r + K^2 + 3` (`beta`/`det_coef_coint`/`alpha`, gamma,
/// deterministic/exogenous coefficients, `sigma_u`, three criteria).
pub(crate) fn fit_output_entries(
    n_series: usize,
    n_short_run: usize,
    n_inside: usize,
    rank: usize,
) -> Result<usize, SeriesError> {
    n_series
        .checked_mul(n_short_run)
        .and_then(|value| {
            value.checked_add(
                n_series
                    .checked_mul(2)?
                    .checked_add(n_inside)?
                    .checked_mul(rank)?,
            )
        })
        .and_then(|value| value.checked_add(n_series.checked_mul(n_series)?))
        .and_then(|value| value.checked_add(3))
        .ok_or(SeriesError::ArithmeticOverflow)
}

/// Reject a flat fit output above `MAX_MULTISERIES_ENTRIES`.
pub(crate) fn check_output_cap(output_entries: usize) -> Result<(), SeriesError> {
    if output_entries > MAX_MULTISERIES_ENTRIES {
        return Err(SeriesError::TooManyEntries {
            count: work(output_entries),
            limit: MAX_MULTISERIES_ENTRIES,
        });
    }
    Ok(())
}

/// Fit the VECM after validation, budgeting and layout.
///
/// The estimator follows statsmodels `VECM._estimate_vecm_ml`:
/// residualise `delta_y` and `y_lag1` on `delta_x`, form
/// `S00/S01/S11`, solve the generalized eigenproblem for the
/// cointegration vectors, normalise `beta` so its first `r` rows are the
/// identity, and regress `delta_y` on `[beta' y_lag1, delta_x]` for
/// `alpha` and the short-run coefficients. `sigma_u` is the
/// maximum-likelihood residual covariance.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive VECM pipeline: residualisation, moment matrices, eigenproblem, normalisation, alpha/gamma/sigma OLS and criteria; splitting it would thread the same buffers through helpers for no reuse"
)]
#[allow(
    clippy::similar_names,
    reason = "the moment matrices are the standard S00/S01/S10/S11 from Lütkepohl, kept verbatim so the statsmodels parity is checkable"
)]
fn fit_prepared(
    endog: &[f64],
    exog: &[f64],
    shape: VecmShape,
    deterministic: VecmDeterministic,
    layout: VecmLayout,
    coint_rank: usize,
) -> Result<VecmFit, SeriesError> {
    let n_series = shape.n_series;
    let n_exog = shape.n_exog;
    let n_rows = layout.n_rows;
    let n_lags = layout.n_lags;
    let k_ar_diff = layout.k_ar_diff;
    let n_short_run = layout.n_short_run;
    let n_inside = deterministic.inside_columns();
    let n_outside = deterministic.outside_columns();
    let rank = coint_rank;
    let lag_columns = n_series * k_ar_diff;
    let coint_columns = n_series + n_inside;

    // The two target matrices and the shared short-run design, aligned on
    // rows t = k_ar..n_obs-1 (statsmodels `_endog_matrices`).
    let mut delta_y = vec![0.0_f64; n_rows * n_series];
    let mut y_lag1 = vec![0.0_f64; n_rows * coint_columns];
    let mut design = vec![0.0_f64; n_rows * n_short_run];
    for row in 0..n_rows {
        let time = n_lags + row;
        for series in 0..n_series {
            delta_y[row * n_series + series] = finite_checked(
                endog[time * n_series + series] - endog[(time - 1) * n_series + series],
            )?;
            y_lag1[row * coint_columns + series] = endog[(time - 1) * n_series + series];
        }
        let mut inside = n_series;
        if deterministic.constant_inside {
            y_lag1[row * coint_columns + inside] = 1.0;
            inside += 1;
        }
        if deterministic.trend_inside {
            y_lag1[row * coint_columns + inside] = count_as_f64(n_lags + row);
        }
        let mut column = 0;
        for lag in 1..=k_ar_diff {
            for series in 0..n_series {
                design[row * n_short_run + column] = finite_checked(
                    endog[(time - lag) * n_series + series]
                        - endog[(time - lag - 1) * n_series + series],
                )?;
                column += 1;
            }
        }
        if deterministic.constant_outside {
            design[row * n_short_run + column] = 1.0;
            column += 1;
        }
        if deterministic.trend_outside {
            design[row * n_short_run + column] = count_as_f64(n_lags + 1 + row);
            column += 1;
        }
        for exogenous in 0..n_exog {
            design[row * n_short_run + column + exogenous] = exog[time * n_exog + exogenous];
        }
    }

    // Residual moment matrices with divisor T (statsmodels `_sij`).
    let r0 = residualise_targets(&design, n_rows, n_short_run, &delta_y, n_series)?;
    let r1 = residualise_targets(&design, n_rows, n_short_run, &y_lag1, coint_columns)?;
    let mut s00 = cross_product(&r0, &r0, n_rows, n_series, n_series)?;
    let mut s01 = cross_product(&r0, &r1, n_rows, n_series, coint_columns)?;
    let mut s11 = cross_product(&r1, &r1, n_rows, coint_columns, coint_columns)?;
    let divisor = count_as_f64(n_rows);
    for entry in s00.iter_mut().chain(s01.iter_mut()).chain(s11.iter_mut()) {
        *entry = finite_checked(*entry / divisor)?;
    }
    let mut s10 = vec![0.0_f64; coint_columns * n_series];
    for left in 0..n_series {
        for right in 0..coint_columns {
            s10[right * n_series + left] = s01[left * coint_columns + right];
        }
    }

    // Generalized eigenproblem; the first `rank` eigenvectors span the
    // cointegration space (statsmodels' `v[:, :coint_rank]`).
    let (_, eigenvectors) = generalized_eigen_vectors(&s11, coint_columns, &s10, &s00, n_series)?;

    let mut beta = Vec::new();
    let mut det_coef_coint = Vec::new();
    let mut alpha = Vec::new();
    let mut beta_full = Vec::new();
    if rank > 0 {
        let mut beta_tilde = vec![0.0_f64; coint_columns * rank];
        for row in 0..coint_columns {
            for relation in 0..rank {
                beta_tilde[row * rank + relation] = eigenvectors[row * coint_columns + relation];
            }
        }
        // Normalise so the first `rank` rows form the identity
        // (statsmodels `beta_tilde @ inv(beta_tilde[:r])`).
        let mut top = vec![0.0_f64; rank * rank];
        for row in 0..rank {
            for relation in 0..rank {
                top[row * rank + relation] = beta_tilde[row * rank + relation];
            }
        }
        let top_inverse = invert_matrix(&top, rank)?;
        beta_full = vec![0.0_f64; coint_columns * rank];
        for row in 0..coint_columns {
            for relation in 0..rank {
                let mut sum = 0.0_f64;
                for inner in 0..rank {
                    sum += beta_tilde[row * rank + inner] * top_inverse[inner * rank + relation];
                }
                beta_full[row * rank + relation] = finite_checked(sum)?;
            }
        }
        beta = vec![0.0_f64; n_series * rank];
        det_coef_coint = vec![0.0_f64; n_inside * rank];
        for row in 0..n_series {
            beta[row * rank..(row + 1) * rank]
                .copy_from_slice(&beta_full[row * rank..(row + 1) * rank]);
        }
        for row in 0..n_inside {
            det_coef_coint[row * rank..(row + 1) * rank]
                .copy_from_slice(&beta_full[(n_series + row) * rank..(n_series + row + 1) * rank]);
        }
        // alpha = S01 beta (beta' S11 beta)^-1.
        let mut s11_beta = vec![0.0_f64; coint_columns * rank];
        for row in 0..coint_columns {
            for relation in 0..rank {
                let mut sum = 0.0_f64;
                for inner in 0..coint_columns {
                    sum += s11[row * coint_columns + inner] * beta_full[inner * rank + relation];
                }
                s11_beta[row * rank + relation] = finite_checked(sum)?;
            }
        }
        let mut moment = vec![0.0_f64; rank * rank];
        for left in 0..rank {
            for right in 0..rank {
                let mut sum = 0.0_f64;
                for inner in 0..coint_columns {
                    sum += beta_full[inner * rank + left] * s11_beta[inner * rank + right];
                }
                moment[left * rank + right] = finite_checked(sum)?;
            }
        }
        let moment_inverse = invert_matrix(&moment, rank)?;
        let mut s01_beta = vec![0.0_f64; n_series * rank];
        for row in 0..n_series {
            for relation in 0..rank {
                let mut sum = 0.0_f64;
                for inner in 0..coint_columns {
                    sum += s01[row * coint_columns + inner] * beta_full[inner * rank + relation];
                }
                s01_beta[row * rank + relation] = finite_checked(sum)?;
            }
        }
        alpha = vec![0.0_f64; n_series * rank];
        for row in 0..n_series {
            for relation in 0..rank {
                let mut sum = 0.0_f64;
                for inner in 0..rank {
                    sum += s01_beta[row * rank + inner] * moment_inverse[inner * rank + relation];
                }
                alpha[row * rank + relation] = finite_checked(sum)?;
            }
        }
    }

    // OLS of delta_y - alpha beta' y_lag1 on delta_x: the short-run
    // Gamma matrices and the deterministic/exogenous coefficients.
    let mut short_target = vec![0.0_f64; n_rows * n_series];
    for row in 0..n_rows {
        for equation in 0..n_series {
            let mut value = delta_y[row * n_series + equation];
            for relation in 0..rank {
                let mut loading = 0.0_f64;
                for inner in 0..coint_columns {
                    loading +=
                        beta_full[inner * rank + relation] * y_lag1[row * coint_columns + inner];
                }
                value -= alpha[equation * rank + relation] * loading;
            }
            short_target[row * n_series + equation] = finite_checked(value)?;
        }
    }
    let all_coefficients = fit_equations(&design, n_rows, n_short_run, &short_target, n_series)?;
    let mut gamma = vec![0.0_f64; n_series * lag_columns];
    let mut det_coef = vec![0.0_f64; n_series * n_outside];
    let mut exog_coefs = vec![0.0_f64; n_series * n_exog];
    for equation in 0..n_series {
        let base = equation * n_short_run;
        gamma[equation * lag_columns..(equation + 1) * lag_columns]
            .copy_from_slice(&all_coefficients[base..base + lag_columns]);
        det_coef[equation * n_outside..(equation + 1) * n_outside]
            .copy_from_slice(&all_coefficients[base + lag_columns..base + lag_columns + n_outside]);
        exog_coefs[equation * n_exog..(equation + 1) * n_exog]
            .copy_from_slice(&all_coefficients[base + lag_columns + n_outside..base + n_short_run]);
    }

    // Maximum-likelihood residual covariance (divisor T).
    let mut residuals = vec![0.0_f64; n_rows * n_series];
    for row in 0..n_rows {
        for equation in 0..n_series {
            let mut value = delta_y[row * n_series + equation];
            for relation in 0..rank {
                let mut loading = 0.0_f64;
                for inner in 0..coint_columns {
                    loading +=
                        beta_full[inner * rank + relation] * y_lag1[row * coint_columns + inner];
                }
                value -= alpha[equation * rank + relation] * loading;
            }
            for regressor in 0..n_short_run {
                value -= all_coefficients[equation * n_short_run + regressor]
                    * design[row * n_short_run + regressor];
            }
            residuals[row * n_series + equation] = finite_checked(value)?;
        }
    }
    let mut sigma_u = cross_product(&residuals, &residuals, n_rows, n_series, n_series)?;
    for entry in &mut sigma_u {
        *entry = finite_checked(*entry / divisor)?;
    }

    // Information criteria: the VAR-style formulas on the VECM's
    // maximum-likelihood covariance and free-parameter count
    // `k_ar_diff*K^2 + K*(det outside + n_exog) + 2*K*r - r^2 + d*r`
    // (alpha, beta up to its r^2 normalisation restrictions, the
    // short-run matrices, and the deterministic/exogenous coefficients).
    let log_det = log_determinant(&sigma_u, n_series)?;
    let rank_square = rank
        .checked_mul(rank)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let free_parameters = k_ar_diff
        .checked_mul(
            n_series
                .checked_mul(n_series)
                .ok_or(SeriesError::ArithmeticOverflow)?,
        )
        .and_then(|value| value.checked_add(n_series.checked_mul(n_outside.checked_add(n_exog)?)?))
        .and_then(|value| value.checked_add(n_series.checked_mul(rank)?.checked_mul(2)?))
        .and_then(|value| value.checked_add(n_inside.checked_mul(rank)?))
        .and_then(|value| value.checked_sub(rank_square))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let free = count_as_f64(free_parameters);
    let aic = finite_checked(log_det + 2.0 * free / divisor)?;
    let bic = finite_checked(log_det + divisor.ln() * free / divisor)?;
    let hqic = if free_parameters == 0 {
        log_det
    } else {
        finite_checked(log_det + 2.0 * divisor.ln().ln() * free / divisor)?
    };

    Ok(VecmFit {
        beta,
        det_coef_coint,
        alpha,
        gamma,
        det_coef,
        exog_coefs,
        sigma_u,
        aic,
        bic,
        hqic,
    })
}

/// Fit a VECM with the two-step reduced-rank estimator.
pub(crate) fn compute_vecm_fit(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    k_ar_diff: u32,
    coint_rank: u32,
    deterministic: &str,
) -> Result<VecmFit, SeriesError> {
    let (shape, deterministic_terms) =
        validate_vecm_inputs(endog, n_series, exog, n_exog, coint_rank, deterministic)?;
    let layout = vecm_layout(shape, deterministic_terms, k_ar_diff)?;
    let rank = count_to_usize(coint_rank)?;
    check_fit_work(shape, deterministic_terms, layout, rank, "vecm_fit_series")?;
    check_output_cap(fit_output_entries(
        shape.n_series,
        layout.n_short_run,
        deterministic_terms.inside_columns(),
        rank,
    )?)?;
    fit_prepared(endog, exog, shape, deterministic_terms, layout, rank)
}

/// Multi-step level forecasts of a fitted VECM.
///
/// The VECM is converted to its level VAR(`k_ar`) representation
/// (`VECMResults.var_rep`) and iterated from the last `k_ar` observed
/// rows, adding the deterministic terms step by step exactly like
/// `VECMResults.predict`: constants (outside or through `alpha` for the
/// inside case), the continued linear trend for `"lo"`/`"li"`, and the
/// caller's future exogenous path.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive forecast pipeline: validation, horizon/budget checks, the fit, the VAR-representation assembly and the level recursion; splitting would thread the same buffers through helpers for no reuse"
)]
#[allow(
    clippy::too_many_arguments,
    reason = "the internal pipeline takes the flat matrix, exog matrix, lag order, rank, deterministic terms, horizon and future exog path - the entire documented export signature"
)]
pub(crate) fn compute_vecm_forecast(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    k_ar_diff: u32,
    coint_rank: u32,
    deterministic: &str,
    steps: u32,
    exog_future: &[f64],
) -> Result<Vec<f64>, SeriesError> {
    let (shape, deterministic_terms) =
        validate_vecm_inputs(endog, n_series, exog, n_exog, coint_rank, deterministic)?;
    if steps == 0 {
        return Err(SeriesError::InvalidHorizon { horizon: 0 });
    }
    let layout = vecm_layout(shape, deterministic_terms, k_ar_diff)?;
    let steps = count_to_usize(steps)?;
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
    let n_outside = deterministic_terms.outside_columns();
    let per_step_terms = n_outside
        .checked_add(shape.n_exog)
        .and_then(|value| value.checked_add(layout.n_lags.checked_mul(shape.n_series)?))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let prediction_work = work(steps)
        .checked_mul(work(shape.n_series))
        .and_then(|value| value.checked_mul(work(per_step_terms)))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    checked_work("vecm_forecast_series", prediction_work, MAX_VAR_VISITS)?;
    let rank = count_to_usize(coint_rank)?;
    check_fit_work(
        shape,
        deterministic_terms,
        layout,
        rank,
        "vecm_forecast_series",
    )?;
    let fit = fit_prepared(endog, exog, shape, deterministic_terms, layout, rank)?;
    let n_series = shape.n_series;
    let n_lags = layout.n_lags;
    let k_ar_diff = layout.k_ar_diff;
    let lag_columns = n_series * k_ar_diff;

    // Level VAR representation A_1..A_k_ar (statsmodels `var_rep`).
    let mut coefficients = vec![0.0_f64; n_lags * n_series * n_series];
    for response in 0..n_series {
        coefficients[response * n_series + response] = 1.0;
    }
    for response in 0..n_series {
        for series in 0..n_series {
            let mut pi = 0.0_f64;
            for relation in 0..rank {
                pi += fit.alpha[response * rank + relation] * fit.beta[series * rank + relation];
            }
            coefficients[response * n_series + series] += pi;
        }
    }
    if k_ar_diff > 0 {
        for response in 0..n_series {
            for series in 0..n_series {
                coefficients[response * n_series + series] +=
                    fit.gamma[response * lag_columns + series];
                coefficients[(n_lags - 1) * n_series * n_series + response * n_series + series] =
                    -fit.gamma[response * lag_columns + (k_ar_diff - 1) * n_series + series];
            }
        }
        for index in 1..n_lags - 1 {
            for response in 0..n_series {
                for series in 0..n_series {
                    coefficients[index * n_series * n_series + response * n_series + series] = fit
                        .gamma[response * lag_columns + index * n_series + series]
                        - fit.gamma[response * lag_columns + (index - 1) * n_series + series];
                }
            }
        }
    }

    // Deterministic part of every forecast step.
    let mut forecasts = vec![0.0_f64; steps * n_series];
    let observations = count_as_f64(shape.n_obs);
    for step in 0..steps {
        let step_position = count_as_f64(step);
        let base = step * n_series;
        if deterministic_terms.constant_outside {
            for response in 0..n_series {
                forecasts[base + response] += fit.det_coef[response * n_outside];
            }
        }
        if deterministic_terms.trend_outside {
            let column = usize::from(deterministic_terms.constant_outside);
            let trend = observations + 1.0 + step_position;
            for response in 0..n_series {
                forecasts[base + response] += fit.det_coef[response * n_outside + column] * trend;
            }
        }
        for exogenous in 0..shape.n_exog {
            for response in 0..n_series {
                forecasts[base + response] += exog_future[step * shape.n_exog + exogenous]
                    * fit.exog_coefs[response * shape.n_exog + exogenous];
            }
        }
        if deterministic_terms.constant_inside {
            for response in 0..n_series {
                let mut value = 0.0_f64;
                for relation in 0..rank {
                    value += fit.alpha[response * rank + relation] * fit.det_coef_coint[relation];
                }
                forecasts[base + response] += value;
            }
        }
        if deterministic_terms.trend_inside {
            let row = usize::from(deterministic_terms.constant_inside);
            let trend = observations + step_position;
            for response in 0..n_series {
                let mut value = 0.0_f64;
                for relation in 0..rank {
                    value += fit.alpha[response * rank + relation]
                        * fit.det_coef_coint[row * rank + relation];
                }
                forecasts[base + response] += value * trend;
            }
        }
    }

    // Level recursion (statsmodels `forecast` on the VAR representation).
    for step in 0..steps {
        for response in 0..n_series {
            let mut value = forecasts[step * n_series + response];
            for lag in 1..=n_lags {
                for series in 0..n_series {
                    let prior = if step < lag {
                        endog[(shape.n_obs - (lag - step)) * n_series + series]
                    } else {
                        forecasts[(step - lag) * n_series + series]
                    };
                    value += coefficients
                        [(lag - 1) * n_series * n_series + response * n_series + series]
                        * prior;
                }
            }
            if !value.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            forecasts[step * n_series + response] = value;
        }
    }
    Ok(forecasts)
}
