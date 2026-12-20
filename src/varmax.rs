//! VARMAX(p, q) fitting and forecasting by multivariate Kalman-filter
//! maximum likelihood (contract §10.20): a stationary vector
//! autoregressive moving-average model with exogenous regressors and a
//! polynomial deterministic trend, the multivariate extension of the
//! §10.15 VAR exports on the state-space core of [`crate::statespace`].
//!
//! # Model
//!
//! With `k = n_series`, `p = ar_order` (`>= 1`), `q = ma_order`, a
//! deterministic trend polynomial `A(t)` and `e = n_exog` exogenous
//! columns:
//!
//! ```text
//! y_t = A(t) + B x_t + A_1 y_{t-1} + ... + A_p y_{t-p}
//!       + eps_t + M_1 eps_{t-1} + ... + M_q eps_{t-q},
//!       eps_t ~ N(0, Sigma)
//! ```
//!
//! exactly the statsmodels `tsa.statespace.varmax.VARMAX` model with
//! `error_cov_type="unstructured"`, `measurement_error=False`,
//! `enforce_stationarity=True` and `enforce_invertibility=True` (the
//! defaults). `trend` is the statsmodels string `""`/`"n"` (none),
//! `"c"` (constant), `"t"` (linear trend) or `"ct"` (both), with the
//! default `trend_offset` of 1: the trend row of observation `t`
//! (zero-based) is `(t + 1)^power` for the included powers. `exog` is an
//! optional flat row-major `rows x n_exog` matrix.
//!
//! # State-space representation
//!
//! With `s = max(p, 1)` and `m = k * (s + q)` states,
//! `z_t = [y_t, ..., y_{t-p+1}, eps_t, ..., eps_{t-q+1}]`:
//!
//! * transition `T`: the top `k` rows hold `A_1..A_p` (column block
//!   `i-1`) and `M_1..M_q` (column block `s + j - 1`), then identity
//!   shift blocks for the lagged `y` and `eps` blocks;
//! * selection `R`: identity in the top `k` rows and (when `q > 0`) in
//!   the first `eps` block, so `R eps_t` enters both;
//! * design `Z = [I_k, 0]`, observation covariance `H = 0`,
//!   state covariance `Q = Sigma` on the selected blocks;
//! * `c_t = A(t) + B x_t` is added to the top `k` state entries when
//!   predicting `z_t` from `z_{t-1}`;
//! * the initial state is the stationary distribution
//!   `a_0 = (I - T)^{-1} [c_0; 0]`, `P_0` solving
//!   `P = T P T' + R Sigma R'` (doubling solver). As in statsmodels'
//!   stationary initialisation, `c_0` is the intercept of the *second*
//!   observation when the sample has more than one row (`exog[1]`,
//!   trend at index 1), the value statsmodels places in its time-varying
//!   `state_intercept` column 0.
//!
//! The Gaussian likelihood is evaluated by the exact multivariate
//! Kalman filter ([`crate::statespace::kalman_filter_multivariate`]),
//! including the `k log(2 pi)` constant, so the log-likelihood matches
//! statsmodels' `llf` for the same parameters.
//!
//! # Parameterisation and constraints
//!
//! The flat parameter vector mirrors statsmodels' `params` order:
//! `[trend (k*d), ar (p*k*k), ma (q*k*k), exog (k*e), chol (k*(k+1)/2)]`,
//! where
//!
//! * `trend` is equation-major with the trend powers inner (constant
//!   before linear), `ar[j, i, l]` is the coefficient of `y_{t-i-1, l}`
//!   in equation `j`, `ma` is laid out identically, and `exog[j, c]` is
//!   the coefficient of exogenous column `c` in equation `j`;
//! * `chol` holds the row-major lower triangle of the Cholesky factor
//!   `L` of `Sigma = L L'` (row-major, so each row's diagonal entry is
//!   its last), statsmodels' `sqrt.var.*`/`sqrt.cov.*` layout but with
//!   a strictly positive diagonal.
//!
//! The optimiser works on an unconstrained vector of the same length.
//! The AR and MA blocks are mapped into the stationary region by a
//! spectral-radius retraction: a companion spectral-radius *upper*
//! bound is computed from Gelfand's formula (repeated squaring of the
//! companion matrix, so the bound is certified, never an underestimate)
//! and, when it exceeds `1 - 1e-6`, every lag matrix is scaled down and
//! re-certified with a boundary-targeted scale up to twelve times (a
//! block still uncertified is `NON_STATIONARY_SYSTEM`), so the fitted AR
//! polynomial is stationary and the MA polynomial invertible by
//! construction (the MA block is
//! transformed with the sign flipped, `M_i = -phi_i`). The covariance
//! block is parameterised by `Sigma = L L'` with `L` lower triangular and
//! `diag(L) = exp(raw)`, which is positive definite for every raw value.
//! A fit whose AR polynomial lands on the retraction boundary is
//! `NON_STATIONARY_SYSTEM` rather than an unstable model.
//!
//! # Likelihood, optimisation and output
//!
//! Deterministic multi-start BFGS (numerical central-difference
//! gradients, Armijo backtracking) over the unconstrained vector from
//! the two-step start of statsmodels `start_params` (OLS trend/exog/VAR,
//! then a VAR on the residuals for the MA block and the Cholesky factor
//! of the residual covariance), plus a zero-AR/MA start and a shrunk
//! start. A rank-deficient OLS design (fewer rows than regressors or
//! collinear columns) is solved by a ridge-regularised normal-equation
//! fallback, the deterministic analogue of statsmodels' pseudo-inverse,
//! instead of failing the start. The evaluation pool
//! ([`MAX_VARMAX_FIT_VISITS`]) is spent on the two-step start first: the
//! fallbacks only run when that search stops before exhausting the pool,
//! because the VARMA likelihood is multi-modal and splitting the pool
//! evenly between starts was measured to converge worse than
//! concentrating it on the statsmodels start. The best finite objective
//! wins (the first start on exact ties); no finite start is
//! `NON_FINITE_RESULT`. Work is bounded by [`MAX_VARMAX_FIT_VISITS`]
//! before optimisation starts.
//!
//! `varmax_fit_series` returns
//! `[params (m), bse (m), log_likelihood, aic, bic, hqic]` with
//! `m = k*d + p*k*k + q*k*k + k*e + k*(k+1)/2`. The standard errors are
//! the square roots of the diagonal of the inverse observed information:
//! the numerical Hessian of the negative log-likelihood with respect to
//! the reported parameters (central differences; a diagonal with only
//! one evaluable side is treated as non-finite and repaired). statsmodels'
//! default `bse` is the outer-product-of-gradients estimator, so the two
//! agree only up to the documented tolerance. When the observed-information
//! Hessian cannot be inverted (a singular or indefinite numerical
//! Hessian near the optimum) the eigenvalues are clipped to a positive
//! floor before inversion, so a successful fit always reports finite
//! standard errors. The criteria are statsmodels'
//! `MLEResults` formulas `AIC = -2 l + 2 m`,
//! `BIC = -2 l + m log n`, `HQIC = -2 l + 2 log(log n) m` with `n` rows
//! and `m` fitted parameters (`df_model = m` under stationary
//! initialisation).
//!
//! `varmax_forecast_series` returns the step-major `steps x k` forecasts
//! from the filtered state at the end of the sample, with the caller's
//! future exogenous path and the trend continued as `(n + h)^power`
//! (one-based `n + h` for step `h = 1..steps`); when `0 < alpha < 1` it
//! appends the lower and upper prediction bounds
//! `forecast +- z_{1-alpha/2} sqrt(diag(Z P_h Z'))`, the exact Gaussian
//! forecast-error variances (`H = 0`), matching statsmodels
//! `get_forecast(steps, exog=...).conf_int(alpha)`.

use crate::error::SeriesError;
use crate::johansen::symmetric_eigen;
use crate::limits::{MAX_FORECAST_POINTS, MAX_MULTISERIES_ENTRIES, MAX_VARMAX_FIT_VISITS};
use crate::special_functions::normal_ppf;
use crate::statespace::{
    forecast_multivariate, kalman_filter_multivariate, solve_discrete_lyapunov,
    solve_linear_system, MultivariateKalmanOutcome, MultivariateStateSpaceModel,
};
use crate::stats::least_squares_qr;
use crate::validation::{
    checked_work, parse_confint_alpha, validate_exog_matrix, validate_future_exog,
};
use crate::var::cholesky_lower;

/// Maximum BFGS iterations per start.
const VARMAX_MAX_ITERATIONS: usize = 4000;

/// Maximum objective evaluations the budget pool can hold (the budget
/// may lower it).
const VARMAX_MAX_EVALS: usize = 4_000;

/// Minimum evaluations in the pool: below it the deterministic search is
/// too short to be meaningful, so the call errors `TOO_MUCH_WORK`.
const VARMAX_MIN_EVALS: usize = 200;

/// Number of deterministic optimiser starts (the two-step start first,
/// then the fallbacks).
const VARMAX_STARTS: usize = 3;

/// Minimum evaluations left in the pool for a fallback start: a shorter
/// run cannot take even a few quasi-Newton steps, so the remaining work
/// is left unused instead.
const VARMAX_MIN_RESTART_EVALS: usize = 100;

/// Boundary of the stationary region enforced by the retraction.
const VARMAX_MAX_RADIUS: f64 = 1.0 - 1e-6;

/// Companion-matrix squarings per certified spectral-radius *upper*
/// bound (Gelfand's formula `rho = lim ||C^n||^(1/n)` with `n = 2^j`,
/// evaluated from above). Fixed so the retraction's worst-case cost is a
/// closed form charged against the work budget; with the bound
/// converging from above, more squarings only tighten it.
const VARMAX_RADIUS_SQUARINGS: usize = 24;

/// Relative safety margin on the certified upper bound, covering the
/// rounding error of the squaring sequence (far below it for the small
/// state dimensions the work budget admits).
const VARMAX_RADIUS_MARGIN: f64 = 1e-12;

/// Radius the retraction targets: just inside the enforced boundary so
/// the certified bound (which converges from above) can certify within
/// the refinement budget while the fit still counts as boundary-pinned.
const VARMAX_RADIUS_TARGET: f64 = VARMAX_MAX_RADIUS - 5e-10;

/// Boundary-targeted scale refinements tried by the retraction before it
/// reports `NON_STATIONARY_SYSTEM`. Each refinement is re-certified, so a
/// returned block is always inside the stationary region; the cap bounds
/// the work and covers every shape the budget admits.
const VARMAX_RADIUS_REFINEMENTS: usize = 12;

/// Relative finite-difference step of the optimiser gradient.
const VARMAX_GRADIENT_STEP: f64 = 1e-6;

/// Relative finite-difference step of the observed-information Hessian.
const VARMAX_HESSIAN_STEP: f64 = 1e-4;

/// Relative ridge of the two-step start's rank-deficient least-squares
/// fallback (`X'X + lambda I`, `lambda` this times the mean diagonal of
/// `X'X`), the deterministic analogue of statsmodels' pseudo-inverse.
const VARMAX_START_RIDGE: f64 = 1e-8;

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

/// Polynomial deterministic trend of a VARMAX model: a constant and/or
/// a linear trend, mapped exactly to statsmodels' `trend` strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TrendSpec {
    /// The constant term is present (`"c"`/`"ct"`).
    constant: bool,
    /// The linear trend is present (`"t"`/`"ct"`).
    linear: bool,
}

impl TrendSpec {
    /// Parse a statsmodels `VARMAX` trend string (trimmed,
    /// case-sensitive).
    fn parse(text: &str) -> Result<Self, SeriesError> {
        match text.trim() {
            "" | "n" => Ok(Self {
                constant: false,
                linear: false,
            }),
            "c" => Ok(Self {
                constant: true,
                linear: false,
            }),
            "t" => Ok(Self {
                constant: false,
                linear: true,
            }),
            "ct" | "tc" => Ok(Self {
                constant: true,
                linear: true,
            }),
            other => Err(SeriesError::UnknownTrend(other.to_owned())),
        }
    }

    /// Number of trend parameters per equation (`k_trend`).
    fn count(self) -> usize {
        usize::from(self.constant) + usize::from(self.linear)
    }

    /// Value of trend term `term` at zero-based observation `t`
    /// (statsmodels `trend_offset = 1`: powers of `t + 1`).
    const fn term(self, term: usize, t: usize) -> f64 {
        let mut remaining = term;
        if self.constant {
            if remaining == 0 {
                return 1.0;
            }
            remaining -= 1;
        }
        if self.linear && remaining == 0 {
            return count_as_f64(t + 1);
        }
        0.0
    }
}

/// Validated shape of a flat multi-column VARMAX input.
#[derive(Clone, Copy)]
struct VarmaxShape {
    /// Number of endogenous series (columns of the flat matrix).
    n_series: usize,
    /// Number of observations (rows of the flat matrix).
    n_obs: usize,
    /// Number of caller-supplied exogenous columns.
    n_exog: usize,
    /// Autoregressive order `p >= 1`.
    ar_order: usize,
    /// Moving-average order `q >= 0`.
    ma_order: usize,
    /// Deterministic trend specification.
    trend: TrendSpec,
}

/// Shape plus the derived counts and the flat-parameter block sizes.
#[derive(Clone, Copy)]
struct VarmaxLayout {
    shape: VarmaxShape,
    /// State dimension `k * (max(p, 1) + q)`.
    state_dim: usize,
    /// Length of the reported parameter vector.
    n_parameters: usize,
    /// Trend block entries `k * d`.
    trend_entries: usize,
    /// AR block entries `p * k^2`.
    ar_entries: usize,
    /// MA block entries `q * k^2`.
    ma_entries: usize,
    /// Exogenous block entries `k * e`.
    exog_entries: usize,
    /// Cholesky block entries `k * (k + 1) / 2`.
    chol_entries: usize,
}

impl VarmaxLayout {
    const fn ar_offset(self) -> usize {
        self.trend_entries
    }

    const fn ma_offset(self) -> usize {
        self.trend_entries + self.ar_entries
    }

    const fn exog_offset(self) -> usize {
        self.ma_offset() + self.ma_entries
    }

    const fn sigma_offset(self) -> usize {
        self.exog_offset() + self.exog_entries
    }

    /// Number of `y` blocks in the state vector, `max(p, 1)`.
    fn y_blocks(self) -> usize {
        self.shape.ar_order.max(1)
    }
}

/// Validate the shared inputs and derive the layout.
///
/// Order (documented per export): matrix shape (`n_series >= 1`,
/// non-empty, `endog.len()` divisible by `n_series`), finite `endog`
/// entries, `exog` shape/finiteness, the trend string, the `(p, q)`
/// domain (`p >= 1`), then observation sufficiency
/// (`n > max(p, 1) + q` and `n * k > m`).
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive validation: matrix shape, finiteness, exog shape, trend, orders, checked layout arithmetic and observation sufficiency, in the documented order"
)]
fn validate_varmax_inputs(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    ar_order: u32,
    ma_order: u32,
    trend: &str,
) -> Result<VarmaxLayout, SeriesError> {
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
    let trend = TrendSpec::parse(trend)?;
    let ar_order = count_to_usize(ar_order)?;
    let ma_order = count_to_usize(ma_order)?;
    if ar_order == 0 {
        return Err(SeriesError::InvalidVarmaxOrder {
            p: 0,
            q: u32::try_from(ma_order).unwrap_or(u32::MAX),
        });
    }
    // State dimension and parameter count with checked products: on the
    // 32-bit wasm target a huge caller order must be a catchable shape
    // error, never a wrap.
    let state_blocks = ar_order
        .max(1)
        .checked_add(ma_order)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let state_dim = n_series
        .checked_mul(state_blocks)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let square = n_series
        .checked_mul(n_series)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let trend_entries = n_series
        .checked_mul(trend.count())
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let ar_entries = ar_order
        .checked_mul(square)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let ma_entries = ma_order
        .checked_mul(square)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let exog_entries = n_series
        .checked_mul(n_exog)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let chol_entries = n_series
        .checked_mul(
            n_series
                .checked_add(1)
                .ok_or(SeriesError::ArithmeticOverflow)?,
        )
        .ok_or(SeriesError::ArithmeticOverflow)?
        / 2;
    let n_parameters = trend_entries
        .checked_add(ar_entries)
        .and_then(|value| value.checked_add(ma_entries))
        .and_then(|value| value.checked_add(exog_entries))
        .and_then(|value| value.checked_add(chol_entries))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let required_rows = ar_order
        .max(1)
        .checked_add(ma_order)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if n_obs <= required_rows {
        return Err(SeriesError::InsufficientObservations {
            observations: n_obs,
            parameters: required_rows,
        });
    }
    let scalar_observations = n_obs
        .checked_mul(n_series)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if scalar_observations <= n_parameters {
        return Err(SeriesError::InsufficientObservations {
            observations: scalar_observations,
            parameters: n_parameters,
        });
    }
    Ok(VarmaxLayout {
        shape: VarmaxShape {
            n_series,
            n_obs,
            n_exog,
            ar_order,
            ma_order,
            trend,
        },
        state_dim,
        n_parameters,
        trend_entries,
        ar_entries,
        ma_entries,
        exog_entries,
        chol_entries,
    })
}

/// One decoded parameter set in the reported (constrained) layout.
#[derive(Clone, Debug)]
struct VarmaxParameters {
    /// Trend coefficients, `k * d`, equation-major.
    trend: Vec<f64>,
    /// AR coefficients, `p * k * k`, statsmodels order
    /// `(equation, lag, source)`.
    ar: Vec<f64>,
    /// MA coefficients, `q * k * k`, same order.
    ma: Vec<f64>,
    /// Exogenous coefficients, `k * e`, equation-major.
    exog: Vec<f64>,
    /// Lower triangle of the Cholesky factor of `Sigma`, row-major
    /// (row `0`: `L_00`; row `1`: `L_10, L_11`; ...), so `Sigma = L L'`.
    chol: Vec<f64>,
}

impl VarmaxParameters {
    /// Flatten back into the documented layout.
    fn into_flat(self) -> Vec<f64> {
        let mut output = Vec::with_capacity(
            self.trend.len() + self.ar.len() + self.ma.len() + self.exog.len() + self.chol.len(),
        );
        output.extend(self.trend);
        output.extend(self.ar);
        output.extend(self.ma);
        output.extend(self.exog);
        output.extend(self.chol);
        output
    }
}

/// Decode the reported (already constrained) parameter vector: every
/// block is used verbatim, the Cholesky block is the stated lower
/// triangle.
fn decode_flat(layout: &VarmaxLayout, flat: &[f64]) -> Result<VarmaxParameters, SeriesError> {
    if flat.len() != layout.n_parameters {
        return Err(SeriesError::ArithmeticOverflow);
    }
    if flat.iter().any(|value| !value.is_finite()) {
        return Err(SeriesError::NonFiniteResult);
    }
    let chol = flat[layout.sigma_offset()..layout.sigma_offset() + layout.chol_entries].to_vec();
    Ok(VarmaxParameters {
        trend: flat[0..layout.trend_entries].to_vec(),
        ar: flat[layout.ar_offset()..layout.ar_offset() + layout.ar_entries].to_vec(),
        ma: flat[layout.ma_offset()..layout.ma_offset() + layout.ma_entries].to_vec(),
        exog: flat[layout.exog_offset()..layout.exog_offset() + layout.exog_entries].to_vec(),
        chol,
    })
}

/// Expand a row-major lower triangle (`k*(k+1)/2` entries) into a full
/// `k x k` lower-triangular matrix.
fn cholesky_matrix(lower_triangle: &[f64], k: usize) -> Result<Vec<f64>, SeriesError> {
    let expected = k
        .checked_mul(k.checked_add(1).ok_or(SeriesError::ArithmeticOverflow)?)
        .ok_or(SeriesError::ArithmeticOverflow)?
        / 2;
    if lower_triangle.len() != expected {
        return Err(SeriesError::ArithmeticOverflow);
    }
    let mut matrix = vec![0.0_f64; k * k];
    let mut index = 0;
    for row in 0..k {
        for column in 0..=row {
            matrix[row * k + column] = lower_triangle[index];
            index += 1;
        }
    }
    Ok(matrix)
}

/// Decode the optimiser's unconstrained vector into constrained
/// parameters: trend/exog verbatim, AR/MA through the stationarity
/// retraction (MA with flipped sign for invertibility) and the Cholesky
/// diagonal through `exp`.
fn decode_unconstrained(
    layout: &VarmaxLayout,
    raw: &[f64],
) -> Result<VarmaxParameters, SeriesError> {
    if raw.len() != layout.n_parameters || raw.iter().any(|value| !value.is_finite()) {
        return Err(SeriesError::NonFiniteResult);
    }
    let k = layout.shape.n_series;
    let ar = constrain_coefficients(
        &raw[layout.ar_offset()..layout.ar_offset() + layout.ar_entries],
        k,
        layout.shape.ar_order,
    )?;
    let ma_stationary = constrain_coefficients(
        &raw[layout.ma_offset()..layout.ma_offset() + layout.ma_entries],
        k,
        layout.shape.ma_order,
    )?;
    let ma = ma_stationary.iter().map(|value| -value).collect();
    let mut chol = Vec::with_capacity(layout.chol_entries);
    let mut index = layout.sigma_offset();
    for row in 0..k {
        for column in 0..=row {
            let value = raw[index];
            index += 1;
            if !value.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            chol.push(if row == column { value.exp() } else { value });
        }
    }
    Ok(VarmaxParameters {
        trend: raw[0..layout.trend_entries].to_vec(),
        ar,
        ma,
        exog: raw[layout.exog_offset()..layout.exog_offset() + layout.exog_entries].to_vec(),
        chol,
    })
}

/// Frobenius norm of a dense row-major matrix.
fn frobenius_norm(matrix: &[f64]) -> f64 {
    matrix.iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// Certified upper bound on the companion spectral radius of a VAR/MA
/// coefficient block (`order x k x k`), from Gelfand's formula.
///
/// With `C` the companion matrix and `n = 2^j`, `||C^n||^(1/n)` is an
/// upper bound on `rho(C)` for every `n` and converges to it from above.
/// The powers are formed by repeated squaring, renormalising after each
/// product so nothing overflows, and the running bound is
/// `E_{j+1} = E_j + log||M_j^2|| / 2^{j+1}` with `E_j` the log of the
/// bound at `j` (`M_j = C^{2^j} / ||C^{2^j}||`). Unlike the power
/// iteration this can never underestimate `rho`, which is what the
/// retraction needs. A small relative margin covers rounding.
fn companion_upper_radius(
    coefficients: &[f64],
    k: usize,
    order: usize,
) -> Result<f64, SeriesError> {
    let state_dim = k
        .checked_mul(order)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if state_dim == 0 {
        return Ok(0.0);
    }
    let square = state_dim
        .checked_mul(state_dim)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let mut matrix = vec![0.0_f64; square];
    for row in 0..k {
        for lag in 0..order {
            for source in 0..k {
                matrix[row * state_dim + lag * k + source] =
                    coefficients[(row * order + lag) * k + source];
            }
        }
    }
    for block in 1..order {
        for row in 0..k {
            matrix[(block * k + row) * state_dim + (block - 1) * k + row] = 1.0;
        }
    }
    let mut norm = frobenius_norm(&matrix);
    if !norm.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    if norm == 0.0 {
        return Ok(0.0);
    }
    for value in &mut matrix {
        *value /= norm;
    }
    let mut log_bound = norm.ln();
    let mut product = vec![0.0_f64; square];
    let mut divisor = 2.0_f64;
    for _ in 0..VARMAX_RADIUS_SQUARINGS {
        for row in 0..state_dim {
            for column in 0..state_dim {
                let mut total = 0.0_f64;
                for inner in 0..state_dim {
                    total += matrix[row * state_dim + inner] * matrix[inner * state_dim + column];
                }
                product[row * state_dim + column] = total;
            }
        }
        norm = frobenius_norm(&product);
        if !norm.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        if norm == 0.0 {
            return Ok(0.0);
        }
        log_bound += norm.ln() / divisor;
        divisor *= 2.0;
        for value in &mut product {
            *value /= norm;
        }
        std::mem::swap(&mut matrix, &mut product);
    }
    let bound = log_bound.exp();
    if !bound.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(bound * (1.0 + VARMAX_RADIUS_MARGIN))
}

/// Spectral-radius retraction of one coefficient block into the
/// stationary region (see the module docs).
///
/// A cheap sufficient condition (`sum_i ||A_i||_F * boundary^{-i} < 1`,
/// which forces every companion eigenvalue inside the boundary) returns
/// the input unchanged; otherwise a certified upper bound is computed and,
/// while it exceeds [`VARMAX_MAX_RADIUS`], the scale is retargeted at the
/// boundary and re-certified (at most [`VARMAX_RADIUS_REFINEMENTS`] times).
/// Because the
/// check is an upper bound, the returned block is provably stationary; a
/// block still uncertified is [`SeriesError::NonStationarySystem`].
fn constrain_coefficients(
    coefficients: &[f64],
    k: usize,
    order: usize,
) -> Result<Vec<f64>, SeriesError> {
    if order == 0 {
        return Ok(Vec::new());
    }
    let entries = order
        .checked_mul(k)
        .and_then(|value| value.checked_mul(k))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if coefficients.len() != entries {
        return Err(SeriesError::ArithmeticOverflow);
    }
    if coefficients.iter().any(|value| !value.is_finite()) {
        return Err(SeriesError::NonFiniteResult);
    }
    // For |lambda| >= boundary the eigenvector relation
    // v = sum_i lambda^{-i} A_i v gives
    // ||v|| <= sum_i boundary^{-i} ||A_i|| ||v||, so a weighted norm sum
    // at most one certifies rho <= boundary with no matrix work.
    let mut weighted_norm = 0.0_f64;
    let mut weight = 1.0 / VARMAX_MAX_RADIUS;
    for lag in 0..order {
        let mut squares = 0.0_f64;
        for row in 0..k {
            for source in 0..k {
                let value = coefficients[(row * order + lag) * k + source];
                squares += value * value;
            }
        }
        weighted_norm += squares.sqrt() * weight;
        weight /= VARMAX_MAX_RADIUS;
    }
    if weighted_norm <= 1.0 {
        return Ok(coefficients.to_vec());
    }
    let mut scale = 1.0_f64;
    for _ in 0..=VARMAX_RADIUS_REFINEMENTS {
        let scaled: Vec<f64> = coefficients.iter().map(|&value| value * scale).collect();
        let bound = companion_upper_radius(&scaled, k, order)?;
        if bound <= VARMAX_MAX_RADIUS {
            return Ok(scaled);
        }
        // The bound is continuous in the scale and tends to zero as the
        // scale does, so the fixed point `scale *= target / bound` drives
        // it towards the target: aiming just below the boundary keeps the
        // retraction continuous there, unlike a coarse halving that would
        // leave a likelihood cliff just outside the region.
        scale *= VARMAX_RADIUS_TARGET / bound;
    }
    Err(SeriesError::NonStationarySystem)
}

/// Build the state-space matrices of one parameter set (without the
/// data-dependent initial state mean).
fn build_state_space(
    layout: &VarmaxLayout,
    parameters: &VarmaxParameters,
) -> Result<MultivariateStateSpaceModel, SeriesError> {
    let k = layout.shape.n_series;
    let p = layout.shape.ar_order;
    let q = layout.shape.ma_order;
    let y_blocks = layout.y_blocks();
    let m = layout.state_dim;
    let m_squared = m.checked_mul(m).ok_or(SeriesError::ArithmeticOverflow)?;
    let mut transition = vec![0.0_f64; m_squared];
    for equation in 0..k {
        for lag in 0..p {
            for source in 0..k {
                transition[equation * m + lag * k + source] =
                    parameters.ar[(equation * p + lag) * k + source];
            }
        }
        for lag in 0..q {
            for source in 0..k {
                transition[equation * m + (y_blocks + lag) * k + source] =
                    parameters.ma[(equation * q + lag) * k + source];
            }
        }
    }
    for block in 1..p {
        for row in 0..k {
            transition[(block * k + row) * m + (block - 1) * k + row] = 1.0;
        }
    }
    for block in 1..q {
        for row in 0..k {
            transition[((y_blocks + block) * k + row) * m + ((y_blocks + block - 1) * k + row)] =
                1.0;
        }
    }
    let mut selection = vec![0.0_f64; m * k];
    for row in 0..k {
        selection[row * k + row] = 1.0;
        if q > 0 {
            selection[(y_blocks * k + row) * k + row] = 1.0;
        }
    }
    let mut design = vec![0.0_f64; k * m];
    for index in 0..k {
        design[index * m + index] = 1.0;
    }
    // Sigma = L L' from the lower-triangular factor.
    let factor = cholesky_matrix(&parameters.chol, k)?;
    let mut state_variance = vec![0.0_f64; k * k];
    for row in 0..k {
        for column in 0..k {
            let mut total = 0.0_f64;
            for inner in 0..=row.min(column) {
                total += factor[row * k + inner] * factor[column * k + inner];
            }
            state_variance[row * k + column] = total;
        }
    }
    // R Sigma R' (the selected blocks).
    let mut selected = vec![0.0_f64; m_squared];
    for row in 0..k {
        for column in 0..k {
            selected[row * m + column] = state_variance[row * k + column];
            if q > 0 {
                selected[row * m + y_blocks * k + column] = state_variance[row * k + column];
                selected[(y_blocks * k + row) * m + column] = state_variance[row * k + column];
                selected[(y_blocks * k + row) * m + y_blocks * k + column] =
                    state_variance[row * k + column];
            }
        }
    }
    let initial_covariance = solve_discrete_lyapunov(&transition, &selected, m)?;
    Ok(MultivariateStateSpaceModel {
        state_dim: m,
        obs_dim: k,
        transition,
        design,
        state_disturbance: selection,
        state_variance,
        observation_variance: vec![0.0_f64; k * k],
        initial_state: vec![0.0_f64; m],
        initial_covariance,
    })
}

/// Per-observation intercepts `c_t = A(t) + B x_t` (`n x k`).
fn observation_intercepts(
    layout: &VarmaxLayout,
    parameters: &VarmaxParameters,
    exog: &[f64],
) -> Result<Vec<f64>, SeriesError> {
    let k = layout.shape.n_series;
    let n = layout.shape.n_obs;
    let e = layout.shape.n_exog;
    let trend = layout.shape.trend;
    let mut intercepts = vec![0.0_f64; n * k];
    for t in 0..n {
        for equation in 0..k {
            let mut value = 0.0_f64;
            for term in 0..trend.count() {
                value += parameters.trend[equation * trend.count() + term] * trend.term(term, t);
            }
            for column in 0..e {
                value += parameters.exog[equation * e + column] * exog[t * e + column];
            }
            if !value.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            intercepts[t * k + equation] = value;
        }
    }
    Ok(intercepts)
}

/// One evaluated model: the state-space representation (with its
/// stationary initial state) and the filter outcome.
struct VarmaxEvaluation {
    state_space: MultivariateStateSpaceModel,
    outcome: MultivariateKalmanOutcome,
}

impl VarmaxEvaluation {
    const fn log_likelihood(&self) -> f64 {
        self.outcome.log_likelihood
    }
}

/// Build the representation, the stationary initial state and run the
/// filter for one parameter set.
fn evaluate(
    layout: &VarmaxLayout,
    endog: &[f64],
    exog: &[f64],
    parameters: &VarmaxParameters,
) -> Result<VarmaxEvaluation, SeriesError> {
    let k = layout.shape.n_series;
    let m = layout.state_dim;
    let mut state_space = build_state_space(layout, parameters)?;
    let intercepts = observation_intercepts(layout, parameters, exog)?;
    let anchor = usize::from(layout.shape.n_obs > 1);
    let mut rhs = vec![0.0_f64; m];
    rhs[..k].copy_from_slice(&intercepts[anchor * k..anchor * k + k]);
    let mut system = vec![0.0_f64; m * m];
    for row in 0..m {
        for column in 0..m {
            let identity = if row == column { 1.0 } else { 0.0 };
            system[row * m + column] = identity - state_space.transition[row * m + column];
        }
    }
    state_space.initial_state = solve_linear_system(&system, &rhs, m, 1)?;
    let outcome = kalman_filter_multivariate(&state_space, endog, &intercepts)?;
    Ok(VarmaxEvaluation {
        state_space,
        outcome,
    })
}

/// Negative log-likelihood of one unconstrained vector (`+inf` when the
/// point is not evaluable, the optimiser's flat rejection).
fn objective(layout: &VarmaxLayout, endog: &[f64], exog: &[f64], raw: &[f64]) -> f64 {
    match decode_unconstrained(layout, raw)
        .and_then(|parameters| evaluate(layout, endog, exog, &parameters))
        .map(|evaluation| -evaluation.log_likelihood())
    {
        Ok(value) if value.is_finite() => value,
        _ => f64::INFINITY,
    }
}

/// Central-difference gradient of `objective` at `point`.
///
/// A side whose objective is not finite falls back to a one-sided
/// difference from the finite side; both sides non-finite gives a zero
/// coordinate (the line search then rejects the direction).
fn numerical_gradient<F>(
    objective: &F,
    point: &[f64],
    value: f64,
    evaluations: &mut usize,
    max_evaluations: usize,
) -> Vec<f64>
where
    F: Fn(&[f64]) -> f64,
{
    let n = point.len();
    let mut gradient = vec![0.0_f64; n];
    for index in 0..n {
        if *evaluations + 2 > max_evaluations {
            break;
        }
        let step = VARMAX_GRADIENT_STEP * point[index].abs().max(1.0);
        let mut plus = point.to_vec();
        plus[index] += step;
        let mut minus = point.to_vec();
        minus[index] -= step;
        let forward = objective(&plus);
        let backward = objective(&minus);
        *evaluations += 2;
        gradient[index] = match (forward.is_finite(), backward.is_finite()) {
            (true, true) => (forward - backward) / (2.0 * step),
            (true, false) => (forward - value) / step,
            (false, true) => (value - backward) / step,
            (false, false) => 0.0,
        };
    }
    gradient
}

/// One bounded BFGS run from `start` (Armijo backtracking line search,
/// numerical gradients). Returns the best point seen and its objective.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive quasi-Newton loop: gradient, direction, backtracking line search and the BFGS update share the same workspace"
)]
fn bfgs<F>(objective: &F, start: &[f64], max_evaluations: usize) -> (Vec<f64>, f64, usize)
where
    F: Fn(&[f64]) -> f64,
{
    let n = start.len();
    if n == 0 || max_evaluations == 0 {
        return (start.to_vec(), objective(start), 1);
    }
    let mut point = start.to_vec();
    let mut value = objective(&point);
    if !value.is_finite() {
        return (point, value, 1);
    }
    let mut evaluations = 1_usize;
    let mut inverse_hessian = vec![0.0_f64; n * n];
    for index in 0..n {
        inverse_hessian[index * n + index] = 1.0;
    }
    let mut gradient =
        numerical_gradient(objective, &point, value, &mut evaluations, max_evaluations);
    for _ in 0..VARMAX_MAX_ITERATIONS {
        if evaluations >= max_evaluations {
            break;
        }
        let mut gradient_norm = 0.0_f64;
        for &entry in &gradient {
            gradient_norm = gradient_norm.max(entry.abs());
        }
        if gradient_norm <= 1e-7 * (1.0 + value.abs()) {
            break;
        }
        let mut direction = vec![0.0_f64; n];
        for row in 0..n {
            let mut total = 0.0_f64;
            for column in 0..n {
                total += inverse_hessian[row * n + column] * gradient[column];
            }
            direction[row] = -total;
        }
        let mut slope = 0.0_f64;
        for index in 0..n {
            slope += gradient[index] * direction[index];
        }
        if slope >= 0.0 || slope.is_nan() {
            // A non-descent direction means the inverse Hessian is no
            // longer positive definite: reset the whole matrix, not just
            // its diagonal, and restart from steepest descent.
            inverse_hessian.fill(0.0);
            for index in 0..n {
                inverse_hessian[index * n + index] = 1.0;
            }
            slope = 0.0;
            for index in 0..n {
                direction[index] = -gradient[index];
                slope -= gradient[index] * gradient[index];
            }
        }
        let mut step = 1.0_f64;
        let mut accepted: Option<(Vec<f64>, f64)> = None;
        while evaluations < max_evaluations {
            let candidate: Vec<f64> = point
                .iter()
                .zip(&direction)
                .map(|(&coordinate, &movement)| coordinate + step * movement)
                .collect();
            let candidate_value = objective(&candidate);
            evaluations += 1;
            if candidate_value.is_finite() && candidate_value <= value + 1e-4 * step * slope {
                accepted = Some((candidate, candidate_value));
                break;
            }
            step *= 0.5;
            if step < 1e-14 {
                break;
            }
        }
        let Some((candidate, candidate_value)) = accepted else {
            break;
        };
        let candidate_gradient = numerical_gradient(
            objective,
            &candidate,
            candidate_value,
            &mut evaluations,
            max_evaluations,
        );
        // BFGS update on the inverse Hessian.
        let mut movement = vec![0.0_f64; n];
        let mut change = vec![0.0_f64; n];
        for index in 0..n {
            movement[index] = candidate[index] - point[index];
            change[index] = candidate_gradient[index] - gradient[index];
        }
        let mut curvature = 0.0_f64;
        for index in 0..n {
            curvature += movement[index] * change[index];
        }
        let mut movement_norm = 0.0_f64;
        let mut change_norm = 0.0_f64;
        for index in 0..n {
            movement_norm += movement[index] * movement[index];
            change_norm += change[index] * change[index];
        }
        if curvature > 1e-12 * (movement_norm * change_norm).sqrt() {
            let mut hessian_change = vec![0.0_f64; n];
            for row in 0..n {
                let mut total = 0.0_f64;
                for column in 0..n {
                    total += inverse_hessian[row * n + column] * change[column];
                }
                hessian_change[row] = total;
            }
            let mut scaled = 0.0_f64;
            for index in 0..n {
                scaled += change[index] * hessian_change[index];
            }
            for row in 0..n {
                for column in 0..n {
                    inverse_hessian[row * n + column] +=
                        (curvature + scaled) * movement[row] * movement[column]
                            / (curvature * curvature)
                            - (hessian_change[row] * movement[column]
                                + movement[row] * hessian_change[column])
                                / curvature;
                }
            }
        }
        point = candidate;
        value = candidate_value;
        gradient = candidate_gradient;
    }
    (point, value, evaluations)
}

/// Multi-start BFGS over the unconstrained parameterisation; returns the
/// best raw vector and its log-likelihood.
fn optimise(
    layout: &VarmaxLayout,
    endog: &[f64],
    exog: &[f64],
    starts: &[Vec<f64>],
    evaluations: usize,
) -> Result<(Vec<f64>, f64), SeriesError> {
    let objective = |raw: &[f64]| objective(layout, endog, exog, raw);
    let mut best: Option<(Vec<f64>, f64)> = None;
    let mut remaining = evaluations;
    for (index, start) in starts.iter().enumerate() {
        // The first start gets the whole pool; a fallback only runs when
        // the previous starts left enough for a meaningful search.
        if index > 0 && remaining < VARMAX_MIN_RESTART_EVALS {
            break;
        }
        let (raw, value, used) = bfgs(&objective, start, remaining);
        remaining = remaining.saturating_sub(used);
        if value.is_finite() && best.as_ref().is_none_or(|(_, current)| value < *current) {
            best = Some((raw, value));
        }
    }
    match best {
        Some((raw, value)) => Ok((raw, -value)),
        None => Err(SeriesError::NonFiniteResult),
    }
}

/// Least squares of one two-step-start equation, falling back to a
/// ridge-regularised normal-equation solve when the plain Householder QR
/// reports a singular design (fewer rows than regressors or collinear
/// columns).
///
/// statsmodels pseudo-inverts a singular design; here the ridge
/// `X'X + lambda I` with `lambda` relative to the mean diagonal is
/// positive definite, so the start stays deterministic and finite
/// instead of failing the whole call with `SINGULAR_DESIGN`. A
/// numerically impossible singular ridge solve contributes zero
/// coefficients (the residual covariance still seeds the optimiser).
fn start_least_squares(
    design: &[f64],
    target: &[f64],
    rows: usize,
    regressors: usize,
) -> Result<Vec<f64>, SeriesError> {
    let expected = rows
        .checked_mul(regressors)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if design.len() != expected || target.len() != rows {
        return Err(SeriesError::ArithmeticOverflow);
    }
    let stride = regressors
        .checked_add(1)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let mut augmented = vec![0.0_f64; rows * stride];
    for row in 0..rows {
        augmented[row * stride..row * stride + regressors]
            .copy_from_slice(&design[row * regressors..(row + 1) * regressors]);
        augmented[row * stride + regressors] = target[row];
    }
    match least_squares_qr(&mut augmented, rows, regressors, false) {
        Ok((beta, _, _)) => Ok(beta),
        Err(SeriesError::SingularDesign) => {
            let mut gram = vec![0.0_f64; regressors * regressors];
            let mut rhs = vec![0.0_f64; regressors];
            for row in 0..rows {
                for left in 0..regressors {
                    let value = design[row * regressors + left];
                    rhs[left] += value * target[row];
                    for right in 0..=left {
                        gram[left * regressors + right] += value * design[row * regressors + right];
                    }
                }
            }
            let mut trace = 0.0_f64;
            for left in 0..regressors {
                for right in 0..left {
                    gram[right * regressors + left] = gram[left * regressors + right];
                }
                trace += gram[left * regressors + left].abs();
            }
            let ridge = if trace > 0.0 {
                trace * VARMAX_START_RIDGE / count_as_f64(regressors)
            } else {
                VARMAX_START_RIDGE
            };
            for index in 0..regressors {
                gram[index * regressors + index] += ridge;
            }
            match solve_linear_system(&gram, &rhs, regressors, 1) {
                Ok(solution) => Ok(solution),
                Err(SeriesError::SingularDesign) => Ok(vec![0.0_f64; regressors]),
                Err(other) => Err(other),
            }
        }
        Err(other) => Err(other),
    }
}

/// The two-step OLS start of statsmodels `VARMAX.start_params` in the
/// reported layout: trend/exogenous/lag coefficients by equation-wise OLS,
/// the residual covariance, and a VAR(q) on the residuals for the MA
/// block.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive two-step start: OLS design, per-equation solves, residual covariance and the MA regression; splitting would thread the same buffers through helpers for no reuse"
)]
#[allow(
    clippy::many_single_char_names,
    reason = "the two-step start transcribes the statsmodels VAR regression, whose dimensions are conventionally k (series), n (rows), p (AR order), q (MA order), e (exog columns) and d (trend terms)"
)]
fn two_step_start(
    layout: &VarmaxLayout,
    endog: &[f64],
    exog: &[f64],
) -> Result<Vec<f64>, SeriesError> {
    let k = layout.shape.n_series;
    let n = layout.shape.n_obs;
    let p = layout.shape.ar_order;
    let q = layout.shape.ma_order;
    let e = layout.shape.n_exog;
    let d = layout.shape.trend.count();
    let trend = layout.shape.trend;
    let rows = n
        .checked_sub(p)
        .ok_or(SeriesError::InsufficientObservations {
            observations: n,
            parameters: p,
        })?;
    let regressors = d
        .checked_add(e)
        .and_then(|value| value.checked_add(p * k))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let mut design = vec![0.0_f64; rows * regressors];
    let mut target = vec![0.0_f64; rows * k];
    for row in 0..rows {
        let t = p + row;
        let base = row * regressors;
        for term in 0..d {
            design[base + term] = trend.term(term, t);
        }
        for column in 0..e {
            design[base + d + column] = exog[t * e + column];
        }
        for lag in 0..p {
            for series in 0..k {
                design[base + d + e + lag * k + series] = endog[(t - 1 - lag) * k + series];
            }
        }
        for series in 0..k {
            target[row * k + series] = endog[t * k + series];
        }
    }
    let mut coefficients = vec![0.0_f64; regressors * k];
    for equation in 0..k {
        let equation_target: Vec<f64> = (0..rows).map(|row| target[row * k + equation]).collect();
        let beta = start_least_squares(&design, &equation_target, rows, regressors)?;
        for regressor in 0..regressors {
            coefficients[regressor * k + equation] = beta[regressor];
        }
    }
    // Residuals and their covariance.
    let mut residuals = vec![0.0_f64; rows * k];
    for row in 0..rows {
        for equation in 0..k {
            let mut fitted = 0.0_f64;
            for regressor in 0..regressors {
                fitted +=
                    design[row * regressors + regressor] * coefficients[regressor * k + equation];
            }
            residuals[row * k + equation] = target[row * k + equation] - fitted;
        }
    }
    let mut sigma = vec![0.0_f64; k * k];
    for row in 0..rows {
        for left in 0..k {
            for right in 0..=left {
                sigma[left * k + right] += residuals[row * k + left] * residuals[row * k + right];
            }
        }
    }
    let divisor = count_as_f64(rows);
    for entry in &mut sigma {
        *entry /= divisor;
    }
    for left in 0..k {
        for right in 0..left {
            sigma[right * k + left] = sigma[left * k + right];
        }
    }
    let factor = cholesky_lower(&sigma, k)?;
    // MA block: a no-intercept VAR(q) on the residuals.
    let mut ma = vec![0.0_f64; q * k * k];
    if q > 0 && rows > q * k + 1 {
        let ma_rows = rows - q;
        let ma_regressors = q * k;
        let mut ma_design = vec![0.0_f64; ma_rows * ma_regressors];
        for row in 0..ma_rows {
            let t = q + row;
            for lag in 0..q {
                for series in 0..k {
                    ma_design[row * ma_regressors + lag * k + series] =
                        residuals[(t - 1 - lag) * k + series];
                }
            }
        }
        for equation in 0..k {
            let ma_target: Vec<f64> = (0..ma_rows)
                .map(|row| residuals[(q + row) * k + equation])
                .collect();
            let beta = start_least_squares(&ma_design, &ma_target, ma_rows, ma_regressors)?;
            for lag in 0..q {
                for series in 0..k {
                    ma[(equation * q + lag) * k + series] = beta[lag * k + series];
                }
            }
        }
    }
    // Assemble the documented layout.
    let mut flat = vec![0.0_f64; layout.n_parameters];
    for equation in 0..k {
        for term in 0..d {
            flat[equation * d + term] = coefficients[term * k + equation];
        }
    }
    for equation in 0..k {
        for lag in 0..p {
            for series in 0..k {
                flat[layout.ar_offset() + (equation * p + lag) * k + series] =
                    coefficients[(d + e + lag * k + series) * k + equation];
            }
        }
    }
    flat[layout.ma_offset()..layout.ma_offset() + q * k * k].copy_from_slice(&ma);
    for equation in 0..k {
        for column in 0..e {
            flat[layout.exog_offset() + equation * e + column] =
                coefficients[(d + column) * k + equation];
        }
    }
    let mut index = layout.sigma_offset();
    for row in 0..k {
        for column in 0..=row {
            flat[index] = factor[row * k + column];
            index += 1;
        }
    }
    Ok(flat)
}

/// Convert a reported parameter vector into optimiser coordinates: the
/// AR/MA blocks are projected into the stationary region (identity when
/// already there) and the Cholesky diagonal is logged.
fn unconstrained_from_flat(layout: &VarmaxLayout, flat: &[f64]) -> Result<Vec<f64>, SeriesError> {
    if flat.len() != layout.n_parameters || flat.iter().any(|value| !value.is_finite()) {
        return Err(SeriesError::NonFiniteResult);
    }
    let k = layout.shape.n_series;
    let mut raw = flat.to_vec();
    let ar = constrain_coefficients(
        &flat[layout.ar_offset()..layout.ar_offset() + layout.ar_entries],
        k,
        layout.shape.ar_order,
    )?;
    raw[layout.ar_offset()..layout.ar_offset() + layout.ar_entries].copy_from_slice(&ar);
    let ma_input: Vec<f64> = flat[layout.ma_offset()..layout.ma_offset() + layout.ma_entries]
        .iter()
        .map(|value| -value)
        .collect();
    let ma = constrain_coefficients(&ma_input, k, layout.shape.ma_order)?;
    for (slot, value) in raw[layout.ma_offset()..layout.ma_offset() + layout.ma_entries]
        .iter_mut()
        .zip(&ma)
    {
        *slot = *value;
    }
    let mut index = layout.sigma_offset();
    for row in 0..k {
        for column in 0..=row {
            if row == column {
                raw[index] = flat[index].ln();
            }
            index += 1;
        }
    }
    Ok(raw)
}

/// Deterministic optimiser starts (the two-step start, a zero-AR/MA
/// start and a half-shrunk start), all sharing the two-step trend,
/// exogenous and covariance values.
fn start_points(
    layout: &VarmaxLayout,
    endog: &[f64],
    exog: &[f64],
) -> Result<Vec<Vec<f64>>, SeriesError> {
    let base = unconstrained_from_flat(layout, &two_step_start(layout, endog, exog)?)?;
    let mut starts = Vec::with_capacity(VARMAX_STARTS);
    starts.push(base.clone());
    let mut zeros = base.clone();
    for slot in &mut zeros[layout.ar_offset()..layout.ma_offset() + layout.ma_entries] {
        *slot = 0.0;
    }
    starts.push(zeros);
    let mut half = base;
    for slot in &mut half[layout.ar_offset()..layout.ma_offset() + layout.ma_entries] {
        *slot *= 0.5;
    }
    starts.push(half);
    Ok(starts)
}

/// Worst-case work of one certified companion spectral-radius upper
/// bound of an `order x k x k` block: building the `m x m` companion and
/// its initial norm, then [`VARMAX_RADIUS_SQUARINGS`] dense `m x m`
/// products and Frobenius norms (`m = order*k`).
fn radius_upper_work(k: usize, order: usize) -> Result<u128, SeriesError> {
    if order == 0 {
        return Ok(0);
    }
    let state = k
        .checked_mul(order)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let square = state
        .checked_mul(state)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let cube = square
        .checked_mul(state)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let per_squaring = work(
        cube.checked_add(square)
            .ok_or(SeriesError::ArithmeticOverflow)?,
    );
    let build_and_norm = work(
        square
            .checked_mul(2)
            .ok_or(SeriesError::ArithmeticOverflow)?,
    );
    work(VARMAX_RADIUS_SQUARINGS)
        .checked_mul(per_squaring)
        .and_then(|value| value.checked_add(build_and_norm))
        .ok_or(SeriesError::ArithmeticOverflow)
}

/// Worst-case work of one stationarity retraction of an
/// `order x k x k` coefficient block: the initial certified bound and the
/// [`VARMAX_RADIUS_REFINEMENTS`] re-certifications.
fn retraction_work(k: usize, order: usize) -> Result<u128, SeriesError> {
    let checks = work(
        1usize
            .checked_add(VARMAX_RADIUS_REFINEMENTS)
            .ok_or(SeriesError::ArithmeticOverflow)?,
    );
    checks
        .checked_mul(radius_upper_work(k, order)?)
        .ok_or(SeriesError::ArithmeticOverflow)
}

/// Per-evaluation work units of one likelihood evaluation charged
/// against [`MAX_VARMAX_FIT_VISITS`]: one filter pass plus the Lyapunov
/// doubling solve (no stationarity retraction).
fn likelihood_work(layout: &VarmaxLayout) -> Result<u128, SeriesError> {
    let observations = work(layout.shape.n_obs);
    let series = work(layout.shape.n_series);
    let state = work(layout.state_dim);
    let cube = state
        .checked_mul(state)
        .and_then(|value| value.checked_mul(state))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let square = state
        .checked_mul(state)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let series_cube = series
        .checked_mul(series)
        .and_then(|value| value.checked_mul(series))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let per_observation = cube
        .checked_add(
            series
                .checked_mul(square)
                .ok_or(SeriesError::ArithmeticOverflow)?,
        )
        .and_then(|value| value.checked_add(series_cube))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let filter = observations
        .checked_mul(per_observation)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    // Doubling solve: 85 iterations x 3 products (A*P, (A*P)*A', A*A) <= 256 m^3.
    let lyapunov = cube
        .checked_mul(256)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    filter
        .checked_add(lyapunov)
        .ok_or(SeriesError::ArithmeticOverflow)
}

/// Per-evaluation work units of one optimiser evaluation: a likelihood
/// evaluation plus the AR and MA stationarity retractions.
fn per_evaluation_work(layout: &VarmaxLayout) -> Result<u128, SeriesError> {
    let stationarity = retraction_work(layout.shape.n_series, layout.shape.ar_order)?
        .checked_add(retraction_work(
            layout.shape.n_series,
            layout.shape.ma_order,
        )?)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    likelihood_work(layout)?
        .checked_add(stationarity)
        .ok_or(SeriesError::ArithmeticOverflow)
}

/// Worst-case work of one two-step-start least-squares equation: the
/// plain Householder QR (`rows * regressors^2`) plus, on a singular
/// design, the ridge normal equations (forming `X'X`: `rows *
/// regressors^2`, the dense solve: `regressors^3`).
fn least_squares_start_work(rows: usize, regressors: usize) -> Result<u128, SeriesError> {
    let square = regressors
        .checked_mul(regressors)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let cube = square
        .checked_mul(regressors)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    work(rows)
        .checked_mul(2)
        .and_then(|value| value.checked_mul(work(square)))
        .and_then(|value| value.checked_add(work(cube)))
        .ok_or(SeriesError::ArithmeticOverflow)
}

/// Work of the two-step OLS start: per-equation Householder QR of the
/// shared `rows x regressors` design (`k * rows * regressors^2`, the
/// same dominant term [`MAX_QR_WORK`] charges) plus the worst-case
/// ridge fallback on a rank-deficient design
/// ([`least_squares_start_work`]), and the no-intercept MA design on
/// the residuals.
fn start_work(layout: &VarmaxLayout) -> Result<u128, SeriesError> {
    let k = layout.shape.n_series;
    let n = layout.shape.n_obs;
    let p = layout.shape.ar_order;
    let q = layout.shape.ma_order;
    let rows = n
        .checked_sub(p)
        .ok_or(SeriesError::InsufficientObservations {
            observations: n,
            parameters: p,
        })?;
    let lag_regressors = p.checked_mul(k).ok_or(SeriesError::ArithmeticOverflow)?;
    let regressors = layout
        .shape
        .trend
        .count()
        .checked_add(layout.shape.n_exog)
        .and_then(|value| value.checked_add(lag_regressors))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let mut total = work(k)
        .checked_mul(least_squares_start_work(rows, regressors)?)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if q > 0 && rows > q * k + 1 {
        let ma_rows = rows - q;
        let ma_regressors = q.checked_mul(k).ok_or(SeriesError::ArithmeticOverflow)?;
        let ma_work = work(k)
            .checked_mul(least_squares_start_work(ma_rows, ma_regressors)?)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        total = total
            .checked_add(ma_work)
            .ok_or(SeriesError::ArithmeticOverflow)?;
    }
    Ok(total)
}

/// Work reserved outside the optimiser for one call: the two-step OLS
/// start, the quasi-Newton inverse-Hessian workspace
/// (`n_parameters^2`), the final stationarity check, the numerical
/// observed-information Hessian (`2 m^2` likelihood evaluations, the
/// fit export) and the forecast propagation.
fn reserved_work(
    layout: &VarmaxLayout,
    horizon: usize,
    with_hessian: bool,
) -> Result<u128, SeriesError> {
    let likelihood = likelihood_work(layout)?;
    let parameters = work(layout.n_parameters);
    let hessian = if with_hessian {
        parameters
            .checked_mul(parameters)
            .and_then(|value| value.checked_mul(2))
            .and_then(|value| value.checked_mul(likelihood))
            .ok_or(SeriesError::ArithmeticOverflow)?
    } else {
        0
    };
    let horizon_work = work(horizon)
        .checked_mul(likelihood)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let start = start_work(layout)?;
    let workspace = parameters
        .checked_mul(parameters)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let final_stationarity = radius_upper_work(layout.shape.n_series, layout.shape.ar_order)?;
    hessian
        .checked_add(horizon_work)
        .and_then(|value| value.checked_add(start))
        .and_then(|value| value.checked_add(workspace))
        .and_then(|value| value.checked_add(final_stationarity))
        .ok_or(SeriesError::ArithmeticOverflow)
}

/// Evaluation pool the work budget allows after the reserved
/// (Hessian/forecast) work: shared by the starts, the first one first.
fn evaluation_pool(
    layout: &VarmaxLayout,
    reserve: u128,
    operation: &'static str,
) -> Result<usize, SeriesError> {
    let per_evaluation = per_evaluation_work(layout)?;
    let available = work(MAX_VARMAX_FIT_VISITS)
        .saturating_sub(reserve)
        .checked_div(per_evaluation)
        .unwrap_or(0);
    let evaluations = available.min(VARMAX_MAX_EVALS as u128);
    if evaluations < VARMAX_MIN_EVALS as u128 {
        return Err(SeriesError::TooMuchWork {
            operation,
            work: work(VARMAX_MIN_EVALS)
                .saturating_mul(per_evaluation)
                .saturating_add(reserve),
            limit: MAX_VARMAX_FIT_VISITS,
        });
    }
    usize::try_from(evaluations).map_err(|_| SeriesError::ArithmeticOverflow)
}

/// Charge the full worst-case fit (the whole evaluation pool) plus the
/// reserved work against the budget (a safety net: the evaluation count
/// was already derived from the same budget).
fn check_fit_work(
    layout: &VarmaxLayout,
    evaluations: usize,
    reserve: u128,
    operation: &'static str,
) -> Result<(), SeriesError> {
    let per_evaluation = per_evaluation_work(layout)?;
    let fit = work(evaluations)
        .checked_mul(per_evaluation)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    checked_work(
        operation,
        fit.checked_add(reserve)
            .ok_or(SeriesError::ArithmeticOverflow)?,
        MAX_VARMAX_FIT_VISITS,
    )
}

/// A fitted VARMAX model shared by the two exports.
struct FittedVarmax {
    layout: VarmaxLayout,
    /// Reported parameters at the optimum.
    parameters: VarmaxParameters,
    /// Filtered model at the optimum.
    evaluation: VarmaxEvaluation,
}

impl FittedVarmax {
    /// AIC/BIC/HQIC of the fitted model, statsmodels' `MLEResults`
    /// formulas on the Gaussian likelihood.
    fn criteria(&self) -> (f64, f64, f64) {
        let log_likelihood = self.evaluation.log_likelihood();
        let parameters = count_as_f64(self.layout.n_parameters);
        let observations = count_as_f64(self.layout.shape.n_obs);
        (
            -2.0 * log_likelihood + 2.0 * parameters,
            -2.0 * log_likelihood + parameters * observations.ln(),
            -2.0 * log_likelihood + 2.0 * observations.ln().ln() * parameters,
        )
    }
}

/// Validate the layout, check the budget, run the multi-start fit and
/// verify the stationarity boundary.
fn fit_model(
    layout: &VarmaxLayout,
    endog: &[f64],
    exog: &[f64],
    horizon: usize,
    with_hessian: bool,
    operation: &'static str,
) -> Result<FittedVarmax, SeriesError> {
    let reserve = reserved_work(layout, horizon, with_hessian)?;
    let evaluations = evaluation_pool(layout, reserve, operation)?;
    check_fit_work(layout, evaluations, reserve, operation)?;
    let starts = start_points(layout, endog, exog)?;
    let (raw, log_likelihood) = optimise(layout, endog, exog, &starts, evaluations)?;
    let parameters = decode_unconstrained(layout, &raw)?;
    let evaluation = evaluate(layout, endog, exog, &parameters)?;
    if (evaluation.log_likelihood() - log_likelihood).abs() > 1e-6 * (1.0 + log_likelihood.abs()) {
        return Err(SeriesError::NonFiniteResult);
    }
    let radius =
        companion_upper_radius(&parameters.ar, layout.shape.n_series, layout.shape.ar_order)?;
    check_stationarity(radius)?;
    Ok(FittedVarmax {
        layout: *layout,
        parameters,
        evaluation,
    })
}

/// Reject a fitted AR polynomial on the retraction boundary: a certified
/// upper bound at [`VARMAX_MAX_RADIUS`] means the likelihood optimum wants
/// a non-stationary process and the reported model would be pinned to the
/// edge of the region rather than estimated.
fn check_stationarity(radius: f64) -> Result<(), SeriesError> {
    if radius >= VARMAX_MAX_RADIUS - 1e-9 {
        return Err(SeriesError::NonStationarySystem);
    }
    Ok(())
}

/// Numerical observed-information Hessian of the negative
/// log-likelihood in the reported coordinates.
///
/// A non-finite Hessian entry (a perturbed point the filter cannot
/// evaluate, including a diagonal with only one evaluable side - a
/// first difference over the squared step would estimate the slope,
/// not the curvature, and could inflate the Hessian by orders of
/// magnitude) is replaced by zero off the diagonal and by the largest
/// finite diagonal entry on it, so the result is always a finite
/// symmetric matrix with a positive diagonal.
fn observed_information_hessian<F>(objective: &F, flat: &[f64], base: f64) -> Vec<f64>
where
    F: Fn(&[f64]) -> f64,
{
    let m = flat.len();
    let mut hessian = vec![0.0_f64; m * m];
    for row in 0..m {
        let row_step = VARMAX_HESSIAN_STEP * flat[row].abs().max(1.0);
        let mut plus = flat.to_vec();
        plus[row] += row_step;
        let mut minus = flat.to_vec();
        minus[row] -= row_step;
        let forward = objective(&plus);
        let backward = objective(&minus);
        hessian[row * m + row] = match (forward.is_finite(), backward.is_finite()) {
            (true, true) => (forward - 2.0 * base + backward) / (row_step * row_step),
            // One-sided: no honest second difference without another
            // evaluation (the far point may not be evaluable either), so
            // the positive-diagonal repair below handles it.
            (true, false) | (false, true) | (false, false) => f64::NAN,
        };
        for column in 0..row {
            let column_step = VARMAX_HESSIAN_STEP * flat[column].abs().max(1.0);
            let mut plus_plus = flat.to_vec();
            plus_plus[row] += row_step;
            plus_plus[column] += column_step;
            let mut plus_minus = flat.to_vec();
            plus_minus[row] += row_step;
            plus_minus[column] -= column_step;
            let mut minus_plus = flat.to_vec();
            minus_plus[row] -= row_step;
            minus_plus[column] += column_step;
            let mut minus_minus = flat.to_vec();
            minus_minus[row] -= row_step;
            minus_minus[column] -= column_step;
            let corners = [
                objective(&plus_plus),
                objective(&plus_minus),
                objective(&minus_plus),
                objective(&minus_minus),
            ];
            let value = if corners.iter().all(|value| value.is_finite()) {
                (corners[0] - corners[1] - corners[2] + corners[3]) / (4.0 * row_step * column_step)
            } else {
                0.0
            };
            hessian[row * m + column] = value;
            hessian[column * m + row] = value;
        }
    }
    // Repair the non-finite / non-positive diagonal so the eigen fallback
    // always has a finite symmetric matrix to work with.
    let mut largest_diagonal = 0.0_f64;
    for index in 0..m {
        let value = hessian[index * m + index];
        if value.is_finite() && value > largest_diagonal {
            largest_diagonal = value;
        }
    }
    if largest_diagonal <= 0.0 {
        largest_diagonal = 1.0;
    }
    for index in 0..m {
        let value = hessian[index * m + index];
        if !(value.is_finite() && value > 0.0) {
            hessian[index * m + index] = largest_diagonal;
        }
    }
    hessian
}

/// Inverse of the observed information: the direct solve when every
/// variance is finite and positive, otherwise the eigenvalue-clipped
/// pseudo-inverse (a positive floor keeps every reciprocal finite and
/// the result positive definite).
fn inverse_observed_information(hessian: &[f64], m: usize) -> Result<Vec<f64>, SeriesError> {
    let mut identity = vec![0.0_f64; m * m];
    for index in 0..m {
        identity[index * m + index] = 1.0;
    }
    let direct = solve_linear_system(hessian, &identity, m, m);
    let usable = match &direct {
        Ok(candidate) => (0..m).all(|index| {
            let variance = candidate[index * m + index];
            variance.is_finite() && variance > 0.0
        }),
        Err(_) => false,
    };
    if usable {
        return direct;
    }
    let (values, vectors) = symmetric_eigen(hessian, m)?;
    let largest = values
        .iter()
        .fold(0.0_f64, |acc, &value| acc.max(value.abs()));
    let floor = if largest > 0.0 { largest * 1e-8 } else { 1e-12 };
    let mut inverse = vec![0.0_f64; m * m];
    for (index, &value) in values.iter().enumerate() {
        let reciprocal = 1.0 / value.max(floor);
        for row in 0..m {
            for column in 0..m {
                inverse[row * m + column] +=
                    vectors[row * m + index] * reciprocal * vectors[column * m + index];
            }
        }
    }
    Ok(inverse)
}

/// Standard errors of the reported parameters: the square roots of the
/// diagonal of the inverse observed information (numerical Hessian of
/// the negative log-likelihood in the reported coordinates, central
/// differences).
///
/// A non-finite Hessian entry is repaired and a singular or indefinite
/// Hessian is inverted after clipping its eigenvalues to a positive
/// floor (see the two helpers), so a successful fit always reports
/// finite standard errors even when the raw numerical Hessian is not
/// invertible.
fn standard_errors(
    layout: &VarmaxLayout,
    endog: &[f64],
    exog: &[f64],
    flat: &[f64],
) -> Result<Vec<f64>, SeriesError> {
    let m = flat.len();
    let objective = |theta: &[f64]| -> f64 {
        match decode_flat(layout, theta)
            .and_then(|parameters| evaluate(layout, endog, exog, &parameters))
            .map(|evaluation| -evaluation.log_likelihood())
        {
            Ok(value) if value.is_finite() => value,
            _ => f64::INFINITY,
        }
    };
    let base = objective(flat);
    if !base.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let hessian = observed_information_hessian(&objective, flat, base);
    let covariance = inverse_observed_information(&hessian, m)?;
    let mut errors = vec![0.0_f64; m];
    for index in 0..m {
        let variance = covariance[index * m + index];
        if !(variance.is_finite() && variance > 0.0) {
            return Err(SeriesError::NonFiniteResult);
        }
        errors[index] = variance.sqrt();
    }
    Ok(errors)
}

/// Fit a stationary VARMAX(p, q) with a trend and optional exogenous
/// columns by multivariate Kalman-filter MLE (§10.20).
pub(crate) fn compute_varmax_fit(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    ar_order: u32,
    ma_order: u32,
    trend: &str,
) -> Result<Vec<f64>, SeriesError> {
    let layout = validate_varmax_inputs(endog, n_series, exog, n_exog, ar_order, ma_order, trend)?;
    let output_entries = layout
        .n_parameters
        .checked_mul(2)
        .and_then(|value| value.checked_add(4))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if output_entries > MAX_MULTISERIES_ENTRIES {
        return Err(SeriesError::TooManyEntries {
            count: work(output_entries),
            limit: MAX_MULTISERIES_ENTRIES,
        });
    }
    let fitted = fit_model(&layout, endog, exog, 0, true, "varmax_fit_series")?;
    let flat = fitted.parameters.clone().into_flat();
    let errors = standard_errors(&layout, endog, exog, &flat)?;
    let (aic, bic, hqic) = fitted.criteria();
    let mut output = flat;
    output.extend(errors);
    output.extend([fitted.evaluation.log_likelihood(), aic, bic, hqic]);
    Ok(output)
}

/// Fit a VARMAX(p, q) and forecast it `steps` ahead with the caller's
/// future exogenous path and optional prediction intervals (§10.20).
#[allow(
    clippy::too_many_arguments,
    reason = "the internal pipeline takes the whole documented export signature (matrix, exog matrix, orders, trend, horizon, future exog path and interval level)"
)]
pub(crate) fn compute_varmax_forecast(
    endog: &[f64],
    n_series: u32,
    exog: &[f64],
    n_exog: u32,
    ar_order: u32,
    ma_order: u32,
    trend: &str,
    steps: u32,
    exog_future: &[f64],
    alpha: f64,
) -> Result<Vec<f64>, SeriesError> {
    let layout = validate_varmax_inputs(endog, n_series, exog, n_exog, ar_order, ma_order, trend)?;
    if steps == 0 {
        return Err(SeriesError::InvalidHorizon { horizon: 0 });
    }
    let steps = count_to_usize(steps)?;
    let horizon_entries = steps
        .checked_mul(layout.shape.n_series)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if horizon_entries > MAX_FORECAST_POINTS {
        return Err(SeriesError::TooManyForecasts {
            horizon: u32::try_from(steps).unwrap_or(u32::MAX),
            limit: MAX_FORECAST_POINTS / layout.shape.n_series.max(1),
        });
    }
    validate_future_exog(exog_future, steps, n_exog)?;
    let significance = parse_confint_alpha(alpha)?;
    if significance.is_some() {
        // The interval layout is [forecasts, lower, upper]: the point cap
        // alone would let it return three times MAX_MULTISERIES_ENTRIES.
        let output_entries = horizon_entries
            .checked_mul(3)
            .ok_or(SeriesError::ArithmeticOverflow)?;
        if output_entries > MAX_MULTISERIES_ENTRIES {
            return Err(SeriesError::TooManyEntries {
                count: work(output_entries),
                limit: MAX_MULTISERIES_ENTRIES,
            });
        }
    }
    let fitted = fit_model(&layout, endog, exog, steps, false, "varmax_forecast_series")?;
    let k = layout.shape.n_series;
    let n = layout.shape.n_obs;
    let e = layout.shape.n_exog;
    let trend = layout.shape.trend;
    let mut future_intercepts = vec![0.0_f64; steps * k];
    for step in 0..steps {
        let t = n.checked_add(step).ok_or(SeriesError::ArithmeticOverflow)?;
        for equation in 0..k {
            let mut value = 0.0_f64;
            for term in 0..trend.count() {
                value +=
                    fitted.parameters.trend[equation * trend.count() + term] * trend.term(term, t);
            }
            for column in 0..e {
                value +=
                    fitted.parameters.exog[equation * e + column] * exog_future[step * e + column];
            }
            if !value.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            future_intercepts[step * k + equation] = value;
        }
    }
    let (forecasts, variances) = forecast_multivariate(
        &fitted.evaluation.state_space,
        &fitted.evaluation.outcome.filtered_state,
        &fitted.evaluation.outcome.filtered_covariance,
        &future_intercepts,
        steps,
    )?;
    match significance {
        None => Ok(forecasts),
        Some(alpha) => {
            // The symmetric lower-tail form stays accurate when
            // `1 - alpha/2` rounds to 1 (which would make the direct
            // upper-tail quantile NaN); parse_confint_alpha already
            // guarantees 0 < alpha < 1.
            let quantile = -normal_ppf(alpha / 2.0);
            if !quantile.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            let mut lower = Vec::with_capacity(forecasts.len());
            let mut upper = Vec::with_capacity(forecasts.len());
            for (&forecast, &variance) in forecasts.iter().zip(&variances) {
                if !(forecast.is_finite() && variance.is_finite() && variance >= 0.0) {
                    return Err(SeriesError::NonFiniteResult);
                }
                let half = quantile * variance.sqrt();
                let low = forecast - half;
                let high = forecast + half;
                if !(half.is_finite() && low.is_finite() && high.is_finite()) {
                    return Err(SeriesError::NonFiniteResult);
                }
                lower.push(low);
                upper.push(high);
            }
            let mut output = forecasts;
            output.extend(lower);
            output.extend(upper);
            Ok(output)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// statsmodels `VARMAX(order=(1, 1), trend="c")` reference on a seeded
    /// 2-series sample with one exogenous column: the Gaussian
    /// log-likelihood at its fitted parameters must match exactly.
    #[test]
    fn log_likelihood_matches_statsmodels_at_reference_parameters() {
        let endog: [f64; 80] = [
            0.5889495810481806,
            -0.1081177050803071,
            0.5586160514584582,
            -0.8093277156485259,
            1.1594500904329337,
            -0.8418789920144764,
            1.3308339857980187,
            -0.01716571594892624,
            1.3536331396398054,
            -0.6005594156539678,
            1.408360601788691,
            -1.0242822174983337,
            0.997010853545581,
            -0.8977146381513956,
            0.8537289596881822,
            -0.7584446730137628,
            0.9517372604422059,
            -0.7073889553194378,
            1.0443758346598118,
            -0.5684303115860644,
            1.1645531852238278,
            -0.5474832858589965,
            1.1343655405762174,
            -0.5717639760101577,
            1.2027887270397866,
            -0.44229503173433893,
            1.275965004715121,
            -0.37500811304369724,
            1.037037148449068,
            0.5387524518776572,
            0.6374753431931068,
            0.33922214707147813,
            0.589974361310275,
            0.054637153137577,
            0.30434187704165994,
            -0.5038865175261554,
            0.73452786379081,
            -1.3508369629222374,
            1.0581197242711453,
            -0.6884605030115702,
            1.330657706237444,
            -0.09720224149430012,
            0.7322858400747361,
            -0.4030180083600128,
            1.3504868003673227,
            -0.10558425802055615,
            1.7247253747924136,
            0.47679028305135895,
            1.53539251177378,
            0.49273814083504736,
            0.5154790369850241,
            -0.31324792663951395,
            0.8332048606573528,
            -0.4466116145286617,
            1.1675340341167288,
            -0.3147656440978121,
            1.2987707836717952,
            -0.5930980382838099,
            1.1920235383687379,
            0.4998561552862345,
            0.908885423023639,
            0.02943265507878956,
            0.6723441680205537,
            0.009349188925041496,
            0.6870494213340611,
            -0.728484041250572,
            0.7959891823734642,
            -0.9439369771359936,
            1.121520773046497,
            -0.9644974731820244,
            1.0538398347023799,
            -1.030650815417443,
            1.291368483667386,
            -1.137053280577582,
            1.2322329855688563,
            -1.5224866936206927,
            1.2497943674719614,
            -0.9014679820953516,
            1.054538590048818,
            -0.05741246770726599,
        ];
        let exog: [f64; 40] = [
            0.19246031830902732,
            0.46131573632768247,
            0.243892883366673,
            -1.7969794203608835,
            0.1686512527517491,
            -0.6060639685941027,
            -0.2011049276951938,
            -0.21442391650257855,
            -1.2184077653121654,
            -0.7454910964396204,
            -0.053086282639708486,
            -0.6147855726664877,
            0.2848332732591646,
            0.6456912693691731,
            -0.4746733793676651,
            1.2968739027610348,
            -0.046614817931896216,
            0.10322442768331883,
            -0.2876773669620766,
            -0.6550749550125453,
            0.03656550581826789,
            -0.34269730031861384,
            -1.0600815479592007,
            -0.20468975379651191,
            -0.9144938681887748,
            1.7798188817785907,
            -0.9878972220077792,
            1.1116080943479176,
            0.49715993713323564,
            0.2496298776515922,
            0.7594233474591017,
            -1.6127248754827879,
            0.5415789544010636,
            0.3028204412892081,
            -0.870267555489593,
            0.8069843264992175,
            -0.9305023005159399,
            0.038544313606952124,
            -0.05898002310658229,
            0.09005612162024283,
        ];
        let parameters: [f64; 15] = [
            0.4551014492200912,
            -0.7682254576647989,
            0.4113668574911929,
            -0.3379213326610256,
            0.48616419047858406,
            0.3797869725125711,
            0.2180769150672438,
            0.23709247606895367,
            0.051239539864946525,
            0.4338061087663556,
            -0.08759423296012876,
            -0.14899996418692465,
            0.21717998769143876,
            0.04513203349257671,
            0.36919196098482543,
        ];
        let layout = validate_varmax_inputs(&endog, 2, &exog, 1, 1, 1, "c").unwrap();
        let decoded = decode_flat(&layout, &parameters).unwrap();
        let evaluation = evaluate(&layout, &endog, &exog, &decoded).unwrap();
        let expected = -13.38088871382202_f64;
        assert!(
            (evaluation.log_likelihood() - expected).abs() < 1e-9,
            "log-likelihood {} != statsmodels {expected}",
            evaluation.log_likelihood()
        );
        // Full fit: the optimiser must reach at least the reference
        // likelihood from the two-step start.
        let fitted = fit_model(&layout, &endog, &exog, 0, true, "varmax_fit_series").unwrap();
        assert!(fitted.evaluation.log_likelihood() >= expected - 1e-4);
    }

    #[test]
    fn stationarity_boundary_is_rejected() {
        assert_eq!(
            check_stationarity(VARMAX_MAX_RADIUS).unwrap_err(),
            SeriesError::NonStationarySystem
        );
        assert!(check_stationarity(0.5).is_ok());
    }

    #[test]
    fn stationarity_retraction_keeps_the_companion_inside() {
        // A clearly explosive VAR(2) block is projected into the region.
        let explosive = [1.4, 0.3, -0.2, 0.9, 0.5, -0.4, 0.2, 0.1];
        assert!(
            companion_upper_radius(&explosive, 2, 2).unwrap() > VARMAX_MAX_RADIUS,
            "the input must be outside the region for the retraction to run"
        );
        let constrained = constrain_coefficients(&explosive, 2, 2).unwrap();
        // The certified upper bound (never an underestimate) is what the
        // retraction guarantees.
        let upper = companion_upper_radius(&constrained, 2, 2).unwrap();
        assert!(upper <= VARMAX_MAX_RADIUS, "upper {upper}");
        // An already-stationary block is returned unchanged.
        let small = [0.2, 0.0, 0.0, 0.1];
        assert_eq!(constrain_coefficients(&small, 2, 1).unwrap(), small);
        // The empty block is empty.
        assert!(constrain_coefficients(&[], 2, 0).unwrap().is_empty());
    }

    #[test]
    fn companion_upper_radius_reads_the_equation_major_layout() {
        // p = 2, k = 2 with A_1 = 0.5 I and A_2 = 0.3 I in the documented
        // equation-major layout: each coordinate is the AR(2)
        // lambda^2 - 0.5 lambda - 0.3, so rho = (0.5 + sqrt(1.45)) / 2.
        let mut coefficients = [0.0_f64; 8];
        // Index of (equation, lag, source) in the equation-major layout.
        let at = |equation: usize, lag: usize, source: usize| (equation * 2 + lag) * 2 + source;
        coefficients[at(0, 0, 0)] = 0.5;
        coefficients[at(1, 0, 1)] = 0.5;
        coefficients[at(0, 1, 0)] = 0.3;
        coefficients[at(1, 1, 1)] = 0.3;
        let expected = (0.5 + (0.25 + 1.2_f64).sqrt()) / 2.0;
        let upper = companion_upper_radius(&coefficients, 2, 2).unwrap();
        assert!(
            upper >= expected && upper - expected < 1e-6,
            "upper {upper}"
        );
        // Retracting an already-stationary block leaves it unchanged.
        assert_eq!(
            constrain_coefficients(&coefficients, 2, 2).unwrap(),
            coefficients
        );
    }

    #[test]
    fn covariance_parameterisation_is_always_positive_definite() {
        let layout = validate_varmax_inputs(
            &[0.5, -0.2, 0.9, 0.1, 1.1, 0.4, 0.3, -0.6, 0.7, 0.2],
            2,
            &[],
            0,
            1,
            0,
            "c",
        )
        .unwrap();
        // Any raw values decode to a positive-definite Sigma: the
        // diagonal is exp(raw) > 0, so L is non-singular by construction.
        let mut raw = vec![0.0_f64; layout.n_parameters];
        raw[layout.sigma_offset()] = -2.0;
        raw[layout.sigma_offset() + 1] = 0.7;
        raw[layout.sigma_offset() + 2] = -1.5;
        let parameters = decode_unconstrained(&layout, &raw).unwrap();
        let factor = cholesky_matrix(&parameters.chol, 2).unwrap();
        let mut sigma = [0.0_f64; 4];
        for row in 0..2 {
            for column in 0..2 {
                for inner in 0..=row.min(column) {
                    sigma[row * 2 + column] += factor[row * 2 + inner] * factor[column * 2 + inner];
                }
            }
        }
        assert!(sigma[0] > 0.0);
        assert!(sigma[0] * sigma[3] - sigma[1] * sigma[2] > 0.0);
    }

    #[test]
    fn one_sided_hessian_is_repaired_not_inflated() {
        // f = 4 x0^2 + x1^2 above x1 = 0.4 and +inf below: at
        // [0, 0.4] coordinate 1 has only a forward point. A first
        // difference over h^2 would report f'/h ~ 8000 there and shrink
        // the standard error by two orders of magnitude; the documented
        // repair instead reuses the largest finite diagonal.
        let objective = |point: &[f64]| {
            if point[1] < 0.4 {
                f64::INFINITY
            } else {
                4.0 * point[0] * point[0] + point[1] * point[1]
            }
        };
        let hessian = observed_information_hessian(&objective, &[0.0, 0.4], 0.16);
        assert!((hessian[0] - 8.0).abs() < 1e-6, "two-sided {}", hessian[0]);
        assert!(
            (hessian[3] - 8.0).abs() < 1e-6,
            "one-sided diagonal {} must be repaired to the largest finite diagonal",
            hessian[3]
        );
        assert_eq!(hessian[1], 0.0);
        assert_eq!(hessian[2], 0.0);
        // The resulting variance is the repair's, not the 1/h^2 blow-up:
        // 1/8 rather than ~1/8000 (a 30x smaller standard error).
        let covariance = inverse_observed_information(&hessian, 2).unwrap();
        assert!(
            (covariance[3] - 0.125).abs() < 1e-9,
            "repaired variance {}",
            covariance[3]
        );
    }

    #[test]
    fn inverse_observed_information_clips_indefinite_and_singular_hessians() {
        // [[1, 2], [2, 1]] has eigenvalues 3 and -1: the direct inverse has
        // a negative variance, so the eigenvalue-clipped fallback runs.
        let indefinite = inverse_observed_information(&[1.0, 2.0, 2.0, 1.0], 2).unwrap();
        assert!(indefinite.iter().all(|value| value.is_finite()));
        assert!(indefinite[0] > 0.0 && indefinite[3] > 0.0);
        // The singular all-ones matrix cannot be solved directly either.
        let singular = inverse_observed_information(&[1.0, 1.0, 1.0, 1.0], 2).unwrap();
        assert!(singular.iter().all(|value| value.is_finite()));
        assert!(singular[0] > 0.0 && singular[3] > 0.0);
        // A positive-definite matrix keeps the direct solve.
        let regular = inverse_observed_information(&[2.0, 0.0, 0.0, 4.0], 2).unwrap();
        assert!((regular[0] - 0.5).abs() < 1e-12);
        assert!((regular[3] - 0.25).abs() < 1e-12);
    }
}
