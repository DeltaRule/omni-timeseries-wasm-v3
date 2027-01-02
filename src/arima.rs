//! ARIMA-family, AR-with-exog, direct multi-step AR, and residual
//! diagnostics (§10.13): conditional-sum-of-squares ARIMA/SARIMA
//! fitting with a deterministic bounded optimiser, flat exogenous
//! regressors (training and future rows), psi-weight prediction
//! intervals, and Ljung-Box / residual-ACF diagnostics. The legacy
//! recursive OLS AR(p) in `forecast.rs` is unchanged and stays the
//! default AR export.

use crate::error::SeriesError;
use crate::forecast::{compute_training_metrics, nelder_mead, validate_forecast_horizon};
use crate::limits::{
    MAX_ARIMA_FIT_VISITS, MAX_ARIMA_STAGE_ENTRIES, MAX_AUTOCORRELATION_PAIR_VISITS,
    MAX_DESIGN_ENTRIES, MAX_QR_WORK,
};
use crate::special_functions::{gamma_q, normal_ppf};
use crate::stats::least_squares_qr;
use crate::validation::{
    checked_work, compute_mean, finite_checked, parse_confint_alpha, parse_forecast_criterion,
    validate_exog_matrix, validate_future_exog, validate_series, ForecastCriterion,
};

/// Count of an in-memory slice/shape as `f64` (exact far below 2^53).
const fn count_f64(count: usize) -> f64 {
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let value = count as f64;
    value
}

/// Number of deterministic starts for the ARIMA CSS optimiser
/// (see [`arima_starts`]); kept in step with its pattern list.
const ARIMA_N_STARTS: usize = 6;

/// Nelder-Mead evaluation budget per start for the ARIMA CSS fits.
const ARIMA_MAX_EVALS_PER_START: usize = 400;

/// Polish restarts (fresh simplex at the incumbent best point)
/// after the multi-start search: the CSS surface has flat valleys
/// (weakly identified MA coefficients) where a single simplex
/// shrinks to the value tolerance far from the optimum.
const ARIMA_POLISH_ROUNDS: usize = 2;

/// Deterministic multi-start points (raw partial-autocorrelation
/// coordinates) for the ARIMA CSS optimiser: uniform bases
/// `0 / ±0.5 / 1`, plus the two mixed-sign patterns (AR factors
/// positive with MA factors negative and vice versa) that reach
/// the ARMA cancellation ridge (`phi` near 1 against a negative
/// MA coefficient) uniform starts miss. See §10.13.
fn arima_starts(spec: ArimaSpec) -> Vec<Vec<f64>> {
    let dim = spec.dim();
    let counts = [spec.p, spec.big_p, spec.q, spec.big_q];
    let mixed = |ar_base: f64, ma_base: f64| -> Vec<f64> {
        let mut start = Vec::with_capacity(dim);
        for (group, &count) in counts.iter().enumerate() {
            let base = if group < 2 { ar_base } else { ma_base };
            start.extend(std::iter::repeat_n(base, count));
        }
        start
    };
    vec![
        vec![0.0; dim],
        vec![0.5; dim],
        vec![-0.5; dim],
        vec![1.0; dim],
        mixed(1.0, -1.0),
        mixed(-1.0, 1.0),
    ]
}

/// Largest non-seasonal order in an ARIMA criterion search (the
/// explicit-order path has no such cap; the cap only bounds the
/// enumerated grid, while the summed candidate work is checked
/// separately against `MAX_ARIMA_FIT_VISITS`).
const ARIMA_SEARCH_MAX_ORDER_CAP: usize = 10;

/// One ARIMA specification (orders already converted to `usize`
/// after the caller's `u64` domain pre-checks).
#[derive(Debug, Clone, Copy)]
struct ArimaSpec {
    p: usize,
    d: usize,
    q: usize,
    big_p: usize,
    big_d: usize,
    big_q: usize,
    seasonal: usize,
    d_u32: u32,
    big_d_u32: u32,
}

impl ArimaSpec {
    /// Total lag removed by all differencing stages.
    const fn total_lag(self) -> usize {
        self.d + self.big_d * self.seasonal
    }

    /// Expanded AR/MA degrees (`p + P*s`, `q + Q*s`).
    const fn degrees(self) -> (usize, usize) {
        (
            self.p + self.big_p * self.seasonal,
            self.q + self.big_q * self.seasonal,
        )
    }

    /// Raw optimiser dimension (`p + P + q + Q`).
    const fn dim(self) -> usize {
        self.p + self.big_p + self.q + self.big_q
    }

    /// Whether the intercept is estimated (statsmodels `ARIMA`
    /// default trend: a constant only when nothing is differenced).
    const fn has_intercept(self) -> bool {
        self.d == 0 && self.big_d == 0
    }
}

/// Core CSS fit result before the flat boundary layout is assembled.
///
/// `mae`/`rmse`/`mape` are placeholders (`0.0`) until
/// [`with_arima_training_metrics`] fills them over the retained
/// `fitted` window: the AIC/BIC search must score every candidate
/// before any candidate's raw-scale metrics are computed (§10.12
/// precedent), so a zero actual inside a losing candidate's own
/// metric window cannot abort the search before scoring.
#[derive(Debug)]
struct ArimaFit {
    forecasts: Vec<f64>,
    residuals: Vec<f64>,
    lower: Option<Vec<f64>>,
    upper: Option<Vec<f64>>,
    sse: f64,
    nobs: usize,
    params: usize,
    fitted: Vec<f64>,
    fitted_start_index: usize,
    mae: f64,
    rmse: f64,
    mape: f64,
}

/// ARIMA coefficients from partial autocorrelations in `(-1, 1)` via
/// the Levinson recursion: the resulting polynomial
/// `1 - a_1 B - .. - a_k B^k` has roots outside the unit circle, so
/// AR factors built this way are stationary and MA factors built
/// this way are invertible for every optimiser point.
pub(crate) fn pacf_to_coeffs(pacf: &[f64]) -> Vec<f64> {
    // Plain arithmetic by design: inputs are `tanh` outputs in
    // (-1, 1) (or NaN if an optimiser point went non-finite, which
    // then propagates to a non-finite objective the caller maps
    // to +inf). Coefficients of a stationary polynomial are
    // bounded, so no finite result can overflow here.
    if pacf.is_empty() {
        return Vec::new();
    }
    let mut coeffs = vec![pacf[0]];
    for k in 2..=pacf.len() {
        let pi = pacf[k - 1];
        let mut next = Vec::with_capacity(k);
        for j in 1..k {
            let forward = coeffs[j - 1];
            let mirrored = coeffs[k - j - 1];
            next.push(forward - pi * mirrored);
        }
        next.push(pi);
        coeffs = next;
    }
    coeffs
}

/// Convolution of two polynomials (coefficient vectors, index = power).
/// Callers guarantee both are non-empty (polynomials with a constant term).
fn convolve(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; a.len() + b.len() - 1];
    for (i, &av) in a.iter().enumerate() {
        for (j, &bv) in b.iter().enumerate() {
            out[i + j] += av * bv;
        }
    }
    out
}

/// Expanded coefficients of `(1 - sum a_i B^i)(1 - sum b_j B^{s*j})`
/// written as `1 - sum A_i B^i`: returns `[A_1, .., A_deg]`, the
/// lags used by the recursion `w_t = sum A_i w_{t-i} + ...`.
fn expand_multiplicative(nonseasonal: &[f64], seasonal: &[f64], period: usize) -> Vec<f64> {
    if seasonal.is_empty() || period == 0 {
        return nonseasonal.to_vec();
    }
    let degree = nonseasonal.len() + seasonal.len() * period;
    let mut poly_a = vec![0.0_f64; degree + 1];
    poly_a[0] = 1.0;
    for (index, &coef) in nonseasonal.iter().enumerate() {
        poly_a[index + 1] = -coef;
    }
    let mut poly_b = vec![0.0_f64; degree + 1];
    poly_b[0] = 1.0;
    for (index, &coef) in seasonal.iter().enumerate() {
        poly_b[(index + 1) * period] = -coef;
    }
    let product = convolve(&poly_a, &poly_b);
    let mut expanded = Vec::with_capacity(degree);
    for &coef in product.get(1..=degree).unwrap_or(&[]) {
        expanded.push(-coef);
    }
    expanded
}

/// One-step-ahead psi weights: `psi[0] = 1`,
/// `psi_j = sum_i alpha_i psi_{j-i} + theta_j` (theta past its
/// degree is 0). `alpha` are the coefficients of
/// `z_t = sum alpha_i z_{t-i} + e_t + sum theta_j e_{t-j}`.
/// Plain arithmetic: an overflowing weight becomes inf/NaN and
/// the caller's half-width finite check rejects it.
fn psi_weights(alpha: &[f64], theta: &[f64], horizon: usize) -> Vec<f64> {
    let mut psi = Vec::with_capacity(horizon);
    for j in 0..horizon {
        if j == 0 {
            psi.push(1.0);
            continue;
        }
        let mut value = 0.0_f64;
        let upper = alpha.len().min(j);
        for i in 1..=upper {
            value += alpha[i - 1] * psi[j - i];
        }
        if j <= theta.len() {
            value += theta[j - 1];
        }
        psi.push(value);
    }
    psi
}

/// Prediction-interval half-widths from psi weights:
/// `z * sqrt(sigma2 * sum_{j<h} psi_j^2)` for steps `1..=horizon`.
fn interval_half_widths(psi: &[f64], sigma2: f64, z: f64) -> Result<Vec<f64>, SeriesError> {
    let mut cumulative = 0.0_f64;
    let mut widths = Vec::with_capacity(psi.len());
    for &weight in psi {
        cumulative += weight * weight;
        let half = finite_checked(z * (sigma2 * cumulative).sqrt())?;
        widths.push(half);
    }
    Ok(widths)
}

/// Differencing stages (`d` regular lags of 1, then `D` seasonal
/// lags of `s`), in application order.
fn differencing_lags(spec: ArimaSpec) -> Vec<usize> {
    let mut lags = Vec::with_capacity(spec.d + spec.big_d);
    lags.extend(std::iter::repeat_n(1, spec.d));
    lags.extend(std::iter::repeat_n(spec.seasonal, spec.big_d));
    lags
}

/// Differenced series `w_t` for original indices
/// `total_lag..n` (stage order as in [`differencing_lags`]).
fn differenced_values(values: &[f64], lags: &[usize]) -> Result<Vec<f64>, SeriesError> {
    let mut current = values.to_vec();
    for &lag in lags {
        let mut next = Vec::with_capacity(current.len() - lag);
        for index in lag..current.len() {
            next.push(finite_checked(current[index] - current[index - lag])?);
        }
        current = next;
    }
    Ok(current)
}

/// Differenced flat exog matrix (same stages), rows aligned to the
/// differenced series.
fn differenced_exog(
    exog: &[f64],
    rows: usize,
    cols: usize,
    lags: &[usize],
) -> Result<Vec<f64>, SeriesError> {
    if cols == 0 {
        return Ok(Vec::new());
    }
    let mut current = exog.to_vec();
    let mut current_rows = rows;
    for &lag in lags {
        let mut next = vec![0.0_f64; (current_rows - lag) * cols];
        for row in 0..current_rows - lag {
            for col in 0..cols {
                let later = current[(row + lag) * cols + col];
                let earlier = current[row * cols + col];
                next[row * cols + col] = finite_checked(later - earlier)?;
            }
        }
        current = next;
        current_rows -= lag;
    }
    Ok(current)
}

/// Aligned differencing stages of `z` (stage 0 is `z` itself; stage
/// `k` holds `stage_{k-1}[t] - stage_{k-1}[t - lag_k]` from its
/// first defined index `sum(lags[..k])` on, `0.0` placeholders
/// before — those entries are never read by the inversion, whose
/// indices always satisfy `t - lag_k >= sum(lags[..k])`).
fn aligned_stages(z: &[f64], lags: &[usize]) -> Vec<Vec<f64>> {
    let n = z.len();
    let mut stages = vec![z.to_vec()];
    let mut cumulative = 0_usize;
    for &lag in lags {
        cumulative += lag;
        let previous_index = stages.len() - 1;
        let previous = &stages[previous_index];
        let mut stage = vec![0.0_f64; n];
        for index in cumulative..n {
            stage[index] = previous[index] - previous[index - lag];
        }
        stages.push(stage);
    }
    stages
}

/// Result of one CSS objective evaluation at a raw coordinate point.
#[derive(Debug)]
struct CssEval {
    sse: f64,
    gamma: Vec<f64>,
    residuals: Vec<f64>,
    ar: Vec<f64>,
    ma: Vec<f64>,
}

/// One CSS objective evaluation: expanded AR/MA factors from the raw
/// coordinates `x` (partial autocorrelations via `tanh`), residuals
/// with the linear parameters profiled out exactly (least squares
/// over the intercept/exog sensitivities), and the SSE over
/// `t >= t0` of the differenced series.
#[allow(
    clippy::too_many_arguments,
    reason = "the CSS evaluation state is flat slices/scalars by design (spec, differenced series/exog, window start)"
)]
fn arima_css_eval(
    spec: ArimaSpec,
    wdiff_y: &[f64],
    dx: &[f64],
    k_exog: usize,
    t0: usize,
    x: &[f64],
) -> Result<CssEval, SeriesError> {
    let has_c = spec.has_intercept();
    let c_offset = usize::from(has_c);
    // Unpack the four partial-autocorrelation groups.
    let mut groups: [Vec<f64>; 4] = Default::default();
    let counts = [spec.p, spec.big_p, spec.q, spec.big_q];
    let mut cursor = 0_usize;
    for (slot, &count) in groups.iter_mut().zip(counts.iter()) {
        let mut pacf = Vec::with_capacity(count);
        for &raw in x.get(cursor..cursor + count).unwrap_or(&[]) {
            pacf.push(raw.tanh());
        }
        cursor += count;
        *slot = pacf_to_coeffs(&pacf);
    }
    let ar = expand_multiplicative(&groups[0], &groups[1], spec.seasonal);
    // The MA factors use the plus convention
    // `w_t = ... + sum ma_j e_{t-j} + e_t`, so their coefficients
    // are the negated AR-form expansion: with
    // `Theta(B) = (1 - a B)(1 - b B^s)`, `ma_1 = -a`, `ma_s = -b`
    // and the cross term `ma_{s+1} = +a*b = ma_1 * ma_s` (the
    // AR-form expansion would give `-a*b`).
    let ma_expanded = expand_multiplicative(&groups[2], &groups[3], spec.seasonal);
    let mut ma = Vec::with_capacity(ma_expanded.len());
    for &coef in &ma_expanded {
        ma.push(-coef);
    }
    let m = wdiff_y.len();
    let g = c_offset + k_exog;
    let mut u = vec![0.0_f64; m];
    let mut de = vec![0.0_f64; m * g];
    for t in 0..m {
        // Initial residuals before the SSE window are zero (the
        // CSS convention): they are not computed from the first
        // observations, whose huge would-be residuals would
        // otherwise propagate into the scored window through the
        // MA terms.
        if t < t0 {
            continue;
        }
        let mut value = wdiff_y[t];
        if has_c {
            de[t * g] = -1.0;
        }
        if k_exog > 0 {
            for col in 0..k_exog {
                de[t * g + c_offset + col] = -dx[t * k_exog + col];
            }
        }
        // t >= t0 >= every expanded lag, so all lagged terms exist.
        // Plain arithmetic in this objective loop by design: an
        // overflowing evaluation produces inf/NaN residuals, hence
        // a non-finite SSE the objective maps to +inf (and the
        // profile QR rejects non-finite designs itself) — the same
        // outcome as per-term finite checks, without them.
        for (index, &coef) in ar.iter().enumerate() {
            let lag = index + 1;
            value -= coef * wdiff_y[t - lag];
            if k_exog > 0 {
                for col in 0..k_exog {
                    let slot = t * g + c_offset + col;
                    de[slot] += coef * dx[(t - lag) * k_exog + col];
                }
            }
        }
        for (index, &coef) in ma.iter().enumerate() {
            let lag = index + 1;
            value -= coef * u[t - lag];
            if g > 0 {
                for col in 0..g {
                    let slot = t * g + col;
                    de[slot] -= coef * de[(t - lag) * g + col];
                }
            }
        }
        u[t] = value;
    }
    // Profile out the linear parameters: e = u + de * gamma, so the
    // least-squares problem is min ||u - (-de) gamma|| over t >= t0.
    let gamma = if g > 0 {
        let rows = m - t0;
        let stride = g + 1;
        let mut augmented = vec![0.0_f64; rows * stride];
        for (row, t) in (t0..m).enumerate() {
            for col in 0..g {
                augmented[row * stride + col] = -de[t * g + col];
            }
            augmented[row * stride + g] = u[t];
        }
        let (gamma, _, _) = least_squares_qr(&mut augmented, rows, g, false)?;
        gamma
    } else {
        Vec::new()
    };
    let mut residuals = u.clone();
    if g > 0 {
        for t in 0..m {
            let mut correction = 0.0_f64;
            for col in 0..g {
                correction += de[t * g + col] * gamma[col];
            }
            residuals[t] = u[t] + correction;
        }
    }
    let mut sse = 0.0_f64;
    for &residual in residuals.iter().skip(t0) {
        sse += residual * residual;
    }
    Ok(CssEval {
        sse,
        gamma,
        residuals,
        ar,
        ma,
    })
}

/// Worst-case CSS objective visits for one fit (see
/// `MAX_ARIMA_FIT_VISITS`): per evaluation, one differenced-series
/// pass per lag term per linear parameter plus the inner QR sweep,
/// plus the once-per-fit differencing/stage/integration work.
#[allow(
    clippy::too_many_arguments,
    reason = "the work formula mirrors the fit's flat shape counts by design"
)]
const fn arima_fit_work(spec: ArimaSpec, m: usize, t0: usize, g: usize, horizon: usize) -> u128 {
    let (deg_ar, deg_ma) = spec.degrees();
    let total_lag = spec.total_lag() as u128;
    let dim = spec.dim();
    let (starts, evals) = if dim == 0 {
        (1_u128, 1_u128)
    } else {
        (
            (ARIMA_N_STARTS + ARIMA_POLISH_ROUNDS) as u128,
            ARIMA_MAX_EVALS_PER_START as u128,
        )
    };
    let m128 = m as u128;
    let rows = m128.saturating_sub(t0 as u128);
    let per_eval = m128 * ((deg_ar + deg_ma) as u128 + 1) * (g as u128 + 1)
        + rows * (g as u128 * g as u128 + g as u128 + 1);
    let horizon128 = horizon as u128;
    let predict = horizon128 * ((deg_ar + deg_ma) as u128 + total_lag + 1);
    // Once-per-fit setup: differencing the series and each exog column,
    // aligning one full-length stage per differencing order, integrating
    // the fitted values back to the raw scale, and (for intervals)
    // convolving the differencing and AR polynomials. The stages are
    // also memory-capped separately (`MAX_ARIMA_STAGE_ENTRIES`).
    let setup =
        m128 * (total_lag + 1) * (g as u128 + 1) + rows * (total_lag + 1) + total_lag * total_lag;
    // The final CSS re-evaluation at the incumbent (one more `per_eval`,
    // even when `dim == 0`) is charged on top of the optimiser sweep.
    starts * evals * per_eval + per_eval + predict + setup
}

/// Domain pre-checks shared by the explicit and search paths, in
/// `u64` space so huge `u32` orders report domain errors instead of
/// overflowing allocations. Returns `(m, t0, g)` for the explicit
/// spec (its own SSE window start).
fn arima_domain(spec: ArimaSpec, n: usize) -> Result<(usize, usize, usize), SeriesError> {
    let n64 = u64::try_from(n).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let total_lag64 = u64::try_from(spec.d).map_err(|_| SeriesError::ArithmeticOverflow)?
        + u64::try_from(spec.big_d).map_err(|_| SeriesError::ArithmeticOverflow)?
            * u64::try_from(spec.seasonal).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if total_lag64 >= n64 {
        return Err(SeriesError::InvalidDifferencingOrder {
            d: spec.d_u32,
            seasonal_d: spec.big_d_u32,
        });
    }
    let total_lag = usize::try_from(total_lag64).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let m = n - total_lag;
    // Expanded degrees in u64 space, checked against m before any
    // usize degree arithmetic (which they now provably fit: a passing
    // degree is < m <= n, an in-memory length).
    let wide = |value: usize| -> Result<u64, SeriesError> {
        u64::try_from(value).map_err(|_| SeriesError::ArithmeticOverflow)
    };
    let deg_ar64 = wide(spec.p)? + wide(spec.big_p)? * wide(spec.seasonal)?;
    let deg_ma64 = wide(spec.q)? + wide(spec.big_q)? * wide(spec.seasonal)?;
    let t0_64 = deg_ar64.max(deg_ma64);
    if t0_64 >= u64::try_from(m).map_err(|_| SeriesError::ArithmeticOverflow)? {
        return Err(SeriesError::InsufficientObservations {
            observations: m.saturating_sub(usize::try_from(t0_64).unwrap_or(usize::MAX)),
            parameters: usize::try_from(
                wide(spec.p)? + wide(spec.big_p)? + wide(spec.q)? + wide(spec.big_q)?,
            )
            .unwrap_or(usize::MAX),
        });
    }
    let t0 = usize::try_from(t0_64).map_err(|_| SeriesError::ArithmeticOverflow)?;
    Ok((m, t0, usize::from(spec.has_intercept())))
}

/// Fit one ARIMA spec by CSS (see the module docs / §10.13) and
/// produce forecasts, one-step fitted values on the raw scale, and
/// optional prediction intervals. The training metrics stay
/// placeholders here (see [`ArimaFit`]); callers fill them via
/// [`with_arima_training_metrics`] once the fit is the one being
/// returned (explicit path, or the search winner). Callers have
/// validated the series, horizon, exog shapes, seasonal-period
/// domain, and work budget.
#[allow(
    clippy::too_many_arguments,
    reason = "mirrors the flat boundary inputs (series, exog pair, spec, horizon, window/interval options) by design"
)]
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive CSS pipeline (evaluation, fitted values, integration, intervals); splitting it would thread the fit state through helpers for no reuse"
)]
fn fit_arima(
    values: &[f64],
    exog: &[f64],
    future_exog: &[f64],
    k_exog: usize,
    spec: ArimaSpec,
    horizon: usize,
    alpha: Option<f64>,
) -> Result<ArimaFit, SeriesError> {
    let n = values.len();
    // Callers have checked the scored-window domain
    // (`m - t0 > dim + g`); `arima_domain` re-checks the
    // differencing/degree bounds in u64 space.
    let (m, t0, c_offset) = arima_domain(spec, n)?;
    let g = c_offset + k_exog;
    let dim = spec.dim();
    let lags = differencing_lags(spec);
    let total_lag = spec.total_lag();
    // Memory guard for the aligned stages (one full-length stage per
    // differencing order, extended by the horizon during integration):
    // the work budget bounds its time cost, this bounds the allocation
    // itself so a caller-controlled differencing order cannot exhaust
    // WASM memory. Checked before the first stage copy is allocated.
    let stage_entries = (lags.len() as u128 + 1) * (n as u128 + horizon as u128);
    checked_work(
        "arima_forecast_series",
        stage_entries,
        MAX_ARIMA_STAGE_ENTRIES,
    )?;
    let wdiff_y = differenced_values(values, &lags)?;
    let dx = differenced_exog(exog, n, k_exog, &lags)?;
    let objective = |x: &[f64]| -> f64 {
        match arima_css_eval(spec, &wdiff_y, &dx, k_exog, t0, x) {
            Ok(eval) if eval.sse.is_finite() => eval.sse,
            _ => f64::INFINITY,
        }
    };
    let (best_x, best_sse) = if dim == 0 {
        let mut empty: Vec<f64> = Vec::new();
        let fx = objective(&empty);
        empty.clear();
        (empty, fx)
    } else {
        let mut best: Option<(Vec<f64>, f64)> = None;
        for start in arima_starts(spec) {
            let (x, fx) = nelder_mead(&objective, &start, 0.5, ARIMA_MAX_EVALS_PER_START);
            if best.as_ref().is_none_or(|(_, best_fx)| fx < *best_fx) {
                best = Some((x, fx));
            }
        }
        let mut best = best.ok_or(SeriesError::NonFiniteResult)?;
        for _ in 0..ARIMA_POLISH_ROUNDS {
            let (x, fx) = nelder_mead(&objective, &best.0, 0.25, ARIMA_MAX_EVALS_PER_START);
            if fx < best.1 {
                best = (x, fx);
            }
        }
        best
    };
    if !best_sse.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let CssEval {
        sse,
        gamma,
        residuals,
        ar,
        ma,
    } = arima_css_eval(spec, &wdiff_y, &dx, k_exog, t0, &best_x)?;
    // `sse` is finite: the incumbent's objective value was checked
    // finite above and this evaluation is deterministic.
    #[allow(
        clippy::float_cmp,
        reason = "exact zero SSE is the documented perfect-fit error (ZeroResidualVariance); near-zero fits stay finite intervals/AIC"
    )]
    if sse == 0.0 {
        return Err(SeriesError::ZeroResidualVariance);
    }
    let intercept = if c_offset == 1 { gamma[0] } else { 0.0 };
    let beta: &[f64] = gamma.get(c_offset..).unwrap_or(&[]);
    let nobs = m - t0;
    // Effective (exog-adjusted) differenced series and aligned stages.
    // Plain exog adjustments: an overflowing adjustment surfaces
    // as a non-finite fitted/forecast value at the checks below.
    let mut w_eff = Vec::with_capacity(m);
    for t in 0..m {
        let mut value = wdiff_y[t];
        for col in 0..k_exog {
            value -= beta[col] * dx[t * k_exog + col];
        }
        w_eff.push(value);
    }
    let mut z = Vec::with_capacity(n);
    for t in 0..n {
        let mut value = values[t];
        for col in 0..k_exog {
            value -= beta[col] * exog[t * k_exog + col];
        }
        z.push(value);
    }
    let stages = aligned_stages(&z, &lags);
    let one_step_w = |history_w: &[f64],
                      history_e: &[f64],
                      ar: &[f64],
                      ma: &[f64]|
     -> Result<f64, SeriesError> {
        // Plain accumulation with one finite check at the end: an
        // overflowing prediction is the same NonFiniteResult
        // either way. Both call sites guarantee the histories hold
        // every lag (fitted: index >= t0 >= both degrees; forecast:
        // the residual history holds every training residual).
        let mut total = intercept;
        for (index, &coef) in ar.iter().enumerate() {
            let lag = index + 1;
            let lagged = *history_w
                .get(
                    history_w
                        .len()
                        .checked_sub(lag)
                        .ok_or(SeriesError::ArithmeticOverflow)?,
                )
                .ok_or(SeriesError::ArithmeticOverflow)?;
            total += coef * lagged;
        }
        for (index, &coef) in ma.iter().enumerate() {
            let lag = index + 1;
            let past = history_e[history_e.len() - lag];
            total += coef * past;
        }
        finite_checked(total)
    };
    // One-step fitted values on the raw scale over t >= t0 (differenced index).
    let fitted_start_index = total_lag + t0;
    let mut fitted = Vec::with_capacity(nobs);
    for w_index in t0..m {
        let what = one_step_w(&w_eff[..w_index], &residuals[..w_index], &ar, &ma)?;
        let tt = total_lag + w_index;
        let mut current = what;
        for si in (1..=lags.len()).rev() {
            current += stages[si - 1][tt - lags[si - 1]];
        }
        let mut forecast = current;
        for col in 0..k_exog {
            forecast += beta[col] * exog[tt * k_exog + col];
        }
        fitted.push(finite_checked(forecast)?);
    }
    // Recursive w forecasts, integrated stage by stage.
    let mut ext = stages;
    let mut w_history = w_eff;
    let mut e_history = residuals.clone();
    let mut forecasts = Vec::with_capacity(horizon);
    for step in 0..horizon {
        let what = one_step_w(&w_history, &e_history, &ar, &ma)?;
        let mut stage_values = vec![0.0_f64; lags.len() + 1];
        stage_values[lags.len()] = what;
        let mut current = what;
        for si in (1..=lags.len()).rev() {
            let lag = lags[si - 1];
            let previous_stage = &ext[si - 1];
            let back = *previous_stage
                .get(previous_stage.len() - lag)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            current += back;
            stage_values[si - 1] = current;
        }
        let mut forecast = stage_values[0];
        for col in 0..k_exog {
            forecast += beta[col] * future_exog[step * k_exog + col];
        }
        let forecast = finite_checked(forecast)?;
        for (stage_index, stage) in ext.iter_mut().enumerate() {
            stage.push(stage_values[stage_index]);
        }
        forecasts.push(forecast);
        w_history.push(what);
        e_history.push(0.0);
    }
    // Prediction intervals from the integrated psi weights.
    let (lower, upper) = if let Some(alpha_value) = alpha {
        let z_value = finite_checked(normal_ppf(1.0 - alpha_value / 2.0))?;
        let denom = count_f64(nobs - (dim + g));
        let sigma2 = sse / denom;
        // P(B) = D(B) * (1 - A(B)); alpha_i = -P_i. Coefficients
        // here are bounded (products of differencing/AR factors),
        // so plain arithmetic cannot overflow from finite inputs.
        let mut dpoly = vec![1.0_f64];
        for &lag in &lags {
            let mut next = vec![0.0_f64; dpoly.len() + lag];
            for (index, &coef) in dpoly.iter().enumerate() {
                next[index] += coef;
                next[index + lag] -= coef;
            }
            dpoly = next;
        }
        let mut apoly = Vec::with_capacity(ar.len() + 1);
        apoly.push(1.0);
        for &coef in &ar {
            apoly.push(-coef);
        }
        let combined = convolve(&dpoly, &apoly);
        let mut alpha_coeffs = Vec::with_capacity(combined.len().saturating_sub(1));
        for &coef in combined.iter().skip(1) {
            alpha_coeffs.push(-coef);
        }
        let psi = psi_weights(&alpha_coeffs, &ma, horizon);
        let half_widths = interval_half_widths(&psi, sigma2, z_value)?;
        let mut lower = Vec::with_capacity(horizon);
        let mut upper = Vec::with_capacity(horizon);
        for (index, &forecast) in forecasts.iter().enumerate() {
            let half = half_widths[index];
            // Plain bounds: the flat-output assembly finite-checks
            // every returned value (bounds can overflow only when
            // forecast + half-width itself does).
            lower.push(forecast - half);
            upper.push(forecast + half);
        }
        (Some(lower), Some(upper))
    } else {
        (None, None)
    };
    // Metrics are deferred (placeholders above): only the fit a
    // caller actually returns is scored, by
    // `with_arima_training_metrics`, so a search's losing candidates
    // never error on their own metric windows.
    Ok(ArimaFit {
        forecasts,
        residuals,
        lower,
        upper,
        sse,
        nobs,
        params: dim + g + 1,
        fitted,
        fitted_start_index,
        mae: 0.0,
        rmse: 0.0,
        mape: 0.0,
    })
}

/// Fill a core CSS fit's training metrics on `values` over its
/// retained fitted window (the §10.12 `with_training_metrics`
/// precedent). Explicit fits score immediately; search candidates
/// score only after selection, so only the winner's metrics can
/// error (a zero actual in the winner's window errors
/// `ZeroActualValue` exactly as the winner's explicit fit would,
/// preserving the winner-equals-explicit-fit invariant).
fn with_arima_training_metrics(values: &[f64], mut fit: ArimaFit) -> Result<ArimaFit, SeriesError> {
    let actual_window = values
        .get(fit.fitted_start_index..)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let (mae, rmse, mean_abs_pct_error) =
        compute_training_metrics(actual_window, &fit.fitted, fit.fitted_start_index)?;
    fit.mae = mae;
    fit.rmse = rmse;
    fit.mape = mean_abs_pct_error;
    Ok(fit)
}

/// Gaussian AIC/BIC from a CSS SSE over its scored window
/// (`llf = -(n/2)(ln(2 pi SSE/n) + 1)`, `k` includes the variance).
/// Callers guarantee `sse` is finite and positive (perfect fits
/// error earlier); plain arithmetic suffices because the flat
/// output assembly finite-checks every returned value.
fn arima_criteria(sse: f64, nobs: usize, params: usize) -> (f64, f64) {
    let nobs_f = count_f64(nobs);
    let sigma2_mle = sse / nobs_f;
    let llf = -0.5 * nobs_f * ((2.0 * core::f64::consts::PI * sigma2_mle).ln() + 1.0);
    let k_f = count_f64(params);
    let aic = -2.0 * llf + 2.0 * k_f;
    let bic = -2.0 * llf + k_f * nobs_f.ln();
    (aic, bic)
}

/// Assemble the flat ARIMA boundary layout:
/// `[forecasts, lower?, upper?, mae, rmse, mape, aic, bic, p, q, P, Q]`.
fn arima_flat(fit: ArimaFit, spec: ArimaSpec) -> Result<Vec<f64>, SeriesError> {
    let (aic, bic) = arima_criteria(fit.sse, fit.nobs, fit.params);
    let mut output = fit.forecasts;
    if let (Some(lower), Some(upper)) = (fit.lower, fit.upper) {
        output.extend(lower);
        output.extend(upper);
    }
    output.push(fit.mae);
    output.push(fit.rmse);
    output.push(fit.mape);
    output.push(aic);
    output.push(bic);
    for selected in [spec.p, spec.q, spec.big_p, spec.big_q] {
        output.push(count_f64(selected));
    }
    for &value in &output {
        finite_checked(value)?;
    }
    Ok(output)
}

/// ARIMA-family forecast (§10.13): `ARIMA(p,d,q)(P,D,Q,s)` by
/// conditional sum of squares on the differenced series, with
/// optional flat exog (training + future rows), optional
/// prediction intervals (`alpha = 0` sentinel for none), and
/// optional AIC/BIC selection over `p, q in 0..=min(max_order, 10)`
/// and seasonal `P, Q in 0..=1` when `s >= 2` (differencing and
/// exog stay caller-fixed during a search). MA/ARMA are the
/// `d = D = 0` cases. The intercept is included exactly when
/// `d = D = 0` (the statsmodels `ARIMA` default trend rule).
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary signature mirrors the documented JS inputs (orders, differencing, horizon, criterion, exog pair, alpha)"
)]
#[allow(
    clippy::too_many_lines,
    reason = "single dispatch over the explicit-order and AIC/BIC-search paths; splitting would thread the shared fit state through helpers for no reuse"
)]
#[allow(
    clippy::many_single_char_names,
    reason = "single-letter names mirror the ARIMA(p,d,q)(P,D,Q,s) notation at the boundary"
)]
#[allow(clippy::missing_errors_doc)]
pub(crate) fn compute_arima_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    p: u32,
    d: u32,
    q: u32,
    big_p: u32,
    big_d: u32,
    big_q: u32,
    seasonal_period: u32,
    horizon: u32,
    criterion: &str,
    max_order: u32,
    exog: &[f64],
    future_exog: &[f64],
    n_exog: u32,
    alpha: f64,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let criterion = parse_forecast_criterion(criterion)?;
    let alpha = parse_confint_alpha(alpha)?;
    let n = values.len();
    let searching = criterion != ForecastCriterion::None;
    // Seasonal-period domain: an explicit seasonal term (or seasonal
    // differencing, which a search keeps) needs s >= 2.
    let explicit_seasonal = big_p > 0 || big_d > 0 || big_q > 0;
    if (!searching && explicit_seasonal && seasonal_period < 2)
        || (searching && big_d > 0 && seasonal_period < 2)
    {
        return Err(SeriesError::InvalidSeasonalArimaPeriod {
            period: seasonal_period,
        });
    }
    let k_exog = validate_exog_matrix(exog, n, n_exog)?;
    validate_future_exog(future_exog, horizon_usize, n_exog)?;
    let to_usize = |value: u32| -> Result<usize, SeriesError> {
        usize::try_from(value).map_err(|_| SeriesError::ArithmeticOverflow)
    };
    let make_spec = |pp: u32, qq: u32, bp: u32, bq: u32| -> Result<ArimaSpec, SeriesError> {
        Ok(ArimaSpec {
            p: to_usize(pp)?,
            d: to_usize(d)?,
            q: to_usize(qq)?,
            big_p: to_usize(bp)?,
            big_d: to_usize(big_d)?,
            big_q: to_usize(bq)?,
            seasonal: to_usize(seasonal_period)?,
            d_u32: d,
            big_d_u32: big_d,
        })
    };
    if !searching {
        let spec = make_spec(p, q, big_p, big_q)?;
        // u64 pre-checks before any lag/degree allocation.
        let (m, t0, c_offset) = arima_domain(spec, n)?;
        let g = c_offset + k_exog;
        if m - t0 <= spec.dim() + g {
            return Err(SeriesError::InsufficientObservations {
                observations: m.saturating_sub(t0),
                parameters: spec.dim() + g,
            });
        }
        checked_work(
            "arima_forecast_series",
            arima_fit_work(spec, m, t0, g, horizon_usize),
            MAX_ARIMA_FIT_VISITS,
        )?;
        let fit = with_arima_training_metrics(
            values,
            fit_arima(
                values,
                exog,
                future_exog,
                k_exog,
                spec,
                horizon_usize,
                alpha,
            )?,
        )?;
        return arima_flat(fit, spec);
    }
    // Criterion search: explicit p/q/P/Q are ignored (the §10.12
    // precedent); d, D, s and exog stay caller-fixed.
    let seasonal_search = seasonal_period >= 2;
    let p_cap = usize::try_from(max_order)
        .unwrap_or(usize::MAX)
        .min(ARIMA_SEARCH_MAX_ORDER_CAP);
    let big_cap = usize::from(seasonal_search);
    let s_wide = u64::from(seasonal_period);
    let t0_common64 = u64::try_from(p_cap)
        .unwrap_or(u64::MAX)
        .saturating_add(u64::try_from(big_cap).unwrap_or(u64::MAX) * s_wide);
    let base_spec = make_spec(0, 0, 0, 0)?;
    let (m, _, c_offset) = arima_domain(base_spec, n)?;
    let g = c_offset + k_exog;
    if t0_common64 >= u64::try_from(m).unwrap_or(u64::MAX) {
        return Err(SeriesError::InsufficientObservations {
            observations: m,
            parameters: usize::try_from(t0_common64).unwrap_or(usize::MAX),
        });
    }
    let t0_common = usize::try_from(t0_common64).map_err(|_| SeriesError::ArithmeticOverflow)?;
    // Candidates are feasible on their own CSS window; scores are
    // then recomputed over the common window t >= t0_common (the
    // largest candidate degree) so SSEs are comparable. The winner
    // is the retained own-window fit, exactly the explicit-order
    // fit at the selected orders (the §10.12 precedent). Candidate
    // fits carry placeholder metrics: training metrics are computed
    // only for the winner below, so a zero actual inside a losing
    // candidate's own (shorter) metric window — e.g. the (0,0) fit
    // when the zero sits before t0_common — cannot abort the search
    // before every candidate has been scored.
    let mut candidates: Vec<(ArimaSpec, usize)> = Vec::new();
    for pp in 0..=p_cap {
        for qq in 0..=p_cap {
            for bp in 0..=big_cap {
                for bq in 0..=big_cap {
                    let spec = ArimaSpec {
                        p: pp,
                        q: qq,
                        big_p: bp,
                        big_q: bq,
                        ..base_spec
                    };
                    let (deg_ar, deg_ma) = spec.degrees();
                    let own_t0 = deg_ar.max(deg_ma);
                    if m - own_t0 > spec.dim() + g {
                        candidates.push((spec, own_t0));
                    }
                }
            }
        }
    }
    if candidates.is_empty() {
        return Err(SeriesError::InsufficientObservations {
            observations: m.saturating_sub(t0_common),
            parameters: g,
        });
    }
    let mut total_work = 0_u128;
    for (spec, own_t0) in &candidates {
        total_work += arima_fit_work(*spec, m, *own_t0, g, horizon_usize);
    }
    checked_work("arima_forecast_series", total_work, MAX_ARIMA_FIT_VISITS)?;
    let mut best: Option<(ArimaSpec, ArimaFit, f64)> = None;
    for (spec, _) in &candidates {
        match fit_arima(
            values,
            exog,
            future_exog,
            k_exog,
            *spec,
            horizon_usize,
            alpha,
        ) {
            Ok(fit) => {
                let mut sse_common = 0.0_f64;
                for &residual in fit.residuals.iter().skip(t0_common) {
                    sse_common += residual * residual;
                }
                #[allow(
                    clippy::float_cmp,
                    reason = "exact zero common SSE scores -inf internally (the §10.12 perfect-fit precedent); it is never returned"
                )]
                let score = if sse_common == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    let (aic, bic) = arima_criteria(sse_common, m - t0_common, fit.params);
                    // `criterion` is AIC/BIC on this path by construction.
                    if criterion == ForecastCriterion::Aic {
                        aic
                    } else {
                        bic
                    }
                };
                if best
                    .as_ref()
                    .is_none_or(|(_, _, best_score)| score < *best_score)
                {
                    best = Some((*spec, fit, score));
                }
            }
            Err(SeriesError::NonFiniteResult | SeriesError::SingularDesign) => {}
            Err(SeriesError::ZeroResidualVariance) => {}
            Err(error) => return Err(error),
        }
    }
    let (spec, fit, _) = best.ok_or(SeriesError::NonFiniteResult)?;
    // Only the winner's metrics can error now: a zero actual in the
    // winner's own window errors exactly as its explicit fit would.
    let fit = with_arima_training_metrics(values, fit)?;
    arima_flat(fit, spec)
}

/// OLS AR(p) with exogenous regressors plus optional prediction
/// intervals (§10.13): regress `y_t` on `[1, lags, X_t]` (the
/// `AutoReg` exog alignment), forecast recursively with the future
/// exog rows. Intervals use the AR psi weights and the unbiased
/// residual variance.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary signature mirrors the documented JS inputs (order, horizon, exog pair, alpha)"
)]
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive OLS pipeline (design, QR, recursive forecasts, intervals); splitting it would thread the fit state through helpers for no reuse"
)]
#[allow(clippy::missing_errors_doc)]
pub(crate) fn compute_ar_exog_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    order: u32,
    horizon: u32,
    exog: &[f64],
    n_exog: u32,
    future_exog: &[f64],
    alpha: f64,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let alpha = parse_confint_alpha(alpha)?;
    if order == 0 {
        return Err(SeriesError::InvalidOrder { order });
    }
    let n = values.len();
    let k_exog = validate_exog_matrix(exog, n, n_exog)?;
    validate_future_exog(future_exog, horizon_usize, n_exog)?;
    let p = usize::try_from(order).map_err(|_| SeriesError::ArithmeticOverflow)?;
    // Parameter count in u128 first: on wasm32 `order = u32::MAX`
    // must report the domain error below, not overflow `1 + p + k`.
    let params_wide = 1_u128 + p as u128 + k_exog as u128;
    let params_report = usize::try_from(params_wide).unwrap_or(usize::MAX);
    if p >= n {
        return Err(SeriesError::InsufficientObservations {
            observations: 0,
            parameters: params_report,
        });
    }
    let params = usize::try_from(params_wide).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let rows = n - p;
    if rows <= params {
        return Err(SeriesError::InsufficientObservations {
            observations: rows,
            parameters: params,
        });
    }
    let entries = rows as u128 * params as u128;
    if entries > MAX_DESIGN_ENTRIES as u128 {
        return Err(SeriesError::DesignTooLarge {
            entries,
            limit: MAX_DESIGN_ENTRIES,
        });
    }
    let work = rows as u128 * params as u128 * params as u128
        + (rows as u128 + horizon_usize as u128) * (p + k_exog) as u128;
    checked_work("ar_exog_forecast_series", work, MAX_QR_WORK)?;
    let stride = params + 1;
    let mut augmented = vec![0.0_f64; rows * stride];
    for (row, t) in (p..n).enumerate() {
        let base = row * stride;
        augmented[base] = 1.0;
        for lag in 1..=p {
            augmented[base + lag] = finite_checked(values[t - lag])?;
        }
        for col in 0..k_exog {
            augmented[base + 1 + p + col] = finite_checked(exog[t * k_exog + col])?;
        }
        augmented[base + params] = finite_checked(values[t])?;
    }
    let (beta, _, _) = least_squares_qr(&mut augmented, rows, params, false)?;
    let predict = |history: &[f64], exog_row: &[f64]| -> Result<f64, SeriesError> {
        // Plain accumulation, one finite check at the end (an
        // overflowing prediction is the same error either way).
        let mut total = beta[0];
        for (offset, &coef) in beta.get(1..=p).unwrap_or(&[]).iter().enumerate() {
            // lag = offset + 1 reads history[len - 1 - offset].
            let lagged = *history
                .get(history.len() - 1 - offset)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            total += coef * lagged;
        }
        for col in 0..k_exog {
            total += beta[1 + p + col] * exog_row[col];
        }
        finite_checked(total)
    };
    let empty_row: Vec<f64> = Vec::new();
    let mut fitted = Vec::with_capacity(rows);
    for t in p..n {
        let row: Vec<f64> = if k_exog > 0 {
            exog[t * k_exog..(t + 1) * k_exog].to_vec()
        } else {
            empty_row.clone()
        };
        fitted.push(predict(&values[..t], &row)?);
    }
    let (mae, rmse, mean_abs_pct_error) = compute_training_metrics(&values[p..], &fitted, p)?;
    let mut forecasts = Vec::with_capacity(horizon_usize);
    let mut history = values.to_vec();
    for step in 0..horizon_usize {
        let row: Vec<f64> = if k_exog > 0 {
            future_exog[step * k_exog..(step + 1) * k_exog].to_vec()
        } else {
            empty_row.clone()
        };
        let forecast = predict(&history, &row)?;
        forecasts.push(forecast);
        history.push(forecast);
    }
    let mut output = forecasts.clone();
    if let Some(alpha_value) = alpha {
        let z_value = finite_checked(normal_ppf(1.0 - alpha_value / 2.0))?;
        let empty: &[f64] = &[];
        let psi = psi_weights(&beta[1..1 + p], empty, horizon_usize);
        let mut ssr = 0.0_f64;
        for (index, &fitted_value) in fitted.iter().enumerate() {
            let error = values[p + index] - fitted_value;
            ssr += error * error;
        }
        // Plain sigma2: an overflowing SSR makes the half-width
        // check in `interval_half_widths` fail with the same error.
        let sigma2 = ssr / count_f64(rows - params);
        let half_widths = interval_half_widths(&psi, sigma2, z_value)?;
        let mut lower = Vec::with_capacity(horizon_usize);
        let mut upper = Vec::with_capacity(horizon_usize);
        for (index, &forecast) in forecasts.iter().enumerate() {
            // Plain bounds; the final output loop finite-checks.
            lower.push(forecast - half_widths[index]);
            upper.push(forecast + half_widths[index]);
        }
        output.extend(lower);
        output.extend(upper);
    }
    output.push(mae);
    output.push(rmse);
    output.push(mean_abs_pct_error);
    for &value in &output {
        finite_checked(value)?;
    }
    Ok(output)
}

/// Direct multi-step AR forecast (§10.13): one OLS regression per
/// horizon step `h`, `y_t` on `[1, y_{t-h}, .., y_{t-h-p+1}, X_t]`
/// over its maximal sample, forecast from the last `p` observations
/// (never feeding predictions back — the explicit alternative to
/// the recursive strategy). Metrics are the `h = 1` model's over
/// `t = p..n-1`; intervals use each step model's residual sd.
#[allow(
    clippy::too_many_arguments,
    reason = "flat boundary signature mirrors the documented JS inputs (order, horizon, exog pair, alpha)"
)]
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive per-step direct pipeline (designs, QR fits, forecasts, intervals); splitting it would thread the fit state through helpers for no reuse"
)]
#[allow(clippy::missing_errors_doc)]
pub(crate) fn compute_ar_direct_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    order: u32,
    horizon: u32,
    exog: &[f64],
    n_exog: u32,
    future_exog: &[f64],
    alpha: f64,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon_usize = validate_forecast_horizon(horizon)?;
    let alpha = parse_confint_alpha(alpha)?;
    if order == 0 {
        return Err(SeriesError::InvalidOrder { order });
    }
    let n = values.len();
    let k_exog = validate_exog_matrix(exog, n, n_exog)?;
    validate_future_exog(future_exog, horizon_usize, n_exog)?;
    let p = usize::try_from(order).map_err(|_| SeriesError::ArithmeticOverflow)?;
    // Parameter count and worst-case row count in u128 first: on
    // wasm32 `horizon + p` overflows `usize` for `u32::MAX` orders,
    // and that must report the domain error below (as native and as
    // `compute_ar_exog_forecast` do), never `ArithmeticOverflow`.
    let params_wide = 1_u128 + p as u128 + k_exog as u128;
    // Worst (largest-h) rows: t = horizon + p - 1 .. n.
    let first_target_wide = horizon_usize as u128 + p as u128 - 1;
    let rows_min_wide = (n as u128).saturating_sub(first_target_wide);
    if rows_min_wide <= params_wide {
        return Err(SeriesError::InsufficientObservations {
            observations: usize::try_from(rows_min_wide).unwrap_or(usize::MAX),
            parameters: usize::try_from(params_wide).unwrap_or(usize::MAX),
        });
    }
    // Passing the check implies `horizon + p - 1 < n`, so the
    // per-step `h + p - 1` indices below cannot overflow.
    let params = usize::try_from(params_wide).map_err(|_| SeriesError::ArithmeticOverflow)?;
    // Work budgets before any design is allocated.
    let mut total_work = 0_u128;
    for h in 1..=horizon_usize {
        let rows_h = n - (h + p - 1);
        let entries = rows_h as u128 * params as u128;
        if entries > MAX_DESIGN_ENTRIES as u128 {
            return Err(SeriesError::DesignTooLarge {
                entries,
                limit: MAX_DESIGN_ENTRIES,
            });
        }
        total_work += rows_h as u128 * params as u128 * params as u128;
    }
    total_work += horizon_usize as u128 * (p + k_exog) as u128;
    checked_work("ar_direct_forecast_series", total_work, MAX_QR_WORK)?;
    let z_value = alpha.map(|alpha_value| 1.0 - alpha_value / 2.0);
    let mut forecasts = Vec::with_capacity(horizon_usize);
    let mut lower = Vec::with_capacity(horizon_usize);
    let mut upper = Vec::with_capacity(horizon_usize);
    let mut fitted_one: Vec<f64> = Vec::new();
    for h in 1..=horizon_usize {
        let start_t = h + p - 1;
        let rows = n - start_t;
        let stride = params + 1;
        let mut augmented = vec![0.0_f64; rows * stride];
        for (row, t) in (start_t..n).enumerate() {
            let base = row * stride;
            let origin = t - h;
            augmented[base] = 1.0;
            for lag in 1..=p {
                augmented[base + lag] = finite_checked(values[origin + 1 - lag])?;
            }
            for col in 0..k_exog {
                augmented[base + 1 + p + col] = finite_checked(exog[t * k_exog + col])?;
            }
            augmented[base + params] = finite_checked(values[t])?;
        }
        let (beta, _, _) = least_squares_qr(&mut augmented, rows, params, false)?;
        let predict_row =
            |origin: usize, exog_row: &[f64], beta: &[f64]| -> Result<f64, SeriesError> {
                // Plain accumulation, one finite check at the end.
                let mut total = beta[0];
                for (offset, &coef) in beta.get(1..=p).unwrap_or(&[]).iter().enumerate() {
                    // lag = offset + 1 reads values[origin - offset].
                    let lagged = *values
                        .get(origin - offset)
                        .ok_or(SeriesError::ArithmeticOverflow)?;
                    total += coef * lagged;
                }
                for col in 0..k_exog {
                    total += beta[1 + p + col] * exog_row[col];
                }
                finite_checked(total)
            };
        if h == 1 {
            fitted_one = Vec::with_capacity(rows);
            for t in start_t..n {
                let row: Vec<f64> = if k_exog > 0 {
                    exog[t * k_exog..(t + 1) * k_exog].to_vec()
                } else {
                    Vec::new()
                };
                fitted_one.push(predict_row(t - h, &row, &beta)?);
            }
        }
        let empty_row: Vec<f64> = Vec::new();
        let future_row: &[f64] = if k_exog > 0 {
            future_exog
                .get((h - 1) * k_exog..h * k_exog)
                .ok_or(SeriesError::ArithmeticOverflow)?
        } else {
            &empty_row
        };
        // Forecast origin is the last observation (index n-1): lags
        // are values[n-1], values[n-2], ... (predict_row indexes the
        // training slice, so read the tail directly here).
        let mut forecast = beta[0];
        for (offset, &coef) in beta.get(1..=p).unwrap_or(&[]).iter().enumerate() {
            // lag = offset + 1 reads values[n - 1 - offset].
            let lagged = *values
                .get(n - 1 - offset)
                .ok_or(SeriesError::ArithmeticOverflow)?;
            forecast += coef * lagged;
        }
        for col in 0..k_exog {
            forecast += beta[1 + p + col] * future_row[col];
        }
        let forecast = finite_checked(forecast)?;
        forecasts.push(forecast);
        if let Some(p_level) = z_value {
            let z = finite_checked(normal_ppf(p_level))?;
            let mut ssr = 0.0_f64;
            for t in start_t..n {
                let exog_row: Vec<f64> = if k_exog > 0 {
                    exog[t * k_exog..(t + 1) * k_exog].to_vec()
                } else {
                    Vec::new()
                };
                let fitted_value = predict_row(t - h, &exog_row, &beta)?;
                let error = values[t] - fitted_value;
                ssr += error * error;
            }
            // Plain sigma/half-width: the half check below plus the
            // final output loop finite-check catch overflow.
            let sigma = (ssr / count_f64(rows - params)).sqrt();
            let half = finite_checked(z * sigma)?;
            lower.push(forecast - half);
            upper.push(forecast + half);
        }
    }
    let (mae, rmse, mean_abs_pct_error) = compute_training_metrics(&values[p..], &fitted_one, p)?;
    let mut output = forecasts;
    if alpha.is_some() {
        output.extend(lower);
        output.extend(upper);
    }
    output.push(mae);
    output.push(rmse);
    output.push(mean_abs_pct_error);
    for &value in &output {
        finite_checked(value)?;
    }
    Ok(output)
}

/// Residual diagnostics (§10.13): residual ACF at lags
/// `1..=max_lag` (`adjusted=False`) and the Ljung-Box statistic
/// `Q = n(n+2) sum rho_k^2/(n-k)` with chi-square p-value at
/// `df = max_lag - model_df` (statsmodels `acorr_ljungbox`
/// conventions). Output `[acf_1..acf_m, Q, p_value, df]`.
pub(crate) fn compute_residual_diagnostics(
    timestamps_ms: &[i64],
    residuals: &[f64],
    max_lag: u32,
    model_df: u32,
) -> Result<Vec<f64>, SeriesError> {
    validate_series(timestamps_ms, residuals)?;
    if max_lag == 0 {
        return Err(SeriesError::InvalidLag { lag: max_lag });
    }
    if model_df >= max_lag {
        return Err(SeriesError::InvalidModelDf { max_lag, model_df });
    }
    let n = residuals.len();
    let lag = usize::try_from(max_lag).map_err(|_| SeriesError::ArithmeticOverflow)?;
    if lag >= n {
        return Err(SeriesError::LagTooLarge {
            max_lag,
            max_allowed: i64::try_from(n - 1).map_err(|_| SeriesError::ArithmeticOverflow)?,
        });
    }
    checked_work(
        "residual_diagnostics_series",
        n as u128 * lag as u128,
        MAX_AUTOCORRELATION_PAIR_VISITS,
    )?;
    let mean = compute_mean(residuals)?;
    // Plain sums with end checks: overflow shows up as a
    // non-finite denominator/numerator/statistic and errors below
    // with the same NonFiniteResult the per-term checks raised.
    let mut centred = Vec::with_capacity(n);
    let mut denominator = 0.0_f64;
    for &value in residuals {
        let centred_value = value - mean;
        denominator += centred_value * centred_value;
        centred.push(centred_value);
    }
    #[allow(
        clippy::float_cmp,
        reason = "exact zero: the centred sum of squares is zero iff every residual equals the mean"
    )]
    if denominator == 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    finite_checked(denominator)?;
    let mut acf = Vec::with_capacity(lag);
    let mut weighted_sum = 0.0_f64;
    for k in 1..=lag {
        let mut numerator = 0.0_f64;
        for t in k..n {
            numerator += centred[t] * centred[t - k];
        }
        let rho = finite_checked(numerator / denominator)?;
        weighted_sum += rho * rho / count_f64(n - k);
        acf.push(rho);
    }
    let n_f = count_f64(n);
    let statistic = finite_checked(n_f * (n_f + 2.0) * weighted_sum)?;
    let df = max_lag - model_df;
    let df_usize = usize::try_from(df).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let p_value = finite_checked(gamma_q(count_f64(df_usize) / 2.0, statistic / 2.0))?;
    let mut output = acf;
    output.push(statistic);
    output.push(p_value);
    output.push(count_f64(df_usize));
    Ok(output)
}

#[allow(clippy::too_many_arguments, clippy::missing_errors_doc)]
pub fn compute_arima_forecast_flat(
    timestamps_ms: &[i64],
    values: &[f64],
    p: u32,
    d: u32,
    q: u32,
    big_p: u32,
    big_d: u32,
    big_q: u32,
    seasonal_period: u32,
    horizon: u32,
    criterion: &str,
    max_order: u32,
    exog: &[f64],
    future_exog: &[f64],
    n_exog: u32,
    alpha: f64,
) -> Result<Vec<f64>, String> {
    compute_arima_forecast(
        timestamps_ms,
        values,
        p,
        d,
        q,
        big_p,
        big_d,
        big_q,
        seasonal_period,
        horizon,
        criterion,
        max_order,
        exog,
        future_exog,
        n_exog,
        alpha,
    )
    .map_err(|e| e.boundary_message())
}

#[allow(clippy::too_many_arguments, clippy::missing_errors_doc)]
pub fn compute_ar_exog_forecast_flat(
    timestamps_ms: &[i64],
    values: &[f64],
    order: u32,
    horizon: u32,
    exog: &[f64],
    n_exog: u32,
    future_exog: &[f64],
    alpha: f64,
) -> Result<Vec<f64>, String> {
    compute_ar_exog_forecast(
        timestamps_ms,
        values,
        order,
        horizon,
        exog,
        n_exog,
        future_exog,
        alpha,
    )
    .map_err(|e| e.boundary_message())
}

#[allow(clippy::too_many_arguments, clippy::missing_errors_doc)]
pub fn compute_ar_direct_forecast_flat(
    timestamps_ms: &[i64],
    values: &[f64],
    order: u32,
    horizon: u32,
    exog: &[f64],
    n_exog: u32,
    future_exog: &[f64],
    alpha: f64,
) -> Result<Vec<f64>, String> {
    compute_ar_direct_forecast(
        timestamps_ms,
        values,
        order,
        horizon,
        exog,
        n_exog,
        future_exog,
        alpha,
    )
    .map_err(|e| e.boundary_message())
}
