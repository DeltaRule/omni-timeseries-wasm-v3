//! General state-space MLE core: a deterministic Kalman filter for
//! linear Gaussian models with scalar observations, exact diffuse
//! initialisation, steady-state handling and bounded work, plus the
//! bounded multi-start optimiser the ETS selection export fits with.
//!
//! # Model
//!
//! The state-space form is
//!
//! ```text
//! x_t = T x_{t-1} + c + R eta_t,     eta_t ~ N(0, Q)
//! y_t = Z x_t + d + epsilon_t,       epsilon_t ~ N(0, H)
//! ```
//!
//! with `m = state_dim`, `T` (`m x m`), `c` (`m`), `R` (`m x r`),
//! `Q` (`r x r`), `Z` (`m`), `d` and `H` supplied row-major by
//! [`StateSpaceModel`]. Only the univariate-observation case is
//! implemented (every current and planned crate model has one
//! observed series at the boundary).
//!
//! The initial distribution `(a_0, P_0)` describes `x_0`, so the
//! first observation is `y_0 = Z x_0 + d + epsilon_0` with no
//! transition applied before it; `T` acts between observations
//! (`x_t = T x_{t-1} + c + R eta_t`). This is the statsmodels
//! indexing convention, which matters only for the diffuse block:
//! a proper initial covariance is propagated identically either
//! way, while the exact diffuse likelihood depends on whether `T`
//! is applied before the first observation.
//!
//! # Diffuse initialisation
//!
//! `x_0 ~ N(a_0, P_* + kappa P_inf)` with `kappa -> infinity` and
//! `P_inf = diag(1)` on the first [`StateSpaceModel::diffuse_states`]
//! states (the ones with no proper prior: initial level/trend of a
//! non-stationary model). The filter carries `(P_inf, P_*)` exactly
//! (Durbin & Koopman's exact diffuse treatment): while `F_inf =
//! Z P_inf Z' > 0` the likelihood contribution is
//! `-log(F_inf)/2` without the `2 pi` constant and the `v^2/F` term
//! (they vanish in the limit), and the state mean/`P_*` updates use
//! the `O(kappa)` gain; once `P_inf` is numerically zero the filter
//! continues with the ordinary proper-prior likelihood
//! `-(log(2 pi F) + v^2 / F)/2`. The reported log-likelihood therefore
//! omits the parameter-independent diffuse constant, the usual
//! convention for comparing models fitted to the same observations.
//!
//! # Steady state
//!
//! After the diffuse phase, if the predicted variance `F` and the gain
//! `K` stop changing (relative change below
//! [`STEADY_STATE_TOLERANCE`] on three consecutive steps), the
//! covariance recursion is frozen: later steps keep the constant `F`
//! and gain, update only the state mean and the likelihood, and skip
//! the `O(m^3)` covariance products. `F` and `K` are exactly the
//! quantities the likelihood and the state recursion consume, so
//! freezing them is exact once they are constant. Non-stationary models
//! (whose covariance keeps growing, e.g. a random walk) never trigger
//! the freeze and keep the full recursion.
//!
//! `P_inf` is discarded only once every entry is numerically zero
//! (below [`STEADY_STATE_TOLERANCE`]). An observation orthogonal to the
//! unresolved diffuse directions (`F_inf = 0`) carries no diffuse
//! information: that step is processed as an ordinary proper step and
//! `P_inf` is kept for later observations.
//!
//! # Work budget
//!
//! One call is charged two bounded terms from its shape counts:
//! `observations * state_dim^3` dense covariance work units (the
//! `T P T'` products dominate a step) and `observations * state_dim`
//! stored state entries (the predicted and filtered mean buffers, two
//! `f64` vectors of that length). Both are formed in `u128` and checked
//! against [`MAX_STATESPACE_VISITS`] and
//! [`MAX_STATESPACE_STATE_ENTRIES`] *before* any filter workspace is
//! allocated, so an over-budget request fails with `TooMuchWork`
//! instead of exhausting WASM memory or running synchronously past
//! cancellation. The entry term matters for narrow models: a
//! univariate filter over hundreds of millions of observations has
//! small `state_dim^3` work but would otherwise attempt a multi-GB
//! allocation.
//!
//! # Convergence / error policy of the optimiser
//!
//! [`optimise_bounded`] runs deterministic Nelder-Mead from every fixed
//! start with each coordinate mapped through a logistic transform onto
//! its documented bound. A start converges when the simplex values
//! agree to `1e-12` relative or its evaluation cap is spent; a start
//! whose objective is non-finite anywhere is simply ranked by
//! `+infinity`. The best finite start wins (the first start wins exact
//! ties). If no start reaches a finite objective the call errors
//! `NonFiniteResult` instead of returning NaN parameters; callers
//! treat every returned value as usable (inside the bounds, finite
//! objective).

#![allow(
    dead_code,
    reason = "general state-space core: the ETS export uses optimise_bounded, the §10.16 unobserved-components export uses the Kalman filter and the optimiser, and the remaining helpers are exercised by the unit tests"
)]

use crate::error::SeriesError;
use crate::forecast::nelder_mead;
use crate::limits::{MAX_STATESPACE_STATE_ENTRIES, MAX_STATESPACE_VISITS};
use crate::validation::checked_work;

/// Relative covariance-change threshold for freezing the filter into
/// its steady state (see the module docs).
pub(crate) const STEADY_STATE_TOLERANCE: f64 = 1e-12;

/// Consecutive unchanged steps required before the steady state is
/// accepted.
const STEADY_STATE_CONFIRMATIONS: u32 = 3;

/// A linear Gaussian state-space model with a scalar observation.
#[derive(Debug, Clone)]
pub(crate) struct StateSpaceModel {
    /// State dimension `m`.
    pub(crate) state_dim: usize,
    /// Transition matrix `T` (`m x m`, row-major).
    pub(crate) transition: Vec<f64>,
    /// State intercept `c` (`m`).
    pub(crate) state_intercept: Vec<f64>,
    /// Observation row `Z` (`m`).
    pub(crate) observation: Vec<f64>,
    /// Observation intercept `d`.
    pub(crate) observation_intercept: f64,
    /// State disturbance selection `R` (`m x r`, row-major).
    pub(crate) state_disturbance: Vec<f64>,
    /// State disturbance covariance `Q` (`r x r`, row-major).
    pub(crate) state_variance: Vec<f64>,
    /// Observation variance `H` (`> 0`).
    pub(crate) observation_variance: f64,
    /// Prior state mean `a_0` (`m`).
    pub(crate) initial_state: Vec<f64>,
    /// Proper part `P_*` of the initial covariance (`m x m`, row-major).
    pub(crate) initial_covariance: Vec<f64>,
    /// Number of leading diffuse states (`P_inf = diag(1)` on them).
    pub(crate) diffuse_states: usize,
}

/// Filter output over one observation vector.
#[derive(Debug, Clone)]
pub(crate) struct KalmanOutcome {
    /// Diffuse-constant-free log-likelihood (see the module docs).
    pub(crate) log_likelihood: f64,
    /// One-step predicted state means `a_t` (`n x m`, row-major).
    pub(crate) predicted_states: Vec<f64>,
    /// Filtered state means `a_{t|t}` (`n x m`, row-major).
    pub(crate) filtered_states: Vec<f64>,
    /// Filtered state covariance `P_{n|n}` (proper part, `m x m`,
    /// row-major) after the last observation. The diffuse part is
    /// resolved (or exactly zero) whenever this is usable for
    /// forecasting.
    pub(crate) filtered_covariance: Vec<f64>,
    /// Observations processed while the diffuse block was active.
    /// The `2 pi` diffuse constant omitted from
    /// [`Self::log_likelihood`] is `diffuse_observations / 2 *
    /// log(2 pi)`; callers that compare against statsmodels add it
    /// back (statsmodels includes it for exact diffuse
    /// initialisation).
    pub(crate) diffuse_observations: usize,
    /// Whether any diffuse covariance entry is still numerically
    /// non-zero after the last observation (forecast variances would be
    /// unbounded; the caller must reject rather than return a finite
    /// interval).
    pub(crate) unresolved_diffuse: bool,
    /// Whether the steady-state freeze engaged before the last step.
    pub(crate) steady_state: bool,
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(&a, &b)| a * b).sum()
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

/// `out = A B A'` for `dim x dim` row-major `A`, symmetric `B`.
fn sandwich(dim: usize, left: &[f64], middle: &[f64], out: &mut [f64], scratch: &mut [f64]) {
    multiply(dim, left, middle, scratch);
    for row in 0..dim {
        for column in 0..dim {
            let mut total = 0.0_f64;
            for inner in 0..dim {
                total += scratch[row * dim + inner] * left[column * dim + inner];
            }
            out[row * dim + column] = total;
        }
    }
}

impl StateSpaceModel {
    /// Validate the matrix shapes and values once, before any filter
    /// workspace is allocated. Non-finite entries, a non-positive
    /// observation variance, a diffuse count beyond the state dimension
    /// and wrong lengths are all errors.
    fn validate(&self) -> Result<(), SeriesError> {
        let m = self.state_dim;
        if m == 0 {
            return Err(SeriesError::InsufficientSamples {
                required: 1,
                actual: 0,
            });
        }
        // Formed with checked products: on the 32-bit wasm target a huge
        // declared dimension must report a catchable shape error, not
        // panic in the length checks below.
        let m_squared = m.checked_mul(m).ok_or(SeriesError::ArithmeticOverflow)?;
        let r = self.state_disturbance.len().checked_div(m).unwrap_or(0);
        let r_squared = r.checked_mul(r).ok_or(SeriesError::ArithmeticOverflow)?;
        if self.transition.len() != m_squared
            || self.state_intercept.len() != m
            || self.observation.len() != m
            || self.initial_state.len() != m
            || self.initial_covariance.len() != m_squared
            || !self.state_disturbance.len().is_multiple_of(m)
            || self.state_variance.len() != r_squared
            || self.diffuse_states > m
        {
            return Err(SeriesError::ArithmeticOverflow);
        }
        let finite = |slice: &[f64]| slice.iter().all(|value| value.is_finite());
        if !finite(&self.transition)
            || !finite(&self.state_intercept)
            || !finite(&self.observation)
            || !self.observation_intercept.is_finite()
            || !finite(&self.state_disturbance)
            || !finite(&self.state_variance)
            || !finite(&self.initial_state)
            || !finite(&self.initial_covariance)
        {
            return Err(SeriesError::NonFiniteResult);
        }
        if !(self.observation_variance.is_finite() && self.observation_variance > 0.0) {
            return Err(SeriesError::ZeroVariance);
        }
        Ok(())
    }
}

/// Charge one filter call's dense-covariance work and stored-state
/// entries against the two budgets before any workspace is allocated
/// (see the module docs).
pub(crate) fn check_filter_budget(
    observations: usize,
    state_dim: usize,
) -> Result<(), SeriesError> {
    let observations = observations as u128;
    let state_dim = state_dim as u128;
    // Dense covariance products dominate: T P T' is two m^3 matrix
    // products. Formed in u128 so a huge shape cannot wrap.
    let visits = observations
        .saturating_mul(state_dim)
        .saturating_mul(state_dim)
        .saturating_mul(state_dim);
    checked_work("kalman_filter", visits, MAX_STATESPACE_VISITS)?;
    // The predicted/filtered mean buffers are observations * state_dim
    // f64 entries each; the dense term alone does not bound them.
    checked_work(
        "kalman_filter",
        observations.saturating_mul(state_dim),
        MAX_STATESPACE_STATE_ENTRIES,
    )
}

/// Run the Kalman filter over `observations` (see the module docs for
/// the exact diffuse treatment, steady-state handling and budget).
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive Kalman recursion: prediction, diffuse/proper update, likelihood and steady-state freeze share the same per-step workspace"
)]
pub(crate) fn kalman_filter(
    model: &StateSpaceModel,
    observations: &[f64],
) -> Result<KalmanOutcome, SeriesError> {
    model.validate()?;
    if observations.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    if observations.iter().any(|value| !value.is_finite()) {
        return Err(SeriesError::NonFiniteValue {
            index: observations
                .iter()
                .position(|value| !value.is_finite())
                .unwrap_or(0),
        });
    }
    let m = model.state_dim;
    let n = observations.len();
    check_filter_budget(n, m)?;

    let transition = &model.transition;
    let mut state = model.initial_state.clone();
    let mut p_inf = vec![0.0_f64; m * m];
    for index in 0..model.diffuse_states {
        p_inf[index * m + index] = 1.0;
    }
    let mut p_star = model.initial_covariance.clone();
    let mut predicted_states = Vec::with_capacity(n * m);
    let mut filtered_states = Vec::with_capacity(n * m);
    let mut log_likelihood = 0.0_f64;

    // Workspace reused by every step.
    let mut next_p_inf = vec![0.0_f64; m * m];
    let mut next_p_star = vec![0.0_f64; m * m];
    let mut scratch = vec![0.0_f64; m * m];
    let mut m_inf = vec![0.0_f64; m];
    let mut m_star = vec![0.0_f64; m];
    let mut gain = vec![0.0_f64; m];
    let r = model.state_disturbance.len().checked_div(m).unwrap_or(0);
    let mut state_variance = vec![0.0_f64; m * m];
    // R Q R' is constant across steps.
    for row in 0..m {
        for column in 0..m {
            let mut total = 0.0_f64;
            for inner_row in 0..r {
                for inner_column in 0..r {
                    total += model.state_disturbance[row * r + inner_row]
                        * model.state_variance[inner_row * r + inner_column]
                        * model.state_disturbance[column * r + inner_column];
                }
            }
            state_variance[row * m + column] = total;
        }
    }

    // Steady-state bookkeeping.
    let mut frozen = false;
    let mut frozen_f = 0.0_f64;
    let mut frozen_gain = vec![0.0_f64; m];
    let mut unchanged_steps = 0_u32;
    let mut previous_gain = vec![0.0_f64; m];
    let mut previous_f = f64::NAN;
    let mut steady_state = false;
    let mut diffuse_observations = 0_usize;

    for (step, &observation) in observations.iter().enumerate() {
        // Prediction between observations (none before the first one,
        // matching the initial-distribution convention in the module
        // docs): a = T a + c.
        if step > 0 {
            let previous_state = state.clone();
            let mut predicted = model.state_intercept.clone();
            for row in 0..m {
                let mut total = model.state_intercept[row];
                for column in 0..m {
                    total += transition[row * m + column] * previous_state[column];
                }
                predicted[row] = total;
            }
            state = predicted;
            if !frozen {
                // Covariance prediction: P_inf = T P_inf T';
                // P_* = T P_* T' + RQR'. Skipped once frozen: F and the gain
                // are constant, so the fixed point is already in place.
                sandwich(m, transition, &p_inf, &mut next_p_inf, &mut scratch);
                std::mem::swap(&mut p_inf, &mut next_p_inf);
                sandwich(m, transition, &p_star, &mut next_p_star, &mut scratch);
                for (slot, &addition) in next_p_star.iter_mut().zip(&state_variance) {
                    *slot += addition;
                }
                std::mem::swap(&mut p_star, &mut next_p_star);
            }
        }
        predicted_states.extend_from_slice(&state);

        if frozen {
            let v = observation - dot(&model.observation, &state) - model.observation_intercept;
            log_likelihood +=
                -0.5 * ((2.0 * std::f64::consts::PI * frozen_f).ln() + v * v / frozen_f);
            for (slot, &k) in state.iter_mut().zip(&frozen_gain) {
                *slot += k * v;
            }
            filtered_states.extend_from_slice(&state);
            continue;
        }

        let v = observation - dot(&model.observation, &state) - model.observation_intercept;
        for row in 0..m {
            let mut total = 0.0_f64;
            for column in 0..m {
                total += p_inf[row * m + column] * model.observation[column];
            }
            m_inf[row] = total;
            let mut total = 0.0_f64;
            for column in 0..m {
                total += p_star[row * m + column] * model.observation[column];
            }
            m_star[row] = total;
        }
        let f_inf = dot(&model.observation, &m_inf);
        let f_star = dot(&model.observation, &m_star) + model.observation_variance;
        // The diffuse block is active only while it is numerically
        // non-zero in a direction the observation sees. An orthogonal
        // observation (`F_inf = 0`) is an ordinary proper step and must
        // leave `P_inf` untouched (it may resolve on a later step).
        let diffuse_scale = p_inf
            .iter()
            .fold(0.0_f64, |scale, &value| scale.max(value.abs()));
        let diffuse = f_inf > STEADY_STATE_TOLERANCE && diffuse_scale > STEADY_STATE_TOLERANCE;
        if diffuse {
            // Exact diffuse step: drop the 2 pi constant and v^2/F.
            diffuse_observations += 1;
            log_likelihood += -0.5 * f_inf.ln();
            for row in 0..m {
                gain[row] = m_inf[row] / f_inf;
            }
            for row in 0..m {
                for column in 0..m {
                    let outer = m_inf[row] * m_inf[column];
                    p_star[row * m + column] -=
                        (m_inf[row] * m_star[column] + m_star[row] * m_inf[column]) / f_inf;
                    p_star[row * m + column] += outer * f_star / (f_inf * f_inf);
                    p_inf[row * m + column] -= outer / f_inf;
                }
            }
        } else {
            log_likelihood += -0.5 * ((2.0 * std::f64::consts::PI * f_star).ln() + v * v / f_star);
            for row in 0..m {
                gain[row] = m_star[row] / f_star;
            }
            for row in 0..m {
                for column in 0..m {
                    p_star[row * m + column] -= m_star[row] * m_star[column] / f_star;
                }
            }
            // Freeze once the proper covariance has settled: an
            // unresolved diffuse block must keep the full recursion so
            // it can resolve on a later observation.
            if diffuse_scale <= STEADY_STATE_TOLERANCE
                && previous_f.is_finite()
                && (f_star - previous_f).abs() <= STEADY_STATE_TOLERANCE * (1.0 + previous_f.abs())
                && gain.iter().zip(&previous_gain).all(|(&now, &before)| {
                    (now - before).abs() <= STEADY_STATE_TOLERANCE * (1.0 + before.abs())
                })
            {
                unchanged_steps += 1;
                if unchanged_steps >= STEADY_STATE_CONFIRMATIONS {
                    frozen = true;
                    steady_state = true;
                    frozen_f = f_star;
                    frozen_gain.clone_from(&gain);
                }
            } else {
                unchanged_steps = 0;
            }
            previous_f = f_star;
            previous_gain.clone_from(&gain);
        }
        // Drop the diffuse block only once it is numerically resolved.
        if p_inf
            .iter()
            .all(|&value| value.abs() <= STEADY_STATE_TOLERANCE)
        {
            p_inf.fill(0.0);
        }
        for (slot, &k) in state.iter_mut().zip(&gain) {
            *slot += k * v;
        }
        filtered_states.extend_from_slice(&state);
    }

    if !log_likelihood.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(KalmanOutcome {
        log_likelihood,
        predicted_states,
        filtered_states,
        filtered_covariance: p_star,
        diffuse_observations,
        unresolved_diffuse: p_inf
            .iter()
            .any(|&value| value.abs() > STEADY_STATE_TOLERANCE),
        steady_state,
    })
}

/// Point forecasts and forecast-error variances from a filtered state:
/// `mean_h = Z T^h a + d` and `var_h = Z P_h Z' + H` with
/// `P_h = T P_{h-1} T' + R Q R'` starting from the filtered
/// `(a, P)`. Used by the unobserved-components export; every output is
/// finite-checked.
pub(crate) fn forecast_from_filtered(
    model: &StateSpaceModel,
    filtered_state: &[f64],
    filtered_covariance: &[f64],
    horizon: usize,
) -> Result<(Vec<f64>, Vec<f64>), SeriesError> {
    let m = model.state_dim;
    if filtered_state.len() != m || filtered_covariance.len() != m * m {
        return Err(SeriesError::ArithmeticOverflow);
    }
    let r = model.state_disturbance.len().checked_div(m).unwrap_or(0);
    let mut state_variance = vec![0.0_f64; m * m];
    for row in 0..m {
        for column in 0..m {
            let mut total = 0.0_f64;
            for inner_row in 0..r {
                for inner_column in 0..r {
                    total += model.state_disturbance[row * r + inner_row]
                        * model.state_variance[inner_row * r + inner_column]
                        * model.state_disturbance[column * r + inner_column];
                }
            }
            state_variance[row * m + column] = total;
        }
    }
    let mut state = filtered_state.to_vec();
    let mut covariance = filtered_covariance.to_vec();
    let mut next = vec![0.0_f64; m * m];
    let mut scratch = vec![0.0_f64; m * m];
    let mut means = Vec::with_capacity(horizon);
    let mut variances = Vec::with_capacity(horizon);
    for _ in 0..horizon {
        let previous = state.clone();
        for row in 0..m {
            let mut total = model.state_intercept[row];
            for column in 0..m {
                total += model.transition[row * m + column] * previous[column];
            }
            state[row] = total;
        }
        sandwich(m, &model.transition, &covariance, &mut next, &mut scratch);
        for (slot, &addition) in next.iter_mut().zip(&state_variance) {
            *slot += addition;
        }
        covariance.clone_from_slice(&next);
        let mean = dot(&model.observation, &state) + model.observation_intercept;
        let mut variance = model.observation_variance;
        for row in 0..m {
            let mut product = 0.0_f64;
            for column in 0..m {
                product += covariance[row * m + column] * model.observation[column];
            }
            variance += model.observation[row] * product;
        }
        if !(mean.is_finite() && variance.is_finite() && variance >= 0.0) {
            return Err(SeriesError::NonFiniteResult);
        }
        means.push(mean);
        variances.push(variance);
    }
    Ok((means, variances))
}

/// One fitted point of a bounded multi-start optimisation.
#[derive(Debug, Clone)]
pub(crate) struct OptimisedParameters {
    /// Best parameters found (inside their bounds).
    pub(crate) parameters: Vec<f64>,
    /// Objective at [`Self::parameters`] (finite by construction).
    pub(crate) objective: f64,
}

/// Bounded multi-start Nelder-Mead (see the module docs for the
/// convergence/error policy). `starts` must be non-empty and every start
/// value strictly inside its bound; `bounds` is one `(lower, upper)`
/// pair per coordinate.
pub(crate) fn optimise_bounded<F>(
    starts: &[&[f64]],
    bounds: &[(f64, f64)],
    max_evals_per_start: usize,
    objective: F,
) -> Result<OptimisedParameters, SeriesError>
where
    F: Fn(&[f64]) -> f64,
{
    if starts.is_empty() || max_evals_per_start == 0 {
        return Err(SeriesError::EmptyCandidateSelection);
    }
    let dimensions = bounds.len();
    for &(lower, upper) in bounds {
        if !(lower.is_finite() && upper.is_finite() && lower < upper) {
            return Err(SeriesError::NonFiniteResult);
        }
    }
    for start in starts {
        if start.len() != dimensions {
            return Err(SeriesError::ArithmeticOverflow);
        }
        for (&value, &(lower, upper)) in start.iter().zip(bounds) {
            if !(value.is_finite() && value > lower && value < upper) {
                return Err(SeriesError::NonFiniteResult);
            }
        }
    }
    let to_parameters = |x: &[f64]| -> Vec<f64> {
        x.iter()
            .zip(bounds)
            .map(|(&value, &(lower, upper))| lower + (upper - lower) * logistic(value))
            .collect()
    };
    let mut best: Option<OptimisedParameters> = None;
    for start in starts {
        let x0: Vec<f64> = start
            .iter()
            .zip(bounds)
            .map(|(&value, &(lower, upper))| logit((value - lower) / (upper - lower)))
            .collect();
        let transformed = |x: &[f64]| objective(&to_parameters(x));
        let (x, fx) = nelder_mead(&transformed, &x0, 0.5, max_evals_per_start);
        if best.as_ref().is_none_or(|current| fx < current.objective) {
            best = Some(OptimisedParameters {
                parameters: to_parameters(&x),
                objective: fx,
            });
        }
    }
    match best {
        Some(best) if best.objective.is_finite() => Ok(best),
        _ => Err(SeriesError::NonFiniteResult),
    }
}

/// Logistic map onto `(0, 1)` used by [`optimise_bounded`], evaluated
/// stably in both tails.
fn logistic(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let exponential = x.exp();
        exponential / (1.0 + exponential)
    }
}

/// Inverse logistic for an interior normalised value.
fn logit(parameter: f64) -> f64 {
    (parameter / (1.0 - parameter)).ln()
}
