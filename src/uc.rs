//! Unobserved-components (structural) state-space models: maximum
//! likelihood fitting and forecasting of univariate structural time
//! series (§10.16), built on the diffuse Kalman filter and bounded
//! multi-start optimiser of [`crate::statespace`].
//!
//! # Model menu
//!
//! The `model` argument selects the level/trend core, with the
//! statsmodels `UnobservedComponents` names and equations
//! (`mu_t = mu_{t-1} + beta_{t-1} + eta_t`,
//! `beta_t = beta_{t-1} + zeta_t`, `y_t = mu_t + ... + eps_t`):
//!
//! | `model` | Equations |
//! | --- | --- |
//! | `"irregular"` | `y_t = eps_t` |
//! | `"local level"` | `y_t = mu_t + eps_t`, `mu_t = mu_{t-1} + eta_t` |
//! | `"local linear trend"` | level and slope both stochastic |
//! | `"smooth trend"` | level integrated (`mu_t = mu_{t-1} + beta_{t-1}`), slope stochastic |
//!
//! Three optional components combine with any menu entry:
//!
//! * `seasonal_period >= 2`: a stochastic dummy seasonal with
//!   `gamma_t = -sum_{j=1..s-1} gamma_{t-j} + omega_t` (so the seasonal
//!   effects sum to zero over one cycle by construction).
//! * `cycle`: a stochastic damped cycle with states
//!   `(c_t, c*_t)`, transition `rho [[cos f, sin f], [-sin f, cos f]]`
//!   and shared variance `sigma2.cycle` on both states.
//! * `ar_order` in `1..=3`: a stationary autoregressive component
//!   `u_t = sum phi_i u_{t-i} + zeta_t` used instead of, or beside,
//!   the irregular.
//!
//! The state vector follows statsmodels' order: level, trend,
//! seasonal (`s - 1` states), cycle (2), AR (`p`).
//!
//! # Parameters, constraints and output
//!
//! The fitted parameter vector is, in order (statsmodels names):
//! `sigma2.irregular`, `sigma2.level`, `sigma2.trend`,
//! `sigma2.seasonal`, `sigma2.cycle`, `sigma2.ar`, `frequency.cycle`,
//! `damping.cycle`, then the AR coefficients `ar.L1..ar.Lp`. Only the
//! parameters of included components are present. Constraints:
//! every variance is strictly positive (searched in log space), the
//! AR polynomial is stationary by construction (Levinson recursion
//! from partial autocorrelations in `(-1, 1)`), the cycle frequency
//! lies in `[2 pi / n, pi)` (a period longer than the sample is not
//! identifiable) and its damping in `(0, 1)`. The initialisation
//! mirrors statsmodels' exact diffuse treatment: every state except
//! the stationary AR block is diffuse; the AR block starts from its
//! stationary covariance.
//!
//! The returned flat layout is
//! `[forecasts (horizon), lower (horizon), upper (horizon),
//! log_likelihood, aic, bic, parameters...]`.
//!
//! # Likelihood and criteria
//!
//! The likelihood is the exact diffuse Kalman likelihood. The core
//! filter omits the parameter-independent diffuse `2 pi` constant;
//! this export adds `-diffuse_observations / 2 * log(2 pi)` so the
//! reported log-likelihood matches statsmodels' exact-diffuse
//! convention. `AIC = -2 l + 2 k` and `BIC = -2 l + k log n` use
//! `k = fitted parameters + diffuse states`, which is statsmodels'
//! `df_model` under exact diffuse initialisation (`df_model` counts the
//! diffuse states on top of `k_params`), so the criteria are directly
//! comparable with `UnobservedComponents(...).fit(use_exact_diffuse=
//! True)`.
//!
//! # Optimisation, convergence and error policy
//!
//! Deterministic multi-start Nelder-Mead over the logistic-bounded
//! coordinates (see [`crate::statespace::optimise_bounded`]):
//! `starts = clamp(parameters + 1, 4, 6)`, and the evaluation budget per
//! start is derived from [`MAX_UC_FIT_VISITS`]
//! (`available = budget / (starts * n * m^3)`), clamped to
//! `100..=600`; a shape whose available budget falls below 100
//! evaluations errors `TooMuchWork` before fitting. Starts are data
//! scaled variance grids crossed with fixed cycle frequency/damping and
//! partial-autocorrelation patterns (no randomness). A start converges
//! when its simplex values agree to `1e-12` relative or its evaluation
//! cap is spent; the best finite start wins (the first start on exact
//! ties) and no finite start errors `NonFiniteResult`. Every returned
//! value is finite (`NON_FINITE_RESULT` instead of NaN), and an
//! unresolved diffuse block after the sample (unbounded forecast
//! variance) is the same error. Degenerate inputs error with stable
//! codes: constant series `ZERO_VARIANCE`, fewer than ten observations
//! `INSUFFICIENT_SAMPLES`, non-finite values `NON_FINITE_VALUE`, an
//! unknown model name `UNKNOWN_UC_MODEL`, a seasonal period of one or
//! above `n / 2` (fewer than two cycles, including any huge caller
//! period) `INVALID_PERIOD`, an AR order outside `0..=3`
//! `INVALID_UC_AR_ORDER`.

use crate::arima::pacf_to_coeffs;
use crate::error::SeriesError;
use crate::forecast::validate_forecast_horizon;
use crate::limits::MAX_UC_FIT_VISITS;
use crate::special_functions::normal_ppf;
use crate::statespace::{
    forecast_from_filtered, kalman_filter, optimise_bounded, KalmanOutcome, StateSpaceModel,
};
use crate::validation::{checked_work, finite_checked, parse_confint_alpha, validate_series};

/// Evaluation ceiling per optimiser start (converged fits spend far
/// fewer; the floor is [`UC_MIN_EVALS_PER_START`]).
const UC_MAX_EVALS_PER_START: usize = 600;

/// Minimum evaluations per start: below it the deterministic search is
/// too short to be meaningful, so the call errors `TooMuchWork`
/// instead of returning a badly optimised fit.
const UC_MIN_EVALS_PER_START: usize = 100;

/// Significance level used when the caller passes `alpha = 0`.
const UC_DEFAULT_ALPHA: f64 = 0.05;

/// Largest supported autoregressive component order.
const UC_MAX_AR_ORDER: u32 = 3;

/// Relative margins keeping optimiser starts strictly inside bounds.
const UC_BOUND_MARGIN: f64 = 1e-6;

/// One parsed structural model specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UcSpec {
    /// A level state is present.
    level: bool,
    /// A slope state is present (always with a level).
    trend: bool,
    /// The level carries a disturbance.
    stochastic_level: bool,
    /// The slope carries a disturbance.
    stochastic_trend: bool,
    /// An irregular (observation) disturbance is present.
    irregular: bool,
    /// Seasonal period `s >= 2` (`0` = no seasonal component).
    seasonal: usize,
    /// A stochastic damped cycle is present.
    cycle: bool,
    /// Autoregressive component order (`0` = none).
    ar_order: usize,
}

/// Kind of one optimiser coordinate (documented in the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UcParameterKind {
    /// A variance, searched in log space.
    Variance,
    /// The cycle frequency in radians, searched directly.
    CycleFrequency,
    /// The cycle damping factor, searched directly.
    CycleDamping,
    /// An AR partial autocorrelation, searched directly.
    ArPacf,
}

impl UcSpec {
    /// State dimension `m`.
    const fn state_dim(self) -> usize {
        let mut dimension: usize = 0;
        if self.level {
            dimension += 1;
        }
        if self.trend {
            dimension += 1;
        }
        if self.seasonal >= 2 {
            // Saturating: a caller-supplied u32 period can be huge, and on
            // the 32-bit wasm target `seasonal - 1` plus the other
            // components would otherwise wrap usize. The fit path rejects
            // any period above n / 2 before this dimension is used.
            dimension = dimension.saturating_add(self.seasonal - 1);
        }
        if self.cycle {
            dimension += 2;
        }
        dimension += self.ar_order;
        dimension
    }

    /// Number of variance parameters (one per stochastic component;
    /// the cycle's two states share one variance).
    fn n_variances(self) -> usize {
        usize::from(self.irregular)
            + usize::from(self.stochastic_level)
            + usize::from(self.stochastic_trend)
            + usize::from(self.seasonal >= 2)
            + usize::from(self.cycle)
            + usize::from(self.ar_order > 0)
    }

    /// Number of fitted parameters (statsmodels `k_params`).
    fn n_parameters(self) -> usize {
        self.n_variances() + if self.cycle { 2 } else { 0 } + self.ar_order
    }

    /// Kinds of the optimiser coordinates, in parameter-vector order.
    fn parameter_kinds(self) -> Vec<UcParameterKind> {
        let mut kinds = vec![UcParameterKind::Variance; self.n_variances()];
        if self.cycle {
            kinds.push(UcParameterKind::CycleFrequency);
            kinds.push(UcParameterKind::CycleDamping);
        }
        kinds.extend(std::iter::repeat_n(UcParameterKind::ArPacf, self.ar_order));
        kinds
    }

    /// Number of deterministic optimiser starts.
    fn start_count(self) -> usize {
        (self.n_parameters() + 1).clamp(4, 6)
    }
}

/// Parse the model menu and the component options.
pub(crate) fn parse_uc_spec(
    model: &str,
    seasonal_period: u32,
    cycle: bool,
    ar_order: u32,
) -> Result<UcSpec, SeriesError> {
    let (level, trend, stochastic_level, stochastic_trend) = match model.trim() {
        "irregular" => (false, false, false, false),
        "local level" => (true, false, true, false),
        "local linear trend" => (true, true, true, true),
        "smooth trend" => (true, true, false, true),
        other => return Err(SeriesError::UnknownUcModel(other.to_owned())),
    };
    if ar_order > UC_MAX_AR_ORDER {
        return Err(SeriesError::InvalidUcArOrder { order: ar_order });
    }
    Ok(UcSpec {
        level,
        trend,
        stochastic_level,
        stochastic_trend,
        irregular: true,
        seasonal: usize::try_from(seasonal_period).map_err(|_| SeriesError::ArithmeticOverflow)?,
        cycle,
        ar_order: usize::try_from(ar_order).map_err(|_| SeriesError::ArithmeticOverflow)?,
    })
}

/// One constrained parameter set (see the module docs for the order).
#[derive(Debug, Clone)]
struct UcParameters {
    irregular: f64,
    level: f64,
    trend: f64,
    seasonal: f64,
    cycle: f64,
    ar: f64,
    cycle_frequency: f64,
    cycle_damping: f64,
    ar_coefficients: Vec<f64>,
}

impl UcParameters {
    /// Flat vector in the documented statsmodels-mirroring order.
    fn to_vector(&self, spec: UcSpec) -> Vec<f64> {
        let mut vector = Vec::with_capacity(spec.n_parameters());
        if spec.irregular {
            vector.push(self.irregular);
        }
        if spec.stochastic_level {
            vector.push(self.level);
        }
        if spec.stochastic_trend {
            vector.push(self.trend);
        }
        if spec.seasonal >= 2 {
            vector.push(self.seasonal);
        }
        if spec.cycle {
            vector.push(self.cycle);
        }
        if spec.ar_order > 0 {
            vector.push(self.ar);
        }
        if spec.cycle {
            vector.push(self.cycle_frequency);
            vector.push(self.cycle_damping);
        }
        vector.extend_from_slice(&self.ar_coefficients);
        vector
    }
}

impl UcSpec {
    /// Decode optimiser coordinates into constrained parameters: a
    /// variance coordinate is its logarithm, frequency/damping/partial
    /// autocorrelations are direct.
    fn parameters_from_coordinates(self, coordinates: &[f64]) -> Result<UcParameters, SeriesError> {
        let kinds = self.parameter_kinds();
        if coordinates.len() != kinds.len() {
            return Err(SeriesError::ArithmeticOverflow);
        }
        let mut parameters = UcParameters {
            irregular: 0.0,
            level: 0.0,
            trend: 0.0,
            seasonal: 0.0,
            cycle: 0.0,
            ar: 0.0,
            cycle_frequency: 0.0,
            cycle_damping: 1.0,
            ar_coefficients: Vec::new(),
        };
        let mut variances = Vec::with_capacity(self.n_variances());
        let mut pacf = Vec::with_capacity(self.ar_order);
        for (&coordinate, kind) in coordinates.iter().zip(&kinds) {
            match kind {
                UcParameterKind::Variance => variances.push(coordinate.exp()),
                UcParameterKind::CycleFrequency => parameters.cycle_frequency = coordinate,
                UcParameterKind::CycleDamping => parameters.cycle_damping = coordinate,
                UcParameterKind::ArPacf => pacf.push(coordinate),
            }
        }
        if variances.iter().any(|value| !value.is_finite()) {
            return Err(SeriesError::NonFiniteResult);
        }
        let mut variances = variances.into_iter();
        if self.irregular {
            parameters.irregular = variances.next().unwrap_or(0.0);
        }
        if self.stochastic_level {
            parameters.level = variances.next().unwrap_or(0.0);
        }
        if self.stochastic_trend {
            parameters.trend = variances.next().unwrap_or(0.0);
        }
        if self.seasonal >= 2 {
            parameters.seasonal = variances.next().unwrap_or(0.0);
        }
        if self.cycle {
            parameters.cycle = variances.next().unwrap_or(0.0);
        }
        if self.ar_order > 0 {
            parameters.ar = variances.next().unwrap_or(0.0);
        }
        parameters.ar_coefficients = pacf_to_coeffs(&pacf);
        Ok(parameters)
    }

    /// Optimiser bounds, one pair per coordinate (see the module docs).
    fn parameter_bounds(self, scale: f64, observations: usize) -> Vec<(f64, f64)> {
        #[allow(
            clippy::cast_precision_loss,
            reason = "observation count is an in-memory length, far below 2^53"
        )]
        let observations = observations as f64;
        // A cycle period longer than the sample is not identifiable, so the
        // frequency is bounded below by one full turn over the sample (the
        // statsmodels default (0, pi) bound shrinks to the identifiable range).
        let minimum_frequency = 2.0 * std::f64::consts::PI / observations;
        self.parameter_kinds()
            .into_iter()
            .map(|kind| match kind {
                UcParameterKind::Variance => ((1e-8 * scale).ln(), (1e3 * scale).ln()),
                UcParameterKind::CycleFrequency => (minimum_frequency, std::f64::consts::PI - 1e-4),
                UcParameterKind::CycleDamping => (1e-4, 1.0 - 1e-4),
                UcParameterKind::ArPacf => (-0.999, 0.999),
            })
            .collect()
    }

    /// Deterministic starts strictly inside [`Self::parameter_bounds`].
    fn start_points(self, scale: f64, bounds: &[(f64, f64)]) -> Vec<Vec<f64>> {
        const VARIANCE_SCALES: [f64; 6] = [0.01, 0.1, 1.0, 0.05, 0.3, 0.003];
        const FREQUENCIES: [f64; 6] = [
            2.0 * std::f64::consts::PI / 12.0,
            2.0 * std::f64::consts::PI / 36.0,
            2.0 * std::f64::consts::PI / 4.0,
            std::f64::consts::FRAC_PI_2,
            2.0 * std::f64::consts::PI / 6.0,
            2.0 * std::f64::consts::PI / 20.0,
        ];
        const DAMPINGS: [f64; 6] = [0.9, 0.5, 0.99, 0.8, 0.3, 0.95];
        const PARTIAL_AUTOCORRELATIONS: [f64; 6] = [0.0, 0.5, -0.5, 0.3, -0.2, 0.1];
        let kinds = self.parameter_kinds();
        let mut starts = Vec::with_capacity(self.start_count());
        for start in 0..self.start_count() {
            let mut point = Vec::with_capacity(kinds.len());
            let mut ar_index = 0_usize;
            for (index, kind) in kinds.iter().enumerate() {
                let value = match kind {
                    UcParameterKind::Variance => {
                        (scale * VARIANCE_SCALES[start % VARIANCE_SCALES.len()]).ln()
                    }
                    UcParameterKind::CycleFrequency => FREQUENCIES[start % FREQUENCIES.len()],
                    UcParameterKind::CycleDamping => DAMPINGS[start % DAMPINGS.len()],
                    UcParameterKind::ArPacf => {
                        let value = PARTIAL_AUTOCORRELATIONS
                            [(start + ar_index) % PARTIAL_AUTOCORRELATIONS.len()];
                        ar_index += 1;
                        value
                    }
                };
                let (lower, upper) = bounds[index];
                let margin = (upper - lower) * UC_BOUND_MARGIN;
                point.push(value.clamp(lower + margin, upper - margin));
            }
            starts.push(point);
        }
        starts
    }

    /// Build the state-space matrices for one parameter set.
    #[allow(
        clippy::too_many_lines,
        reason = "one cohesive model builder: each component writes its transition, observation and disturbance block in state order"
    )]
    fn state_space(self, parameters: &UcParameters) -> Result<StateSpaceModel, SeriesError> {
        let m = self.state_dim();
        if m == 0 {
            // Pure irregular (white noise): statsmodels carries one unused
            // dummy state, known to be exactly zero, so the observation is
            // just the irregular disturbance. Keeping the general filter
            // shape (one state) avoids a zero-dimension special case in the
            // Kalman core.
            return Ok(StateSpaceModel {
                state_dim: 1,
                transition: vec![1.0],
                state_intercept: vec![0.0],
                observation: vec![0.0],
                observation_intercept: 0.0,
                state_disturbance: Vec::new(),
                state_variance: Vec::new(),
                observation_variance: parameters.irregular,
                initial_state: vec![0.0],
                initial_covariance: vec![0.0],
                diffuse_states: 0,
            });
        }
        let mut transition = vec![0.0_f64; m * m];
        let mut observation = vec![0.0_f64; m];
        let mut selection: Vec<Vec<f64>> = Vec::new();
        let mut variances: Vec<f64> = Vec::new();
        let add_disturbance = |selection: &mut Vec<Vec<f64>>,
                               variances: &mut Vec<f64>,
                               state: usize,
                               variance: f64| {
            let mut column = vec![0.0_f64; m];
            column[state] = 1.0;
            selection.push(column);
            variances.push(variance);
        };
        let mut index = 0_usize;
        if self.level {
            transition[index * m + index] = 1.0;
            if self.trend {
                transition[index * m + index + 1] = 1.0;
            }
            observation[index] = 1.0;
            if self.stochastic_level {
                add_disturbance(&mut selection, &mut variances, index, parameters.level);
            }
            index += 1;
        }
        if self.trend {
            transition[index * m + index] = 1.0;
            if self.stochastic_trend {
                add_disturbance(&mut selection, &mut variances, index, parameters.trend);
            }
            index += 1;
        }
        if self.seasonal >= 2 {
            let states = self.seasonal - 1;
            for column in 0..states {
                transition[index * m + index + column] = -1.0;
            }
            for row in 1..states {
                transition[(index + row) * m + index + row - 1] = 1.0;
            }
            observation[index] = 1.0;
            add_disturbance(&mut selection, &mut variances, index, parameters.seasonal);
            index += states;
        }
        if self.cycle {
            let cosine = parameters.cycle_frequency.cos();
            let sine = parameters.cycle_frequency.sin();
            let damping = parameters.cycle_damping;
            transition[index * m + index] = damping * cosine;
            transition[index * m + index + 1] = damping * sine;
            transition[(index + 1) * m + index] = -damping * sine;
            transition[(index + 1) * m + index + 1] = damping * cosine;
            observation[index] = 1.0;
            add_disturbance(&mut selection, &mut variances, index, parameters.cycle);
            add_disturbance(&mut selection, &mut variances, index + 1, parameters.cycle);
            index += 2;
        }
        if self.ar_order > 0 {
            for (lag, &coefficient) in parameters.ar_coefficients.iter().enumerate() {
                transition[index * m + index + lag] = coefficient;
            }
            for lag in 1..self.ar_order {
                transition[(index + lag) * m + index + lag - 1] = 1.0;
            }
            observation[index] = 1.0;
            add_disturbance(&mut selection, &mut variances, index, parameters.ar);
            index += self.ar_order;
        }
        debug_assert_eq!(index, m);
        let r = selection.len();
        let mut state_disturbance = vec![0.0_f64; m * r];
        for (column, values) in selection.iter().enumerate() {
            for (row, &value) in values.iter().enumerate() {
                state_disturbance[row * r + column] = value;
            }
        }
        let mut state_variance = vec![0.0_f64; r * r];
        for (diagonal, &variance) in variances.iter().enumerate() {
            state_variance[diagonal * r + diagonal] = variance;
        }
        let mut initial_covariance = vec![0.0_f64; m * m];
        if self.ar_order > 0 {
            let offset = m - self.ar_order;
            let stationary = stationary_ar_covariance(&parameters.ar_coefficients, parameters.ar)?;
            for row in 0..self.ar_order {
                for column in 0..self.ar_order {
                    initial_covariance[(offset + row) * m + offset + column] =
                        stationary[row * self.ar_order + column];
                }
            }
        }
        Ok(StateSpaceModel {
            state_dim: m,
            transition,
            state_intercept: vec![0.0_f64; m],
            observation,
            observation_intercept: 0.0,
            state_disturbance,
            state_variance,
            observation_variance: parameters.irregular,
            initial_state: vec![0.0_f64; m],
            initial_covariance,
            diffuse_states: m - self.ar_order,
        })
    }

    /// Exact diffuse log-likelihood in statsmodels' convention (the
    /// core filter's diffuse `2 pi` constant added back).
    fn log_likelihood(
        self,
        values: &[f64],
        parameters: &UcParameters,
    ) -> Result<(f64, KalmanOutcome), SeriesError> {
        let model = self.state_space(parameters)?;
        let outcome = kalman_filter(&model, values)?;
        #[allow(
            clippy::cast_precision_loss,
            reason = "diffuse observation count is bounded by the series length, far below 2^53"
        )]
        let diffuse = outcome.diffuse_observations as f64;
        let log_likelihood = finite_checked(
            outcome.log_likelihood - 0.5 * diffuse * (2.0 * std::f64::consts::PI).ln(),
        )?;
        Ok((log_likelihood, outcome))
    }
}

/// Stationary covariance of an AR(p) block: the solution of
/// `P = T P T' + Q` with `T` the companion transition and `Q` the AR
/// innovation variance on the first state. Solved exactly as a
/// `p^2 x p^2` linear system (`(I - T kron T) vec(P) = vec(Q)`) by
/// Gaussian elimination with partial pivoting; `p <= 3`, so the system
/// is at most nine by nine.
fn stationary_ar_covariance(
    ar_coefficients: &[f64],
    variance: f64,
) -> Result<Vec<f64>, SeriesError> {
    let p = ar_coefficients.len();
    if p == 0 {
        return Ok(Vec::new());
    }
    let mut transition = vec![0.0_f64; p * p];
    for (lag, &coefficient) in ar_coefficients.iter().enumerate() {
        transition[lag] = coefficient;
    }
    for row in 1..p {
        transition[row * p + row - 1] = 1.0;
    }
    let dim = p * p;
    let mut matrix = vec![0.0_f64; dim * dim];
    for index in 0..dim {
        matrix[index * dim + index] = 1.0;
    }
    for row in 0..p {
        for column in 0..p {
            for inner_row in 0..p {
                for inner_column in 0..p {
                    matrix[(row * p + column) * dim + inner_row * p + inner_column] -=
                        transition[row * p + inner_row] * transition[column * p + inner_column];
                }
            }
        }
    }
    let mut rhs = vec![0.0_f64; dim];
    rhs[0] = variance;
    // Forward elimination with partial pivoting.
    for pivot in 0..dim {
        let mut best = pivot;
        for row in pivot + 1..dim {
            if matrix[row * dim + pivot].abs() > matrix[best * dim + pivot].abs() {
                best = row;
            }
        }
        if matrix[best * dim + pivot] == 0.0 {
            return Err(SeriesError::SingularDesign);
        }
        if best != pivot {
            for column in 0..dim {
                matrix.swap(pivot * dim + column, best * dim + column);
            }
            rhs.swap(pivot, best);
        }
        let diagonal = matrix[pivot * dim + pivot];
        for row in pivot + 1..dim {
            let factor = matrix[row * dim + pivot] / diagonal;
            if factor == 0.0 {
                continue;
            }
            for column in pivot..dim {
                matrix[row * dim + column] -= factor * matrix[pivot * dim + column];
            }
            rhs[row] -= factor * rhs[pivot];
        }
    }
    let mut solution = vec![0.0_f64; dim];
    for row in (0..dim).rev() {
        let mut total = rhs[row];
        for column in row + 1..dim {
            total -= matrix[row * dim + column] * solution[column];
        }
        solution[row] = total / matrix[row * dim + row];
        if !solution[row].is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
    }
    Ok(solution)
}

/// One fitted structural model returned to the boundary.
#[derive(Debug, Clone)]
pub(crate) struct UcForecastResult {
    pub(crate) forecasts: Vec<f64>,
    pub(crate) lower: Vec<f64>,
    pub(crate) upper: Vec<f64>,
    pub(crate) log_likelihood: f64,
    pub(crate) aic: f64,
    pub(crate) bic: f64,
    pub(crate) parameters: Vec<f64>,
}

impl UcForecastResult {
    /// Flat boundary layout: `[forecasts, lower, upper, log_likelihood,
    /// aic, bic, parameters]`.
    #[must_use]
    pub fn into_flat(self) -> Vec<f64> {
        let mut output = self.forecasts;
        output.extend(self.lower);
        output.extend(self.upper);
        output.push(self.log_likelihood);
        output.push(self.aic);
        output.push(self.bic);
        output.extend(self.parameters);
        output
    }
}

/// Unbiased-in-the-limit data scale for variance bounds and starts:
/// the population variance, required strictly positive (a constant
/// series is rejected earlier with its own error).
fn series_variance(values: &[f64]) -> Result<f64, SeriesError> {
    #[allow(
        clippy::cast_precision_loss,
        reason = "observation count is an in-memory length, far below 2^53"
    )]
    let count = values.len() as f64;
    let mut total = 0.0_f64;
    for &value in values {
        total = finite_checked(total + value)?;
    }
    let mean = finite_checked(total / count)?;
    let mut squares = 0.0_f64;
    for &value in values {
        let centred = finite_checked(value - mean)?;
        squares = finite_checked(squares + centred * centred)?;
    }
    let variance = finite_checked(squares / count)?;
    if variance <= 0.0 {
        return Err(SeriesError::ZeroVariance);
    }
    Ok(variance)
}

/// Fit and forecast one structural model (§10.16; see the module docs).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the documented boundary inputs and one cohesive validate/budget/optimise/forecast pipeline; the stages share the parsed spec and scale"
)]
#[allow(clippy::missing_errors_doc)]
pub(crate) fn compute_uc_forecast(
    timestamps_ms: &[i64],
    values: &[f64],
    model: &str,
    seasonal_period: u32,
    cycle: bool,
    ar_order: u32,
    horizon: u32,
    alpha: f64,
) -> Result<UcForecastResult, SeriesError> {
    validate_series(timestamps_ms, values)?;
    let horizon = validate_forecast_horizon(horizon)?;
    let significance = match parse_confint_alpha(alpha)? {
        Some(alpha) => alpha,
        None => UC_DEFAULT_ALPHA,
    };
    let spec = parse_uc_spec(model, seasonal_period, cycle, ar_order)?;
    let n = values.len();
    if n < 10 {
        return Err(SeriesError::InsufficientSamples {
            required: 10,
            actual: n,
        });
    }
    if spec.seasonal == 1 || (spec.seasonal >= 2 && spec.seasonal > n / 2) {
        // Written as `seasonal > n / 2` (equivalent to `n < 2 * seasonal`
        // for integers): forming `2 * seasonal` would overflow usize on
        // the 32-bit wasm target for a huge caller period, panicking in
        // debug instead of returning this documented domain error.
        return Err(SeriesError::InvalidPeriod {
            period: seasonal_period,
            observations: n,
        });
    }
    let scale = series_variance(values)?;

    // Deterministic work budget: one filter pass costs n * m^3 dense
    // covariance visits; the budget fixes the evaluation count.
    let m = spec.state_dim().max(1);
    let dimension = u128::try_from(m).unwrap_or(u128::MAX);
    let observations = u128::try_from(n).unwrap_or(u128::MAX);
    let filter_work = observations
        .saturating_mul(dimension)
        .saturating_mul(dimension)
        .saturating_mul(dimension);
    let starts = u128::try_from(spec.start_count()).unwrap_or(u128::MAX);
    let available = u128::try_from(MAX_UC_FIT_VISITS)
        .unwrap_or(u128::MAX)
        .checked_div(starts.saturating_mul(filter_work))
        .unwrap_or(0);
    let evaluations = available.min(UC_MAX_EVALS_PER_START as u128);
    if evaluations < UC_MIN_EVALS_PER_START as u128 {
        return Err(SeriesError::TooMuchWork {
            operation: "unobserved_components_forecast_series",
            work: starts
                .saturating_mul(UC_MIN_EVALS_PER_START as u128)
                .saturating_mul(filter_work),
            limit: MAX_UC_FIT_VISITS,
        });
    }
    let evaluations = usize::try_from(evaluations).map_err(|_| SeriesError::ArithmeticOverflow)?;
    let horizon_work = u128::try_from(horizon)
        .unwrap_or(u128::MAX)
        .saturating_mul(dimension)
        .saturating_mul(dimension)
        .saturating_mul(dimension)
        .saturating_mul(2);
    checked_work(
        "unobserved_components_forecast_series",
        starts
            .saturating_mul(evaluations as u128)
            .saturating_mul(filter_work)
            .saturating_add(horizon_work),
        MAX_UC_FIT_VISITS,
    )?;

    let bounds = spec.parameter_bounds(scale, n);
    let starts = spec.start_points(scale, &bounds);
    let start_refs: Vec<&[f64]> = starts.iter().map(Vec::as_slice).collect();
    let objective = |coordinates: &[f64]| -> f64 {
        let Ok(parameters) = spec.parameters_from_coordinates(coordinates) else {
            return f64::INFINITY;
        };
        match spec.log_likelihood(values, &parameters) {
            Ok((log_likelihood, _)) if log_likelihood.is_finite() => -log_likelihood,
            _ => f64::INFINITY,
        }
    };
    let optimised = optimise_bounded(&start_refs, &bounds, evaluations, objective)?;
    let parameters = spec.parameters_from_coordinates(&optimised.parameters)?;
    let (log_likelihood, outcome) = spec.log_likelihood(values, &parameters)?;
    if outcome.unresolved_diffuse {
        return Err(SeriesError::NonFiniteResult);
    }
    // statsmodels' df_model under exact diffuse initialisation counts
    // the diffuse states on top of the fitted parameters (the pure
    // irregular model's dummy state is known, not diffuse).
    let fitted = spec.n_parameters() + spec.state_dim().saturating_sub(spec.ar_order);
    #[allow(
        clippy::cast_precision_loss,
        reason = "parameter/state counts are small in-memory counts, exact in f64"
    )]
    let fitted = fitted as f64;
    let aic = finite_checked(-2.0 * log_likelihood + 2.0 * fitted)?;
    #[allow(
        clippy::cast_precision_loss,
        reason = "observation count is an in-memory length, far below 2^53"
    )]
    let bic = finite_checked(-2.0 * log_likelihood + fitted * (n as f64).ln())?;

    let state_space = spec.state_space(&parameters)?;
    let last_state = outcome
        .filtered_states
        .get(outcome.filtered_states.len().saturating_sub(m)..)
        .ok_or(SeriesError::NonFiniteResult)?
        .to_vec();
    let (forecasts, variances) = forecast_from_filtered(
        &state_space,
        &last_state,
        &outcome.filtered_covariance,
        horizon,
    )?;
    let quantile = normal_ppf(1.0 - significance / 2.0);
    let mut lower = Vec::with_capacity(horizon);
    let mut upper = Vec::with_capacity(horizon);
    for (&forecast, &variance) in forecasts.iter().zip(&variances) {
        let half = finite_checked(quantile * variance.sqrt())?;
        lower.push(finite_checked(forecast - half)?);
        upper.push(finite_checked(forecast + half)?);
    }
    Ok(UcForecastResult {
        forecasts,
        lower,
        upper,
        log_likelihood,
        aic,
        bic,
        parameters: parameters.to_vector(spec),
    })
}

#[allow(clippy::too_many_arguments, clippy::missing_errors_doc)]
pub fn compute_uc_forecast_flat(
    timestamps_ms: &[i64],
    values: &[f64],
    model: &str,
    seasonal_period: u32,
    cycle: bool,
    ar_order: u32,
    horizon: u32,
    alpha: f64,
) -> Result<Vec<f64>, String> {
    compute_uc_forecast(
        timestamps_ms,
        values,
        model,
        seasonal_period,
        cycle,
        ar_order,
        horizon,
        alpha,
    )
    .map(UcForecastResult::into_flat)
    .map_err(|e| e.boundary_message())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parameter_decoding_rejects_malformed_coordinates() {
        let spec = parse_uc_spec("local level", 0, false, 0).unwrap();
        assert_eq!(
            spec.parameters_from_coordinates(&[]).unwrap_err(),
            SeriesError::ArithmeticOverflow
        );
        assert_eq!(
            spec.parameters_from_coordinates(&[f64::INFINITY, 0.0])
                .unwrap_err(),
            SeriesError::NonFiniteResult
        );
    }

    #[test]
    fn stationary_ar_covariance_covers_its_defensive_edges() {
        assert!(stationary_ar_covariance(&[], 1.0).unwrap().is_empty());
        // A unit AR coefficient makes the Lyapunov system singular.
        assert_eq!(
            stationary_ar_covariance(&[1.0], 1.0).unwrap_err(),
            SeriesError::SingularDesign
        );
        // An infinite innovation variance overflows the solution.
        assert_eq!(
            stationary_ar_covariance(&[0.5], f64::INFINITY).unwrap_err(),
            SeriesError::NonFiniteResult
        );
        // P = 0.25 P + 1 -> P = 4/3 for the AR(1) stationary variance.
        let covariance = stationary_ar_covariance(&[0.5], 1.0).unwrap();
        assert!((covariance[0] - 4.0 / 3.0).abs() < 1e-12);
    }
}
