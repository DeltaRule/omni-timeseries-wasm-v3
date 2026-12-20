//! Size caps and deterministic work budgets, checked before the
//! heavy computation they bound so an absurd request fails with a
//! catchable error instead of exhausting WASM memory or running
//! synchronously past any chance of cancellation.

/// Upper bound on resampled (downsampled bucket / upsampled grid) points
/// produced by one call. Checked before allocating so a hostile or buggy
/// range fails with `TooManyPoints` instead of exhausting WASM memory.
pub(crate) const MAX_RESAMPLED_POINTS: usize = 1_000_000;

/// Upper bound on ADF design-matrix entries (`observations x parameters`)
/// built by one call. Checked before allocating so a hostile lag/series
/// combination fails with `DesignTooLarge` instead of exhausting WASM
/// memory; the QR solve is also quadratic in the parameter count.
pub(crate) const MAX_DESIGN_ENTRIES: usize = 1_000_000;

/// Upper bound on feature-matrix entries (lag/rolling feature rows)
/// produced by one call. Checked before allocating so an absurd
/// lag/series combination fails with `TooManyFeatures` instead of
/// exhausting WASM memory.
pub(crate) const MAX_FEATURE_ENTRIES: usize = 1_000_000;

/// Upper bound on forecast horizon points produced by one call. Checked
/// before allocating (and before recursive AR forecasting) so an absurd
/// horizon fails with `TooManyForecasts` instead of exhausting memory.
pub(crate) const MAX_FORECAST_POINTS: usize = 1_000_000;

/// Upper bound on samples accepted by `dominant_fft_series` in one call.
/// The transform itself is `O(n log n)` (Bluestein convolution for
/// arbitrary `n`; see `fft_power_spectrum`), but the bounded input keeps
/// the `2^ceil(log2(2n-1))`-point convolution buffers — and therefore
/// the synchronous WASM call time — finite and documented. Checked
/// before allocating the centred copy.
pub(crate) const MAX_FFT_POINTS: usize = 1_000_000;

/// At or below this many samples the dominant-FFT bin search uses the
/// direct `O(n^2)` DFT (bit-identical to the historical implementation,
/// so exact-tie behaviour on small series cannot drift); above it the
/// Bluestein FFT path takes over.
pub(crate) const FFT_DIRECT_MAX_POINTS: usize = 1_024;

/// Upper bound on total rolling-window samples visited by one
/// trailing-time rolling call (`rolling_mean_series`,
/// `rolling_std_series`, `rolling_features_series`: sum over anchors
/// of the trailing `(t-window_ms, t]` window sizes) or one
/// count-based window call (`rolling_mean_window_series`,
/// `rolling_std_window_series`, `rolling_features_window_series`:
/// sum over *emitted* anchors of the clipped count-window sizes).
/// The per-window statistics are recomputed from each window's own
/// samples (no sliding subtraction), so this sum is the call's
/// dominant work term; it is computed with an `O(n)` scan and checked
/// (`TooMuchWork`) *before* any window statistic is evaluated.
pub(crate) const MAX_ROLLING_WINDOW_SAMPLES: usize = 16_000_000;

/// Admission ceiling for one `ewma_std_series` call, counted as
/// `n * (n + 1)` work units: the pair-visit count of the former
/// direct two-pass weighted evaluation (`2 * sum_t (t + 1)`).
/// The deviation now evaluates by West's one-pass incremental
/// recurrence, but the ceiling formula and value are retained
/// unchanged (conservatively, so over-budget inputs error
/// exactly as before, capping `n` at about 3,999). The EWMA mean
/// is a linear recurrence and needs no budget. Checked
/// (`TooMuchWork`) before the scaled copy is allocated or any
/// weighted statistic is evaluated.
pub(crate) const MAX_EWMA_STD_VISITS: usize = 16_000_000;

/// Upper bound on pairwise point visits by one `mutual_info`
/// feature-selection call, i.e. `n_features * rows * rows`. The Kraskov
/// estimator is brute-force `O(n_features * rows^2)` (no KD-tree), so
/// this product is checked (`TooMuchWork`) before any column is scored.
pub(crate) const MAX_MUTUAL_INFO_PAIR_VISITS: usize = 40_000_000;

/// Upper bound on worst-case objective sample visits by one optimised
/// smoother fit (SES/Holt/Holt-Winters), i.e.
/// `starts * evaluations_per_start * n` for the fixed multi-start
/// Nelder-Mead budgets of each model. Actual fits usually converge far
/// below the evaluation caps; the budget bounds the *worst* case a
/// synchronous WASM call can be asked to run, and is checked
/// (`TooMuchWork`) before optimisation starts. The §10.12
/// period searches (seasonal-naive, Holt-Winters) charge the
/// same cap: per-candidate pipeline/fit visits plus one
/// `horizon` term for the winner's deferred forecasts (losing
/// candidates generate no horizon forecasts).
pub(crate) const MAX_FORECAST_FIT_SAMPLE_VISITS: usize = 40_000_000;

/// Upper bound on total worst-case visits by one
/// `forecast_backtest_series` call: the sum over its folds of each
/// fold's fit plus horizon-forecast work (the same per-model terms
/// the single-fit budgets charge: smoother `starts * evaluations *
/// observations`, AR QR plus prediction loops, Theta optimisation
/// plus classical filter visits, seasonal-naive one pass, and one
/// visit per forecast step generated). Checked (`TooMuchWork`)
/// after fold construction and before the first fold is fitted, so
/// a small `step` over a long series cannot run unbounded refits.
pub(crate) const MAX_BACKTEST_VISITS: usize = 400_000_000;

/// Upper bound on direct autocovariance pair visits by one
/// `autocorrelation_series` call (the numerator sums plus the
/// lag-0 denominator pass: `sum_{k=0..max_lag} (n-k)`) or
/// adjusted-autocovariance gamma computation by one
/// `partial_autocorrelation_series` call (the same sum). Above
/// the bound the same sums are
/// computed by an `O(n log n)` FFT convolution (zero-padded
/// power-spectrum inversion, reusing `fft_pow2`) when
/// `n <= MAX_FFT_POINTS`; a larger series whose direct sum exceeds
/// the bound is rejected (`TooMuchWork`) before the centred copy is
/// allocated. At or below the bound the historical direct summation
/// order is kept bit-for-bit.
pub(crate) const MAX_AUTOCORRELATION_PAIR_VISITS: usize = 40_000_000;

/// Upper bound on Levinson-Durbin coefficient visits by one
/// `partial_autocorrelation_series` call, i.e. `max_lag * (max_lag - 1)`
/// (the numerator and coefficient-update loops together visit
/// `2 * sum_{k=2..max_lag} (k-1)` coefficients). The recursion is
/// inherently quadratic in the lag count, so this shapes the call
/// even when the autocovariances come from the FFT path. Checked
/// (`TooMuchWork`) before any autocovariance is computed.
pub(crate) const MAX_PACF_LEVINSON_VISITS: usize = 40_000_000;

/// Upper bound on centred-filter weighted visits by one
/// `seasonal_decompose_series` call (or the classical decomposition
/// inside `theta_forecast_series`, which charges the same budget to
/// itself), i.e.
/// `trend_count * filter_len` with `filter_len = period + 1` for
/// even periods and `period` for odd ones. The trend filter is
/// recomputed from each window's own samples (a prefix/sliding sum
/// would change overflow behaviour for extreme values), so this
/// product is the call's dominant work term when the period is a
/// large fraction of `n`. Checked (`TooMuchWork`) before the trend
/// loop, after the period/positivity validation.
pub(crate) const MAX_SEASONAL_FILTER_VISITS: usize = 40_000_000;

/// Upper bound on LOESS/moving-average visits by one
/// `stl_decompose_series` call, counted as
/// `(outer_iter + 1) * inner_iter * ((n + 2 * period) * (seasonal + 3) + n * (trend + low_pass))`:
/// the first inner term bounds the seasonal smoothing (phase passes and
/// the two endpoint fits per phase, plus the three low-pass moving
/// averages), and the second bounds the trend and low-pass LOESS fits
/// (one fit per sample, each visiting at most its window). The inner
/// loop runs `inner_iter` times per outer pass and the outer loop runs
/// `outer_iter + 1` times (statsmodels' loop increments before the
/// break). Checked (`TooMuchWork`) before any workspace is allocated
/// or smoothed.
pub(crate) const MAX_STL_VISITS: usize = 400_000_000;

/// Upper bound on least-squares work units (`rows * params^2`, the
/// Householder QR dominant term) for one ADF or AR fit. The
/// `MAX_DESIGN_ENTRIES` cap bounds only the design size
/// (`rows * params`): a 1,000 x 1,000 design fits under it yet
/// needs ~1e9 QR operations, so the quadratic product is checked
/// (`TooMuchWork`) before the design is allocated. For AR the
/// counted work also includes the fitted-window and recursive
/// forecast prediction loops, `(observations + horizon) * order`.
pub(crate) const MAX_QR_WORK: usize = 40_000_000;

/// Upper bound on least-squares work units (`candidates * rows *
/// params^2`) for the break loop of one `zivot_andrews_test_series` call.
/// The test is inherently a sequence of O(n) ADF-sized QR fits (one per
/// trimmed candidate break), so the single-fit [`MAX_QR_WORK`] would
/// reject ordinary series: this budget admits a few hundred full-length
/// fits while still bounding the synchronous WASM call. The up-front
/// ADF lag search charges its own [`MAX_QR_WORK`] separately, and each
/// auxiliary design is capped by [`MAX_DESIGN_ENTRIES`]. Checked
/// (`TooMuchWork`) before any break design is allocated.
pub(crate) const MAX_ZA_WORK: usize = 200_000_000;

/// Upper bound on autocovariance pair visits by one `kpss_test_series`
/// call: the Hobijn et al. automatic-lag scan
/// (`sum_{i=1..covlags} (n-i)` visits, `covlags = int(n^(2/9))`) plus
/// the Newey-West long-run-variance estimator
/// (`sum_{i=1..lags} (n-i)` visits at the resolved truncation lag).
/// Both sums are computed in `u128` from shape counts and checked
/// (`TooMuchWork`) before the corresponding dot-product loop runs;
/// the automatic-lag scan is checked before any of its products are
/// formed, and the sigma scan before the estimator loop. The trend
/// residual regression for `"ct"` is linear and unbudgeted.
pub(crate) const MAX_KPSS_PAIR_VISITS: usize = 40_000_000;

/// Upper bound on autocovariance pair visits by one
/// `phillips_perron_series` call: the automatic-lag scan
/// (`sum_{i=0..n_init} (m-i)` visits over the `m = n - 1` regression
/// residuals) plus the Newey-West long-run-variance estimator
/// (`sum_{i=1..lags} (m-i)` visits at the resolved truncation lag).
/// Both sums are computed in `u128` from shape counts and checked
/// (`TooMuchWork`) before the corresponding dot-product loop runs; the
/// PP regression itself is a fixed three-column QR solve, linear in
/// `n`.
pub(crate) const MAX_PP_PAIR_VISITS: usize = 40_000_000;

/// Upper bound on multi-series output entries (`rows x series`) produced
/// by one `merge_series`, `align_series`, or
/// `align_series_onto_inferred_grid` call. Checked before allocating the
/// flat row-major output so an absurd join/grid combination fails with
/// `TooManyEntries` instead of exhausting WASM memory. Sort,
/// deduplication, and concatenation outputs are bounded by the input
/// length itself (already in memory at the boundary), so they need no
/// separate entry cap.
pub(crate) const MAX_MULTISERIES_ENTRIES: usize = 1_000_000;

/// Upper bound on direct-DFT visits by one Welch PSD or spectrogram
/// call, counted as `segments * nperseg * (nperseg/2 + 1)` complex
/// multiply-add terms (one per bin/sample pair of every segment DFT).
/// Segment spectra are evaluated by a direct DFT (exact integer phase
/// steps) so their rounding matches the reference definition bin by
/// bin; the product is checked (`TooMuchWork`) before any segment runs.
pub(crate) const MAX_SPECTRAL_VISITS: usize = 40_000_000;

/// Upper bound on point-frequency visits by one Lomb-Scargle call,
/// counted as `observations * frequencies` (one visit per sample and
/// frequency: the tau search and the rotated projection each evaluate
/// the sample's trig terms, charged together as one pair visit). The
/// computation is inherently `O(observations * frequencies)` with no
/// FFT acceleration (unevenly sampled data), so this product is
/// checked (`TooMuchWork`) before any frequency is evaluated.
pub(crate) const MAX_LOMB_SCARGLE_VISITS: usize = 40_000_000;

/// Upper bound on worst-case objective visits by one ARIMA-family
/// conditional-sum-of-squares fit (§10.13): `starts * evaluations * per-evaluation
/// visits`, where one evaluation visits the differenced series once per
/// (lag, linear-parameter) sensitivity pass plus the inner QR sweep
/// (`rows * linear_params^2`), plus the once-per-fit differencing,
/// stage-alignment, fitted-value integration and interval-polynomial
/// work. Actual fits usually converge far below the per-start
/// evaluation cap; the budget bounds the worst case a synchronous
/// WASM call can run and is checked (`TooMuchWork`) before
/// optimisation starts. A selection search charges the sum over its
/// candidates.
pub(crate) const MAX_ARIMA_FIT_VISITS: usize = 400_000_000;

/// Upper bound on entries in the ARIMA-family aligned differencing
/// stages (§10.13), i.e. `(d + D + 1) * (n + horizon)`: the inversion
/// keeps one full-length stage per differencing order for fitted
/// values and extends each by the forecast horizon. Checked
/// (`TooMuchWork`) before the stages are allocated, so a
/// caller-controlled differencing order cannot exhaust WASM memory
/// even when its time cost fits the [`MAX_ARIMA_FIT_VISITS`] budget.
pub(crate) const MAX_ARIMA_STAGE_ENTRIES: usize = 16_000_000;

/// Upper bound on dense covariance work by one `kalman_filter` call,
/// counted as `observations * state_dim^3` (the `T P T'` matrix
/// products dominate one step). Checked (`TooMuchWork`) from shape
/// counts before any filter workspace is allocated, so a huge
/// observation/state shape fails catchably instead of exhausting WASM
/// memory or running synchronously past cancellation.
pub(crate) const MAX_STATESPACE_VISITS: usize = 400_000_000;

/// Upper bound on state entries stored by one `kalman_filter` call,
/// counted as `observations * state_dim` for each of the predicted and
/// filtered mean buffers (two `f64` vectors; 4,000,000 entries is 32 MB
/// per buffer). Checked (`TooMuchWork`) from shape counts before any
/// filter workspace is allocated: the dense covariance term alone does
/// not bound memory for narrow models (a univariate filter over
/// hundreds of millions of observations has small `state_dim^3` work
/// but would attempt a multi-gigabyte allocation), so this second cap
/// completes the never-exhaust-WASM-memory guarantee.
pub(crate) const MAX_STATESPACE_STATE_ENTRIES: usize = 4_000_000;

/// Upper bound on smoothing visits by one `ets_forecast_series` call:
/// `sum over candidates of starts * evaluations * observations * 3`
/// (level, trend and one ring-buffered seasonal slot per observation),
/// plus the winner's interval propagation. Checked (`TooMuchWork`)
/// before any candidate is fitted.
pub(crate) const MAX_ETS_FIT_VISITS: usize = 400_000_000;

/// Upper bound on Kalman-filter visits by one
/// `unobserved_components_forecast_series` call: the deterministic
/// multi-start structural fit charges
/// `starts * evaluations_per_start * observations * state_dim^3`
/// (the dense covariance work of one filter pass, the same unit as
/// [`MAX_STATESPACE_VISITS`]) plus the winner's forecast propagation
/// `2 * horizon * state_dim^3`. The evaluation count per start is
/// derived from this budget (clamped to the documented floor/ceiling)
/// and the whole charge is checked (`TooMuchWork`) before any
/// optimisation starts.
pub(crate) const MAX_UC_FIT_VISITS: usize = 400_000_000;

/// Upper bound on matrix multiply-add terms by one VAR export
/// (`var_irf_fevd_series`'s MA recursion, orthogonalisation and
/// forecast-error covariance updates; `var_forecast_series`'s
/// recursive prediction), counted from shape/order/period counts and
/// checked (`TooMuchWork`) before the corresponding loop runs. The
/// shared least-squares fits are separately budgeted by
/// [`MAX_QR_WORK`] and their designs by [`MAX_DESIGN_ENTRIES`].
pub(crate) const MAX_VAR_VISITS: usize = 40_000_000;

/// Upper bound on deterministic work by one
/// `johansen_cointegration_series` call (§10.18): the level detrending
/// (`2 * observations * n_series` for the mean, `9 * observations *
/// n_series` for the linear-trend QR), the `2 * n_series` auxiliary QR
/// factorisations of the shared design (`2 * n_series * rows *
/// (k_ar_diff * n_series + det + 1)^2`, once per target column), the
/// `S00/S01/S11/S10` moment products (`rows * 2 * n_series^2`) and the
/// eigen/normalisation sweeps (`128 * n_series^3`). Checked
/// (`TooMuchWork`) from shape counts before any matrix is allocated;
/// the aggregate QR work is also checked against [`MAX_QR_WORK`] and
/// the auxiliary design against [`MAX_DESIGN_ENTRIES`].
pub(crate) const MAX_JOHANSEN_VISITS: usize = 40_000_000;

/// Upper bound on deterministic work by one `vecm_fit_series` /
/// `vecm_forecast_series` call (§10.19): the data/lag layout
/// (`T * K * (k_ar_diff + 1)`), the `(3 * K + d)` augmented QR
/// factorisations of the shared `T x (q + 1)` design (two target blocks,
/// then the `K` short-run equations; `q = k_ar_diff * K + deterministic
/// outside + n_exog`, `d = deterministic inside`), the residual moment
/// products (`T * (K^2 + K*(K+d) + (K+d)^2)`), the eigen/normalisation
/// sweeps (`128 * (K+d)^3 + 4 * r^3`) and the forecast recursion is
/// charged separately against [`MAX_VAR_VISITS`]. Checked
/// (`TooMuchWork`) from shape counts before any matrix is allocated;
/// the aggregate QR work is also checked against [`MAX_QR_WORK`] and
/// the design against [`MAX_DESIGN_ENTRIES`].
pub(crate) const MAX_VECM_VISITS: usize = 40_000_000;

/// Upper bound on sample visits by one `garch_volatility_series` fit:
/// `(starts * evaluations_per_start + 16 + 1) * observations` (one pass
/// over the series per likelihood evaluation: the optimiser, arch's
/// 16-candidate starting grid and the returned variance path), plus the
/// horizon forecast propagation. Checked (`TooMuchWork`) before
/// optimisation starts; the evaluation count per start is derived from
/// this budget and clamped to the documented floor/ceiling, and a shape
/// whose share falls below the floor errors instead of returning a badly
/// optimised fit.
pub(crate) const MAX_GARCH_FIT_VISITS: usize = 40_000_000;

/// Upper bound on multivariate Kalman-filter work by one
/// `varmax_fit_series` / `varmax_forecast_series` call (§10.20): the
/// multi-start quasi-Newton fit charges `evaluation_pool *
/// per-evaluation work` (one shared evaluation pool: the two-step start
/// runs first and may consume all of it; one filter pass
/// `observations * (state_dim^3 + n_series*state_dim^2 + n_series^3)`,
/// the Lyapunov doubling solve and the AR/MA stationarity retraction -
/// at most 13 certified Gelfand checks of 24 companion squarings each),
/// plus the two-step OLS start, the `parameters^2` workspace, the final
/// stationarity check, the `2 * parameters^2` observed-information
/// likelihood evaluations and the forecast propagation. The evaluation
/// pool is derived from this budget and clamped to the documented
/// floor/ceiling, and the whole charge is checked (`TooMuchWork`)
/// before optimisation starts.
pub(crate) const MAX_VARMAX_FIT_VISITS: usize = 400_000_000;

/// Fixed neighbour count for the mutual-information estimator
/// (scikit-learn `mutual_info_regression`'s default `n_neighbors`).
pub(crate) const MI_N_NEIGHBORS: usize = 3;

/// Fixed legacy-MT19937 seed for the mutual-information tie-breaking
/// jitter (the harness calls scikit-learn with `random_state=42`).
pub(crate) const MI_RANDOM_STATE_SEED: u32 = 42;
