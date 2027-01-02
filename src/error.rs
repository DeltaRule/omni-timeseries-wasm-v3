//! The crate's internal error type: every variant, its stable
//! machine-readable code, its verbatim human message, and the single
//! place where an error crosses into JS as a `[CODE] <message>`
//! string. Split mechanically from the former single-file layout;
//! behaviour is unchanged.

use std::fmt;

#[cfg(feature = "wasm")]
use wasm_bindgen::prelude::JsValue;

/// Error type for the series operations.
///
/// Deliberately private: JS and native callers only ever see the
/// `Result` at the boundary (`Err(JsValue)` carrying this message), so
/// the internal representation can change without breaking the API.
#[derive(Debug, PartialEq)]
pub(crate) enum SeriesError {
    /// Input slice/vector was empty.
    EmptyInput,
    /// Timestamps and values had different lengths.
    LengthMismatch { timestamps: usize, values: usize },
    /// A value was NaN or infinite.
    NonFiniteValue { index: usize },
    /// A computed result overflowed to a non-finite value.
    NonFiniteResult,
    /// A timestamp repeated its predecessor (also covers the all-equal
    /// case: the second sample is the first duplicate).
    DuplicateTimestamp { index: usize, timestamp_ms: i64 },
    /// A timestamp was earlier than its predecessor.
    UnsortedTimestamp {
        index: usize,
        previous_ms: i64,
        current_ms: i64,
    },
    /// Placeholder-summary `&str` option was not recognised.
    UnknownOption(String),
    /// Downsample aggregation `&str` was not recognised.
    UnknownAggregation(String),
    /// Window bound start was not before the (exclusive) end.
    InvalidWindow { start_ms: i64, end_ms: i64 },
    /// Downsample bucket width was zero or negative.
    InvalidBucketWidth { bucket_ms: i64 },
    /// Upsample grid step was zero or negative.
    InvalidStep { step_ms: i64 },
    /// Upsample `max_gap_ms` was negative.
    InvalidMaxGap { max_gap_ms: i64 },
    /// Rolling window length was zero or negative.
    InvalidRollingWindow { window_ms: i64 },
    /// Gap-count threshold was negative.
    InvalidGapThreshold { threshold_ms: i64 },
    /// A half-open window/bucket contained no samples, so a mean/min/max
    /// style aggregate over it is undefined (never reported as NaN).
    EmptyWindow { start_ms: i64, end_ms: i64 },
    /// Downsample bucket `index` contained no samples.
    EmptyBucket {
        index: usize,
        start_ms: i64,
        end_ms: i64,
    },
    /// An upsample grid point lay outside `[first_ms, last_ms]`; the
    /// contract is no extrapolation, so this is an error, not a guess.
    GridPointOutOfRange {
        timestamp_ms: i64,
        first_ms: i64,
        last_ms: i64,
    },
    /// Interpolation would have to bridge the gap before sample `index`,
    /// which is larger than the caller explicitly allowed.
    GapTooLarge {
        index: usize,
        gap_ms: i128,
        max_gap_ms: i64,
    },
    /// A mean-like divisor was zero (guarded; division never happens).
    ZeroDivisor,
    /// Two bracketing timestamps were equal (defensive; validated series
    /// have strictly increasing timestamps, so this cannot be reached
    /// through the public boundary today).
    ZeroDuration,
    /// Checked `i64` arithmetic overflowed (e.g. a gap wider than the
    /// `i64` return type can represent). Never silently wrapped.
    ArithmeticOverflow,
    /// A resampling grid/bucket count exceeded the safety cap.
    TooManyPoints { count: u128, limit: usize },
    /// A count did not fit in the `u32` returned to JS (checked, never
    /// silently truncated).
    CountOutOfRange { count: usize },
    /// ADF regression `&str` was not recognised.
    UnknownRegression(String),
    /// Seasonal-decomposition model `&str` was not recognised.
    UnknownSeasonalModel(String),
    /// The series is constant, so a variance-normalised statistic
    /// (skew/kurtosis, ACF/PACF, ADF) is undefined. SciPy/statsmodels
    /// return NaN here; this contract errors instead (see
    /// `docs/data-contract.md`).
    ZeroVariance,
    /// A lag exceeded the largest lag defined for this series/operation.
    LagTooLarge { max_lag: u32, max_allowed: i64 },
    /// Seasonal period was < 2 or the series holds fewer than two whole
    /// cycles (`observations < 2 * period`).
    InvalidPeriod { period: u32, observations: usize },
    /// Too few regression observations for the parameter count
    /// (non-positive residual degrees of freedom).
    InsufficientObservations {
        observations: usize,
        parameters: usize,
    },
    /// A least-squares/Levinson system was exactly singular (zero pivot).
    /// statsmodels falls back to a pseudo-inverse; this contract errors.
    SingularDesign,
    /// The ADF regression fit perfectly (zero residual variance), so the
    /// t-statistic would be a division by a zero standard error.
    ZeroResidualVariance,
    /// A multiplicative decomposition met a zero/negative value.
    NonPositiveValue { index: usize },
    /// An ADF design matrix exceeded the safety cap on entries.
    DesignTooLarge { entries: u128, limit: usize },
    /// A feature/differencing lag was zero.
    InvalidLag { lag: u32 },
    /// Feature-selection method `&str` was not recognised.
    UnknownSelectionMethod(String),
    /// Feature-selection score threshold was non-finite
    /// (`feature_selection_series`'s optional `threshold`).
    InvalidSelectionThreshold { threshold: f64 },
    /// Feature-selection threshold-mode `&str` was not recognised
    /// (`"at_least"` / `"at_most"`).
    UnknownSelectionThresholdMode(String),
    /// Mutual-information discreteness-mode `&str` was not recognised
    /// (`"continuous"` / `"discrete_features"` / `"discrete_target"` /
    /// `"discrete"`).
    UnknownMutualInfoMode(String),
    /// Flat feature matrix shape did not match rows x features.
    InvalidFeatureShape {
        entries: usize,
        rows: usize,
        n_features: u32,
    },
    /// Too few samples for the requested statistic.
    InsufficientSamples { required: usize, actual: usize },
    /// A discrete column of a continuous-discrete mutual-information pair
    /// has no repeated label, so the Ross estimator has no neighbour
    /// evidence (scikit-learn raises or returns NaN there).
    NoRepeatedLabel { rows: usize, distinct_labels: usize },
    /// A feature matrix exceeded the safety cap on entries.
    TooManyFeatures { count: u128, limit: usize },
    /// Forecast horizon was zero.
    InvalidHorizon { horizon: u32 },
    /// Forecast horizon exceeded the safety cap on forecast points.
    TooManyForecasts { horizon: u32, limit: usize },
    /// AR order was zero (an AR(p) forecast here has p >= 1).
    InvalidOrder { order: u32 },
    /// Seasonal-naive period was zero or left no fitted observation
    /// (period must be at least 1 and less than the observation count).
    InvalidForecastPeriod { period: u32, observations: usize },
    /// Rolling-origin backtest origin stride was zero
    /// (`forecast_backtest_series`).
    InvalidFoldStep { step: usize },
    /// A training actual value in the metric window was zero, so MAPE
    /// (a mean of |error / actual| terms) is undefined at that index.
    ZeroActualValue { index: usize },
    /// A deterministic work budget for a super-linear export was
    /// exceeded (FFT input size, rolling window samples,
    /// autocorrelation pair visits / PACF Levinson visits, seasonal
    /// filter visits, ADF/AR QR work, mutual-information pair
    /// visits, or smoother-fit objective visits). Checked before
    /// the heavy computation so an oversized call fails fast with
    /// a catchable error instead of freezing the synchronous WASM
    /// call; `work` is in the operation's documented work units
    /// (see `docs/api-reference.md`).
    TooMuchWork {
        operation: &'static str,
        work: u128,
        limit: usize,
    },
    /// Spacing is not a single regular calendar/fixed pattern, so no
    /// frequency can be inferred without guessing. `index` is the
    /// first sample (index >= 1) whose preceding interval breaks the
    /// pattern established by the first interval.
    IrregularFrequency { index: usize },
    /// Time-zone argument was not one of the supported zones
    /// (`"UTC"`, a fixed offset such as `"+05:30"`,
    /// `"America/New_York"`, or `"Europe/London"`). Other IANA names
    /// are never guessed at: there is no embedded tz database.
    UnknownTimeZone(String),
    /// An ISO date-time string (or a zone-era local time) was invalid.
    /// `reason` states the violated rule (field range, leap-second
    /// policy, unexpected offset, unsupported zone era, ...).
    InvalidDateTime { input: String, reason: &'static str },
    /// A local wall time falls in the repeated hour at a fall-back
    /// DST transition, so it names two distinct instants. This
    /// contract never picks a fold implicitly.
    AmbiguousLocalTime { input: String },
    /// A local wall time falls in the skipped hour at a spring-forward
    /// DST transition, so it names no instant at all.
    NonexistentLocalTime { input: String },
    /// Resample-onto-inferred-grid mode string was not recognised.
    UnknownResampleMode(String),
    /// Sort-direction string was not recognised (`sort_series`).
    UnknownSortDirection(String),
    /// Deduplication policy string was not recognised
    /// (`deduplicate_series`).
    UnknownDedupePolicy(String),
    /// Merge/join mode string was not recognised (`merge_series`).
    UnknownJoinMode(String),
    /// Gap/missing policy string was not recognised (merge/alignment).
    UnknownMissingPolicy(String),
    /// `series_lengths` did not partition the flat inputs (sum mismatch).
    InvalidSeriesPartition { partitioned: u128, total: usize },
    /// A partition entry named a series with zero samples.
    EmptySeries { series_index: usize },
    /// A merge/alignment row has no exact sample in `series_index`
    /// (missing policy `"error"`; gaps are never filled silently).
    MissingSample {
        series_index: usize,
        timestamp_ms: i64,
    },
    /// A merge/alignment produced no complete rows.
    EmptyResult,
    /// A multi-series output (`rows x series`) exceeded the entry cap.
    TooManyEntries { count: u128, limit: usize },
    /// Every value was NaN (missing) in an opt-in NaN-as-missing
    /// export that needs at least one observed sample to fill or
    /// interpolate from (zero-fill is the documented exception).
    AllMissing,
    /// A leading/trailing missing run has no observed sample on the
    /// required side, so filling/interpolating it would be
    /// extrapolation. `index` is the first index of that run.
    UnresolvedMissing { index: usize },
    /// Imputation method `&str` was not recognised (`impute_series`).
    UnknownImputeMethod(String),
    /// Interpolation kind `&str` was not recognised
    /// (`interpolate_series` / `upsample_series`).
    UnknownInterpolationKind(String),
    /// Count-based rolling window kind `&str` was not recognised
    /// (`rolling_mean_window_series` / `rolling_std_window_series` /
    /// `rolling_features_window_series`).
    UnknownRollingKind(String),
    /// Count-based rolling `window`/`min_periods` counts were outside
    /// their domain (`window >= 1` and `1 <= min_periods <= window`).
    InvalidRollingCount { window: u32, min_periods: u32 },
    /// Exponentially-weighted parameter mode `&str` was not recognised
    /// (`ewma_series` / `ewma_std_series`).
    UnknownEwmaMode(String),
    /// Exponentially-weighted `parameter` was outside the domain of
    /// its `mode` (`"alpha"`: `0 < alpha <= 1`; `"span"`: `span >= 1`;
    /// `"halflife"`: `halflife > 0`; the resolved alpha must lie in
    /// `(0, 1]`, and below `1` for the EWMA standard deviation).
    InvalidEwmaParameter { mode: String, parameter: f64 },
    /// Descriptive-statistics `ddof` was not 0 or 1 (`descriptive_stats_series`
    /// exposes the population `ddof=0` and sample `ddof=1` variants only).
    InvalidDdof { ddof: u32 },
    /// ACF/PACF confidence-band `alpha` was neither the no-bands sentinel
    /// `0.0` nor a finite significance level in `(0, 1)`.
    InvalidConfintAlpha { alpha: f64 },
    /// PACF method `&str` was not recognised (`partial_autocorrelation_series`).
    UnknownPacfMethod(String),
    /// ADF autolag `&str` was not recognised
    /// (`augmented_dickey_fuller_series`).
    UnknownAutolagMethod(String),
    /// Flat exogenous-regressor matrix shape did not match
    /// `observations x n_exog` (ADF `exog`).
    InvalidExogShape {
        entries: usize,
        observations: usize,
        n_exog: u32,
    },
    /// KPSS regression `&str` was not recognised (`kpss_test_series`).
    UnknownKpssRegression(String),
    /// KPSS truncation-lag mode `&str` was not recognised
    /// (`kpss_test_series`).
    UnknownKpssLagsMode(String),
    /// Phillips-Perron regression `&str` was not recognised
    /// (`phillips_perron_series`).
    UnknownPpRegression(String),
    /// Phillips-Perron truncation-lag mode `&str` was not recognised
    /// (`phillips_perron_series`).
    UnknownPpLagsMode(String),
    /// Zivot-Andrews regression `&str` was not recognised
    /// (`zivot_andrews_test_series`).
    UnknownZaRegression(String),
    /// Zivot-Andrews `trim` fraction was non-finite or outside
    /// statsmodels' accepted `[0, 1/3]` range (`zivot_andrews_test_series`).
    InvalidZaTrim { trim: f64 },
    /// No candidate break leaves observations on both sides of the break
    /// inside the auxiliary regression sample (`zivot_andrews_test_series`).
    NoAdmissibleBreak { trim: f64, observations: usize },
    /// Seasonal `extrapolate_trend` argument was not recognised
    /// (`seasonal_decompose_series`).
    UnknownExtrapolateTrend(String),
    /// An inferred frequency has no seasonal-period mapping
    /// (statsmodels `freq_to_period` domain), so `period = 0`
    /// inference cannot resolve a period from it.
    FrequencyPeriodUnknown { label: String },
    /// Calendar-sine period `&str` was not recognised
    /// (`calendar_sine_series`).
    UnknownCalendarPeriod(String),
    /// Multi-series feature selection was given fewer than two
    /// series, so there is no target-plus-candidate pair to score
    /// (`multi_series_feature_selection_series`).
    TooFewSeries { n_series: u32 },
    /// Multi-series feature-selection target index was outside the
    /// series range (`multi_series_feature_selection_series`).
    InvalidTargetIndex { target_index: u32, n_series: u32 },
    /// Calendar-feature name was not recognised (`calendar_features_series`).
    UnknownCalendarFeature(String),
    /// A feature/column name appeared twice in one selection list
    /// (`calendar_features_series` / the rolling-feature selected exports).
    DuplicateFeatureName(String),
    /// A feature selection list was empty (no lags/leads, no calendar
    /// features, or no rolling-feature columns were requested).
    EmptyFeatureSelection,
    /// Rolling-feature column name was not recognised (the selected
    /// rolling-feature exports).
    UnknownRollingFeature(String),
    /// A lag or lead appeared twice in one `lag_lead_features_series`
    /// selection (`lead = false` for a lag, `true` for a lead).
    DuplicateLagOffset { lag: u32, lead: bool },
    /// The requested lag/lead combination leaves no complete row
    /// (`observations <= max_lag + max_lead`).
    InvalidOffsetSelection {
        max_lag: u32,
        max_lead: u32,
        observations: usize,
    },
    /// Matrix-scaler method `&str` was not recognised (`scale_matrix_series`).
    UnknownScaler(String),
    /// A value to one-hot encode has no category in the fit matrix for
    /// its column (`one_hot_encode_series`, `handle_unknown="error"`).
    UnknownCategory { column: usize, value: f64 },
    /// Spectral window-function `&str` was not recognised (the Welch /
    /// spectrogram / windowed-dominant-FFT exports).
    UnknownSpectralWindow(String),
    /// Spectral scaling `&str` was not recognised (`"density"` /
    /// `"spectrum"`; the Welch / spectrogram exports).
    UnknownSpectralScaling(String),
    /// Welch/spectrogram segment shape was outside its domain
    /// (`nperseg < 2`, `nperseg > observations`, or `noverlap >= nperseg`).
    InvalidSpectralSegment {
        nperseg: u32,
        noverlap: u32,
        observations: usize,
    },
    /// Sampling frequency was non-finite or not positive (the Welch /
    /// spectrogram exports take `fs` in cycles per observation unit).
    InvalidSamplingFrequency { fs: f64 },
    /// A Lomb-Scargle frequency was non-finite or not strictly positive
    /// (an angular frequency in radians per mapped time unit).
    InvalidFrequency { index: usize, frequency: f64 },
    /// The Lomb-Scargle frequency range was empty or outside its domain
    /// (`start > 0`, `end > start`, `step > 0`, all finite).
    InvalidFrequencyRange { start: f64, end: f64, step: f64 },
    /// Neither a frequency grid nor a range was supplied to the
    /// Lomb-Scargle export.
    EmptyFrequencyGrid,
    /// The Lomb-Scargle frequency grid held fewer than two distinct
    /// frequencies (the periodogram needs at least two to be a spectrum).
    TooFewDistinctFrequencies { distinct: usize },
    /// Forecast auto-selection criterion `&str` was not recognised
    /// (the §10.12 forecast-options exports).
    UnknownForecastCriterion(String),
    /// Forecast transform `&str` was not recognised (the §10.12
    /// forecast-options exports).
    UnknownForecastTransform(String),
    /// Forecast internal-preprocessing scale `&str` was not recognised
    /// (the §10.12 forecast-options exports).
    UnknownForecastScale(String),
    /// Caller-supplied Box-Cox `lambda` was infinite (NaN is the
    /// documented estimate sentinel, never an error; §10.12).
    InvalidBoxCoxLambda { lambda: f64 },
    /// A log/Box-Cox transform met a non-positive value, for which the
    /// transform is not real-valued (the §10.12 forecast-options
    /// exports; statsmodels returns NaN/-inf there).
    NonPositiveTransformValue { index: usize },
    /// An auto-selection search was given no candidates (empty period
    /// candidate list with a criterion; §10.12).
    EmptyCandidateSelection,
    /// A period candidate appeared twice in one selection
    /// (`seasonal_naive_forecast_options_series` /
    /// `holt_winters_forecast_options_series`).
    DuplicatePeriodCandidate { period: u32 },
    /// AR auto-selection `max_order` was zero (a search over orders
    /// `1..=max_order` needs at least one candidate; §10.12).
    InvalidMaxOrder { max_order: u32 },
    /// A seasonal ARIMA order/differencing term was supplied with a
    /// seasonal period below 2 (or zero), so no seasonal lag exists
    /// (§10.13).
    InvalidSeasonalArimaPeriod { period: u32 },
    /// A differencing order was so large (in combination with the
    /// seasonal period/count) that no differenced observation remains
    /// (§10.13).
    InvalidDifferencingOrder { d: u32, seasonal_d: u32 },
    /// Residual-diagnostics `model_df` consumed at least as many lags
    /// as were tested, leaving no positive chi-square degrees of
    /// freedom for the Ljung-Box p-value (§10.13).
    InvalidModelDf { max_lag: u32, model_df: u32 },
    /// A future-exog matrix shape did not match
    /// `horizon x n_exog` (AR/ARIMA-family forecasting requires one
    /// future exog row per forecast step; §10.13).
    InvalidFutureExogShape {
        entries: usize,
        horizon: usize,
        n_exog: u32,
    },
    /// An STL smoother window was outside its domain: `seasonal` must be
    /// an odd integer >= 3, and `trend`/`low_pass` must be odd integers
    /// >= 3 and greater than the seasonal period (§10.9).
    InvalidStlWindow {
        parameter: &'static str,
        window: u32,
        period: u32,
    },
    /// MSTL periods were not strictly increasing
    /// (`mstl_decompose_series`): statsmodels sorts silently, this
    /// contract requires the caller's order to be the output order.
    UnsortedPeriod {
        index: usize,
        previous: u32,
        current: u32,
    },
    /// MSTL periods repeated a value (`mstl_decompose_series`).
    DuplicatePeriod { index: usize, period: u32 },
    /// The MSTL seasonal-window list was neither empty (all defaults)
    /// nor one entry per period (`mstl_decompose_series`).
    MstlWindowCountMismatch { periods: usize, windows: usize },
    /// The Granger target and candidate cause series had different
    /// lengths (`granger_causality_series`).
    GrangerLengthMismatch { y: usize, x: usize },
    /// The Granger `max_lag` was zero or left no residual degrees of
    /// freedom: the joint regression at the largest lag has
    /// `n - 3 * max_lag - 1 <= 0` (statsmodels' rule is
    /// `n > 3 * maxlag + 1`).
    InvalidGrangerLag { max_lag: u32, observations: usize },
    /// A flat multi-column VAR matrix was empty in its column count or
    /// its entry count did not divide by the column count into whole
    /// rows (`var_*_series`; contract §10.15).
    InvalidVarShape { entries: usize, n_series: u32 },
    /// A VAR lag order was zero (`var_*_series`; a fitted VAR has
    /// `order >= 1`).
    InvalidVarOrder { order: u32 },
    /// The residual covariance of a VAR fit was singular, so its
    /// Cholesky factorisation / log-determinant (information criteria,
    /// orthogonalised IRFs) is undefined. statsmodels returns `-inf`
    /// criteria and NaNs there; this contract errors instead.
    SingularResidualCovariance,
    /// Impulse-response / variance-decomposition `periods` was zero
    /// (`var_irf_fevd_series` needs at least one horizon).
    InvalidPeriods { periods: u32 },
    /// The Johansen deterministic-term selector was not `-1`, `0` or
    /// `1` (`johansen_cointegration_series`; contract §10.18).
    InvalidDetOrder { det_order: i32 },
    /// The Johansen test was asked for more series than the
    /// critical-value tables cover (`johansen_cointegration_series`;
    /// statsmodels warns and returns NaNs above 12).
    UnsupportedSeriesCount { n_series: u32, limit: u32 },
    /// The VECM deterministic-term string was not one of the documented
    /// statsmodels `VECM` spellings (`vecm_fit_series` /
    /// `vecm_forecast_series`; contract §10.19).
    UnknownDeterministic(String),
    /// The VECM cointegration rank was outside `0..=n_series`
    /// (`vecm_fit_series` / `vecm_forecast_series`; contract §10.19).
    InvalidCointRank { rank: u32, n_series: u32 },
    /// Unobserved-components model name was not recognised
    /// (`unobserved_components_forecast_series`).
    UnknownUcModel(String),
    /// Unobserved-components autoregressive order was outside its
    /// documented `0..=3` domain
    /// (`unobserved_components_forecast_series`).
    InvalidUcArOrder { order: u32 },
    /// A GARCH conditional-variance recursion produced a non-positive
    /// value at `index`, a position in the returned `sigma2` path
    /// followed by the variance forecasts
    /// (`garch_volatility_series`; never NaN).
    NonPositiveVariance { index: usize },
    /// The GARCH optimiser found no finite likelihood at any start, the
    /// fitted point was not finite/stationary, or the residual scale left
    /// no representable optimiser bounds (`garch_volatility_series`).
    GarchNonConvergence,
    /// A VARMAX order pair was outside its documented domain
    /// (`varmax_fit_series` / `varmax_forecast_series`; `p >= 1`,
    /// `q >= 0`, contract §10.20).
    InvalidVarmaxOrder { p: u32, q: u32 },
    /// The VARMAX trend string was not one of the documented
    /// statsmodels `VARMAX` spellings (`varmax_fit_series` /
    /// `varmax_forecast_series`; contract §10.20).
    UnknownTrend(String),
    /// The VARMAX maximum-likelihood estimate lies on the stationarity
    /// boundary, so the fitted autoregressive polynomial is not
    /// stationary (`varmax_fit_series` / `varmax_forecast_series`; the
    /// transform projects raw coefficients into the stationary region,
    /// contract §10.20).
    NonStationarySystem,
}

impl fmt::Display for SeriesError {
    #[allow(
        clippy::too_many_lines,
        reason = "one exhaustive match rendering every SeriesError variant; splitting it would scatter the variant-to-message mapping without adding reuse"
    )]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "empty input: at least one sample is required"),
            Self::LengthMismatch { timestamps, values } => write!(
                f,
                "length mismatch: {timestamps} timestamps for {values} values"
            ),
            Self::NonFiniteValue { index } => {
                write!(f, "non-finite value at index {index}")
            }
            Self::NonFiniteResult => write!(f, "non-finite result: sum overflowed"),
            Self::DuplicateTimestamp {
                index,
                timestamp_ms,
            } => write!(
                f,
                "duplicate timestamp {timestamp_ms} at index {index}: timestamps must be \
                 unique; deduplicate explicitly before calling"
            ),
            Self::UnsortedTimestamp {
                index,
                previous_ms,
                current_ms,
            } => write!(
                f,
                "timestamps must be strictly increasing (decrease at index {index}: \
                 {previous_ms} -> {current_ms}); sort explicitly before calling"
            ),
            Self::UnknownOption(option) => write!(
                f,
                "unknown option {option:?}: expected \"\", \"summary\" or \"mean\""
            ),
            Self::UnknownAggregation(option) => write!(
                f,
                "unknown aggregation {option:?}: expected \"mean\", \"sum\", \"min\", \
                 \"max\" or \"count\""
            ),
            Self::InvalidWindow { start_ms, end_ms } => write!(
                f,
                "invalid window [{start_ms}, {end_ms}): start must be before end"
            ),
            Self::InvalidBucketWidth { bucket_ms } => write!(
                f,
                "invalid bucket width {bucket_ms}: bucket_ms must be positive"
            ),
            Self::InvalidStep { step_ms } => {
                write!(f, "invalid grid step {step_ms}: step_ms must be positive")
            }
            Self::InvalidMaxGap { max_gap_ms } => write!(
                f,
                "invalid max_gap_ms {max_gap_ms}: max_gap_ms must not be negative"
            ),
            Self::InvalidRollingWindow { window_ms } => write!(
                f,
                "invalid rolling window {window_ms}: window_ms must be positive"
            ),
            Self::InvalidGapThreshold { threshold_ms } => write!(
                f,
                "invalid gap threshold {threshold_ms}: threshold_ms must not be negative"
            ),
            Self::EmptyWindow { start_ms, end_ms } => write!(
                f,
                "empty window [{start_ms}, {end_ms}): no samples, aggregate is undefined"
            ),
            Self::EmptyBucket {
                index,
                start_ms,
                end_ms,
            } => write!(
                f,
                "empty bucket {index} [{start_ms}, {end_ms}): no samples in bucket"
            ),
            Self::GridPointOutOfRange {
                timestamp_ms,
                first_ms,
                last_ms,
            } => write!(
                f,
                "grid point {timestamp_ms} is outside the observed range \
                 [{first_ms}, {last_ms}]: extrapolation is not supported"
            ),
            Self::GapTooLarge {
                index,
                gap_ms,
                max_gap_ms,
            } => write!(
                f,
                "gap of {gap_ms} ms before index {index} exceeds max_gap_ms \
                 {max_gap_ms}: refusing to interpolate across a large gap"
            ),
            Self::ZeroDivisor => {
                write!(
                    f,
                    "division by zero: aggregate over zero samples is undefined"
                )
            }
            Self::ZeroDuration => {
                write!(f, "zero duration: bracketing timestamps are equal")
            }
            Self::ArithmeticOverflow => {
                write!(f, "arithmetic overflow: result does not fit in i64")
            }
            Self::TooManyPoints { count, limit } => write!(
                f,
                "too many resampled points: {count} requested, limit is {limit}"
            ),
            Self::CountOutOfRange { count } => {
                write!(f, "count {count} does not fit in u32")
            }
            Self::UnknownRegression(option) => write!(
                f,
                "unknown regression {option:?}: expected \"c\", \"ct\", \"ctt\" or \"n\""
            ),
            Self::UnknownSeasonalModel(option) => write!(
                f,
                "unknown seasonal model {option:?}: expected \"additive\" or \
                 \"multiplicative\""
            ),
            Self::ZeroVariance => write!(
                f,
                "zero variance: series is constant, so the statistic is undefined \
                 (libraries return NaN here; this contract errors instead)"
            ),
            Self::LagTooLarge {
                max_lag,
                max_allowed,
            } => write!(
                f,
                "lag {max_lag} exceeds the maximum allowed lag {max_allowed} \
                 for this series"
            ),
            Self::InvalidPeriod {
                period,
                observations,
            } => write!(
                f,
                "invalid period {period} for {observations} observations: \
                 period must be at least 2 and the series must hold at least \
                 two complete cycles"
            ),
            Self::InsufficientObservations {
                observations,
                parameters,
            } => write!(
                f,
                "insufficient observations: {observations} regression \
                 observations for {parameters} parameters"
            ),
            Self::SingularDesign => write!(
                f,
                "singular design: regression system has a zero pivot \
                 (collinear regressors)"
            ),
            Self::ZeroResidualVariance => write!(
                f,
                "zero residual variance: regression fits perfectly, so the \
                 test statistic is undefined"
            ),
            Self::NonPositiveValue { index } => write!(
                f,
                "non-positive value at index {index}: multiplicative \
                 seasonality requires strictly positive values"
            ),
            Self::DesignTooLarge { entries, limit } => write!(
                f,
                "design too large: {entries} entries requested, limit is {limit}"
            ),
            Self::InvalidLag { lag } => {
                write!(f, "invalid lag {lag}: lag must be at least 1 observation")
            }
            Self::UnknownSelectionMethod(method) => write!(
                f,
                "unknown selection method {method:?}: expected \"pearson\", \
                 \"spearman\", \"f_regression\" or \"mutual_info\""
            ),
            Self::InvalidSelectionThreshold { threshold } => write!(
                f,
                "invalid selection threshold {threshold}: threshold must be finite"
            ),
            Self::UnknownSelectionThresholdMode(mode) => write!(
                f,
                "unknown selection threshold mode {mode:?}: expected \"at_least\" or \
                 \"at_most\""
            ),
            Self::UnknownMutualInfoMode(mode) => write!(
                f,
                "unknown mutual-information mode {mode:?}: expected \"continuous\", \
                 \"discrete_features\", \"discrete_target\" or \"discrete\""
            ),
            Self::InvalidFeatureShape {
                entries,
                rows,
                n_features,
            } => write!(
                f,
                "invalid feature matrix shape: {entries} entries for {rows} \
                 rows x {n_features} features (row-major)"
            ),
            Self::InsufficientSamples { required, actual } => write!(
                f,
                "insufficient samples: {actual} provided, at least {required} required"
            ),
            Self::NoRepeatedLabel {
                rows,
                distinct_labels,
            } => write!(
                f,
                "no repeated label: {rows} samples have {distinct_labels} \
                 distinct labels; continuous-discrete mutual information \
                 needs at least one label occurring twice"
            ),
            Self::TooManyFeatures { count, limit } => write!(
                f,
                "too many feature entries: {count} requested, limit is {limit}"
            ),
            Self::InvalidHorizon { horizon } => write!(
                f,
                "invalid horizon {horizon}: horizon must be at least 1 forecast step"
            ),
            Self::TooManyForecasts { horizon, limit } => write!(
                f,
                "too many forecast points: {horizon} requested, limit is {limit}"
            ),
            Self::InvalidOrder { order } => {
                write!(f, "invalid AR order {order}: order must be at least 1 lag")
            }
            Self::InvalidForecastPeriod {
                period,
                observations,
            } => write!(
                f,
                "invalid seasonal-naive period {period} for {observations} \
                 observations: period must be at least 1 and less than the \
                 observation count"
            ),
            Self::InvalidFoldStep { step } => write!(
                f,
                "invalid fold step {step}: step must advance by at least one \
                 origin"
            ),
            Self::ZeroActualValue { index } => write!(
                f,
                "zero actual value at index {index}: MAPE is undefined for a \
                 zero actual (training metrics are an error, never NaN)"
            ),
            Self::TooMuchWork {
                operation,
                work,
                limit,
            } => write!(
                f,
                "too much work for {operation}: {work} work units requested, \
                 limit is {limit}; reduce the input size (split or \
                 downsample the series) before calling"
            ),
            Self::IrregularFrequency { index } => write!(
                f,
                "irregular frequency: spacing is not a single regular pattern \
                 (first break at index {index}); frequency cannot be inferred \
                 without guessing"
            ),
            Self::UnknownTimeZone(zone) => write!(
                f,
                "unknown time zone {zone:?}: expected \"UTC\", a fixed offset \
                 such as \"+05:30\" or \"-04:00\", \"America/New_York\" or \
                 \"Europe/London\" (other IANA names are not supported; no \
                 tz database is embedded)"
            ),
            Self::InvalidDateTime { input, reason } => {
                write!(f, "invalid date-time {input:?}: {reason}")
            }
            Self::AmbiguousLocalTime { input } => write!(
                f,
                "ambiguous local time {input:?}: this wall time occurs twice \
                 at a fall-back DST transition; disambiguate with an explicit \
                 UTC offset instead of guessing a fold"
            ),
            Self::NonexistentLocalTime { input } => write!(
                f,
                "nonexistent local time {input:?}: this wall time is skipped \
                 at a spring-forward DST transition and names no instant"
            ),
            Self::UnknownResampleMode(mode) => write!(
                f,
                "unknown resample mode {mode:?}: expected \"aggregate\" or \
                 \"interpolate\""
            ),
            Self::UnknownSortDirection(direction) => write!(
                f,
                "unknown sort direction {direction:?}: expected \"ascending\" or \
                 \"descending\""
            ),
            Self::UnknownDedupePolicy(policy) => write!(
                f,
                "unknown deduplication policy {policy:?}: expected \"error\", \
                 \"first\", \"last\", \"mean\", \"sum\", \"min\", \"max\" or \"count\""
            ),
            Self::UnknownJoinMode(mode) => write!(
                f,
                "unknown join mode {mode:?}: expected \"inner\", \"outer\" or \"left\""
            ),
            Self::UnknownMissingPolicy(policy) => write!(
                f,
                "unknown missing policy {policy:?}: expected \"error\" or \"drop_row\""
            ),
            Self::InvalidSeriesPartition { partitioned, total } => write!(
                f,
                "invalid series partition: series_lengths sum to {partitioned} \
                 but the flat inputs hold {total} samples"
            ),
            Self::EmptySeries { series_index } => write!(
                f,
                "empty series at partition index {series_index}: every series \
                 in a partition must hold at least one sample"
            ),
            Self::MissingSample {
                series_index,
                timestamp_ms,
            } => write!(
                f,
                "missing sample: series {series_index} has no sample at \
                 timestamp {timestamp_ms}; the \"error\" missing policy never \
                 fills gaps (interpolate/impute explicitly upstream or use \
                 \"drop_row\")"
            ),
            Self::EmptyResult => write!(
                f,
                "empty result: the join/alignment produced no complete rows"
            ),
            Self::TooManyEntries { count, limit } => {
                write!(f, "too many entries: {count} requested, limit is {limit}")
            }
            Self::AllMissing => write!(
                f,
                "all values are missing: every value is NaN, so there is no \
                 observed sample to fill or interpolate from"
            ),
            Self::UnresolvedMissing { index } => write!(
                f,
                "unresolved missing value at index {index}: a leading or \
                 trailing missing run has no observed sample on the required \
                 side, and extrapolation is not supported"
            ),
            Self::UnknownImputeMethod(method) => write!(
                f,
                "unknown imputation method {method:?}: expected \
                 \"forward_fill\", \"back_fill\" or \"zero_fill\""
            ),
            Self::UnknownInterpolationKind(kind) => write!(
                f,
                "unknown interpolation kind {kind:?}: expected \"linear\", \
                 \"nearest\", \"previous\", \"next\" or \"cubic_spline\""
            ),
            Self::UnknownRollingKind(kind) => write!(
                f,
                "unknown rolling window kind {kind:?}: expected \
                 \"trailing_count\", \"centred\" or \"forward\""
            ),
            Self::InvalidRollingCount {
                window,
                min_periods,
            } => write!(
                f,
                "invalid rolling count window {window} with min_periods \
                 {min_periods}: window must be at least 1 and min_periods \
                 must satisfy 1 <= min_periods <= window"
            ),
            Self::UnknownEwmaMode(mode) => write!(
                f,
                "unknown exponentially-weighted parameter mode {mode:?}: \
                 expected \"alpha\", \"span\" or \"halflife\""
            ),
            Self::InvalidEwmaParameter { mode, parameter } => write!(
                f,
                "invalid exponentially-weighted parameter {parameter} for \
                 mode {mode:?}: expected alpha in (0, 1], span >= 1, or \
                 halflife > 0 (all finite); the EWMA standard deviation \
                 additionally requires the resolved alpha to be below 1"
            ),
            Self::InvalidDdof { ddof } => write!(
                f,
                "invalid ddof {ddof}: expected 0 (population standard \
                 deviation) or 1 (sample standard deviation)"
            ),
            Self::InvalidConfintAlpha { alpha } => write!(
                f,
                "invalid confidence alpha {alpha}: expected 0 for no \
                 confidence bands, or a finite alpha in (0, 1) for bands \
                 at level 1 - alpha"
            ),
            Self::UnknownPacfMethod(method) => write!(
                f,
                "unknown PACF method {method:?}: expected \"ywadjusted\" \
                 (or \"\" for the default), \"ols\" or \"ld\""
            ),
            Self::UnknownAutolagMethod(method) => write!(
                f,
                "unknown ADF autolag method {method:?}: expected \"AIC\", \
                 \"BIC\" or \"t-stat\", or \"\"/\"none\" for the explicit \
                 lag (no autolag search)"
            ),
            Self::InvalidExogShape {
                entries,
                observations,
                n_exog,
            } => write!(
                f,
                "invalid exog shape: {entries} entries for {observations} \
                 observations x {n_exog} exogenous regressors (row-major, \
                 one row per series sample)"
            ),
            Self::UnknownKpssRegression(regression) => write!(
                f,
                "unknown KPSS regression {regression:?}: expected \"c\" \
                 (level stationarity) or \"ct\" (trend stationarity)"
            ),
            Self::UnknownKpssLagsMode(mode) => write!(
                f,
                "unknown KPSS lags mode {mode:?}: expected \"auto\" (or \"\" \
                 for the default), \"legacy\" or \"explicit\""
            ),
            Self::UnknownPpRegression(regression) => write!(
                f,
                "unknown Phillips-Perron regression {regression:?}: expected \
                 \"c\" (constant) or \"ct\" (constant and linear trend)"
            ),
            Self::UnknownPpLagsMode(mode) => write!(
                f,
                "unknown Phillips-Perron lags mode {mode:?}: expected \"auto\" \
                 (or \"\" for the default), \"legacy\" or \"explicit\""
            ),
            Self::UnknownZaRegression(regression) => write!(
                f,
                "unknown Zivot-Andrews regression {regression:?}: expected \"c\" \
                 (intercept break), \"t\" (trend break) or \"ct\" (both)"
            ),
            Self::InvalidZaTrim { trim } => write!(
                f,
                "invalid Zivot-Andrews trim {trim}: trim must be finite and in \
                 [0, 1/3] (the fraction of the series excluded at each end from \
                 the break search)"
            ),
            Self::NoAdmissibleBreak { trim, observations } => write!(
                f,
                "no admissible break: trim {trim} over {observations} observations \
                 leaves no candidate break with observations on both sides of the \
                 auxiliary regression"
            ),
            Self::UnknownExtrapolateTrend(value) => write!(
                f,
                "unknown extrapolate_trend {value:?}: expected \"0\" (or \"\" \
                 for no extrapolation), a positive decimal count, \"period\" \
                 or the deprecated \"freq\" alias"
            ),
            Self::FrequencyPeriodUnknown { label } => write!(
                f,
                "inferred frequency {label:?} has no seasonal period: \
                 period inference maps only yearly (1), quarterly (4), \
                 monthly (12), weekly (52), daily (7), business-day (5) \
                 and hourly (24) frequencies; pass an explicit period"
            ),
            Self::UnknownCalendarPeriod(period) => write!(
                f,
                "unknown calendar period {period:?}: expected \"day\", \
                 \"week\", \"month\" or \"year\""
            ),
            Self::TooFewSeries { n_series } => write!(
                f,
                "too few series: {n_series} provided, at least 2 required \
                 (a target series plus at least one candidate series)"
            ),
            Self::InvalidTargetIndex {
                target_index,
                n_series,
            } => write!(
                f,
                "invalid target series index {target_index}: must be less \
                 than the series count {n_series}"
            ),
            Self::UnknownCalendarFeature(feature) => write!(
                f,
                "unknown calendar feature {feature:?}: expected a comma-separated \
                 list drawn from \"hour\", \"minute\", \"second\", \"millisecond\", \
                 \"day\", \"month\", \"year\", \"dayofyear\", \"dayofweek\", \
                 \"quarter\", \"weekend\", \"hour_sin\", \"hour_cos\", \
                 \"dayofweek_sin\", \"dayofweek_cos\", \"month_sin\", \"month_cos\", \
                 \"dayofyear_sin\" or \"dayofyear_cos\""
            ),
            Self::DuplicateFeatureName(feature) => write!(
                f,
                "duplicate feature name {feature:?}: each requested feature or \
                 column may appear only once in a selection list"
            ),
            Self::EmptyFeatureSelection => write!(
                f,
                "empty feature selection: at least one lag/lead, calendar \
                 feature or rolling-feature column is required"
            ),
            Self::UnknownRollingFeature(feature) => write!(
                f,
                "unknown rolling feature {feature:?}: expected a comma-separated \
                 list drawn from \"mean\", \"std\", \"min\", \"max\", \"median\", \
                 \"slope\" or \"autocorr_lag1\""
            ),
            Self::DuplicateLagOffset { lag, lead } => {
                let kind = if *lead { "lead" } else { "lag" };
                write!(
                    f,
                    "duplicate {kind} {lag}: each lag/lead may appear only once \
                     in a lag_lead_features_series selection"
                )
            }
            Self::InvalidOffsetSelection {
                max_lag,
                max_lead,
                observations,
            } => write!(
                f,
                "invalid lag/lead selection (max lag {max_lag}, max lead \
                 {max_lead}) for {observations} observations: at least one \
                 complete row requires observations > max_lag + max_lead"
            ),
            Self::UnknownScaler(method) => write!(
                f,
                "unknown scaler {method:?}: expected \"standard\" or \"minmax\""
            ),
            Self::UnknownCategory { column, value } => write!(
                f,
                "unknown category {value} in column {column}: the value has no \
                 category in the fit matrix for that column (unseen categories \
                 are an error, never a dropped or all-zero row)"
            ),
            Self::UnknownSpectralWindow(window) => write!(
                f,
                "unknown spectral window {window:?}: expected \"boxcar\", \
                 \"hann\", \"hamming\", \"blackman\", \"bartlett\" or \"flattop\""
            ),
            Self::UnknownSpectralScaling(scaling) => write!(
                f,
                "unknown spectral scaling {scaling:?}: expected \"density\" \
                 or \"spectrum\""
            ),
            Self::InvalidSpectralSegment {
                nperseg,
                noverlap,
                observations,
            } => write!(
                f,
                "invalid spectral segment (nperseg {nperseg}, noverlap \
                 {noverlap}) for {observations} observations: nperseg must \
                 be at least 2 and at most the observation count, and \
                 noverlap must be less than nperseg"
            ),
            Self::InvalidSamplingFrequency { fs } => write!(
                f,
                "invalid sampling frequency {fs}: expected a finite positive \
                 number (samples per time unit; pass 1 for cycles per \
                 observation)"
            ),
            Self::InvalidFrequency { index, frequency } => write!(
                f,
                "invalid frequency at index {index}: {frequency} (expected a \
                 finite positive angular frequency)"
            ),
            Self::InvalidFrequencyRange { start, end, step } => write!(
                f,
                "invalid frequency range (start {start}, end {end}, step \
                 {step}): expected finite start > 0, end > start and step > 0"
            ),
            Self::EmptyFrequencyGrid => write!(
                f,
                "empty frequency grid: provide at least two frequencies or a \
                 positive start/end/step range"
            ),
            Self::TooFewDistinctFrequencies { distinct } => write!(
                f,
                "too few distinct frequencies ({distinct}): at least two are \
                 required"
            ),
            Self::UnknownForecastCriterion(criterion) => write!(
                f,
                "unknown forecast criterion {criterion:?}: expected \"AIC\", \
                 \"BIC\" or \"\"/\"none\" for no auto-selection search"
            ),
            Self::UnknownForecastTransform(transform) => write!(
                f,
                "unknown forecast transform {transform:?}: expected \"log\", \
                 \"boxcox\" or \"\"/\"none\" for no transform"
            ),
            Self::UnknownForecastScale(scale) => write!(
                f,
                "unknown forecast scale {scale:?}: expected \"standard\", \
                 \"minmax\" or \"\"/\"none\" for no internal scaling"
            ),
            Self::InvalidBoxCoxLambda { lambda } => write!(
                f,
                "invalid Box-Cox lambda {lambda}: expected a finite lambda \
                 (or NaN to estimate it from the training series)"
            ),
            Self::NonPositiveTransformValue { index } => write!(
                f,
                "non-positive value at index {index}: the log/Box-Cox \
                 transform requires strictly positive values"
            ),
            Self::EmptyCandidateSelection => write!(
                f,
                "empty candidate selection: an auto-selection search needs \
                 at least one candidate"
            ),
            Self::DuplicatePeriodCandidate { period } => write!(
                f,
                "duplicate period candidate {period}: each candidate \
                 seasonal period may appear only once in a forecast \
                 period search"
            ),
            Self::InvalidMaxOrder { max_order } => write!(
                f,
                "invalid AR max_order {max_order}: expected at least 1 \
                 (the search ranges over orders 1..=max_order)"
            ),
            Self::InvalidSeasonalArimaPeriod { period } => write!(
                f,
                "invalid seasonal ARIMA period {period}: a seasonal \
                 ARIMA term requires a period of at least 2 observations"
            ),
            Self::InvalidDifferencingOrder { d, seasonal_d } => write!(
                f,
                "invalid differencing orders d={d}, seasonal_d={seasonal_d}: \
                 differencing leaves no observations for this series"
            ),
            Self::InvalidModelDf { max_lag, model_df } => write!(
                f,
                "invalid model_df {model_df} for max_lag {max_lag}: \
                 Ljung-Box degrees of freedom (max_lag - model_df) \
                 must be positive"
            ),
            Self::InvalidFutureExogShape {
                entries,
                horizon,
                n_exog,
            } => write!(
                f,
                "invalid future exog shape: {entries} entries for \
                 {horizon} forecast steps x {n_exog} exogenous \
                 regressors (row-major, one future row per step)"
            ),
            Self::InvalidStlWindow {
                parameter,
                window,
                period,
            } => write!(
                f,
                "invalid STL {parameter} window {window} for period {period}: \
                 windows must be odd integers >= 3, and trend/low_pass must \
                 be greater than the period"
            ),
            Self::UnsortedPeriod {
                index,
                previous,
                current,
            } => write!(
                f,
                "unsorted MSTL periods: period {current} at index {index} is \
                 below the previous period {previous}; periods must be \
                 strictly increasing (the caller's order is the output order)"
            ),
            Self::DuplicatePeriod { index, period } => write!(
                f,
                "duplicate MSTL period {period} at index {index}: each \
                 seasonal period may appear only once"
            ),
            Self::MstlWindowCountMismatch { periods, windows } => write!(
                f,
                "invalid MSTL seasonal windows: {windows} provided for \
                 {periods} periods; pass one window per period or none for \
                 the statsmodels defaults"
            ),
            Self::GrangerLengthMismatch { y, x } => write!(
                f,
                "length mismatch: {y} target (y) values for {x} candidate (x) \
                 values; both series must share the timestamp axis length"
            ),
            Self::InvalidGrangerLag {
                max_lag,
                observations,
            } => write!(
                f,
                "invalid Granger max_lag {max_lag} for {observations} \
                 observations: max_lag must be at least 1 and leave positive \
                 residual degrees of freedom (n > 3 * max_lag + 1)"
            ),
            Self::InvalidVarShape { entries, n_series } => write!(
                f,
                "invalid VAR matrix shape: {entries} flat entries do not form whole \
                 rows of {n_series} series (the column count must divide the flat input)"
            ),
            Self::InvalidVarOrder { order } => {
                write!(f, "invalid VAR order {order}: order must be at least 1 lag")
            }
            Self::SingularResidualCovariance => write!(
                f,
                "singular residual covariance: the VAR residuals are collinear or fit \
                 perfectly, so the Cholesky factor / information criteria are undefined"
            ),
            Self::InvalidPeriods { periods } => write!(
                f,
                "invalid periods {periods}: impulse responses need at least one horizon"
            ),
            Self::InvalidDetOrder { det_order } => write!(
                f,
                "invalid det_order {det_order}: expected -1 (no deterministic \
                 term), 0 (constant) or 1 (linear trend)"
            ),
            Self::UnsupportedSeriesCount { n_series, limit } => write!(
                f,
                "unsupported series count {n_series}: the Johansen critical \
                 values are tabulated for at most {limit} series"
            ),
            Self::UnknownDeterministic(value) => write!(
                f,
                "unknown deterministic terms {value:?}: expected \"\" (or \"n\"/\"nc\") \
                 for none, \"co\", \"ci\", \"lo\", \"li\", \"coli\", \"cili\", \"colo\" \
                 or \"cilo\""
            ),
            Self::InvalidCointRank { rank, n_series } => write!(
                f,
                "invalid cointegration rank {rank}: must be at most the series \
                 count {n_series}"
            ),
            Self::UnknownUcModel(model) => write!(
                f,
                "unknown unobserved-components model {model:?}: expected \
                 \"irregular\", \"local level\", \"local linear trend\" or \
                 \"smooth trend\""
            ),
            Self::InvalidUcArOrder { order } => write!(
                f,
                "invalid unobserved-components AR order {order}: expected \
                 0 (no autoregressive component) or 1..=3"
            ),
            Self::NonPositiveVariance { index } => write!(
                f,
                "non-positive conditional variance at index {index}: the \
                 GARCH recursion must stay strictly positive"
            ),
            Self::GarchNonConvergence => write!(
                f,
                "GARCH optimisation did not converge: no start produced a \
                 finite, stationary likelihood (try a longer or \
                 better-scaled series)"
            ),
            Self::InvalidVarmaxOrder { p, q } => write!(
                f,
                "invalid VARMAX order (p, q) = ({p}, {q}): p must be at \
                 least 1 and q is the moving-average order"
            ),
            Self::UnknownTrend(value) => write!(
                f,
                "unknown trend {value:?}: expected one of \"\", \"n\", \
                 \"c\", \"t\", \"ct\", \"tc\""
            ),
            Self::NonStationarySystem => write!(
                f,
                "the estimated VARMAX system is not stationary: the \
                 likelihood optimum lies on the stationarity boundary \
                 (difference or detrend the series)"
            ),
        }
    }
}

impl SeriesError {
    /// Stable, machine-readable code for this error variant.
    ///
    /// One code per variant, defined here as the single source of truth
    /// and never changed or reused for a different meaning (a new
    /// variant gets a new code). JS callers branch on this code —
    /// e.g. `TOO_MUCH_WORK` (reduce/split the input and retry) versus
    /// the fixable-input codes (do not retry unchanged) — instead of
    /// substring-matching the human message. The full
    /// variant → code → meaning/remediation table is in
    /// `docs/api-reference.md` §1.1.
    #[allow(
        clippy::too_many_lines,
        reason = "one exhaustive match rendering every SeriesError variant's stable code; splitting it would scatter the variant-to-code mapping without adding reuse"
    )]
    pub(crate) const fn code(&self) -> &'static str {
        match self {
            Self::EmptyInput => "EMPTY_INPUT",
            Self::LengthMismatch { .. } => "LENGTH_MISMATCH",
            Self::NonFiniteValue { .. } => "NON_FINITE_VALUE",
            Self::NonFiniteResult => "NON_FINITE_RESULT",
            Self::DuplicateTimestamp { .. } => "DUPLICATE_TIMESTAMP",
            Self::UnsortedTimestamp { .. } => "UNSORTED_TIMESTAMP",
            Self::UnknownOption(_) => "UNKNOWN_OPTION",
            Self::UnknownAggregation(_) => "UNKNOWN_AGGREGATION",
            Self::InvalidWindow { .. } => "INVALID_WINDOW",
            Self::InvalidBucketWidth { .. } => "INVALID_BUCKET_WIDTH",
            Self::InvalidStep { .. } => "INVALID_STEP",
            Self::InvalidMaxGap { .. } => "INVALID_MAX_GAP",
            Self::InvalidRollingWindow { .. } => "INVALID_ROLLING_WINDOW",
            Self::InvalidGapThreshold { .. } => "INVALID_GAP_THRESHOLD",
            Self::EmptyWindow { .. } => "EMPTY_WINDOW",
            Self::EmptyBucket { .. } => "EMPTY_BUCKET",
            Self::GridPointOutOfRange { .. } => "GRID_POINT_OUT_OF_RANGE",
            Self::GapTooLarge { .. } => "GAP_TOO_LARGE",
            Self::ZeroDivisor => "ZERO_DIVISOR",
            Self::ZeroDuration => "ZERO_DURATION",
            Self::ArithmeticOverflow => "ARITHMETIC_OVERFLOW",
            Self::TooManyPoints { .. } => "TOO_MANY_POINTS",
            Self::CountOutOfRange { .. } => "COUNT_OUT_OF_RANGE",
            Self::UnknownRegression(_) => "UNKNOWN_REGRESSION",
            Self::UnknownSeasonalModel(_) => "UNKNOWN_SEASONAL_MODEL",
            Self::ZeroVariance => "ZERO_VARIANCE",
            Self::LagTooLarge { .. } => "LAG_TOO_LARGE",
            Self::InvalidPeriod { .. } => "INVALID_PERIOD",
            Self::InsufficientObservations { .. } => "INSUFFICIENT_OBSERVATIONS",
            Self::SingularDesign => "SINGULAR_DESIGN",
            Self::ZeroResidualVariance => "ZERO_RESIDUAL_VARIANCE",
            Self::NonPositiveValue { .. } => "NON_POSITIVE_VALUE",
            Self::DesignTooLarge { .. } => "DESIGN_TOO_LARGE",
            Self::InvalidLag { .. } => "INVALID_LAG",
            Self::UnknownSelectionMethod(_) => "UNKNOWN_SELECTION_METHOD",
            Self::InvalidSelectionThreshold { .. } => "INVALID_SELECTION_THRESHOLD",
            Self::UnknownSelectionThresholdMode(_) => "UNKNOWN_SELECTION_THRESHOLD_MODE",
            Self::UnknownMutualInfoMode(_) => "UNKNOWN_MUTUAL_INFO_MODE",
            Self::InvalidFeatureShape { .. } => "INVALID_FEATURE_SHAPE",
            Self::InsufficientSamples { .. } => "INSUFFICIENT_SAMPLES",
            Self::NoRepeatedLabel { .. } => "NO_REPEATED_LABEL",
            Self::TooManyFeatures { .. } => "TOO_MANY_FEATURES",
            Self::InvalidHorizon { .. } => "INVALID_HORIZON",
            Self::TooManyForecasts { .. } => "TOO_MANY_FORECASTS",
            Self::InvalidOrder { .. } => "INVALID_ORDER",
            Self::InvalidForecastPeriod { .. } => "INVALID_FORECAST_PERIOD",
            Self::InvalidFoldStep { .. } => "INVALID_FOLD_STEP",
            Self::ZeroActualValue { .. } => "ZERO_ACTUAL_VALUE",
            Self::TooMuchWork { .. } => "TOO_MUCH_WORK",
            Self::IrregularFrequency { .. } => "IRREGULAR_FREQUENCY",
            Self::UnknownTimeZone(_) => "UNKNOWN_TIME_ZONE",
            Self::InvalidDateTime { .. } => "INVALID_DATE_TIME",
            Self::AmbiguousLocalTime { .. } => "AMBIGUOUS_LOCAL_TIME",
            Self::NonexistentLocalTime { .. } => "NONEXISTENT_LOCAL_TIME",
            Self::UnknownResampleMode(_) => "UNKNOWN_RESAMPLE_MODE",
            Self::UnknownSortDirection(_) => "UNKNOWN_SORT_DIRECTION",
            Self::UnknownDedupePolicy(_) => "UNKNOWN_DEDUPE_POLICY",
            Self::UnknownJoinMode(_) => "UNKNOWN_JOIN_MODE",
            Self::UnknownMissingPolicy(_) => "UNKNOWN_MISSING_POLICY",
            Self::InvalidSeriesPartition { .. } => "INVALID_SERIES_PARTITION",
            Self::EmptySeries { .. } => "EMPTY_SERIES",
            Self::MissingSample { .. } => "MISSING_SAMPLE",
            Self::EmptyResult => "EMPTY_RESULT",
            Self::TooManyEntries { .. } => "TOO_MANY_ENTRIES",
            Self::AllMissing => "ALL_MISSING",
            Self::UnresolvedMissing { .. } => "UNRESOLVED_MISSING",
            Self::UnknownImputeMethod(_) => "UNKNOWN_IMPUTE_METHOD",
            Self::UnknownInterpolationKind(_) => "UNKNOWN_INTERPOLATION_KIND",
            Self::UnknownRollingKind(_) => "UNKNOWN_ROLLING_KIND",
            Self::InvalidRollingCount { .. } => "INVALID_ROLLING_COUNT",
            Self::UnknownEwmaMode(_) => "UNKNOWN_EWMA_MODE",
            Self::InvalidEwmaParameter { .. } => "INVALID_EWMA_PARAMETER",
            Self::InvalidDdof { .. } => "INVALID_DDOF",
            Self::InvalidConfintAlpha { .. } => "INVALID_CONFINT_ALPHA",
            Self::UnknownPacfMethod(_) => "UNKNOWN_PACF_METHOD",
            Self::UnknownAutolagMethod(_) => "UNKNOWN_AUTOLAG_METHOD",
            Self::InvalidExogShape { .. } => "INVALID_EXOG_SHAPE",
            Self::UnknownKpssRegression(_) => "UNKNOWN_KPSS_REGRESSION",
            Self::UnknownKpssLagsMode(_) => "UNKNOWN_KPSS_LAGS_MODE",
            Self::UnknownPpRegression(_) => "UNKNOWN_PP_REGRESSION",
            Self::UnknownPpLagsMode(_) => "UNKNOWN_PP_LAGS_MODE",
            Self::UnknownZaRegression(_) => "UNKNOWN_ZA_REGRESSION",
            Self::InvalidZaTrim { .. } => "INVALID_ZA_TRIM",
            Self::NoAdmissibleBreak { .. } => "NO_ADMISSIBLE_BREAK",
            Self::UnknownExtrapolateTrend(_) => "UNKNOWN_EXTRAPOLATE_TREND",
            Self::FrequencyPeriodUnknown { .. } => "FREQUENCY_PERIOD_UNKNOWN",
            Self::UnknownCalendarPeriod(_) => "UNKNOWN_CALENDAR_PERIOD",
            Self::TooFewSeries { .. } => "TOO_FEW_SERIES",
            Self::InvalidTargetIndex { .. } => "INVALID_TARGET_INDEX",
            Self::UnknownCalendarFeature(_) => "UNKNOWN_CALENDAR_FEATURE",
            Self::DuplicateFeatureName(_) => "DUPLICATE_FEATURE_NAME",
            Self::EmptyFeatureSelection => "EMPTY_FEATURE_SELECTION",
            Self::UnknownRollingFeature(_) => "UNKNOWN_ROLLING_FEATURE",
            Self::DuplicateLagOffset { .. } => "DUPLICATE_LAG_OFFSET",
            Self::InvalidOffsetSelection { .. } => "INVALID_OFFSET_SELECTION",
            Self::UnknownScaler(_) => "UNKNOWN_SCALER",
            Self::UnknownCategory { .. } => "UNKNOWN_CATEGORY",
            Self::UnknownSpectralWindow(_) => "UNKNOWN_SPECTRAL_WINDOW",
            Self::UnknownSpectralScaling(_) => "UNKNOWN_SPECTRAL_SCALING",
            Self::InvalidSpectralSegment { .. } => "INVALID_SPECTRAL_SEGMENT",
            Self::InvalidSamplingFrequency { .. } => "INVALID_SAMPLING_FREQUENCY",
            Self::InvalidFrequency { .. } => "INVALID_FREQUENCY",
            Self::InvalidFrequencyRange { .. } => "INVALID_FREQUENCY_RANGE",
            Self::EmptyFrequencyGrid => "EMPTY_FREQUENCY_GRID",
            Self::TooFewDistinctFrequencies { .. } => "TOO_FEW_DISTINCT_FREQUENCIES",
            Self::UnknownForecastCriterion(_) => "UNKNOWN_FORECAST_CRITERION",
            Self::UnknownForecastTransform(_) => "UNKNOWN_FORECAST_TRANSFORM",
            Self::UnknownForecastScale(_) => "UNKNOWN_FORECAST_SCALE",
            Self::InvalidBoxCoxLambda { .. } => "INVALID_BOX_COX_LAMBDA",
            Self::NonPositiveTransformValue { .. } => "NON_POSITIVE_TRANSFORM_VALUE",
            Self::EmptyCandidateSelection => "EMPTY_CANDIDATE_SELECTION",
            Self::DuplicatePeriodCandidate { .. } => "DUPLICATE_PERIOD_CANDIDATE",
            Self::InvalidMaxOrder { .. } => "INVALID_MAX_ORDER",
            Self::InvalidSeasonalArimaPeriod { .. } => "INVALID_SEASONAL_ARIMA_PERIOD",
            Self::InvalidDifferencingOrder { .. } => "INVALID_DIFFERENCING_ORDER",
            Self::InvalidModelDf { .. } => "INVALID_MODEL_DF",
            Self::InvalidFutureExogShape { .. } => "INVALID_FUTURE_EXOG_SHAPE",
            Self::InvalidStlWindow { .. } => "INVALID_STL_WINDOW",
            Self::UnsortedPeriod { .. } => "UNSORTED_PERIOD",
            Self::DuplicatePeriod { .. } => "DUPLICATE_PERIOD",
            Self::MstlWindowCountMismatch { .. } => "MSTL_WINDOW_COUNT_MISMATCH",
            Self::GrangerLengthMismatch { .. } => "GRANGER_LENGTH_MISMATCH",
            Self::InvalidGrangerLag { .. } => "INVALID_GRANGER_LAG",
            Self::InvalidVarShape { .. } => "INVALID_VAR_SHAPE",
            Self::InvalidVarOrder { .. } => "INVALID_VAR_ORDER",
            Self::SingularResidualCovariance => "SINGULAR_RESIDUAL_COVARIANCE",
            Self::InvalidPeriods { .. } => "INVALID_PERIODS",
            Self::InvalidDetOrder { .. } => "INVALID_DET_ORDER",
            Self::UnsupportedSeriesCount { .. } => "UNSUPPORTED_SERIES_COUNT",
            Self::UnknownDeterministic(_) => "UNKNOWN_DETERMINISTIC",
            Self::InvalidCointRank { .. } => "INVALID_COINT_RANK",
            Self::UnknownUcModel(_) => "UNKNOWN_UC_MODEL",
            Self::InvalidUcArOrder { .. } => "INVALID_UC_AR_ORDER",
            Self::NonPositiveVariance { .. } => "NON_POSITIVE_VARIANCE",
            Self::GarchNonConvergence => "GARCH_NON_CONVERGENCE",
            Self::InvalidVarmaxOrder { .. } => "INVALID_VARMAX_ORDER",
            Self::UnknownTrend(_) => "UNKNOWN_TREND",
            Self::NonStationarySystem => "NON_STATIONARY_SYSTEM",
        }
    }

    /// The message thrown to JS: `[CODE] ` followed by the `Display`
    /// message verbatim.
    ///
    /// The human message is preserved exactly as a substring (after
    /// the prefix), so existing substring/`RegExp` matching on the
    /// message keeps working; only the leading `[CODE] ` is new. JS
    /// parses the code from the prefix (`/^\[([A-Z_]+)\] /`) and
    /// branches on it without touching the prose. A documented prefix
    /// was chosen over a `js_sys::Error` carrying a `code` property
    /// because it keeps the thrown value a plain string (the shape
    /// every existing JS caller already catches and stringifies) and
    /// adds no `js-sys` runtime dependency — `wasm-bindgen` remains
    /// the only runtime dependency.
    pub(crate) fn boundary_message(&self) -> String {
        format!("[{}] {}", self.code(), self)
    }
}

impl std::error::Error for SeriesError {}

/// Map an internal error to the JS value thrown at the boundary.
///
/// This is the single place where internal errors cross into JS, so no
/// boundary function needs to format (or panic on) its own errors.
#[allow(
    clippy::needless_pass_by_value,
    reason = "the owned error is consumed by map_err at every boundary call site; taking a reference would force a closure at each site and save no clone"
)]
#[cfg(feature = "wasm")]
pub(crate) fn to_js_value(error: SeriesError) -> JsValue {
    JsValue::from_str(&error.boundary_message())
}
