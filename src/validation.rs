//! Input validation and finite-output primitives: `&str` option
//! parsing, series/window structural checks, finite-checked scalar
//! helpers, and the generic pre-computation work-budget guard.

use crate::error::SeriesError;

/// Placeholder summary modes selectable through the `&str` options input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SummaryMode {
    /// Full `count=..;start_ms=..;end_ms=..;mean=..;min=..;max=..` text.
    Summary,
    /// Only `mean=..` text.
    Mean,
}

/// Parse the `&str` options input.
///
/// Surrounding whitespace is trimmed and matching is case-sensitive:
/// `""` and `"summary"` select the full summary, `"mean"` selects the
/// mean only, anything else is an error.
pub(crate) fn parse_summary_mode(options: &str) -> Result<SummaryMode, SeriesError> {
    match options.trim() {
        "" | "summary" => Ok(SummaryMode::Summary),
        "mean" => Ok(SummaryMode::Mean),
        other => Err(SeriesError::UnknownOption(other.to_owned())),
    }
}

/// Aggregation selectable through the downsample `&str` argument.
///
/// Unlike the placeholder summary options there is no empty-string
/// default: downsampling must state its aggregation explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Aggregation {
    Mean,
    Sum,
    Min,
    Max,
    Count,
}

/// Parse the downsample aggregation argument (trimmed, case-sensitive).
pub(crate) fn parse_aggregation(aggregation: &str) -> Result<Aggregation, SeriesError> {
    match aggregation.trim() {
        "mean" => Ok(Aggregation::Mean),
        "sum" => Ok(Aggregation::Sum),
        "min" => Ok(Aggregation::Min),
        "max" => Ok(Aggregation::Max),
        "count" => Ok(Aggregation::Count),
        other => Err(SeriesError::UnknownAggregation(other.to_owned())),
    }
}

/// ADF deterministic-regressor specification (`&str` at the boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AdfRegression {
    /// `"n"`: no constant, no trend.
    None,
    /// `"c"`: constant only (the statsmodels default).
    Constant,
    /// `"ct"`: constant and linear trend.
    ConstantTrend,
    /// `"ctt"`: constant, linear and quadratic trend.
    ConstantTrendQuadratic,
}

impl AdfRegression {
    /// Number of deterministic regressors appended after the lagged
    /// level and lagged differences (statsmodels' `ntrend`).
    pub(crate) const fn deterministic_count(self) -> usize {
        match self {
            Self::None => 0,
            Self::Constant => 1,
            Self::ConstantTrend => 2,
            Self::ConstantTrendQuadratic => 3,
        }
    }
}

/// Parse the ADF regression argument (trimmed, case-sensitive).
pub(crate) fn parse_adf_regression(regression: &str) -> Result<AdfRegression, SeriesError> {
    match regression.trim() {
        "n" => Ok(AdfRegression::None),
        "c" => Ok(AdfRegression::Constant),
        "ct" => Ok(AdfRegression::ConstantTrend),
        "ctt" => Ok(AdfRegression::ConstantTrendQuadratic),
        other => Err(SeriesError::UnknownRegression(other.to_owned())),
    }
}

/// Seasonal-decomposition model selectable through the `&str` argument.
/// Like the downsample aggregation there is no empty-string default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SeasonalModel {
    Additive,
    Multiplicative,
}

/// Parse the seasonal model argument (trimmed, case-sensitive).
pub(crate) fn parse_seasonal_model(model: &str) -> Result<SeasonalModel, SeriesError> {
    match model.trim() {
        "additive" => Ok(SeasonalModel::Additive),
        "multiplicative" => Ok(SeasonalModel::Multiplicative),
        other => Err(SeriesError::UnknownSeasonalModel(other.to_owned())),
    }
}

/// Univariate feature-selection method (`&str` at the boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SelectionMethod {
    /// `"pearson"`: `SciPy` `pearsonr` correlation coefficient.
    Pearson,
    /// `"spearman"`: `SciPy` `spearmanr` rank correlation coefficient.
    Spearman,
    /// `"f_regression"`: scikit-learn univariate F-statistic.
    FRegression,
    /// `"mutual_info"`: scikit-learn `mutual_info_regression`.
    MutualInfo,
}

/// Parse the feature-selection method argument (trimmed, case-sensitive).
pub(crate) fn parse_selection_method(method: &str) -> Result<SelectionMethod, SeriesError> {
    match method.trim() {
        "pearson" => Ok(SelectionMethod::Pearson),
        "spearman" => Ok(SelectionMethod::Spearman),
        "f_regression" => Ok(SelectionMethod::FRegression),
        "mutual_info" => Ok(SelectionMethod::MutualInfo),
        other => Err(SeriesError::UnknownSelectionMethod(other.to_owned())),
    }
}

/// Threshold direction of the optional feature-selection score cut
/// (`feature_selection_series`'s `threshold_mode` argument).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SelectionThresholdMode {
    /// `"at_least"` (the default): keep features whose ranking
    /// criterion is `>= threshold`.
    AtLeast,
    /// `"at_most"`: keep features whose ranking criterion is
    /// `<= threshold`.
    AtMost,
}

/// Parse the selection threshold mode (trimmed, case-sensitive).
pub(crate) fn parse_selection_threshold_mode(
    mode: &str,
) -> Result<SelectionThresholdMode, SeriesError> {
    match mode.trim() {
        "at_least" => Ok(SelectionThresholdMode::AtLeast),
        "at_most" => Ok(SelectionThresholdMode::AtMost),
        other => Err(SeriesError::UnknownSelectionThresholdMode(other.to_owned())),
    }
}

/// Discreteness combination of the mutual-information estimator
/// (`feature_selection_series`'s `mutual_info_mode` argument): the
/// four cases of scikit-learn's internal `_compute_mi`, with the
/// continuous sides scaled and jittered exactly as the default path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MutualInfoMode {
    /// `"continuous"` (the default): continuous features and target
    /// (Kraskov `_compute_mi_cc`).
    Continuous,
    /// `"discrete_features"`: discrete features, continuous target
    /// (`mutual_info_regression(discrete_features=True)`).
    DiscreteFeatures,
    /// `"discrete_target"`: continuous features, discrete target
    /// (`mutual_info_classif(discrete_features=False)`).
    DiscreteTarget,
    /// `"discrete"`: discrete features and target
    /// (`mutual_info_classif(discrete_features=True)`).
    Discrete,
}

impl MutualInfoMode {
    pub(crate) const fn features_discrete(self) -> bool {
        matches!(self, Self::DiscreteFeatures | Self::Discrete)
    }

    pub(crate) const fn target_discrete(self) -> bool {
        matches!(self, Self::DiscreteTarget | Self::Discrete)
    }
}

/// Parse the mutual-information discreteness mode (trimmed,
/// case-sensitive).
pub(crate) fn parse_mutual_info_mode(mode: &str) -> Result<MutualInfoMode, SeriesError> {
    match mode.trim() {
        "continuous" => Ok(MutualInfoMode::Continuous),
        "discrete_features" => Ok(MutualInfoMode::DiscreteFeatures),
        "discrete_target" => Ok(MutualInfoMode::DiscreteTarget),
        "discrete" => Ok(MutualInfoMode::Discrete),
        other => Err(SeriesError::UnknownMutualInfoMode(other.to_owned())),
    }
}

/// Count-based rolling window kind (`&str` at the boundary).
///
/// These kinds count *observations* in series order (the pandas
/// `rolling(window=N)` convention), never milliseconds; the
/// pre-existing trailing time-based window of
/// `rolling_mean_series`/`rolling_std_series`/`rolling_features_series`
/// stays the default and is unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RollingKind {
    /// `"trailing_count"`: window `[i-window+1, i]` anchored at `i`.
    TrailingCount,
    /// `"centred"` (alias `"centered"`): the pandas `center=True`
    /// window, `[i - window/2, i - window/2 + window)`.
    Centred,
    /// `"forward"`: window `[i, i+window)` starting at `i`.
    Forward,
}

/// Parse the count-based rolling window-kind argument (trimmed,
/// case-sensitive). `"centered"` is accepted as an alias of
/// `"centred"` (the pandas spelling); anything else is an error.
pub(crate) fn parse_rolling_kind(kind: &str) -> Result<RollingKind, SeriesError> {
    match kind.trim() {
        "trailing_count" => Ok(RollingKind::TrailingCount),
        "centred" | "centered" => Ok(RollingKind::Centred),
        "forward" => Ok(RollingKind::Forward),
        other => Err(SeriesError::UnknownRollingKind(other.to_owned())),
    }
}

/// Exponentially-weighted parameter mode (`&str` at the boundary):
/// how the smoothing factor `alpha` is derived from the caller's
/// single `parameter` value (pandas `ewm` conventions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EwmaMode {
    /// `"alpha"`: the parameter is `alpha` itself, in `(0, 1]`.
    Alpha,
    /// `"span"`: `alpha = 2 / (span + 1)`, `span >= 1`.
    Span,
    /// `"halflife"`: `alpha = 1 - 0.5^(1 / halflife)`, `halflife > 0`.
    Halflife,
}

impl EwmaMode {
    /// The documented mode spelling carried into error messages.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Alpha => "alpha",
            Self::Span => "span",
            Self::Halflife => "halflife",
        }
    }
}

/// Parse the exponentially-weighted parameter-mode argument
/// (trimmed, case-sensitive).
pub(crate) fn parse_ewma_mode(mode: &str) -> Result<EwmaMode, SeriesError> {
    match mode.trim() {
        "alpha" => Ok(EwmaMode::Alpha),
        "span" => Ok(EwmaMode::Span),
        "halflife" => Ok(EwmaMode::Halflife),
        other => Err(SeriesError::UnknownEwmaMode(other.to_owned())),
    }
}

/// Resolve the smoothing factor `alpha` from a mode/parameter pair:
/// `"alpha"` takes the parameter verbatim (`0 < alpha <= 1`),
/// `"span"` gives `alpha = 2 / (span + 1)` (`span >= 1`), and
/// `"halflife"` gives `alpha = 1 - exp(-ln(2) / halflife)`
/// (`halflife > 0`) — exactly the pandas `ewm` conversions. The
/// parameter must be finite and the resolved alpha must lie in
/// `(0, 1]` (a huge halflife can round the resolved alpha to `0`,
/// which is an error rather than a silently frozen average).
pub(crate) fn ewma_alpha(mode: EwmaMode, parameter: f64) -> Result<f64, SeriesError> {
    let invalid = || SeriesError::InvalidEwmaParameter {
        mode: mode.name().to_owned(),
        parameter,
    };
    if !parameter.is_finite() {
        return Err(invalid());
    }
    let alpha = match mode {
        EwmaMode::Alpha => {
            if parameter <= 0.0 || parameter > 1.0 {
                return Err(invalid());
            }
            parameter
        }
        EwmaMode::Span => {
            if parameter < 1.0 {
                return Err(invalid());
            }
            2.0 / (parameter + 1.0)
        }
        EwmaMode::Halflife => {
            if parameter <= 0.0 {
                return Err(invalid());
            }
            1.0 - (-core::f64::consts::LN_2 / parameter).exp()
        }
    };
    if !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 {
        return Err(invalid());
    }
    Ok(alpha)
}

/// Partial-autocorrelation estimation method (`&str` at the boundary,
/// statsmodels `pacf(method=...)` spellings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PacfMethod {
    /// `"ywadjusted"` (also `""`, the default): Yule-Walker on the
    /// adjusted (`n - k` denominator) autocovariances. Evaluated by
    /// the Levinson-Durbin recursion, which solves the same Toeplitz
    /// systems order by order.
    YwAdjusted,
    /// `"ols"`: coefficient on the `k`-th lag in the per-lag OLS
    /// regression of `x_t` on a constant and lags `1..=k`, each fit on
    /// its maximal sample `t = k..n-1` (statsmodels' efficient OLS).
    Ols,
    /// `"ld"`: Levinson-Durbin recursion on the adjusted
    /// autocovariances. statsmodels routes this method through
    /// `acovf(adjusted=True)` plus `levinson_durbin`, i.e. the same
    /// adjusted autocovariances and recursion as `"ywadjusted"`, so
    /// the two methods agree to rounding.
    Ld,
}

/// ADF automatic lag-length selection (`&str` at the boundary,
/// statsmodels `adfuller(autolag=...)` spellings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AdfAutolag {
    /// `""` / `"none"`: no search; the caller's explicit `max_lag` is
    /// the lag used (statsmodels `autolag=None`). This preserves the
    /// pre-autolag export behaviour exactly.
    None,
    /// `"AIC"`: lag in `0..=maxlag` minimising the Akaike information
    /// criterion over the common search sample.
    Aic,
    /// `"BIC"`: lag in `0..=maxlag` minimising the Bayesian
    /// information criterion over the common search sample.
    Bic,
    /// `"t-stat"`: largest lag whose last-lag coefficient is
    /// significant at 5% (`|t| >= 1.6448536269514722`), scanning down
    /// from `maxlag` (statsmodels `_autolag`).
    TStat,
}

/// Parse the ADF autolag argument (trimmed, case-sensitive). `""` and
/// `"none"` select the explicit-lag mode (the default); `"AIC"`,
/// `"BIC"` and `"t-stat"` select the statsmodels searches. Anything
/// else is an error.
pub(crate) fn parse_adf_autolag(autolag: &str) -> Result<AdfAutolag, SeriesError> {
    match autolag.trim() {
        "" | "none" => Ok(AdfAutolag::None),
        "AIC" => Ok(AdfAutolag::Aic),
        "BIC" => Ok(AdfAutolag::Bic),
        "t-stat" => Ok(AdfAutolag::TStat),
        other => Err(SeriesError::UnknownAutolagMethod(other.to_owned())),
    }
}

/// KPSS deterministic-regressor specification (`&str` at the
/// boundary, statsmodels `kpss(regression=...)` spellings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KpssRegression {
    /// `"c"`: level stationarity (residuals about the mean).
    Level,
    /// `"ct"`: trend stationarity (residuals about a linear trend).
    Trend,
}

/// Parse the KPSS regression argument (trimmed, case-sensitive).
pub(crate) fn parse_kpss_regression(regression: &str) -> Result<KpssRegression, SeriesError> {
    match regression.trim() {
        "c" => Ok(KpssRegression::Level),
        "ct" => Ok(KpssRegression::Trend),
        other => Err(SeriesError::UnknownKpssRegression(other.to_owned())),
    }
}

/// KPSS long-run-variance truncation-lag selection (`&str` at the
/// boundary, statsmodels `kpss(nlags=...)` spellings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KpssLagsMode {
    /// `""` / `"auto"`: Hobijn et al. (1998) data-dependent lag
    /// (the statsmodels default).
    Auto,
    /// `"legacy"`: Schwert (1989) `ceil(12 * (n / 100)^(1/4))`
    /// (statsmodels `nlags="legacy"`).
    Legacy,
    /// `"explicit"`: the caller's `nlags` value verbatim.
    Explicit,
}

/// Parse the KPSS lags-mode argument (trimmed, case-sensitive).
pub(crate) fn parse_kpss_lags_mode(mode: &str) -> Result<KpssLagsMode, SeriesError> {
    match mode.trim() {
        "" | "auto" => Ok(KpssLagsMode::Auto),
        "legacy" => Ok(KpssLagsMode::Legacy),
        "explicit" => Ok(KpssLagsMode::Explicit),
        other => Err(SeriesError::UnknownKpssLagsMode(other.to_owned())),
    }
}

/// Phillips-Perron deterministic-regressor specification (`&str` at
/// the boundary, arch `PhillipsPerron(trend=...)` spellings restricted
/// to the two this contract ships).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PpRegression {
    /// `"c"`: constant only (arch's default).
    Constant,
    /// `"ct"`: constant and linear trend.
    Trend,
}

impl PpRegression {
    /// Number of deterministic columns appended after the lagged level
    /// in the PP test regression (`k = 1 + this`).
    pub(crate) const fn deterministic_count(self) -> usize {
        match self {
            Self::Constant => 1,
            Self::Trend => 2,
        }
    }
}

/// Parse the Phillips-Perron regression argument (trimmed,
/// case-sensitive). arch also accepts `"n"`; this contract ships only
/// the two `MacKinnon` surfaces documented below.
pub(crate) fn parse_pp_regression(regression: &str) -> Result<PpRegression, SeriesError> {
    match regression.trim() {
        "c" => Ok(PpRegression::Constant),
        "ct" => Ok(PpRegression::Trend),
        other => Err(SeriesError::UnknownPpRegression(other.to_owned())),
    }
}

/// Phillips-Perron Newey-West truncation-lag selection (`&str` at the
/// boundary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PpLagsMode {
    /// `""` / `"auto"`: Andrews (1991)/Newey-West (1994) data-dependent
    /// bandwidth on the PP regression residuals (the arch
    /// `auto_bandwidth` Bartlett plug-in), truncated to an integer lag.
    Auto,
    /// `"legacy"`: the sample-size-only Schwert (1989) rule
    /// `ceil(12 * (n / 100)^(1/4))` (arch's PP default).
    Legacy,
    /// `"explicit"`: the caller's `lags` value verbatim.
    Explicit,
}

/// Parse the Phillips-Perron lags-mode argument (trimmed,
/// case-sensitive).
pub(crate) fn parse_pp_lags_mode(mode: &str) -> Result<PpLagsMode, SeriesError> {
    match mode.trim() {
        "" | "auto" => Ok(PpLagsMode::Auto),
        "legacy" => Ok(PpLagsMode::Legacy),
        "explicit" => Ok(PpLagsMode::Explicit),
        other => Err(SeriesError::UnknownPpLagsMode(other.to_owned())),
    }
}

/// Zivot-Andrews deterministic-break surface (`&str` at the boundary,
/// statsmodels `zivot_andrews(regression=...)` values).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ZaRegression {
    /// `"c"`: intercept break. The auxiliary regression also carries a
    /// full linear trend column (statsmodels `basecols = 4`).
    Constant,
    /// `"t"`: trend break (statsmodels `basecols = 4`).
    Trend,
    /// `"ct"`: intercept and trend break (statsmodels `basecols = 5`).
    ConstantTrend,
}

impl ZaRegression {
    /// Number of deterministic columns appended after the lagged level
    /// and lagged differences in the auxiliary regression: `"c"` and
    /// `"t"` carry `[constant, trend]` plus one break term (3), `"ct"`
    /// carries both break terms (4). With the level this is statsmodels'
    /// `basecols` (4 or 5).
    pub(crate) const fn deterministic_count(self) -> usize {
        match self {
            Self::Constant | Self::Trend => 3,
            Self::ConstantTrend => 4,
        }
    }
}

/// Parse the Zivot-Andrews regression argument (trimmed,
/// case-sensitive). statsmodels spells the three surfaces `"c"`,
/// `"t"` and `"ct"`.
pub(crate) fn parse_za_regression(regression: &str) -> Result<ZaRegression, SeriesError> {
    match regression.trim() {
        "c" => Ok(ZaRegression::Constant),
        "t" => Ok(ZaRegression::Trend),
        "ct" => Ok(ZaRegression::ConstantTrend),
        other => Err(SeriesError::UnknownZaRegression(other.to_owned())),
    }
}

/// Validate the Zivot-Andrews `trim` fraction: finite and inside
/// statsmodels' accepted `[0, 1/3]` range (its code allows exactly
/// `1/3` even though the error message mentions `[0, 1/3)`). The
/// fraction of the series excluded at each end from the break search.
pub(crate) fn parse_za_trim(trim: f64) -> Result<f64, SeriesError> {
    if trim.is_finite() && (0.0..=1.0 / 3.0).contains(&trim) {
        Ok(trim)
    } else {
        Err(SeriesError::InvalidZaTrim { trim })
    }
}

/// Seasonal trend extrapolation (`&str` at the boundary, statsmodels
/// `seasonal_decompose(extrapolate_trend=...)` values).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExtrapolateTrend {
    /// `"0"` (or `""`): no extrapolation; trend/resid edges are
    /// omitted as before (the pre-option behaviour).
    None,
    /// A positive decimal count `k`: least-squares extrapolation
    /// from the `k + 1` closest defined trend points at each edge
    /// that has omitted edges (statsmodels' `extrapolate_trend + 1`
    /// point count).
    Count(u32),
    /// `"period"` (and its deprecated `"freq"` alias in statsmodels
    /// 0.15): `period` closest defined trend points at each edge.
    Period,
}

/// Parse the seasonal `extrapolate_trend` argument (trimmed,
/// case-sensitive): `""`/`"0"` for none, a non-empty ASCII decimal
/// count for `Count`, `"period"`/`"freq"` for `Period`. Anything
/// else (signs, decimals, out-of-range counts) is an error.
pub(crate) fn parse_extrapolate_trend(value: &str) -> Result<ExtrapolateTrend, SeriesError> {
    let trimmed = value.trim();
    match trimmed {
        "" | "0" => Ok(ExtrapolateTrend::None),
        "period" | "freq" => Ok(ExtrapolateTrend::Period),
        other => {
            let digits_only = !other.is_empty() && other.bytes().all(|byte| byte.is_ascii_digit());
            if digits_only {
                if let Ok(count) = other.parse::<u32>() {
                    if count > 0 {
                        return Ok(ExtrapolateTrend::Count(count));
                    }
                }
            }
            Err(SeriesError::UnknownExtrapolateTrend(trimmed.to_owned()))
        }
    }
}

/// Parse the PACF method argument (trimmed, case-sensitive). `""`
/// selects the `"ywadjusted"` default, preserving the pre-option
/// behaviour; anything else outside `"ywadjusted"`/`"ols"`/`"ld"` is
/// an error.
pub(crate) fn parse_pacf_method(method: &str) -> Result<PacfMethod, SeriesError> {
    match method.trim() {
        "" | "ywadjusted" => Ok(PacfMethod::YwAdjusted),
        "ols" => Ok(PacfMethod::Ols),
        "ld" => Ok(PacfMethod::Ld),
        other => Err(SeriesError::UnknownPacfMethod(other.to_owned())),
    }
}

/// Parse the ACF/PACF confidence-band significance level `alpha`
/// (statsmodels `acf(alpha=...)` / `pacf(alpha=...)`).
///
/// The flat numeric boundary has no `None`, so `0.0` is the documented
/// no-bands sentinel (the default) and any finite `0 < alpha < 1`
/// requests bands at level `1 - alpha`. Everything else — negatives,
/// `alpha >= 1`, NaN, infinities — is an error rather than a
/// non-finite band (statsmodels returns inf/NaN bands there).
pub(crate) fn parse_confint_alpha(alpha: f64) -> Result<Option<f64>, SeriesError> {
    #[allow(
        clippy::float_cmp,
        reason = "exact equality against the documented 0.0 no-bands sentinel; any nonzero alpha must lie in (0, 1)"
    )]
    if alpha == 0.0 {
        return Ok(None);
    }
    if alpha.is_finite() && alpha > 0.0 && alpha < 1.0 {
        Ok(Some(alpha))
    } else {
        Err(SeriesError::InvalidConfintAlpha { alpha })
    }
}

/// VECM deterministic-term specification (`&str` at the boundary;
/// statsmodels `VECM(deterministic=...)` spellings restricted to the
/// non-seasonal, no-`exog_coint` forms): a constant and/or linear
/// trend, each either outside or inside the cointegration relation.
/// Combinations follow statsmodels' documented menu (`"coli"`,
/// `"cili"`, `"colo"`, `"cilo"`); `"co"` with `"ci"` (or `"lo"` with
/// `"li"`) never combine because statsmodels rejects that ambiguity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VecmDeterministic {
    /// A constant outside the cointegration relation (`"co"`).
    pub(crate) constant_outside: bool,
    /// A constant inside the cointegration relation (`"ci"`).
    pub(crate) constant_inside: bool,
    /// A linear trend outside the cointegration relation (`"lo"`).
    pub(crate) trend_outside: bool,
    /// A linear trend inside the cointegration relation (`"li"`).
    pub(crate) trend_inside: bool,
}

impl VecmDeterministic {
    /// Number of deterministic columns outside the cointegration
    /// relation (constant then trend, statsmodels' `delta_x` order).
    pub(crate) const fn outside_columns(self) -> usize {
        (if self.constant_outside { 1 } else { 0 }) + (if self.trend_outside { 1 } else { 0 })
    }

    /// Number of deterministic rows inside the cointegration relation
    /// (constant then trend, statsmodels' `y_lag1` order).
    pub(crate) const fn inside_columns(self) -> usize {
        (if self.constant_inside { 1 } else { 0 }) + (if self.trend_inside { 1 } else { 0 })
    }
}

/// Parse the VECM deterministic-term argument (trimmed, case-sensitive):
/// the statsmodels `VECM` spellings `""`/`"n"`/`"nc"` (no deterministic
/// terms), `"co"`, `"ci"`, `"lo"`, `"li"`, `"coli"`, `"cili"`,
/// `"colo"` and `"cilo"`. Anything else is an error.
pub(crate) fn parse_vecm_deterministic(value: &str) -> Result<VecmDeterministic, SeriesError> {
    let none = VecmDeterministic {
        constant_outside: false,
        constant_inside: false,
        trend_outside: false,
        trend_inside: false,
    };
    match value.trim() {
        "" | "n" | "nc" => Ok(none),
        "co" => Ok(VecmDeterministic {
            constant_outside: true,
            ..none
        }),
        "ci" => Ok(VecmDeterministic {
            constant_inside: true,
            ..none
        }),
        "lo" => Ok(VecmDeterministic {
            trend_outside: true,
            ..none
        }),
        "li" => Ok(VecmDeterministic {
            trend_inside: true,
            ..none
        }),
        "coli" => Ok(VecmDeterministic {
            constant_outside: true,
            trend_inside: true,
            ..none
        }),
        "cili" => Ok(VecmDeterministic {
            constant_inside: true,
            trend_inside: true,
            ..none
        }),
        "colo" => Ok(VecmDeterministic {
            constant_outside: true,
            trend_outside: true,
            ..none
        }),
        "cilo" => Ok(VecmDeterministic {
            constant_inside: true,
            trend_outside: true,
            ..none
        }),
        other => Err(SeriesError::UnknownDeterministic(other.to_owned())),
    }
}

/// Rolling-feature statistic selectable through the §10.11
/// comma-separated column list (`rolling_features_selected_series` /
/// `rolling_features_window_selected_series`). The spellings are the
/// §10.2 column names exactly; the fixed seven-column exports keep
/// the canonical order `[mean, std, min, max, median, slope,
/// autocorr_lag1]` and are this enum in that order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RollingFeatureColumn {
    /// `"mean"`: per-window mean (`mean_from_sum` over the raw sum).
    Mean,
    /// `"std"`: population (`ddof=0`) standard deviation.
    Std,
    /// `"min"`: per-window minimum.
    Min,
    /// `"max"`: per-window maximum.
    Max,
    /// `"median"`: middle value (mean of the two middles when even).
    Median,
    /// `"slope"`: OLS slope of value on timestamp-ms.
    Slope,
    /// `"autocorr_lag1"`: window lag-1 autocorrelation.
    AutocorrLag1,
}

/// Parse one rolling-feature column token (exact, case-sensitive; the
/// caller has already trimmed it).
fn parse_rolling_feature_column(token: &str) -> Result<RollingFeatureColumn, SeriesError> {
    match token {
        "mean" => Ok(RollingFeatureColumn::Mean),
        "std" => Ok(RollingFeatureColumn::Std),
        "min" => Ok(RollingFeatureColumn::Min),
        "max" => Ok(RollingFeatureColumn::Max),
        "median" => Ok(RollingFeatureColumn::Median),
        "slope" => Ok(RollingFeatureColumn::Slope),
        "autocorr_lag1" => Ok(RollingFeatureColumn::AutocorrLag1),
        other => Err(SeriesError::UnknownRollingFeature(other.to_owned())),
    }
}

/// The fixed seven rolling-feature columns in canonical order (the
/// pre-§10.11 exports); the selected exports delegate to the same
/// per-window computation with a caller-chosen subset/order.
pub(crate) const ALL_ROLLING_FEATURE_COLUMNS: [RollingFeatureColumn; 7] = [
    RollingFeatureColumn::Mean,
    RollingFeatureColumn::Std,
    RollingFeatureColumn::Min,
    RollingFeatureColumn::Max,
    RollingFeatureColumn::Median,
    RollingFeatureColumn::Slope,
    RollingFeatureColumn::AutocorrLag1,
];

/// Parse a comma-separated rolling-feature column list (§10.11):
/// tokens are trimmed and case-sensitive, the list must hold at least
/// one column (`EmptyFeatureSelection` for an all-whitespace/empty
/// string), every token must be a documented column (`UnknownRollingFeature`,
/// including an empty token from a leading/trailing/doubled comma),
/// and no column may repeat (`DuplicateFeatureName`). Output order is
/// the caller's order.
pub(crate) fn parse_rolling_feature_columns(
    columns: &str,
) -> Result<Vec<RollingFeatureColumn>, SeriesError> {
    if columns.trim().is_empty() {
        return Err(SeriesError::EmptyFeatureSelection);
    }
    let mut selected: Vec<RollingFeatureColumn> = Vec::new();
    for token in columns.split(',') {
        let token = token.trim();
        let column = parse_rolling_feature_column(token)?;
        if selected.contains(&column) {
            return Err(SeriesError::DuplicateFeatureName(token.to_owned()));
        }
        selected.push(column);
    }
    Ok(selected)
}

/// Matrix scaler selectable through the `&str` method argument
/// (`scale_matrix_series`; scikit-learn `StandardScaler` /
/// `MinMaxScaler` with their defaults: `with_mean`/`with_std` on,
/// population variance, `feature_range=(0, 1)`, `clip=False`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScalerMethod {
    /// `"standard"`: `(x - mean_fit) / scale_fit` per column.
    Standard,
    /// `"minmax"`: `(x - min_fit) / (max_fit - min_fit)` per column
    /// (range-scaled to `[0, 1]` on the fit slice; values outside the
    /// fit range extrapolate outside `[0, 1]` — `clip=False`).
    MinMax,
}

/// Parse the matrix-scaler method argument (trimmed, case-sensitive,
/// no empty-string default).
pub(crate) fn parse_scaler_method(method: &str) -> Result<ScalerMethod, SeriesError> {
    match method.trim() {
        "standard" => Ok(ScalerMethod::Standard),
        "minmax" => Ok(ScalerMethod::MinMax),
        other => Err(SeriesError::UnknownScaler(other.to_owned())),
    }
}

/// Spectral window function (`&str` at the boundary; the periodic
/// `SciPy` `get_window(name, M, fftbins=True)` definitions — see
/// `docs/data-contract.md` §10.11 for the pinned subset/formulas).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpectralWindow {
    /// `"boxcar"`: all ones (`SciPy` rectangular window).
    Boxcar,
    /// `"hann"`: `0.5 - 0.5·cos(2πn/M)`.
    Hann,
    /// `"hamming"`: `0.54 - 0.46·cos(2πn/M)`.
    Hamming,
    /// `"blackman"`: `0.42 - 0.5·cos(2πn/M) + 0.08·cos(4πn/M)`.
    Blackman,
    /// `"bartlett"`: periodic triangular, `1 - |(n - M/2)/(M/2)|`.
    Bartlett,
    /// `"flattop"`: the five-term `SciPy` flattop cosine sum.
    Flattop,
}

/// Parse the spectral window argument (trimmed, case-sensitive, no
/// empty-string default). The remaining `SciPy` windows (`triang`,
/// `parzen`, `bohman`, `blackmanharris`, `nuttall`, `barthann`,
/// `kaiser`, `gaussian`, `chebwin`, `tukey`, …) are deliberately not
/// exposed (§10.11): the documented six are the crate's window set.
pub(crate) fn parse_spectral_window(window: &str) -> Result<SpectralWindow, SeriesError> {
    match window.trim() {
        "boxcar" => Ok(SpectralWindow::Boxcar),
        "hann" => Ok(SpectralWindow::Hann),
        "hamming" => Ok(SpectralWindow::Hamming),
        "blackman" => Ok(SpectralWindow::Blackman),
        "bartlett" => Ok(SpectralWindow::Bartlett),
        "flattop" => Ok(SpectralWindow::Flattop),
        other => Err(SeriesError::UnknownSpectralWindow(other.to_owned())),
    }
}

/// Spectral scaling (`&str` at the boundary; `SciPy` `signal.welch` /
/// `signal.spectrogram` `scaling=` spellings, pinned in §10.11):
/// `"density"` divides by `fs · Σw²` (power per unit frequency) and
/// `"spectrum"` divides by `(Σw)²` (the windowed DFT magnitude
/// squared, normalised for a perfectly coherent sinusoid); neither
/// ever evaluates the other by renaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SpectralScaling {
    /// `"density"`: `P = |DFT|² / (fs · Σw²)`, one-sided doubled.
    Density,
    /// `"spectrum"`: `P = |DFT|² / (Σw)²`, one-sided doubled.
    Spectrum,
}

/// Parse the spectral scaling argument (trimmed, case-sensitive, no
/// empty-string default).
pub(crate) fn parse_spectral_scaling(scaling: &str) -> Result<SpectralScaling, SeriesError> {
    match scaling.trim() {
        "density" => Ok(SpectralScaling::Density),
        "spectrum" => Ok(SpectralScaling::Spectrum),
        other => Err(SeriesError::UnknownSpectralScaling(other.to_owned())),
    }
}

/// Forecast auto-selection criterion (`&str` at the boundary; the
/// §10.12 forecast-options exports).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ForecastCriterion {
    /// `""` / `"none"`: no search; the caller's explicit order/period
    /// is used (the legacy behaviour).
    None,
    /// `"AIC"`: smallest Akaike information criterion over the
    /// documented fitted-window SSE (§10.12 per-model formulas).
    Aic,
    /// `"BIC"`: smallest Bayesian information criterion over the same
    /// SSE conventions (§10.12).
    Bic,
}

/// Parse the forecast criterion argument (trimmed, case-sensitive).
/// `""` and `"none"` select no search; anything else outside
/// `"AIC"`/`"BIC"` is an error.
pub(crate) fn parse_forecast_criterion(criterion: &str) -> Result<ForecastCriterion, SeriesError> {
    match criterion.trim() {
        "" | "none" => Ok(ForecastCriterion::None),
        "AIC" => Ok(ForecastCriterion::Aic),
        "BIC" => Ok(ForecastCriterion::Bic),
        other => Err(SeriesError::UnknownForecastCriterion(other.to_owned())),
    }
}

/// Value transform applied inside the forecast-options exports before
/// fitting and inverted on the forecasts afterwards (§10.12;
/// statsmodels `ExponentialSmoothing(use_boxcox=...)` spellings).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ForecastTransform {
    /// `""` / `"none"`: fit on the values as given (no transform).
    None,
    /// `"log"`: natural logarithm (the Box-Cox `lambda = 0` case,
    /// statsmodels `use_boxcox=0.0`).
    Log,
    /// `"boxcox"`: `(x^lambda - 1) / lambda` (`ln x` at `lambda = 0`).
    /// `Some(lambda)` is caller-supplied; `None` estimates `lambda`
    /// by the Box-Cox normal maximum likelihood on the training
    /// series (statsmodels `use_boxcox=True`).
    BoxCox(Option<f64>),
}

/// Parse the forecast transform argument (trimmed, case-sensitive)
/// together with the caller-supplied Box-Cox `lambda`.
///
/// `""`/`"none"` selects no transform and `"log"` the logarithm; the
/// `lambda` argument is consulted only for `"boxcox"`, where a finite
/// value is the caller's `lambda`, NaN is the documented
/// estimate-it-from-the-training-series sentinel (the flat boundary
/// has no `Option<f64>`), and an infinite value is an error rather
/// than a non-finite transformed series.
pub(crate) fn parse_forecast_transform(
    transform: &str,
    boxcox_lambda: f64,
) -> Result<ForecastTransform, SeriesError> {
    match transform.trim() {
        "" | "none" => Ok(ForecastTransform::None),
        "log" => Ok(ForecastTransform::Log),
        "boxcox" => {
            if boxcox_lambda.is_nan() {
                Ok(ForecastTransform::BoxCox(None))
            } else if boxcox_lambda.is_infinite() {
                Err(SeriesError::InvalidBoxCoxLambda {
                    lambda: boxcox_lambda,
                })
            } else {
                Ok(ForecastTransform::BoxCox(Some(boxcox_lambda)))
            }
        }
        other => Err(SeriesError::UnknownForecastTransform(other.to_owned())),
    }
}

/// Parse the forecast internal-scaling argument (trimmed,
/// case-sensitive): `""`/`"none"` for no scaling (the default), or
/// the `scale_matrix_series` scaler spellings `"standard"`/`"minmax"`
/// fitted on the training series only (§10.12).
pub(crate) fn parse_forecast_scale(scale: &str) -> Result<Option<ScalerMethod>, SeriesError> {
    match scale.trim() {
        "" | "none" => Ok(None),
        "standard" => Ok(Some(ScalerMethod::Standard)),
        "minmax" => Ok(Some(ScalerMethod::MinMax)),
        other => Err(SeriesError::UnknownForecastScale(other.to_owned())),
    }
}

/// Validate a flat row-major exog matrix against its row count and
/// column count, returning the column count as `usize`.
///
/// Shared by the ADF export (§10.9, one row per series sample) and
/// the AR/ARIMA-family exports (§10.13, whose future-exog matrix uses
/// [`validate_future_exog`] with the horizon as the row count): wrong
/// entry counts are `InvalidExogShape`/`InvalidFutureExogShape`, and
/// non-finite entries are `NonFiniteValue` at the flat index, exactly
/// as the ADF export has always reported them. Its only callers are
/// the ADF export and the three §10.13 forecast exports
/// (`arima_forecast_series`, `ar_exog_forecast_series`,
/// `ar_direct_forecast_series`).
pub(crate) fn validate_exog_matrix(
    entries: &[f64],
    rows: usize,
    n_exog: u32,
) -> Result<usize, SeriesError> {
    let cols = usize::try_from(n_exog).map_err(|_| SeriesError::InvalidExogShape {
        entries: entries.len(),
        observations: rows,
        n_exog,
    })?;
    let expected = rows
        .checked_mul(cols)
        .ok_or(SeriesError::InvalidExogShape {
            entries: entries.len(),
            observations: rows,
            n_exog,
        })?;
    if entries.len() != expected {
        return Err(SeriesError::InvalidExogShape {
            entries: entries.len(),
            observations: rows,
            n_exog,
        });
    }
    for (index, entry) in entries.iter().enumerate() {
        if !entry.is_finite() {
            return Err(SeriesError::NonFiniteValue { index });
        }
    }
    Ok(cols)
}

/// Validate the future-exog matrix (`horizon x n_exog`, one row per
/// forecast step) for the §10.13 forecasting exports; see
/// [`validate_exog_matrix`] for the shared shape/finiteness rules.
pub(crate) fn validate_future_exog(
    entries: &[f64],
    horizon: usize,
    n_exog: u32,
) -> Result<usize, SeriesError> {
    let cols = usize::try_from(n_exog).map_err(|_| SeriesError::InvalidFutureExogShape {
        entries: entries.len(),
        horizon,
        n_exog,
    })?;
    let expected = horizon
        .checked_mul(cols)
        .ok_or(SeriesError::InvalidFutureExogShape {
            entries: entries.len(),
            horizon,
            n_exog,
        })?;
    if entries.len() != expected {
        return Err(SeriesError::InvalidFutureExogShape {
            entries: entries.len(),
            horizon,
            n_exog,
        });
    }
    for (index, entry) in entries.iter().enumerate() {
        if !entry.is_finite() {
            return Err(SeriesError::NonFiniteValue { index });
        }
    }
    Ok(cols)
}

/// Require a non-empty, strictly increasing timestamp axis.
///
/// Duplicates and decreases are distinct errors so callers can tell a
/// double-written sample from merely unsorted input. An all-equal axis
/// of length >= 2 therefore fails as a duplicate at index 1. A single
/// timestamp is valid.
pub(crate) fn validate_timestamps(timestamps_ms: &[i64]) -> Result<(), SeriesError> {
    if timestamps_ms.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    for (index, pair) in timestamps_ms.windows(2).enumerate() {
        // `windows(2)` on a non-empty slice only yields full pairs.
        if let [previous, current] = pair {
            let at = index + 1;
            if current == previous {
                return Err(SeriesError::DuplicateTimestamp {
                    index: at,
                    timestamp_ms: *current,
                });
            }
            if current < previous {
                return Err(SeriesError::UnsortedTimestamp {
                    index: at,
                    previous_ms: *previous,
                    current_ms: *current,
                });
            }
        }
    }
    Ok(())
}

/// Require every value to be finite (no NaN / infinities).
///
/// NaN is rejected rather than treated as "missing": missing samples are
/// represented by gaps between timestamps, so a NaN can never silently
/// poison (or be skipped by) an aggregate.
pub(crate) fn validate_values(values: &[f64]) -> Result<(), SeriesError> {
    for (index, value) in values.iter().enumerate() {
        if !value.is_finite() {
            return Err(SeriesError::NonFiniteValue { index });
        }
    }
    Ok(())
}

/// Canonical series validation, in deterministic order: equal lengths,
/// non-empty, strictly increasing timestamps, finite values.
pub(crate) fn validate_series(timestamps_ms: &[i64], values: &[f64]) -> Result<(), SeriesError> {
    if timestamps_ms.len() != values.len() {
        return Err(SeriesError::LengthMismatch {
            timestamps: timestamps_ms.len(),
            values: values.len(),
        });
    }
    validate_timestamps(timestamps_ms)?;
    validate_values(values)
}

/// Require a half-open window `[start_ms, end_ms)` to be non-empty:
/// `start_ms < end_ms`. An empty (`start == end`) or reversed window is
/// an error everywhere in this contract, never a zero-length result.
pub(crate) const fn validate_window(start_ms: i64, end_ms: i64) -> Result<(), SeriesError> {
    if start_ms >= end_ms {
        return Err(SeriesError::InvalidWindow { start_ms, end_ms });
    }
    Ok(())
}

/// Validate then sum `values`, rejecting a non-finite (overflowed) sum.
pub(crate) fn finite_sum(values: &[f64]) -> Result<f64, SeriesError> {
    if values.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    validate_values(values)?;
    let sum: f64 = values.iter().sum();
    if !sum.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(sum)
}

/// Divide `sum` by `count`, guarding the divisor explicitly: a zero
/// count is an error (never a division), and a non-finite quotient
/// (possible only from a non-finite sum, which callers reject first)
/// is an error too.
pub(crate) fn mean_from_sum(sum: f64, count: usize) -> Result<f64, SeriesError> {
    if count == 0 {
        return Err(SeriesError::ZeroDivisor);
    }
    if !sum.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "count of an in-memory slice is far below 2^53, so f64 is exact here"
    )]
    let divisor = count as f64;
    let mean = sum / divisor;
    if !mean.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(mean)
}

/// Mean of a non-empty slice of finite values.
pub(crate) fn compute_mean(values: &[f64]) -> Result<f64, SeriesError> {
    let sum = finite_sum(values)?;
    mean_from_sum(sum, values.len())
}

/// Smallest value of a non-empty slice (callers guarantee non-empty and
/// finite; the result is still checked finite before returning).
pub(crate) fn min_value(values: &[f64]) -> Result<f64, SeriesError> {
    let mut iter = values.iter();
    let mut min = *iter.next().ok_or(SeriesError::EmptyInput)?;
    for &value in iter {
        if value < min {
            min = value;
        }
    }
    if !min.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(min)
}

/// Largest value of a non-empty slice (see `min_value`).
pub(crate) fn max_value(values: &[f64]) -> Result<f64, SeriesError> {
    let mut iter = values.iter();
    let mut max = *iter.next().ok_or(SeriesError::EmptyInput)?;
    for &value in iter {
        if value > max {
            max = value;
        }
    }
    if !max.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    Ok(max)
}

/// Return `value` if finite, else a `NonFiniteResult` error. The single
/// finite-check used by the analytics below.
pub(crate) const fn finite_checked(value: f64) -> Result<f64, SeriesError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SeriesError::NonFiniteResult)
    }
}

/// Reject a deterministic work estimate above its budget.
///
/// `work` is computed in `u128` from already-validated shape counts
/// (input sizes, window sizes, fixed optimiser budgets), so the check
/// itself is `O(1)` or `O(n)` pointer scans only — never the heavy
/// computation it guards. `operation` is the exported function name
/// carried into the JS error message.
pub(crate) const fn checked_work(
    operation: &'static str,
    work: u128,
    limit: usize,
) -> Result<(), SeriesError> {
    if work > limit as u128 {
        return Err(SeriesError::TooMuchWork {
            operation,
            work,
            limit,
        });
    }
    Ok(())
}
