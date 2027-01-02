//! `time-series-wasm-v3`: time series analyser in Rust/WebAssembly.
//!
//! The opt-in ordering/multi-series exports (`sort_series`,
//! `deduplicate_series`, `concat_series`, `merge_series`,
//! `align_series`, `align_series_onto_inferred_grid`; contract
//! §10.5) are the only operations accepting unsorted/duplicated
//! input or several series; every other export keeps the strict
//! single-series validation below unchanged, and gaps are never
//! filled by merge/alignment (explicit `"error"`/`"drop_row"`
//! missing policies only). The opt-in missing-data exports
//! (`impute_series`, `interpolate_series`, `upsample_series`;
//! contract §10.6) are the only ones treating NaN as a missing
//! marker — forward/back/zero fill, dense interpolation, and
//! grid upsampling in linear/nearest/previous/next/cubic-spline
//! kinds over the observed samples, always gap-gated and never
//! extrapolating; every pre-existing export still errors on NaN.
//! The opt-in count-window/EWMA rolling exports
//! (`rolling_mean_window_series`, `rolling_std_window_series`,
//! `rolling_features_window_series`, `ewma_series`,
//! `ewma_std_series`; contract §10.7) add observation-count
//! trailing/centred/forward windows and exponentially-weighted
//! mean/std over the validated series; the trailing time windows
//! stay the default, unchanged. The sample/bias-corrected
//! statistics, ACF/PACF variant, and confidence-band options
//! (`descriptive_stats_series` `ddof`/`bias_corrected`,
//! `autocorrelation_series`
//! `adjusted`/`fft`/`alpha`/`bartlett_confint`,
//! `partial_autocorrelation_series` `method`/`alpha`; contract
//! §10.8) are explicit options whose defaults reproduce the
//! pre-option outputs.
//!
//! A small, typed `#[wasm_bindgen]` surface over flat, JS-friendly inputs,
//! with private internal types and `Result` (never a panic/abort) at the
//! boundary for every fallible operation.
//!
//! # Core data contract
//!
//! The full contract is documented in `docs/data-contract.md`; in short:
//!
//! * The time axis is UTC epoch milliseconds (`i64`). Durations are
//!   plain millisecond differences; the additive calendar exports
//!   (`infer_frequency_series`, `has_regular_grid_series`, ISO
//!   parsing/formatting in explicit zones, `business_day_grid_series`,
//!   `resample_onto_inferred_grid_series`; see
//!   `docs/data-contract.md` §10.4) are the only place
//!   timezone/calendar/DST arithmetic exists, under an explicit
//!   `zone` argument with a deliberately small supported set (no
//!   tz database, no leap-second representation).
//! * Windows partition time as half-open intervals `[start_ms, end_ms)`:
//!   inclusive start, exclusive end. A sample exactly at `end_ms` belongs
//!   to the next window. The one documented exception is a trailing
//!   rolling window anchored at a sample, `(t - window_ms, t]`, which
//!   must include its anchor sample (see `compute_rolling_mean`).
//! * A valid series is non-empty, has equally many timestamps/values,
//!   strictly increasing timestamps (duplicates and unsorted input are
//!   distinct errors), and finite (`f64`) values. Missing samples are
//!   gaps between observed timestamps, never NaN sentinels and never
//!   filled in silently.
//! * Downsampling aggregates observed samples per bucket; upsampling
//!   interpolates linearly only when `upsample_series_linear` is called
//!   explicitly, never extrapolates, and refuses to bridge a gap larger
//!   than the caller's `max_gap_ms`. No operation silently invents data.
//! * Every floating-point output is checked finite before it is returned
//!   and every division is guarded against a zero divisor.
//! * The analytics exports (descriptive statistics, rolling standard
//!   deviation, autocorrelation/partial autocorrelation, the
//!   Augmented Dickey-Fuller, Zivot-Andrews and Phillips-Perron tests,
//!   KPSS, ARCH-LM,
//!   GARCH(1,1)/GJR-GARCH(1,1)/EGARCH(1,1) volatility
//!   fitting/forecasting, seasonal decomposition, STL, and MSTL)
//!   treat
//!   lags and seasonal periods as *observation counts* (the
//!   statsmodels convention), never as millisecond durations: the
//!   validated timestamp axis still establishes order/uniqueness/
//!   finiteness, and these exports do not infer a cadence internally
//!   (the explicit §10.4 gate checks that assumption; see
//!   `docs/data-contract.md`).
//! * The feature exports (past-only lag features, time-windowed
//!   rolling feature rows, differencing, dominant FFT period/power,
//!   univariate feature selection over a flat feature matrix, and
//!   multi-entry selection of every other column against a chosen
//!   main column — with `calendar_sine_series` day/week/month/year
//!   sines as date candidates; contract §10.10), plus the §10.11
//!   expanded features (`lag_lead_features_series` non-contiguous
//!   lags with explicit, leakage-prone leads never in the default
//!   past-only matrix, `calendar_features_series` zone-local
//!   calendar fields/cyclic encodings, fit-on-train
//!   `scale_matrix_series` / `one_hot_encode_series`,
//!   `rolling_features_selected_series` /
//!   `rolling_features_window_selected_series` caller-chosen
//!   rolling columns, and the spectral exports
//!   `welch_psd_series` / `spectrogram_series` /
//!   `dominant_windowed_fft_series` / `lomb_scargle_series` with
//!   pinned `SciPy`-reference window/scaling conventions, normalised
//!   power, dominant-bin phase and the uneven-sampling Lomb-Scargle
//!   periodogram over an explicit angular-frequency grid or range;
//!   contract §10.11)
//!   follow the same validated contract; lag/difference/FFT/selection
//!   counts are observations, rolling feature rows reuse the §7
//!   trailing time window (the §10.7 count-window feature rows
//!   reuse the same columns over emitted count windows), and every
//!   leakage/alignment rule is documented in
//!   `docs/data-contract.md` §10.2.
//! * The prediction exports (seasonal-naive, simple exponential
//!   smoothing, Holt linear trend, Holt-Winters additive/
//!   multiplicative, OLS AR(p), the Theta method with optional
//!   classical deseasonalisation, and ETS selection with prediction
//!   intervals) fit on the validated series as
//!   given (observation order; no cadence inferred, no scaling) and
//!   return a flat `[forecasts (horizon), mae, rmse, mape]` array:
//!   point forecasts plus training metrics over a documented fitted
//!   window (see `docs/data-contract.md` §10.3). The §10.12
//!   `*_forecast_options_series` exports add, on the training slice
//!   only, `AIC`/`BIC` AR-order and seasonal-period selection
//!   (selected order/period appended), damped trend, log/Box-Cox
//!   transforms, internal detrend/deseasonalise/scaling, and a
//!   wider multi-start smoothing search — each off by default,
//!   with gaps still observation-order (§10.12). The §10.13
//!   ARIMA-family exports (`arima_forecast_series` CSS
//!   ARIMA/SARIMA with flat exog/future-exog and AIC/BIC order
//!   search, `ar_exog_forecast_series`, the direct multi-step
//!   `ar_direct_forecast_series`, psi-weight prediction intervals
//!   on those three, and `residual_diagnostics_series`
//!   Ljung-Box/ACF) are separate exports again — the legacy
//!   recursive OLS AR(p) stays the default (§10.13). `ets_forecast_series`
//!   is the ETS-selection export using the state-space core's bounded
//!   multi-start optimiser: it fits the documented error/trend/seasonal
//!   grid, selects by AIC/AICc/BIC and returns
//!   `[forecasts, lower, upper, selected_code, aic, bic]`. The §10.14
//!   rolling-origin `forecast_backtest_series` refits one of these
//!   forecast cores at expanding/sliding origins and returns per-fold
//!   one-step/h-step forecasts and errors plus pooled MAE/RMSE/MAPE;
//!   each fold trains strictly before its origin.
//! * Super-linear exports carry deterministic work budgets checked
//!   before the heavy computation (`TooMuchWork`): dominant FFT input
//!   capped at `MAX_FFT_POINTS` samples (Bluestein `O(n log n)`
//!   transform above 1,024 samples, direct DFT at/below), every
//!   rolling export (the §7 trailing-time exports and the §10.7
//!   count-window exports) capped at `MAX_ROLLING_WINDOW_SAMPLES`
//!   total window samples from an allocation-free `O(n)` pre-scan,
//!   the EWMA standard deviation under the retained
//!   `MAX_EWMA_STD_VISITS` admission ceiling (`n * (n + 1)`
//!   counted work units; the recurrence itself is one pass),
//!   ACF/PACF autocovariances direct
//!   up to `MAX_AUTOCORRELATION_PAIR_VISITS` pair visits and
//!   FFT-based (`O(n log n)`, `n <= MAX_FFT_POINTS`) above it, PACF
//!   Levinson-Durbin at `MAX_PACF_LEVINSON_VISITS` coefficient
//!   visits, seasonal trend filtering at
//!   `MAX_SEASONAL_FILTER_VISITS` weighted visits, STL and MSTL LOESS
//!   at `MAX_STL_VISITS`, the Lomb-Scargle periodogram at
//!   `MAX_LOMB_SCARGLE_VISITS` point-frequency visits, ADF/AR/ARCH-LM
//!   least-squares QR (plus AR fitted/forecast prediction) at
//!   `MAX_QR_WORK`, the GARCH fit at `MAX_GARCH_FIT_VISITS`,
//!   the Johansen cointegration test at `MAX_JOHANSEN_VISITS`
//!   deterministic work units, mutual information at
//!   `MAX_MUTUAL_INFO_PAIR_VISITS` pair visits, and optimised
//!   smoother fits at `MAX_FORECAST_FIT_SAMPLE_VISITS` worst-case
//!   objective visits (streaming SSE, no per-evaluation fitted
//!   allocation), the ETS selection at `MAX_ETS_FIT_VISITS`
//!   smoothing visits, the rolling-origin backtest at
//!   `MAX_BACKTEST_VISITS` summed fold fit/forecast visits, and the general Kalman
//!   core at
//!   `MAX_STATESPACE_VISITS` dense covariance work plus
//!   `MAX_STATESPACE_STATE_ENTRIES` stored state entries (the §10.16
//!   unobserved-components structural fit charges its own
//!   `MAX_UC_FIT_VISITS` over the same dense-covariance unit). Measured scale
//!   timings live in
//!   `docs/api-reference.md` §2.6 and the manual timing audit
//!   (`docs/timing-report.md`), reproducible via `scale_timing_report`.
//! * Deterministic validation order: series structure (length, emptiness,
//!   timestamp order, finite values), then scalar parameters, then
//!   per-window/range computation.
//! * Stable machine-readable error codes: every fallible export throws
//!   a JS string of the form `[CODE] <message>`, where `CODE` is the
//!   single-source `SeriesError::code()` for the variant (one unique,
//!   never-reused code per variant; see `docs/api-reference.md` §1.1
//!   for the variant → code → remediation table) and `<message>` is the
//!   human `Display` text verbatim. JS callers branch on the code
//!   (e.g. retryable budget codes vs fixable input codes) instead of
//!   substring-matching prose; the prose remains a substring after the
//!   prefix so existing substring matching keeps working. A prefix was
//!   chosen over a `js_sys::Error` with a `code` property so the thrown
//!   value stays a plain string and `wasm-bindgen` remains the only
//!   runtime dependency.
//!
//! Boundary shapes (see README.md "Exported API" for the JS view):
//! timestamps are `&[i64]` UTC epoch milliseconds (`bigint[]` /
//! `BigInt64Array` in JS), values are `&[f64]` or `Vec<f64>`
//! (`Float64Array` / `number[]` in JS), options are `&str`, and window
//! bounds are scalar `i64` epoch-ms (`bigint` in JS). Passing plain JS
//! numbers for an `i64` input throws in JS before entering WASM, which
//! is the correct typed behaviour for epoch-ms values.
//!
//! Allocations: `wasm-bindgen` copies flat slices into WASM linear
//! memory; `Vec<f64>` also allocates an owned buffer here. Resampling
//! allocates one output element per bucket/grid point, capped at
//! `MAX_RESAMPLED_POINTS` points checked *before* allocating so an
//! absurd grid fails with a catchable error instead of aborting. The
//! work-budgeted exports above are likewise checked before their
//! heavy computation, because a WASM call runs synchronously to
//! completion and cannot be cancelled mid-flight.
//! Parsing `&str` options allocates only on the error path (the
//! offending option is copied into the error message).
//!
//! # Goals and non-goals
//!
//! Goals: one boundary-validated, contract-first surface for JS
//! callers (flat arrays, catchable errors, finite outputs), verified
//! against the Python scientific stack (`SciPy` / statsmodels /
//! scikit-learn, with pandas/NumPy references) on real-data golden
//! fixtures, with `wasm-bindgen` as the only runtime dependency.
//!
//! Non-goals — explicitly unsupported (full list in
//! `docs/api-reference.md` §5 and `README.md`): **no CI/CD test
//! pipeline by owner decision** (no hosted general test
//! pipeline exists — the sole GitHub Actions workflow,
//! `.github/workflows/pages.yml`, builds `site/` via build.sh
//! (site-test-gated) and deploys it; full checks are local
//! pre-commit hooks/manual commands only); no server/CLI/file I/O, streaming, or model
//! persistence; no general IANA tz database, historical DST rules
//! outside the stated eras, holiday calendars, or leap-second
//! representation (the §10.4 supported zone set only); no
//! NaN-as-missing or filling inside any strict export (both exist
//! only as the explicit §10.6 opt-in exports, and sorting,
//! deduplication, and multi-series merge/alignment only as the
//! explicit §10.5 opt-in exports, never inside the strict
//! exports); no time-based centred/forward rolling windows
//! (centred/forward exist only as count windows, §10.7); no
//! interpolation besides the explicit [`upsample_series_linear`],
//! [`interpolate_series`], [`upsample_series`], and the §10.4
//! inferred-grid `"interpolate"` mode, and no series
//! extrapolation anywhere (the §10.9 seasonal `extrapolate_trend`
//! edge-line fill is a decomposition option, not new samples); no
//! polynomial interpolation (no
//! defensible stability bound — §10.6); no automatic
//! period/order/model selection beyond the explicit ADF and
//! Zivot-Andrews `autolag` searches (§10.9) and the §10.12
//! forecast-options searches; no damped trend, value transforms, or
//! scaling *inside* the legacy forecast/statistic exports
//! (explicit fit-on-train matrix scaling exists as the §10.11
//! `scale_matrix_series` opt-in and the §10.12 internal
//! preprocessing opt-ins),
//! multivariate state-space/structural-VAR fitting
//! (structural VARs remain researched follow-ons needing the
//! multivariate Kalman surface, §10.13 decision note and §11; VAR(p),
//! VARMAX(p, q), the VECM and the Johansen
//! cointegration rank test ship as the explicit `var_*_series`,
//! `varmax_*_series` (contract §10.20), `vecm_*_series` (contract §10.19)
//! and `johansen_cointegration_series`
//! (contract §10.18) exports, ETS selection ships as the explicit
//! `ets_forecast_series`, unobserved-components fitting as the explicit
//! `unobserved_components_forecast_series` (§10.16), and SARIMA, exog forecasting,
//! prediction intervals, direct multi-step AR, and residual
//! diagnostics ship as the explicit §10.13 exports). Library options are fixed to
//! the documented values in `docs/data-contract.md` (§§10–11), or
//! exposed as the explicit documented options there (the §10.5–
//! §10.9 opt-ins), not as open menus; known deviations from SciPy/statsmodels/
//! scikit-learn/pandas are tabulated there (summary in
//! `docs/api-reference.md` §6).
//!
//! # Quickstart
//!
//! Docker (pinned multi-stage image, see `DOCKER.md`):
//! `docker build -t time-series-wasm-v3:0.1.0 .` then
//! `docker run --rm time-series-wasm-v3:0.1.0` (the `--target verify`
//! image instead carries the pinned Python stack).
//!
//! Native: `cargo test --locked` (unit + golden tests through the
//! `rlib` at 1e-8), `cargo clippy --locked --all-targets -- -D warnings`
//! plus the named non-test-lib lint subset the `cargo-clippy` pre-commit
//! hook denies (see `.pre-commit-config.yaml`),
//! `RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps`, and
//! `cargo fmt --all --check`.
//!
//! WASM: `wasm-pack build --release --locked --target nodejs` +
//! `node examples/node_placeholder.cjs` exercises every export from
//! JS; `wasm-pack test --node` re-runs the golden cases inside WASM
//! at 1e-6; `--target web` plus `./demo/build.sh` builds the browser
//! demo package. The full per-export reference (input shapes, units,
//! window/gap rules, Python reference and tolerance per function) is
//! `docs/api-reference.md`; `README.md` §"Exported API" is the quick
//! table.
//!
//! # Verification and parity report
//!
//! Every export is checked against Python-computed golden fixtures
//! (`verification/fixtures/`, generated by
//! `verification/generate_fixtures.py`; see
//! `docs/verification-harness.md`). The generated parity report —
//! maximum absolute/relative error per function over those fixtures —
//! lives in `docs/parity-report.md` / `docs/parity-report.json` and
//! is regenerated with
//! `cargo test --locked generate_parity_report -- --ignored --nocapture`;
//! the normal native test suite fails while the committed report is
//! stale. Tolerances: 1e-8 native / 1e-6 WASM globally, exact for
//! integer-valued results, with per-case forecast exceptions
//! (seasonal-naive global; AR 1e-6 pure relative vs
//! `AutoReg`/conditional OLS; optimised smoothers 6% forecasts /
//! 15% metrics relative vs statsmodels heuristic-init fits — the
//! Rust optimiser is deterministic multi-start Nelder-Mead, not
//! statsmodels' L-BFGS-B, so smoother parity is closeness, not
//! equality; see `docs/data-contract.md` §10.3). The §10.12
//! options cases extend the same per-case tolerances (AR order
//! selection exact against a recomputed `AutoReg` search, forecasts
//! 1e-6; smoothers 6%/15% against heuristic-init fits with the
//! damped/Box-Cox equivalents; see §10.12). The §10.13 ARIMA
//! cases compare the CSS fits against statsmodels `SARIMAX` MLE
//! at per-case tolerances (forecasts 6%, ARMA(1,1) cases 10%,
//! metrics 15%, interval half-widths 15%, selected search orders
//! exact; measured maximum deviation 7.7%), AR-exog/direct at
//! 1e-6, and diagnostics at the global tolerance (see §10.13). The
//! ETS selection cases compare against a multi-start
//! statsmodels `ETSModel` heuristic-init reference: the selected
//! components are exact, forecasts carry 6%, AIC/BIC 1%, and interval
//! half-widths 1e-4 (exact reference) or 15% (statsmodels simulation)
//! relative tolerances; measured maximum deviation 9.9% (see §10.13).
//!
//! Line and region coverage of the non-test code is audited manually
//! (like `scale_timing_report`, never in the fast hooks) with
//! `python3 verification/coverage_audit.py`; the recorded baseline
//! and per-line/per-region triage live in `docs/coverage-report.md` /
//! `docs/coverage-baseline.json`.
//!
//! # Real-data sources and licences
//!
//! Golden fixtures also include a generated `America/New_York`
//! business-day fixture across the 2024 spring-forward transition
//! (no external data), pinning the §10.4 calendar exports against
//! pandas tz-aware references. Golden fixtures use `AirPassengers` (R `datasets::AirPassengers` via
//! Rdatasets; GPL-3 redistribution terms recorded in the manifest),
//! Mauna Loa monthly CO2 in ppm (NOAA GML; free public use with
//! attribution/citation), yearly sunspots 1700–2008 (National
//! Geophysical Data Center via statsmodels; public domain), and a
//! seeded (`seed=42`) synthetic irregular series generated for this
//! project (no external data). The crate itself is MIT-licensed
//! (see `LICENSE`); bundled datasets keep their own terms (`NOTICE`).
//! Per-fixture source/citation/licence/SHA-256: each
//! `verification/fixtures/*.json` manifest; summary in `docs/api-reference.md` §4.

// Lint-subset scope: the fast local `cargo-clippy` pre-commit hook denies a
// named clippy subset (see `.pre-commit-config.yaml`) on the non-test library.
// `clippy::suboptimal_flops` (mul_add/FMA suggestions) is deliberately not in
// that subset: a fused multiply-add changes rounding versus the separate
// multiply/add operations the Python golden references compute, and
// `wasm32-unknown-unknown` has no hardware FMA, so `f64::mul_add` would fall
// back to a slower software implementation there.
// `clippy::redundant_pub_crate` is also deliberately not in that subset:
// after the module split internal items carry explicit `pub(crate)` inside
// private modules, which the nursery lint calls redundant next to `pub`;
// retaining `pub(crate)` records the crate-internal intent independently of
// module privacy (it would not leak if a module's visibility ever widened).
// Re-probed after the split, a full
// `cargo clippy --locked --lib -- -W clippy::pedantic -W clippy::nursery`
// run reported 213 warnings (71 `suboptimal_flops`, 128
// `redundant_pub_crate`, 14 `wildcard_imports`). The non-test library now
// uses explicit imports throughout — including the explicit
// pub use ffi::{...}` re-export below — and `wildcard_imports` is in the
// gated subset, so that probe now reports 199 warnings in the two
// deliberately unenforced groups above and no wildcard imports.
// Test code — the `cfg(test)` modules (`src/tests.rs`,
// `src/wasm_tests.rs`, and the golden / boundary-sweep modules) — is
// deliberately out of scope for that subset, so
// it is allowed crate-wide under `cfg(test)` only; the non-test library
// compilation (the `--lib` target inside `--all-targets`) is unaffected.
#![cfg_attr(
    test,
    allow(
        clippy::cast_lossless,
        clippy::cast_precision_loss,
        clippy::doc_markdown,
        clippy::explicit_iter_loop,
        clippy::float_cmp,
        clippy::manual_midpoint,
        clippy::many_single_char_names,
        clippy::missing_const_for_fn,
        clippy::missing_errors_doc,
        clippy::must_use_candidate,
        clippy::needless_pass_by_value,
        clippy::redundant_clone,
        clippy::redundant_closure,
        clippy::redundant_closure_for_method_calls,
        clippy::similar_names,
        clippy::too_many_lines,
        clippy::unreadable_literal,
        clippy::wildcard_imports,
        reason = "test code is out of scope for the non-test lib lint subset enforced by the cargo-clippy hook"
    )
)]

mod arima;
mod calendar;
mod error;
mod ets;
mod features;
#[cfg(feature = "wasm")]
mod ffi;
mod forecast;
mod garch;
mod johansen;
mod limits;
mod missing;
mod multiseries;
mod resampling;
mod rolling;
mod special_functions;
mod statespace;
mod stats;
mod uc;
mod validation;
pub mod var;
mod varmax;
mod vecm;
mod workflow;

#[allow(unused_imports)]
pub use arima::{
    compute_ar_direct_forecast_flat, compute_ar_exog_forecast_flat, compute_arima_forecast_flat,
};
#[allow(unused_imports)]
pub(crate) use error::SeriesError;
#[allow(unused_imports)]
pub use ets::compute_ets_forecast_flat;
#[allow(unused_imports)]
pub use forecast::{
    compute_ar_forecast_flat, compute_holt_forecast_flat, compute_holt_winters_forecast_flat,
    compute_seasonal_naive_forecast_flat, compute_simple_exponential_smoothing_forecast_flat,
    compute_theta_forecast_flat,
};
#[allow(unused_imports)]
pub use garch::compute_garch_forecast_flat;
#[allow(unused_imports)]
pub use uc::compute_uc_forecast_flat;
#[allow(unused_imports)]
pub use var::compute_var_forecast_flat;

#[cfg(feature = "wasm")]
pub use ffi::{
    align_series, align_series_onto_inferred_grid, ar_direct_forecast_series,
    ar_exog_forecast_series, ar_forecast_options_series, ar_forecast_series, arch_lm_test_series,
    arima_forecast_series, augmented_dickey_fuller_series, autocorrelation_series,
    business_day_grid_series, calendar_features_series, calendar_sine_series, concat_series,
    count_gaps_over_ms, crate_version, deduplicate_series, descriptive_stats_series,
    differenced_series, dominant_fft_series, dominant_windowed_fft_series, downsample_series,
    egarch_volatility_series, epoch_ms_to_iso_timestamp, ets_forecast_series, ewma_series,
    ewma_std_series, feature_selection_series, forecast_backtest_series, garch_volatility_series,
    gjr_garch_volatility_series, granger_causality_series, has_regular_grid_series,
    holt_forecast_options_series, holt_forecast_series, holt_winters_forecast_options_series,
    holt_winters_forecast_series, impute_series, infer_frequency_series, interpolate_series,
    iso_timestamp_to_epoch_ms, johansen_cointegration_series, kpss_test_series,
    lag_features_series, lag_lead_features_series, largest_gap_ms, lomb_scargle_series,
    merge_series, mstl_decompose_series, multi_series_feature_selection_series,
    one_hot_encode_series, partial_autocorrelation_series, phillips_perron_series,
    placeholder_count_in_window, placeholder_mean, placeholder_summary,
    resample_onto_inferred_grid_series, residual_diagnostics_series, rfe_series,
    rolling_features_selected_series, rolling_features_series,
    rolling_features_window_selected_series, rolling_features_window_series, rolling_mean_series,
    rolling_mean_window_series, rolling_std_series, rolling_std_window_series, scale_matrix_series,
    seasonal_decompose_series, seasonal_naive_forecast_options_series,
    seasonal_naive_forecast_series, simple_exponential_smoothing_forecast_options_series,
    simple_exponential_smoothing_forecast_series, sort_series, spectrogram_series,
    stl_decompose_series, theta_forecast_series, unobserved_components_forecast_series,
    upsample_series, upsample_series_linear, var_fit_series, var_forecast_series,
    var_irf_fevd_series, var_select_order_series, varmax_fit_series, varmax_forecast_series,
    vecm_fit_series, vecm_forecast_series, welch_psd_series, zivot_andrews_test_series,
    zoned_timestamp_to_epoch_ms,
};

#[cfg(test)]
mod boundary_sweep_tests;

#[cfg(test)]
mod golden_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod wasm_tests;
