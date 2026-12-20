# Parity / tolerance report (generated)

GENERATED FILE — do not edit by hand. Regenerate with:

```sh
cargo test --locked generate_parity_report -- --ignored --nocapture
```

This writes `docs/parity-report.json` and this file from a native
Rust run (`src/golden_tests.rs`) over every case in
`verification/fixtures/*.json`: for each golden operation it
summarises the maximum absolute error (and maximum relative error
`|actual - expected| / |expected|` over non-zero expected values)
between the Rust actuals and the Python-computed `expected` values.
The `parity_report_matches_golden_fixtures` test fails if this
report is stale, and `verification/test_documentation.py` checks
the Markdown table against the JSON.

## How to read this report

- **Tolerances.** Native golden comparisons use `1e-8` absolute +
  `1e-8` relative; the same cases under WASM (`wasm-pack test
  --node`) use `1e-6`. The one exception is forecasts (contract
  §10.3): seasonal-naive uses the global rule, AR uses a pure
  `1e-6` relative tolerance, and the optimised smoothers
  (SES/Holt/Holt-Winters) use per-case `0.06` (forecasts) / `0.15`
  (metrics) relative tolerances because the Rust Nelder-Mead
  optimiser is not statsmodels' L-BFGS-B — their rows below are
  therefore expected to show large max-abs/max-rel errors and are
  bounded by those per-case tolerances, not by `1e-8`. ETS
  selection uses per-case `0.06` (forecasts), `0.01` (AIC/BIC) and
  `0.15` (simulated interval half-widths; exact-form intervals use
  `1e-4`) relative tolerances, with the selected code exact, for
  the same optimiser reason (contract §10.13). GARCH(1,1),
  GJR-GARCH(1,1) and EGARCH(1,1) use `0.02` (parameters/
  persistence/log-likelihood/AIC/BIC) and `0.05`
  (conditional-variance path and forecasts) relative
  tolerances against arch, also an optimiser difference
  (contract §10.17).
- **Integer-exact rows.** Counts, gaps, timestamps, bucket/grid
  starts, rankings, and indices are compared exactly and record
  no float comparisons; `max_abs_error = 0` there is by
  construction (the golden test would have failed otherwise).
- **Forecast rows** pool the horizon forecasts and the
  `mae`/`rmse`/`mape` training metrics of that model across its
  golden cases (AirPassengers and CO2 strict train/test splits).
- **`crate_version`** has no golden case: it returns the exact
  `CARGO_PKG_VERSION` string, asserted by a native unit test.
- **Error cases** are the `expect_error` golden cases: the Rust
  call must fail with an error containing the recorded substring.
  They carry no numeric error.

Full precision values live in `docs/parity-report.json`; the
Markdown table below rounds to 7 significant figures. The
freshness test compares regenerated values against the committed
ones with a `1e-9` relative allowance, absorbing last-ulp
codegen/layout variation (observed on the FFT power) without
masking any material drift; case/comparison counts are exact.

## Max error per function

| Golden operation | Exported function | Success cases | Error cases | Float comparisons | Max abs error | Max rel error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `acf` | `autocorrelation_series` | 20 | 4 | 303 | 1.776357e-15 | 4.383210e-15 |
| `adf` | `augmented_dickey_fuller_series` | 24 | 0 | 120 | 3.856915e-13 | 7.134602e-13 |
| `align_inferred_series` | `align_series_onto_inferred_grid` | 3 | 4 | 368 | 2.273737e-13 | 1.711687e-16 |
| `align_series` | `align_series` | 8 | 4 | 1730 | 2.273737e-13 | 1.718765e-16 |
| `arch_lm` | `arch_lm_test_series` | 12 | 4 | 48 | 2.939487e-9 | 2.540862e-13 |
| `business_day_grid` | `business_day_grid_series` | 1 | 0 | 0 | 0 | n/a |
| `calendar_features` | `calendar_features_series` | 5 | 4 | 7600 | 1.110223e-16 | 1.612489e-16 |
| `calendar_sine` | `calendar_sine_series` | 20 | 4 | 3808 | 1.110223e-16 | 1.408285e-16 |
| `concat_series` | `concat_series` | 4 | 0 | 1416 | 0 | 0 |
| `count_gaps_over_ms` | `count_gaps_over_ms` | 4 | 0 | 0 | 0 | n/a |
| `count_in_window` | `placeholder_count_in_window` | 4 | 0 | 0 | 0 | n/a |
| `deduplicate_series` | `deduplicate_series` | 28 | 4 | 1169 | 0 | 0 |
| `descriptive_stats` | `descriptive_stats_series` | 12 | 0 | 84 | 5.820766e-11 | 2.077154e-14 |
| `differenced` | `differenced_series` | 8 | 4 | 1845 | 1.421085e-14 | 2.176908e-16 |
| `dominant_fft` | `dominant_fft_series` | 4 | 0 | 12 | 8.940697e-8 | 1.116779e-15 |
| `dominant_windowed_fft` | `dominant_windowed_fft_series` | 8 | 0 | 40 | 7.450581e-9 | 1.786358e-15 |
| `downsample` | `downsample_series` | 11 | 4 | 41 | 1.136868e-13 | 3.510121e-16 |
| `egarch` | `egarch_volatility_series` | 2 | 8 | 595 | 2.755815e0 | 5.014702e-3 |
| `epoch_to_iso` | `epoch_ms_to_iso_timestamp` | 1 | 0 | 0 | 0 | n/a |
| `ewma` | `ewma_series` | 16 | 4 | 3776 | 2.273737e-13 | 8.299257e-16 |
| `ewma_std` | `ewma_std_series` | 8 | 0 | 1888 | 1.216804e-13 | 5.326952e-14 |
| `feature_selection` | `feature_selection_series` | 16 | 0 | 156 | 2.379128e-5 | 8.337431e-11 |
| `forecast_ar` | `ar_forecast_series` | 2 | 2 | 54 | 1.080025e-11 | 3.003057e-14 |
| `forecast_ar_direct` | `ar_direct_forecast_series` | 2 | 0 | 54 | 2.216893e-12 | 1.489696e-14 |
| `forecast_ar_exog` | `ar_exog_forecast_series` | 2 | 0 | 54 | 3.365130e-11 | 1.064898e-13 |
| `forecast_ar_options` | `ar_forecast_options_series` | 6 | 2 | 162 | 1.080025e-11 | 3.003057e-14 |
| `forecast_arima` | `arima_forecast_series` | 7 | 2 | 285 | 2.003036e1 | 7.656916e-2 |
| `forecast_backtest` | `forecast_backtest_series` | 16 | 2 | 78 | 1.523138e1 | 3.582975e-2 |
| `forecast_ets` | `ets_forecast_series` | 12 | 1 | 492 | 4.514661e0 | 9.883875e-2 |
| `forecast_holt` | `holt_forecast_series` | 2 | 0 | 54 | 7.799281e-7 | 1.199856e-8 |
| `forecast_holt_options` | `holt_forecast_options_series` | 3 | 2 | 81 | 4.975375e-7 | 1.183287e-8 |
| `forecast_holt_winters` | `holt_winters_forecast_series` | 4 | 0 | 108 | 1.418830e1 | 1.019497e-1 |
| `forecast_holt_winters_options` | `holt_winters_forecast_options_series` | 7 | 2 | 189 | 1.418830e1 | 1.063062e-1 |
| `forecast_seasonal_naive` | `seasonal_naive_forecast_series` | 2 | 2 | 54 | 1.776357e-15 | 5.311758e-16 |
| `forecast_seasonal_naive_options` | `seasonal_naive_forecast_options_series` | 4 | 0 | 108 | 5.684342e-14 | 1.260174e-15 |
| `forecast_ses` | `simple_exponential_smoothing_forecast_series` | 2 | 0 | 54 | 4.023314e-7 | 1.079529e-8 |
| `forecast_ses_options` | `simple_exponential_smoothing_forecast_options_series` | 3 | 0 | 81 | 8.996748e-3 | 5.315786e-3 |
| `forecast_theta` | `theta_forecast_series` | 4 | 4 | 108 | 3.284456e-3 | 7.924567e-5 |
| `forecast_uc` | `unobserved_components_forecast_series` | 14 | 3 | 570 | 1.210747e-1 | 1.491437e-3 |
| `garch` | `garch_volatility_series` | 2 | 8 | 269 | 1.592810e-1 | 3.996483e-4 |
| `gjr_garch` | `gjr_garch_volatility_series` | 2 | 8 | 271 | 3.985881e-1 | 4.220111e-4 |
| `granger` | `granger_causality_series` | 4 | 0 | 126 | 9.322321e-12 | 6.259861e-12 |
| `has_regular_grid` | `has_regular_grid_series` | 5 | 0 | 0 | 0 | n/a |
| `impute_series` | `impute_series` | 20 | 12 | 4720 | 0 | 0 |
| `infer_frequency` | `infer_frequency_series` | 4 | 1 | 0 | 0 | n/a |
| `interpolate_series` | `interpolate_series` | 20 | 12 | 4720 | 7.673862e-13 | 7.362830e-15 |
| `iso_to_epoch_ms` | `iso_timestamp_to_epoch_ms` | 1 | 1 | 0 | 0 | n/a |
| `johansen` | `johansen_cointegration_series` | 4 | 1 | 144 | 2.948752e-12 | 9.078489e-14 |
| `kpss` | `kpss_test_series` | 16 | 0 | 96 | 5.160317e-13 | 4.346775e-13 |
| `lag_features` | `lag_features_series` | 4 | 4 | 10410 | 0 | 0 |
| `lag_lead_features` | `lag_lead_features_series` | 4 | 4 | 2772 | 0 | 0 |
| `largest_gap_ms` | `largest_gap_ms` | 4 | 0 | 0 | 0 | n/a |
| `lomb_scargle` | `lomb_scargle_series` | 15 | 0 | 240 | 9.895302e-10 | 1.215051e-13 |
| `mean` | `placeholder_mean` | 4 | 0 | 4 | 1.136868e-13 | 7.140831e-16 |
| `merge_series` | `merge_series` | 12 | 4 | 1500 | 2.273737e-13 | 1.711687e-16 |
| `mstl` | `mstl_decompose_series` | 12 | 0 | 10384 | 1.205080e-11 | 2.422475e-9 |
| `multi_feature_selection` | `multi_series_feature_selection_series` | 5 | 0 | 10 | 1.429967e-13 | 1.018285e-12 |
| `one_hot_encode` | `one_hot_encode_series` | 4 | 0 | 8335 | 0 | 0 |
| `pacf` | `partial_autocorrelation_series` | 16 | 0 | 201 | 2.776807e-13 | 1.699088e-11 |
| `pp` | `phillips_perron_series` | 24 | 0 | 168 | 3.646505e-11 | 7.184854e-12 |
| `resample_inferred` | `resample_onto_inferred_grid_series` | 2 | 0 | 16 | 0 | 0 |
| `residual_diagnostics` | `residual_diagnostics_series` | 2 | 2 | 24 | 2.664535e-15 | 3.305556e-15 |
| `rfe` | `rfe_series` | 12 | 0 | 0 | 0 | n/a |
| `rolling_features` | `rolling_features_series` | 4 | 0 | 6608 | 1.705303e-13 | 3.283865e-13 |
| `rolling_features_selected` | `rolling_features_selected_series` | 4 | 4 | 2832 | 1.705303e-13 | 1.516243e-13 |
| `rolling_features_window` | `rolling_features_window_series` | 8 | 0 | 13076 | 6.226963e-14 | 2.955021e-9 |
| `rolling_features_window_selected` | `rolling_features_window_selected_series` | 4 | 0 | 2820 | 5.684342e-14 | 2.410196e-13 |
| `rolling_mean` | `rolling_mean_series` | 4 | 0 | 944 | 1.705303e-13 | 4.802497e-16 |
| `rolling_mean_window` | `rolling_mean_window_series` | 24 | 4 | 5600 | 5.684342e-14 | 1.945626e-16 |
| `rolling_std` | `rolling_std_series` | 4 | 0 | 944 | 1.421085e-14 | 4.824684e-16 |
| `rolling_std_window` | `rolling_std_window_series` | 12 | 0 | 2792 | 1.421085e-14 | 4.634402e-16 |
| `scale_matrix` | `scale_matrix_series` | 8 | 4 | 3744 | 2.398082e-14 | 1.880685e-11 |
| `seasonal_decompose` | `seasonal_decompose_series` | 25 | 5 | 17645 | 5.115908e-13 | 1.072109e-11 |
| `sort_series` | `sort_series` | 8 | 0 | 1888 | 0 | 0 |
| `spectrogram` | `spectrogram_series` | 4 | 4 | 1156 | 2.182787e-11 | 1.496099e-12 |
| `stl` | `stl_decompose_series` | 12 | 0 | 8496 | 2.256684e-11 | 4.940954e-9 |
| `summary` | `placeholder_summary` | 4 | 0 | 12 | 1.136868e-13 | 7.140831e-16 |
| `upsample_linear` | `upsample_series_linear` | 4 | 8 | 396 | 1.136868e-13 | 2.389027e-16 |
| `upsample_series` | `upsample_series` | 20 | 8 | 1210 | 9.947598e-14 | 2.317277e-14 |
| `var_fit` | `var_fit_series` | 2 | 1 | 272 | 6.439294e-15 | 2.085447e-12 |
| `var_forecast` | `var_forecast_series` | 2 | 0 | 20 | 4.440892e-15 | 2.261122e-15 |
| `var_irf_fevd` | `var_irf_fevd_series` | 2 | 0 | 72 | 1.984524e-15 | 3.257968e-14 |
| `var_select_order` | `var_select_order_series` | 2 | 0 | 36 | 7.216450e-16 | 5.871743e-14 |
| `varmax_fit` | `varmax_fit_series` | 7 | 2 | 248 | 7.515566e-2 | 3.480317e-1 |
| `varmax_forecast` | `varmax_forecast_series` | 4 | 0 | 80 | 1.155707e-2 | 9.664165e-3 |
| `vecm_fit` | `vecm_fit_series` | 14 | 3 | 427 | 6.217249e-14 | 1.001220e1 |
| `vecm_forecast` | `vecm_forecast_series` | 4 | 0 | 60 | 2.309264e-14 | 3.588599e-15 |
| `welch_psd` | `welch_psd_series` | 8 | 4 | 128 | 5.456968e-12 | 8.305015e-14 |
| `za` | `zivot_andrews_test_series` | 31 | 0 | 155 | 2.216900e-9 | 3.490118e-10 |
| `zoned_to_epoch_ms` | `zoned_timestamp_to_epoch_ms` | 1 | 1 | 0 | 0 | n/a |

## Regeneration

```sh
cargo test --locked generate_parity_report -- --ignored --nocapture
git diff docs/parity-report.json docs/parity-report.md   # review
```

Regeneration is deterministic for a given fixture set and
implementation (operations sorted by name, no timestamps). Commit
the regenerated pair together with any code/fixture change that
moves the numbers; `cargo test --locked` (the local pre-commit
`cargo-test` hook) fails while the committed report is stale.
