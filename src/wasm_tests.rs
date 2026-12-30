use std::fmt;
use wasm_bindgen_test::wasm_bindgen_test;

use super::*;
use crate::error::*;
use crate::features::*;
#[allow(unused_imports)]
use crate::forecast::*;
use crate::resampling::*;
use crate::stats::*;

#[wasm_bindgen_test]
fn crate_version_is_exposed_to_wasm() {
    assert_eq!(crate_version(), env!("CARGO_PKG_VERSION"));
}

#[wasm_bindgen_test]
fn placeholder_summary_end_to_end() {
    let timestamps = [1_700_000_000_000_i64, 1_700_000_001_000, 1_700_000_002_000];
    let values = [1.0, 2.0, 3.0];
    let summary = placeholder_summary(&timestamps, &values, "summary")
        .unwrap_or_else(|err| panic!("expected Ok summary, got {err:?}"));
    assert_eq!(
        summary,
        "count=3;start_ms=1700000000000;end_ms=1700000002000;\
         mean=2.000000;min=1.000000;max=3.000000"
    );
    let mean = placeholder_summary(&timestamps, &values, "mean")
        .unwrap_or_else(|err| panic!("expected Ok mean, got {err:?}"));
    assert_eq!(mean, "mean=2.000000");
    let default = placeholder_summary(&timestamps, &values, "")
        .unwrap_or_else(|err| panic!("expected Ok default, got {err:?}"));
    assert_eq!(default, summary);
}

#[wasm_bindgen_test]
fn placeholder_summary_errors_are_returned_not_thrown_panics() {
    // Each failure must come back as Err(JsValue), so a JS caller can
    // catch it and keep running (verified in the Node example).
    for (timestamps, values, options) in [
        (&[][..], &[1.0][..], "summary"),
        (&[1_i64, 2][..], &[1.0][..], "summary"),
        (&[1_i64, 1][..], &[1.0, 2.0][..], "summary"),
        (&[1_i64, 2][..], &[1.0, f64::NAN][..], "summary"),
        (&[1_i64, 2][..], &[1.0, 2.0][..], "median"),
    ] {
        let error = placeholder_summary(timestamps, values, options).unwrap_err();
        assert!(error.as_string().is_some(), "error should be a message");
    }
}

#[wasm_bindgen_test]
fn boundary_errors_carry_stable_codes() {
    // The thrown JS value is `[CODE] <message>`: the code is the
    // stable branchable prefix, the prose follows verbatim.
    let empty = placeholder_summary(&[], &[], "summary")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert_eq!(
        empty,
        "[EMPTY_INPUT] empty input: at least one sample is required"
    );
    let duplicate = rolling_mean_series(&[1_000, 1_000], &[1.0, 2.0], 1_000)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        duplicate.starts_with("[DUPLICATE_TIMESTAMP] duplicate timestamp 1000"),
        "unexpected duplicate-timestamp error: {duplicate}"
    );
    let constant = descriptive_stats_series(&[0, 1_000, 2_000], &[5.0, 5.0, 5.0], 0, false)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        constant.starts_with("[ZERO_VARIANCE] zero variance"),
        "unexpected zero-variance error: {constant}"
    );
}

#[wasm_bindgen_test]
fn placeholder_mean_accepts_owned_vec() {
    assert_eq!(placeholder_mean(vec![1.0, 2.0, 3.0, 4.0]), Ok(2.5));
    assert!(placeholder_mean(Vec::new()).is_err());
    assert!(placeholder_mean(vec![f64::INFINITY]).is_err());
}

#[wasm_bindgen_test]
fn placeholder_count_in_window_is_half_open() {
    let timestamps = [0_i64, 1_000, 2_000, 3_000];
    assert_eq!(
        placeholder_count_in_window(&timestamps, 1_000, 3_000),
        Ok(2)
    );
    assert!(placeholder_count_in_window(&timestamps, 3_000, 3_000).is_err());
    assert!(placeholder_count_in_window(&[], 0, 1).is_err());
}

#[wasm_bindgen_test]
fn data_contract_exports_end_to_end() {
    let timestamps = [0_i64, 1_000, 2_000, 10_000];
    let values = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(largest_gap_ms(&timestamps), Ok(8_000));
    assert_eq!(count_gaps_over_ms(&timestamps, 1_000), Ok(1));
    assert_eq!(
        rolling_mean_series(&timestamps, &values, 2_000),
        Ok(vec![1.0, 1.5, 2.5, 4.0])
    );
    // Buckets [0,1000), [1000,2000), [2000,3000) over the dense part.
    assert_eq!(
        downsample_series(&timestamps, &values, 0, 3_000, 1_000, "mean"),
        Ok(vec![1.0, 2.0, 3.0])
    );
    // Explicit interpolation between the first two samples only.
    assert_eq!(
        upsample_series_linear(&[0, 2_000], &[0.0, 4.0], 0, 2_001, 1_000, 2_000),
        Ok(vec![0.0, 2.0, 4.0])
    );
}

#[wasm_bindgen_test]
fn data_contract_errors_are_returned_not_panics() {
    let timestamps = [0_i64, 1_000, 3_000];
    let values = [1.0, 2.0, 4.0];
    for error in [
        largest_gap_ms(&[]).unwrap_err(),
        largest_gap_ms(&[1, 1]).unwrap_err(),
        count_gaps_over_ms(&timestamps, -1).unwrap_err(),
        rolling_mean_series(&timestamps, &values, 0).unwrap_err(),
        // Empty bucket [1000, 2000) is inside this range? No:
        // samples at 1000 fill it; use a range with an empty bucket.
        downsample_series(&[0, 3_000], &[1.0, 4.0], 0, 4_000, 1_000, "mean").unwrap_err(),
        downsample_series(&timestamps, &values, 0, 3_000, 1_000, "").unwrap_err(),
        downsample_series(&timestamps, &values, 0, 3_000, 0, "mean").unwrap_err(),
        // Extrapolation before the first sample.
        upsample_series_linear(&timestamps, &values, -1_000, 1_000, 500, 5_000).unwrap_err(),
        // Bridging the 2000 ms gap with max_gap_ms = 1000.
        upsample_series_linear(&timestamps, &values, 1_000, 3_001, 1_000, 1_000).unwrap_err(),
    ] {
        assert!(error.as_string().is_some(), "error should be a message");
    }
}

#[wasm_bindgen_test]
fn missing_data_exports_end_to_end_in_wasm() {
    let timestamps = [0_i64, 1_000, 2_000, 3_000];
    let values = [1.0, f64::NAN, f64::NAN, 4.0];
    // The strict exports still error on NaN (unchanged default).
    assert!(rolling_mean_series(&timestamps, &values, 2_000).is_err());
    assert_eq!(
        impute_series(&timestamps, &values, "forward_fill"),
        Ok(vec![1.0, 1.0, 1.0, 4.0])
    );
    assert_eq!(
        impute_series(&timestamps, &values, "back_fill"),
        Ok(vec![1.0, 4.0, 4.0, 4.0])
    );
    assert_eq!(
        impute_series(&timestamps, &values, "zero_fill"),
        Ok(vec![1.0, 0.0, 0.0, 4.0])
    );
    assert_eq!(
        interpolate_series(&timestamps, &values, "linear", 3_000),
        Ok(vec![1.0, 2.0, 3.0, 4.0])
    );
    assert_eq!(
        interpolate_series(&timestamps, &values, "previous", 3_000),
        Ok(vec![1.0, 1.0, 1.0, 4.0])
    );
    assert_eq!(
        upsample_series(&[0, 2_000], &[0.0, 4.0], 0, 2_001, 1_000, 2_000, "next"),
        Ok(vec![0.0, 4.0, 4.0])
    );
    let cubic = upsample_series(
        &[0, 1_000, 2_000, 3_000],
        &[0.0, 1.0, 4.0, 9.0],
        0,
        3_001,
        500,
        3_000,
        "cubic_spline",
    )
    .unwrap_or_else(|err| panic!("cubic upsample failed: {err:?}"));
    assert!(
        (cubic[1] - 0.25).abs() < 1e-9,
        "cubic midpoint: {}",
        cubic[1]
    );
    assert!(
        (cubic[3] - 2.25).abs() < 1e-9,
        "cubic midpoint: {}",
        cubic[3]
    );
}

#[wasm_bindgen_test]
fn missing_data_errors_carry_stable_codes_in_wasm() {
    let unresolved = impute_series(&[0, 1_000], &[f64::NAN, 2.0], "forward_fill")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        unresolved.starts_with("[UNRESOLVED_MISSING] "),
        "{unresolved}"
    );
    let all_missing = interpolate_series(&[0, 1_000], &[f64::NAN, f64::NAN], "linear", 1_000)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(all_missing.starts_with("[ALL_MISSING] "), "{all_missing}");
    // Shared §3 precedence (§10.6): scalar/kind errors precede
    // `ALL_MISSING` in every §10.6 export, and `ALL_MISSING`
    // precedes the `TOO_MANY_POINTS` grid budget in `upsample_series`.
    let kind_first = interpolate_series(&[0, 1_000], &[f64::NAN, f64::NAN], "polynomial", 1_000)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        kind_first.starts_with("[UNKNOWN_INTERPOLATION_KIND] "),
        "{kind_first}"
    );
    let gap_first = interpolate_series(&[0, 1_000], &[f64::NAN, f64::NAN], "linear", -1)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(gap_first.starts_with("[INVALID_MAX_GAP] "), "{gap_first}");
    let method_first = impute_series(&[0, 1_000], &[f64::NAN, f64::NAN], "ffill")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        method_first.starts_with("[UNKNOWN_IMPUTE_METHOD] "),
        "{method_first}"
    );
    let window_first =
        upsample_series(&[0, 1_000], &[f64::NAN, f64::NAN], 0, 0, 1_000, 0, "linear")
            .unwrap_err()
            .as_string()
            .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        window_first.starts_with("[INVALID_WINDOW] "),
        "{window_first}"
    );
    let budget_after = upsample_series(
        &[0, 1_000],
        &[f64::NAN, f64::NAN],
        0,
        2_000_000,
        1,
        0,
        "linear",
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(budget_after.starts_with("[ALL_MISSING] "), "{budget_after}");
    let method = impute_series(&[0], &[1.0], "ffill")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(method.starts_with("[UNKNOWN_IMPUTE_METHOD] "), "{method}");
    let kind = upsample_series(
        &[0, 1_000],
        &[1.0, 2.0],
        0,
        1_001,
        1_000,
        1_000,
        "quadratic",
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(kind.starts_with("[UNKNOWN_INTERPOLATION_KIND] "), "{kind}");
    let gap = interpolate_series(&[0, 1_000, 2_000], &[0.0, f64::NAN, 2.0], "linear", 1_000)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(gap.starts_with("[GAP_TOO_LARGE] "), "{gap}");
}

#[wasm_bindgen_test]
fn analytics_exports_end_to_end() {
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    // [count, sum, min, max, mean, std, skew, kurtosis_excess];
    // for 1..=10 skew is 0 by symmetry.
    let stats = descriptive_stats_series(&timestamps, &values, 0, false)
        .unwrap_or_else(|err| panic!("descriptive stats failed: {err:?}"));
    assert_eq!(&stats[..5], &[10.0, 55.0, 1.0, 10.0, 5.5]);
    assert!(stats[5].is_finite() && stats[6].abs() < 1e-12 && stats[7].is_finite());
    assert_eq!(
        rolling_std_series(&timestamps[..4], &values[..4], 2_000),
        Ok(vec![0.0, 0.5, 0.5, 0.5])
    );
    let acf = autocorrelation_series(&timestamps, &values, 2, false, false, 0.0, true)
        .unwrap_or_else(|err| panic!("acf failed: {err:?}"));
    assert_eq!(acf[0], 1.0);
    assert!((acf[1] - 0.7).abs() < 1e-12);
    let pacf = partial_autocorrelation_series(&timestamps, &values, 1, "ywadjusted", 0.0)
        .unwrap_or_else(|err| panic!("pacf failed: {err:?}"));
    assert!((pacf[1] - 0.777_777_777_777_777_8).abs() < 1e-12);
    // Explicit option variants at the boundary: sample/bias-free
    // moments, adjusted/FFT ACF with Bartlett bands, and the PACF
    // "ld"/"ols" methods with bands (flat length triples).
    let sample_stats = descriptive_stats_series(&timestamps, &values, 1, true)
        .unwrap_or_else(|err| panic!("sample stats failed: {err:?}"));
    assert!((sample_stats[5] - 3.027_650_354_097_491_7).abs() < 1e-12);
    assert!(sample_stats[6].abs() < 1e-12 && (sample_stats[7] + 1.2).abs() < 1e-12);
    let acf_banded = autocorrelation_series(&timestamps, &values, 2, true, true, 0.05, true)
        .unwrap_or_else(|err| panic!("acf banded failed: {err:?}"));
    assert_eq!(acf_banded.len(), 9);
    assert_eq!(acf_banded[0], 1.0);
    assert_eq!(acf_banded[3], 1.0);
    assert_eq!(acf_banded[6], 1.0);
    assert!((acf_banded[1] - 0.777_777_777_777_777_8).abs() < 1e-12);
    let pacf_ols = partial_autocorrelation_series(
        &timestamps[..8],
        &[2.0, 8.0, 0.0, 4.0, 1.0, 9.0, 9.0, 0.0],
        2,
        "ols",
        0.05,
    )
    .unwrap_or_else(|err| panic!("pacf ols failed: {err:?}"));
    assert_eq!(pacf_ols.len(), 9);
    assert!((pacf_ols[1] + 0.395_312_5).abs() < 1e-12);
    let pacf_ld = partial_autocorrelation_series(&timestamps, &values, 2, "ld", 0.0)
        .unwrap_or_else(|err| panic!("pacf ld failed: {err:?}"));
    assert!((pacf_ld[1] - 0.777_777_777_777_777_8).abs() < 1e-12);
    // (1..=10 is an arithmetic progression: a perfect ADF fit, so
    // use a zig-zag series here instead.)
    let adf_values = [2.0, 3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0];
    let adf = augmented_dickey_fuller_series(&timestamps, &adf_values, 0, "c", "", &[], 0)
        .unwrap_or_else(|err| panic!("adf failed: {err:?}"));
    assert_eq!(adf.len(), 6);
    assert_eq!(adf[5], 0.0); // used_lag = explicit max_lag
    assert!(adf.iter().all(|v| v.is_finite()));
    assert!(adf[1] >= 0.0 && adf[1] <= 1.0, "p-value in [0, 1]");
    // Autolag search + KPSS stationarity test over the same series.
    let adf_auto = augmented_dickey_fuller_series(&timestamps, &adf_values, 0, "c", "AIC", &[], 0)
        .unwrap_or_else(|err| panic!("adf autolag failed: {err:?}"));
    assert_eq!(adf_auto.len(), 6);
    assert!(adf_auto.iter().all(|v| v.is_finite()));
    let kpss = kpss_test_series(&timestamps, &adf_values, "c", "", 0)
        .unwrap_or_else(|err| panic!("kpss failed: {err:?}"));
    assert_eq!(kpss.len(), 7);
    assert!(kpss.iter().all(|v| v.is_finite()));
    assert!(
        kpss[1] >= 0.01 && kpss[1] <= 0.1,
        "kpss p-value in table range"
    );
    // Phillips-Perron unit-root test over the same series: seven flat
    // outputs, a resolved lag, and a p-value in [0, 1].
    let pp = phillips_perron_series(&timestamps, &adf_values, "c", "", 0)
        .unwrap_or_else(|err| panic!("pp failed: {err:?}"));
    assert_eq!(pp.len(), 7);
    assert!(pp.iter().all(|v| v.is_finite()));
    assert!(pp[1] >= 0.0 && pp[1] <= 1.0, "pp p-value in [0, 1]");
    assert_eq!(pp[2], pp[2].trunc(), "pp lags is an integer");
    let pp_explicit = phillips_perron_series(&timestamps, &adf_values, "ct", "explicit", 2)
        .unwrap_or_else(|err| panic!("pp explicit failed: {err:?}"));
    assert_eq!(pp_explicit[2], 2.0);
    // ARCH-LM and GARCH(1,1): flat layouts with finite values and a
    // stationary fitted persistence.
    let heteroskedastic: Vec<f64> = (0..80)
        .map(|t| ((t * 13) % 23) as f64 - 11.0 + if t % 2 == 0 { 3.0 } else { -4.0 })
        .collect();
    let hetero_timestamps: Vec<i64> = (0..80).map(|i| i * 1_000).collect();
    let arch = arch_lm_test_series(&hetero_timestamps, &heteroskedastic, 3)
        .unwrap_or_else(|err| panic!("arch lm failed: {err:?}"));
    assert_eq!(arch.len(), 5);
    assert_eq!(arch[4], 3.0);
    assert!(arch.iter().all(|v| v.is_finite()));
    let garch = garch_volatility_series(&hetero_timestamps, &heteroskedastic, 5)
        .unwrap_or_else(|err| panic!("garch failed: {err:?}"));
    assert_eq!(garch.len(), 8 + 80 + 5);
    assert!(garch.iter().all(|v| v.is_finite()));
    assert!(garch[4] > 0.0 && garch[4] < 1.0, "persistence in (0, 1)");
    // GJR-GARCH(1,1): same smoke shape with the asymmetric gamma.
    let gjr = gjr_garch_volatility_series(&hetero_timestamps, &heteroskedastic, 5)
        .unwrap_or_else(|err| panic!("gjr garch failed: {err:?}"));
    assert_eq!(gjr.len(), 9 + 80 + 5);
    assert!(gjr.iter().all(|v| v.is_finite()));
    assert!(gjr[5] > 0.0 && gjr[5] < 1.0, "gjr persistence in (0, 1)");
    // EGARCH(1,1): log-variance form with persistence beta.
    let egarch = egarch_volatility_series(&hetero_timestamps, &heteroskedastic, 5)
        .unwrap_or_else(|err| panic!("egarch failed: {err:?}"));
    assert_eq!(egarch.len(), 9 + 80 + 5);
    assert!(egarch.iter().all(|v| v.is_finite()));
    assert!(
        egarch[5] > 0.0 && egarch[5] < 1.0,
        "egarch persistence in (0, 1)"
    );
    // Zivot-Andrews structural-break unit root: seven flat outputs
    // (statistic, p, three critical values, lag, break index), a
    // p-value in [0, 1], and integer lag/break positions.
    let za = zivot_andrews_test_series(&hetero_timestamps, &heteroskedastic, 2, "c", "AIC", 0.15)
        .unwrap_or_else(|err| panic!("za failed: {err:?}"));
    assert_eq!(za.len(), 7);
    assert!(za.iter().all(|v| v.is_finite()));
    assert!(za[1] >= 0.0 && za[1] <= 1.0, "za p-value in [0, 1]");
    assert_eq!(za[5], za[5].trunc(), "za lag is an integer");
    assert_eq!(za[6], za[6].trunc(), "za break index is an integer");
    // Flat layout: [seasonal (16), trend (12), resid (12)].
    let seasonal_values = [
        12.0, 15.0, 14.0, 18.0, 13.0, 16.0, 15.0, 19.0, 14.0, 17.0, 16.0, 20.0, 15.0, 18.0, 17.0,
        21.0,
    ];
    let seasonal_timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    let decomposed = seasonal_decompose_series(
        &seasonal_timestamps,
        &seasonal_values,
        4,
        "additive",
        true,
        "0",
        "UTC",
    )
    .unwrap_or_else(|err| panic!("seasonal decompose failed: {err:?}"));
    assert_eq!(decomposed.len(), 16 + 12 + 12);
    assert_eq!(decomposed[16], 14.875);
    assert!(decomposed.iter().all(|v| v.is_finite()));
    // One-sided filter + trend extrapolation: full-length trend/resid.
    let decomposed_opts = seasonal_decompose_series(
        &seasonal_timestamps,
        &seasonal_values,
        4,
        "additive",
        false,
        "period",
        "UTC",
    )
    .unwrap_or_else(|err| panic!("seasonal options failed: {err:?}"));
    assert_eq!(decomposed_opts.len(), 16 + 16 + 16);
    assert!(decomposed_opts.iter().all(|v| v.is_finite()));
    // STL: full-length [seasonal (n), trend (n), resid (n)], zero
    // sentinels for the statsmodels defaults, additive identity.
    let stl = stl_decompose_series(
        &seasonal_timestamps,
        &seasonal_values,
        4,
        0,
        0,
        0,
        false,
        0,
        0,
    )
    .unwrap_or_else(|err| panic!("stl failed: {err:?}"));
    assert_eq!(stl.len(), 3 * 16);
    assert!(stl.iter().all(|v| v.is_finite()));
    for (index, &value) in seasonal_values.iter().enumerate() {
        assert!((value - (stl[index] + stl[16 + index] + stl[32 + index])).abs() < 1e-8);
    }
    let stl_robust = stl_decompose_series(
        &seasonal_timestamps,
        &seasonal_values,
        4,
        0,
        0,
        0,
        true,
        0,
        0,
    )
    .unwrap_or_else(|err| panic!("stl robust failed: {err:?}"));
    assert_eq!(stl_robust.len(), 3 * 16);
    assert!(stl_robust.iter().all(|v| v.is_finite()));
    // MSTL: flat [trend (n), seasonal_1 (n), seasonal_2 (n), resid (n)],
    // additive identity, statsmodels defaults.
    let mstl = mstl_decompose_series(
        &seasonal_timestamps,
        &seasonal_values,
        &[4, 7],
        &[],
        0,
        0,
        0,
        0,
        0,
    )
    .unwrap_or_else(|err| panic!("mstl failed: {err:?}"));
    assert_eq!(mstl.len(), 4 * 16);
    assert!(mstl.iter().all(|v| v.is_finite()));
    for (index, &value) in seasonal_values.iter().enumerate() {
        let reconstructed = mstl[index] + mstl[16 + index] + mstl[32 + index] + mstl[48 + index];
        assert!((value - reconstructed).abs() < 1e-8);
    }
    // Granger causality: flat per-lag blocks of
    // [lag, ssr_f, ssr_f_p, ssr_chi2, ssr_chi2_p, lr, lr_p,
    // params_f, params_f_p] (statsmodels grangercausalitytests).
    let granger_y: Vec<f64> = (0..24)
        .map(|t| ((t * 7) % 11) as f64 + 0.1 * t as f64)
        .collect();
    let granger_x: Vec<f64> = (0..24)
        .map(|t| ((t * 5) % 9) as f64 - 0.05 * t as f64)
        .collect();
    let granger_timestamps: Vec<i64> = (0..24).map(|i| i * 1_000).collect();
    let granger = granger_causality_series(&granger_timestamps, &granger_y, &granger_x, 2)
        .unwrap_or_else(|err| panic!("granger failed: {err:?}"));
    assert_eq!(granger.len(), 2 * 9);
    assert_eq!(granger[0], 1.0);
    assert_eq!(granger[9], 2.0);
    assert!(granger.iter().all(|v| v.is_finite()));
    for block in granger.as_chunks::<9>().0 {
        for p_value in [block[2], block[4], block[6], block[8]] {
            assert!((0.0..=1.0).contains(&p_value), "p-value {p_value}");
        }
    }
}

#[wasm_bindgen_test]
fn analytics_errors_are_returned_not_panics() {
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    let constant = [5.0_f64; 10];
    for error in [
        descriptive_stats_series(&timestamps, &constant, 0, false).unwrap_err(),
        rolling_std_series(&timestamps, &values, 0).unwrap_err(),
        autocorrelation_series(&timestamps, &values, 10, false, false, 0.0, true).unwrap_err(),
        autocorrelation_series(&timestamps, &constant, 1, false, false, 0.0, true).unwrap_err(),
        partial_autocorrelation_series(&timestamps, &values, 6, "ywadjusted", 0.0).unwrap_err(),
        augmented_dickey_fuller_series(&timestamps, &values, 0, "C", "", &[], 0).unwrap_err(),
        augmented_dickey_fuller_series(&timestamps, &values, 4, "c", "", &[], 0).unwrap_err(),
        // Phillips-Perron: unknown regression/lags mode, oversized
        // explicit lag, and a constant series.
        phillips_perron_series(&timestamps, &values, "n", "", 0).unwrap_err(),
        phillips_perron_series(&timestamps, &values, "c", "fixed", 0).unwrap_err(),
        phillips_perron_series(&timestamps, &values, "c", "explicit", 10).unwrap_err(),
        phillips_perron_series(&timestamps, &constant, "c", "", 0).unwrap_err(),
        // Zivot-Andrews: unknown surface/autolag, out-of-range trim, and
        // an oversized lag.
        zivot_andrews_test_series(&timestamps, &values, 1, "n", "", 0.15).unwrap_err(),
        zivot_andrews_test_series(&timestamps, &values, 1, "c", "aic", 0.15).unwrap_err(),
        zivot_andrews_test_series(&timestamps, &values, 1, "c", "", 0.5).unwrap_err(),
        zivot_andrews_test_series(&timestamps, &values, 50, "c", "", 0.15).unwrap_err(),
        // ARCH-LM oversized lag and GARCH constant/horizon errors.
        arch_lm_test_series(&timestamps, &values, 10).unwrap_err(),
        garch_volatility_series(&timestamps, &constant, 1).unwrap_err(),
        garch_volatility_series(&timestamps, &values, 0).unwrap_err(),
        gjr_garch_volatility_series(&timestamps, &constant, 1).unwrap_err(),
        gjr_garch_volatility_series(&timestamps, &values, 0).unwrap_err(),
        egarch_volatility_series(&timestamps, &constant, 1).unwrap_err(),
        egarch_volatility_series(&timestamps, &values, 0).unwrap_err(),
        seasonal_decompose_series(&timestamps, &values, 6, "additive", true, "0", "UTC")
            .unwrap_err(),
        seasonal_decompose_series(&timestamps, &values, 2, "geometric", true, "0", "UTC")
            .unwrap_err(),
        // Granger: length mismatch, zero/oversized lag, constant inputs.
        granger_causality_series(&timestamps, &values, &values[..9], 1).unwrap_err(),
        granger_causality_series(&timestamps, &values, &values, 0).unwrap_err(),
        granger_causality_series(&timestamps, &values, &values, 4).unwrap_err(),
        granger_causality_series(&timestamps, &constant, &values, 1).unwrap_err(),
        granger_causality_series(&timestamps, &values, &constant, 1).unwrap_err(),
        // STL: too-short series, invalid period and window domains.
        stl_decompose_series(&timestamps, &values, 6, 0, 0, 0, false, 0, 0).unwrap_err(),
        stl_decompose_series(&timestamps, &values, 1, 0, 0, 0, false, 0, 0).unwrap_err(),
        stl_decompose_series(&timestamps, &values, 2, 8, 0, 0, false, 0, 0).unwrap_err(),
        // At period 4, trend/low-pass 3 is not greater than the period.
        stl_decompose_series(&timestamps, &values, 4, 0, 3, 0, false, 0, 0).unwrap_err(),
        stl_decompose_series(&timestamps, &values, 4, 0, 0, 3, false, 0, 0).unwrap_err(),
        // MSTL: no periods, period 1, unsorted/duplicate periods,
        // too-long max period for n, window-count mismatch and
        // out-of-domain windows.
        mstl_decompose_series(&timestamps, &values, &[], &[], 0, 0, 0, 0, 0).unwrap_err(),
        mstl_decompose_series(&timestamps, &values, &[1], &[], 0, 0, 0, 0, 0).unwrap_err(),
        mstl_decompose_series(&timestamps, &values, &[4, 2], &[], 0, 0, 0, 0, 0).unwrap_err(),
        mstl_decompose_series(&timestamps, &values, &[2, 2], &[], 0, 0, 0, 0, 0).unwrap_err(),
        mstl_decompose_series(&timestamps, &values, &[2, 6], &[], 0, 0, 0, 0, 0).unwrap_err(),
        mstl_decompose_series(&timestamps, &values, &[2, 3], &[7], 0, 0, 0, 0, 0).unwrap_err(),
        mstl_decompose_series(&timestamps, &values, &[2, 3], &[8, 7], 0, 0, 0, 0, 0).unwrap_err(),
        mstl_decompose_series(&timestamps, &values, &[2, 3], &[], 2, 2, 0, 0, 0).unwrap_err(),
    ] {
        assert!(error.as_string().is_some(), "error should be a message");
    }
    // STL rejects non-finite values before any smoother runs, and
    // rejects over-budget LOESS work before allocating its workspace.
    let mut with_nan = values.clone();
    with_nan[4] = f64::NAN;
    assert!(stl_decompose_series(&timestamps, &with_nan, 2, 0, 0, 0, false, 0, 0).is_err());
    let long_timestamps: Vec<i64> = (0..10_000).map(|i| i * 1_000).collect();
    let long_values: Vec<f64> = (0..10_000).map(|i| (i % 13) as f64).collect();
    assert!(stl_decompose_series(
        &long_timestamps,
        &long_values,
        5_000,
        5_001,
        5_001,
        5_001,
        true,
        0,
        0
    )
    .is_err());
    assert!(mstl_decompose_series(&timestamps, &with_nan, &[2], &[], 0, 0, 0, 0, 0).is_err());
    assert!(mstl_decompose_series(
        &long_timestamps,
        &long_values,
        &[4_000, 4_500],
        &[5_001, 5_001],
        5_001,
        5_001,
        0,
        0,
        0
    )
    .is_err());
    // Multiplicative decomposition of a zero-containing series
    // must error (the constant series above is positive, so it is
    // not used for this check).
    let mut with_zero = values.clone();
    with_zero[3] = 0.0;
    assert!(seasonal_decompose_series(
        &timestamps,
        &with_zero,
        2,
        "multiplicative",
        true,
        "0",
        "UTC"
    )
    .is_err());
    assert_eq!(
        autocorrelation_series(&timestamps, &values, 0, false, false, 0.0, true),
        Ok(vec![1.0])
    );
}

#[wasm_bindgen_test]
fn feature_exports_end_to_end() {
    let timestamps = [0_i64, 1_000, 2_000, 3_000];
    let values = [10.0, 20.0, 30.0, 40.0];
    assert_eq!(
        lag_features_series(&timestamps, &values, 2),
        Ok(vec![20.0, 10.0, 30.0, 20.0])
    );
    assert_eq!(
        differenced_series(&timestamps, &values, 1),
        Ok(vec![10.0, 10.0, 10.0])
    );
    // First rolling row is its anchor alone: [x, 0, x, x, x, 0, 0].
    let rolling = rolling_features_series(&timestamps, &values, 2_000)
        .unwrap_or_else(|err| panic!("rolling features failed: {err:?}"));
    assert_eq!(rolling.len(), 28);
    assert_eq!(&rolling[..7], &[10.0, 0.0, 10.0, 10.0, 10.0, 0.0, 0.0]);
    // Period-4 cosine: [period, power, bin, frequency] = [4, 64, 4, 0.25].
    let cos_ts: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    let mut cosine = Vec::with_capacity(16);
    for _ in 0..4 {
        cosine.extend([1.0, 0.0, -1.0, 0.0]);
    }
    let dominant = dominant_fft_series(&cos_ts, &cosine)
        .unwrap_or_else(|err| panic!("dominant fft failed: {err:?}"));
    assert_eq!(dominant[0], 4.0);
    assert!((dominant[1] - 64.0).abs() < 1e-9);
    assert_eq!(dominant[2], 4.0);
    assert_eq!(dominant[3], 0.25);
    // Selection: [scores (3), ranking (3)] flat layout.
    let features = [
        1.1, 6.2, 2.0, 2.0, 4.9, 5.0, 2.9, 4.1, 1.0, 4.2, 2.8, 6.0, 4.8, 2.1, 3.0, 6.1, 0.9, 4.0,
    ];
    let target = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let selection =
        feature_selection_series(&features, &target, 3, "pearson", None, None, None, None)
            .unwrap_or_else(|err| panic!("feature selection failed: {err:?}"));
    assert_eq!(selection.len(), 6);
    assert!((selection[0] - 0.996_902_831_533_563_5).abs() < 1e-12);
    assert_eq!(&selection[3..], &[1.0, 0.0, 2.0]);
}

#[wasm_bindgen_test]
fn rfe_export_end_to_end_in_wasm() {
    let features = [
        1.1, 6.2, 2.0, 2.0, 4.9, 5.0, 2.9, 4.1, 1.0, 4.2, 2.8, 6.0, 4.8, 2.1, 3.0, 6.1, 0.9, 4.0,
    ];
    let target = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    // k = 1: [ranking (3), support (3)].
    assert_eq!(
        rfe_series(&features, &target, 3, Some(1)),
        Ok(vec![2.0, 1.0, 3.0, 0.0, 1.0, 0.0])
    );
    // No k: the full elimination ranking only.
    assert_eq!(
        rfe_series(&features, &target, 3, None),
        Ok(vec![2.0, 1.0, 3.0])
    );
    // k = 0 eliminates everything; k = n and k > n keep everything.
    assert_eq!(
        rfe_series(&features, &target, 3, Some(0)),
        Ok(vec![3.0, 2.0, 4.0, 0.0, 0.0, 0.0])
    );
    for k in [3, 4] {
        assert_eq!(
            rfe_series(&features, &target, 3, Some(k)),
            Ok(vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        );
    }
    // Empty input, constant column/target, and rows < features are
    // returned errors, never panics.
    for result in [
        rfe_series(&[], &[], 1, None),
        rfe_series(&[3.0, 3.0, 3.0, 3.0], &target, 1, None),
        rfe_series(&target, &[7.0, 7.0, 7.0, 7.0], 1, None),
        rfe_series(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &target[..2], 3, None),
    ] {
        assert!(result.is_err(), "expected an error result");
    }
}

#[wasm_bindgen_test]
fn prediction_exports_end_to_end() {
    let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=16).map(f64::from).collect();
    // Flat layout everywhere: [forecasts (horizon), mae, rmse, mape].
    let naive = seasonal_naive_forecast_series(&timestamps[..12], &values[..12], 4, 3)
        .unwrap_or_else(|err| panic!("seasonal naive failed: {err:?}"));
    assert_eq!(&naive[..3], &[9.0, 10.0, 11.0]);
    assert_eq!(naive.len(), 3 + 3);
    let ses = simple_exponential_smoothing_forecast_series(&timestamps[..8], &values[..8], 2)
        .unwrap_or_else(|err| panic!("ses failed: {err:?}"));
    assert_eq!(ses.len(), 2 + 3);
    assert!(ses.iter().all(|v| v.is_finite()));
    let holt = holt_forecast_series(&timestamps[..12], &values[..12], 3)
        .unwrap_or_else(|err| panic!("holt failed: {err:?}"));
    assert!((holt[0] - 13.0).abs() < 1e-6, "holt forecast: {}", holt[0]);
    assert_eq!(holt.len(), 3 + 3);
    let seasonal = [-3.0, -1.0, 1.0, 3.0];
    let hw_values: Vec<f64> = (0..16).map(|t| 20.0 + t as f64 + seasonal[t % 4]).collect();
    let hw = holt_winters_forecast_series(&timestamps, &hw_values, 4, 2, "additive")
        .unwrap_or_else(|err| panic!("holt-winters failed: {err:?}"));
    assert!((hw[0] - 33.0).abs() < 1e-6, "hw forecast: {}", hw[0]);
    let ar = ar_forecast_series(
        &timestamps[..10],
        &[3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0],
        2,
        2,
    )
    .unwrap_or_else(|err| panic!("ar failed: {err:?}"));
    assert!(
        (ar[0] - 12.152_380_952_380_953).abs() < 1e-9,
        "ar forecast: {}",
        ar[0]
    );
    assert_eq!(ar.len(), 2 + 3);
}

#[wasm_bindgen_test]
fn prediction_errors_are_returned_not_panics() {
    let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=8).map(f64::from).collect();
    for error in [
        seasonal_naive_forecast_series(&timestamps, &values, 0, 1).unwrap_err(),
        seasonal_naive_forecast_series(&timestamps, &values, 2, 0).unwrap_err(),
        simple_exponential_smoothing_forecast_series(&timestamps[..1], &values[..1], 1)
            .unwrap_err(),
        holt_forecast_series(&timestamps, &values, 0).unwrap_err(),
        holt_winters_forecast_series(&timestamps, &values, 9, 1, "additive").unwrap_err(),
        holt_winters_forecast_series(&timestamps, &values, 2, 1, "geometric").unwrap_err(),
        ar_forecast_series(&timestamps, &values, 0, 1).unwrap_err(),
        ar_forecast_series(&timestamps, &values, 2, 0).unwrap_err(),
    ] {
        assert!(error.as_string().is_some(), "error should be a message");
    }
    let mut with_zero = values.clone();
    with_zero[2] = 0.0;
    assert!(holt_winters_forecast_series(&timestamps, &with_zero, 2, 1, "multiplicative").is_err());
    // Regression: order = u32::MAX overflowed `order + 1` in a
    // 32-bit `usize` on this target and surfaced as a misleading
    // ArithmeticOverflow; it must be the same domain error as
    // every smaller oversized order (and as on 64-bit native).
    let error = ar_forecast_series(&timestamps, &values, u32::MAX, 1).unwrap_err();
    let message = error
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        message.starts_with("[INSUFFICIENT_OBSERVATIONS] insufficient observations"),
        "unexpected AR oversized-order error: {message}"
    );
}

#[wasm_bindgen_test]
fn prediction_options_end_to_end() {
    let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=16).map(f64::from).collect();
    // Damped Holt on the perfect line bends below the undamped path.
    let damped = holt_forecast_options_series(
        &timestamps[..12],
        &values[..12],
        3,
        true,
        "",
        f64::NAN,
        "",
        false,
        false,
        0,
    )
    .unwrap_or_else(|err| panic!("damped holt failed: {err:?}"));
    assert_eq!(damped.len(), 3 + 3);
    assert!(
        damped[0] > 12.0 && damped[0] < 13.0,
        "damped forecast: {}",
        damped[0]
    );
    // Log SES inverse-transforms to the raw scale.
    let logged = simple_exponential_smoothing_forecast_options_series(
        &timestamps[..8],
        &values[..8],
        2,
        "log",
        f64::NAN,
        "",
        false,
        false,
        0,
    )
    .unwrap_or_else(|err| panic!("log ses failed: {err:?}"));
    assert_eq!(logged.len(), 2 + 3);
    assert!(logged.iter().all(|v| v.is_finite()));
    // Seasonal-naive BIC search appends the selected period.
    let seasonal = [-3.0, -1.0, 1.0, 3.0];
    let hw_values: Vec<f64> = (0..16).map(|t| 20.0 + t as f64 + seasonal[t % 4]).collect();
    let naive_options = seasonal_naive_forecast_options_series(
        &timestamps,
        &hw_values,
        4,
        2,
        "BIC",
        &[4],
        "",
        f64::NAN,
        "",
        false,
        false,
    )
    .unwrap_or_else(|err| panic!("naive options failed: {err:?}"));
    assert_eq!(naive_options.len(), 2 + 4);
    assert_eq!(naive_options[5], 4.0);
    // Damped Holt-Winters appends the explicit period.
    let hw_options = holt_winters_forecast_options_series(
        &timestamps,
        &hw_values,
        4,
        2,
        "additive",
        true,
        "",
        &[],
        "",
        f64::NAN,
        "",
        false,
        false,
    )
    .unwrap_or_else(|err| panic!("hw options failed: {err:?}"));
    assert_eq!(hw_options.len(), 2 + 4);
    assert_eq!(hw_options[5], 4.0);
    // AR AIC search appends the selected order (<= max_order).
    let ar_options = ar_forecast_options_series(
        &timestamps[..10],
        &[3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0],
        1,
        2,
        "AIC",
        3,
        "",
        f64::NAN,
        "",
        false,
        false,
        0,
    )
    .unwrap_or_else(|err| panic!("ar options failed: {err:?}"));
    assert_eq!(ar_options.len(), 2 + 4);
    assert!((1.0..=3.0).contains(&ar_options[5]));
}

#[wasm_bindgen_test]
fn prediction_options_errors_are_returned_not_panics() {
    let timestamps: Vec<i64> = (0..8).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=8).map(f64::from).collect();
    for error in [
        seasonal_naive_forecast_options_series(
            &timestamps,
            &values,
            2,
            1,
            "bogus",
            &[2],
            "",
            f64::NAN,
            "",
            false,
            false,
        )
        .unwrap_err(),
        simple_exponential_smoothing_forecast_options_series(
            &timestamps,
            &values,
            1,
            "boxcox",
            f64::INFINITY,
            "",
            false,
            false,
            0,
        )
        .unwrap_err(),
        holt_forecast_options_series(
            &timestamps,
            &values,
            1,
            false,
            "",
            f64::NAN,
            "bogus",
            false,
            false,
            0,
        )
        .unwrap_err(),
        holt_winters_forecast_options_series(
            &timestamps,
            &values,
            2,
            1,
            "additive",
            false,
            "AIC",
            &[],
            "",
            f64::NAN,
            "",
            false,
            false,
        )
        .unwrap_err(),
        ar_forecast_options_series(
            &timestamps,
            &values,
            1,
            1,
            "BIC",
            0,
            "",
            f64::NAN,
            "",
            false,
            false,
            0,
        )
        .unwrap_err(),
    ] {
        assert!(error.as_string().is_some(), "error should be a message");
    }
}

#[wasm_bindgen_test]
fn feature_errors_are_returned_not_panics() {
    let timestamps = [0_i64, 1_000, 2_000];
    let values = [1.0, 2.0, 3.0];
    for error in [
        lag_features_series(&timestamps, &values, 0).unwrap_err(),
        lag_features_series(&timestamps, &values, 3).unwrap_err(),
        differenced_series(&timestamps, &values, 0).unwrap_err(),
        rolling_features_series(&timestamps, &values, 0).unwrap_err(),
        dominant_fft_series(&timestamps, &[5.0, 5.0, 5.0]).unwrap_err(),
        feature_selection_series(&[1.0, 2.0], &values, 1, "kendall", None, None, None, None)
            .unwrap_err(),
        feature_selection_series(&[1.0, 2.0], &values, 2, "pearson", None, None, None, None)
            .unwrap_err(),
    ] {
        assert!(error.as_string().is_some(), "error should be a message");
    }
}

/// Local scale/timing report for the quadratic-cost exports.
///
/// Ignored by default (owner non-goal: no CI bench service); run
/// manually with `cargo test --release --locked scale_timing_report
/// -- --ignored --nocapture` and read the printed timings. The
/// documented limits in `docs/api-reference.md` are calibrated
/// from this report, so re-run it after changing a budget.
///
/// Each deterministic shape below (including the two over-budget
/// ADF/AR reject shapes) runs `TIMING_AUDIT_REPETITIONS` times
/// (default 5) and reports the median wall-clock time of those
/// runs twice: the human `scale_timing` line, and a machine-readable
/// `timing_audit_json: {...}` line that
/// `python3 verification/timing_audit.py` parses into the recorded
/// baseline in `docs/timing-baseline.json` (see
/// `docs/timing-report.md`). The median is the recorded statistic:
/// a single run is not a baseline.
#[test]
#[ignore = "local scale timing report; run manually with --ignored --nocapture"]
fn scale_timing_report() {
    use std::time::Instant;

    fn series(n: usize) -> (Vec<i64>, Vec<f64>) {
        let timestamps: Vec<i64> = (0..n).map(|i| i as i64 * 1_000).collect();
        let values: Vec<f64> = (0..n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f64;
                10.0 + (t * 0.017).sin() + ((i % 97) as f64) * 0.01 + (i % 7) as f64 * 0.001
            })
            .collect();
        (timestamps, values)
    }
    fn repetitions() -> usize {
        std::env::var("TIMING_AUDIT_REPETITIONS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|count| *count >= 1)
            .unwrap_or(5)
    }
    fn median_ms(mut runs_ms: Vec<f64>) -> f64 {
        runs_ms.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
        let middle = runs_ms.len() / 2;
        if runs_ms.len() % 2 == 1 {
            runs_ms[middle]
        } else {
            (runs_ms[middle - 1] + runs_ms[middle]) / 2.0
        }
    }
    fn json_string(text: &str) -> String {
        let mut escaped = String::with_capacity(text.len() + 2);
        escaped.push('"');
        for ch in text.chars() {
            match ch {
                '"' => escaped.push_str("\\\""),
                '\\' => escaped.push_str("\\\\"),
                '\n' => escaped.push_str("\\n"),
                '\r' => escaped.push_str("\\r"),
                '\t' => escaped.push_str("\\t"),
                ch if ch.is_control() => {
                    escaped.push_str(&format!("\\u{:04x}", ch as u32));
                }
                ch => escaped.push(ch),
            }
        }
        escaped.push('"');
        escaped
    }
    fn report<T: fmt::Debug>(label: &str, mut run: impl FnMut() -> Result<T, SeriesError>) {
        let runs = repetitions();
        let mut runs_ms: Vec<f64> = Vec::with_capacity(runs);
        let mut first_error: Option<String> = None;
        for _ in 0..runs {
            let start = Instant::now();
            let outcome = run();
            let elapsed_ms = start.elapsed().as_secs_f64() * 1_000.0;
            runs_ms.push(elapsed_ms);
            if let Err(error) = outcome {
                if first_error.is_none() {
                    first_error = Some(error.to_string());
                }
            }
        }
        let median = median_ms(runs_ms.clone());
        let (outcome, error_json) = match &first_error {
            None => ("ok", "null".to_string()),
            Some(error) => ("err", json_string(error)),
        };
        match &first_error {
            None => eprintln!("scale_timing {label}: OK in {median:.6} ms (median of {runs} runs)"),
            Some(error) => eprintln!(
                "scale_timing {label}: ERR {error} in {median:.6} ms (median of {runs} runs)"
            ),
        }
        let runs_json = runs_ms
            .iter()
            .map(|value| format!("{value:.6}"))
            .collect::<Vec<_>>()
            .join(",");
        eprintln!(
            "timing_audit_json: {{\"target\":\"native\",\"label\":{},\"outcome\":\"{outcome}\",\"error\":{error_json},\"repetitions\":{runs},\"runs_ms\":[{runs_json}],\"median_ms\":{median:.6}}}",
            json_string(label)
        );
    }

    for n in [1_000_usize, 8_000, 100_007, 262_144] {
        let (timestamps, values) = series(n);
        report(&format!("dominant_fft_series n={n}"), || {
            compute_dominant_fft(&timestamps, &values)
        });
    }
    let (timestamps, values) = series(4_000);
    report("rolling_features_series n=4000 full-length window", || {
        compute_rolling_features(&timestamps, &values, i64::MAX / 2)
    });
    let (timestamps, values) = series(100_000);
    report(
        "rolling_features_series n=100000 window=100 samples (16M budget)",
        || compute_rolling_features(&timestamps, &values, 100_000),
    );
    for rows in [1_600_usize, 4_000] {
        let (_, target) = series(rows);
        let mut features = Vec::with_capacity(rows * 2);
        for i in 0..rows {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f64;
            features.push((t * 0.031).sin() + t * 0.000_1);
            features.push(((i % 89) as f64) * 0.02 + (t * 0.007).cos());
        }
        report(
            &format!("feature_selection_series mutual_info rows={rows} cols=2"),
            || compute_feature_selection(&features, &target, 2, "mutual_info"),
        );
    }
    for n in [444_usize, 2_000, 5_000] {
        let (timestamps, values) = series(n);
        report(&format!("ses_forecast n={n}"), || {
            compute_simple_exponential_smoothing_forecast(&timestamps, &values, 4)
                .map(|r| r.forecasts.len())
        });
        report(&format!("holt_forecast n={n}"), || {
            compute_holt_forecast(&timestamps, &values, 4).map(|r| r.forecasts.len())
        });
        report(&format!("holt_winters_forecast n={n} period=12"), || {
            compute_holt_winters_forecast(&timestamps, &values, 12, 4, "additive")
                .map(|r| r.forecasts.len())
        });
    }
    // Rolling mean/std share the 16M window-sample budget.
    let (timestamps, values) = series(4_000);
    report("rolling_mean_series n=4000 full-length window", || {
        compute_rolling_mean(&timestamps, &values, i64::MAX / 2)
    });
    report("rolling_std_series n=4000 full-length window", || {
        compute_rolling_std(&timestamps, &values, i64::MAX / 2)
    });
    let (timestamps, values) = series(100_000);
    report(
        "rolling_mean_series n=100000 window=100 samples (16M budget)",
        || compute_rolling_mean(&timestamps, &values, 100_000),
    );
    report(
        "rolling_std_series n=100000 window=100 samples (16M budget)",
        || compute_rolling_std(&timestamps, &values, 100_000),
    );
    // ACF/PACF: direct visits exceed 40M, so the FFT
    // autocovariance path runs (PACF also fits Levinson).
    report(
        "autocorrelation_series n=100000 lag=1000 (FFT path)",
        || {
            compute_autocorrelation(&timestamps, &values, 1_000, false, false, 0.0, true)
                .map(|r| r.len())
        },
    );
    report(
        "partial_autocorrelation_series n=100000 lag=1000 (FFT path)",
        || {
            compute_partial_autocorrelation(&timestamps, &values, 1_000, "ywadjusted", 0.0)
                .map(|r| r.len())
        },
    );
    // Seasonal trend filter near its visit budget.
    let (timestamps, values) = series(20_000);
    report("seasonal_decompose_series n=20000 period=1000", || {
        compute_seasonal_decomposition(&timestamps, &values, 1_000, "additive")
            .map(|r| r.trend.len())
    });
    // STL near its LOESS visit budget (defaults: period 1,000,
    // seasonal 7, trend 1,911, low-pass 1,001, inner 5, outer 0).
    report("stl_decompose_series n=20000 period=1000", || {
        compute_stl_decomposition(
            &timestamps,
            &values,
            StlOptions {
                period: 1_000,
                seasonal: 0,
                trend: 0,
                low_pass: 0,
                robust: false,
                inner_iter: 0,
                outer_iter: 0,
            },
        )
        .map(|r| r.trend.len())
    });
    // ADF/AR QR: one within-budget fit each, plus the
    // over-budget shapes rejecting in pre-check time.
    let (timestamps, values) = series(2_000);
    report(
        "augmented_dickey_fuller_series n=2000 lag=100 (QR in budget)",
        || compute_augmented_dickey_fuller(&timestamps, &values, 100, "c").map(|r| r.observations),
    );
    let (timestamps, values) = series(1_201);
    report(
        "augmented_dickey_fuller_series n=1201 lag=200 (QR over budget)",
        || compute_augmented_dickey_fuller(&timestamps, &values, 200, "c").map(|r| r.observations),
    );
    let (timestamps, values) = series(1_200);
    report(
        "ar_forecast_series n=1200 order=100 horizon=100 (QR in budget)",
        || compute_ar_forecast(&timestamps, &values, 100, 100).map(|r| r.forecasts.len()),
    );
    let (timestamps, values) = series(300);
    report(
        "ar_forecast_series n=300 order=100 horizon=1000000 (over budget)",
        || compute_ar_forecast(&timestamps, &values, 100, 1_000_000).map(|r| r.forecasts.len()),
    );
}

#[wasm_bindgen_test]
fn multiseries_exports_end_to_end_in_wasm() {
    // Stable sort both ways (equal timestamps keep original order).
    let timestamps = [2_000_i64, 1_000, 2_000, 1_000];
    let values = [21.0, 11.0, 22.0, 12.0];
    assert_eq!(
        sort_series(&timestamps, &values, "ascending"),
        Ok(vec![11.0, 12.0, 21.0, 22.0])
    );
    assert_eq!(
        sort_series(&timestamps, &values, "descending"),
        Ok(vec![21.0, 22.0, 11.0, 12.0])
    );
    // Deduplication policies over the ts-2000 group [21, 22] + ts-1000 [11, 12].
    assert_eq!(
        deduplicate_series(&timestamps, &values, "mean"),
        Ok(vec![11.5, 21.5])
    );
    assert_eq!(
        deduplicate_series(&timestamps, &values, "count"),
        Ok(vec![2.0, 2.0])
    );
    // Concat + merge + align over two overlapping windows.
    let flat_ts = [0_i64, 1_000, 2_000, 1_000, 2_000, 3_000];
    let flat_values = [1.0, 2.0, 3.0, 20.0, 30.0, 40.0];
    assert_eq!(
        concat_series(&flat_ts, &flat_values, &[3, 3]),
        Ok(flat_values.to_vec())
    );
    assert_eq!(
        merge_series(&flat_ts, &flat_values, &[3, 3], "inner", "error"),
        Ok(vec![2.0, 20.0, 3.0, 30.0])
    );
    assert_eq!(
        align_series(&flat_ts, &flat_values, &[3, 3], &[1_000, 2_000], "error"),
        Ok(vec![2.0, 20.0, 3.0, 30.0])
    );
    // Monthly inferred alignment: A Jan-Mar, B Feb-Apr -> Feb/Mar rows.
    let january = 1_704_067_200_000_i64;
    let february = 1_706_745_600_000;
    let march = 1_709_251_200_000;
    let april = 1_711_929_600_000;
    let monthly_ts = [january, february, march, february, march, april];
    let monthly_values = [1.0, 2.0, 3.0, 20.0, 30.0, 40.0];
    assert_eq!(
        align_series_onto_inferred_grid(&monthly_ts, &monthly_values, &[3, 3], "UTC", "drop_row"),
        Ok(vec![2.0, 20.0, 3.0, 30.0])
    );
}

#[wasm_bindgen_test]
fn multiseries_errors_carry_stable_codes_in_wasm() {
    let direction = sort_series(&[0], &[1.0], "sideways")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        direction.starts_with("[UNKNOWN_SORT_DIRECTION] "),
        "{direction}"
    );
    let policy = deduplicate_series(&[0], &[1.0], "median")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(policy.starts_with("[UNKNOWN_DEDUPE_POLICY] "), "{policy}");
    let duplicate = deduplicate_series(&[0, 0], &[1.0, 2.0], "error")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        duplicate.starts_with("[DUPLICATE_TIMESTAMP] "),
        "{duplicate}"
    );
    let partition = concat_series(&[0, 1_000], &[1.0, 2.0], &[1])
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        partition.starts_with("[INVALID_SERIES_PARTITION] "),
        "{partition}"
    );
    let missing = merge_series(&[0, 1_000], &[1.0, 2.0], &[1, 1], "outer", "error")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(missing.starts_with("[MISSING_SAMPLE] "), "{missing}");
    let empty = merge_series(&[0, 1_000], &[1.0, 2.0], &[1, 1], "inner", "error")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(empty.starts_with("[EMPTY_RESULT] "), "{empty}");
}

#[wasm_bindgen_test]
fn calendar_exports_end_to_end_in_wasm() {
    let monthly = [1_704_067_200_000_i64, 1_706_745_600_000, 1_709_251_200_000];
    let values = [10.0, 20.0, 30.0];
    assert_eq!(
        infer_frequency_series(&monthly, "UTC").unwrap_or_else(|err| panic!("{err:?}")),
        "MS"
    );
    assert!(has_regular_grid_series(&monthly, "UTC").unwrap_or_else(|err| panic!("{err:?}")));
    assert_eq!(
        iso_timestamp_to_epoch_ms("2024-01-01").unwrap_or_else(|err| panic!("{err:?}")),
        1_704_067_200_000
    );
    assert_eq!(
        zoned_timestamp_to_epoch_ms("2024-03-07T00:00:00", "America/New_York")
            .unwrap_or_else(|err| panic!("{err:?}")),
        1_709_787_600_000
    );
    assert_eq!(
        epoch_ms_to_iso_timestamp(1_710_129_600_000, "America/New_York")
            .unwrap_or_else(|err| panic!("{err:?}")),
        "2024-03-11T00:00:00-04:00"
    );
    let grid = business_day_grid_series(1_709_787_600_000, 1_710_302_400_000, "America/New_York")
        .unwrap_or_else(|err| panic!("{err:?}"));
    assert_eq!(
        grid,
        vec![
            1_709_787_600_000,
            1_709_874_000_000,
            1_710_129_600_000,
            1_710_216_000_000
        ]
    );
    let resampled =
        resample_onto_inferred_grid_series(&monthly, &values, "UTC", "aggregate", "mean", 0)
            .unwrap_or_else(|err| panic!("{err:?}"));
    assert_eq!(resampled, values);
}

#[wasm_bindgen_test]
fn calendar_errors_carry_stable_codes_in_wasm() {
    let leap = iso_timestamp_to_epoch_ms("2016-12-31T23:59:60Z")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(leap.starts_with("[INVALID_DATE_TIME] "), "{leap}");
    let gap = zoned_timestamp_to_epoch_ms("2024-03-10T02:30:00", "America/New_York")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(gap.starts_with("[NONEXISTENT_LOCAL_TIME] "), "{gap}");
    let irregular = infer_frequency_series(&[0, 86_400_000, 3 * 86_400_000], "UTC")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        irregular.starts_with("[IRREGULAR_FREQUENCY] "),
        "{irregular}"
    );
    let zone = business_day_grid_series(0, 86_400_000, "Asia/Tokyo")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(zone.starts_with("[UNKNOWN_TIME_ZONE] "), "{zone}");
}

#[wasm_bindgen_test]
fn calendar_sine_export_end_to_end_in_wasm() {
    // 2024-01-15 (UTC) at 00/06/12/18:00: sin(0), sin(pi/4),
    // sin(pi/2), sin(3pi/4) for the "day" period.
    let timestamps = [
        1_705_276_800_000_i64,
        1_705_298_400_000,
        1_705_320_000_000,
        1_705_341_600_000,
    ];
    let sine = calendar_sine_series(&timestamps, "day", "UTC")
        .unwrap_or_else(|err| panic!("calendar sine failed: {err:?}"));
    assert_eq!(sine.len(), 4);
    assert_eq!(sine[0], 0.0);
    assert!(
        (sine[1] - core::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12,
        "{sine:?}"
    );
    assert_eq!(sine[2], 1.0);
    assert!(
        (sine[3] - core::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12,
        "{sine:?}"
    );
    let period = calendar_sine_series(&timestamps, "hour", "UTC")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(period.starts_with("[UNKNOWN_CALENDAR_PERIOD] "), "{period}");
    let zone = calendar_sine_series(&timestamps, "day", "Asia/Tokyo")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(zone.starts_with("[UNKNOWN_TIME_ZONE] "), "{zone}");
}

#[wasm_bindgen_test]
fn multi_feature_selection_export_end_to_end_in_wasm() {
    // Columns [temperature, wind, humidity]: humidity ranks first
    // against temperature (|r| = 1), wind second (r = 0.8); the
    // flat output is [scores (candidate order), ranking (original
    // column indices)].
    #[rustfmt::skip]
    let values = [
        10.0, 10.0, 50.0,
        20.0, 30.0, 40.0,
        30.0, 20.0, 30.0,
        40.0, 50.0, 20.0,
        50.0, 40.0, 10.0,
    ];
    let flat = multi_series_feature_selection_series(&values, 3, 0, "pearson")
        .unwrap_or_else(|err| panic!("multi feature selection failed: {err:?}"));
    assert_eq!(flat.len(), 4);
    assert!((flat[0] - 0.8).abs() < 1e-12, "{flat:?}");
    assert!((flat[1] + 1.0).abs() < 1e-12, "{flat:?}");
    assert_eq!(&flat[2..], &[2.0, 1.0]);
    let target = multi_series_feature_selection_series(&values, 3, 3, "pearson")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(target.starts_with("[INVALID_TARGET_INDEX] "), "{target}");
    let few = multi_series_feature_selection_series(&values[..5], 1, 0, "pearson")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(few.starts_with("[TOO_FEW_SERIES] "), "{few}");
}

#[wasm_bindgen_test]
fn rolling_window_and_ewma_exports_end_to_end_in_wasm() {
    let timestamps = [0_i64, 1_000, 2_000, 3_000, 4_000, 5_000];
    let values = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
    assert_eq!(
        rolling_mean_window_series(&timestamps, &values, "trailing_count", 3, 3),
        Ok(vec![20.0, 30.0, 40.0, 50.0])
    );
    assert_eq!(
        rolling_mean_window_series(&timestamps, &values, "centred", 4, 4),
        Ok(vec![25.0, 35.0, 45.0])
    );
    assert_eq!(
        rolling_mean_window_series(&timestamps, &values, "forward", 3, 2),
        Ok(vec![20.0, 30.0, 40.0, 50.0, 55.0])
    );
    let stds = rolling_std_window_series(&timestamps, &values, "centred", 4, 4)
        .unwrap_or_else(|err| panic!("centred rolling std failed: {err:?}"));
    assert_eq!(stds.len(), 3);
    assert!((stds[0] - 11.180_339_887_498_949).abs() < 1e-9);
    let rows = rolling_features_window_series(&timestamps, &values, "centred", 3, 3)
        .unwrap_or_else(|err| panic!("centred rolling features failed: {err:?}"));
    assert_eq!(rows.len(), 28);
    assert_eq!(rows[0], 20.0);
    let ewma = ewma_series(&timestamps, &values, "alpha", 0.5, false)
        .unwrap_or_else(|err| panic!("ewma failed: {err:?}"));
    assert_eq!(ewma, vec![10.0, 15.0, 22.5, 31.25, 40.625, 50.3125]);
    let ewma_std = ewma_std_series(&timestamps, &values, "span", 3.0, true)
        .unwrap_or_else(|err| panic!("ewma std failed: {err:?}"));
    assert_eq!(ewma_std.len(), 6);
    assert_eq!(ewma_std[0], 0.0);
    assert!(ewma_std
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0));
}

#[wasm_bindgen_test]
fn rolling_window_and_ewma_errors_carry_stable_codes_in_wasm() {
    let timestamps = [0_i64, 1_000, 2_000];
    let values = [1.0, 2.0, 3.0];
    let kind = rolling_mean_window_series(&timestamps, &values, "sideways", 2, 2)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(kind.starts_with("[UNKNOWN_ROLLING_KIND] "), "{kind}");
    let count = rolling_std_window_series(&timestamps, &values, "centred", 0, 1)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(count.starts_with("[INVALID_ROLLING_COUNT] "), "{count}");
    let mode = ewma_series(&timestamps, &values, "decay", 0.5, true)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(mode.starts_with("[UNKNOWN_EWMA_MODE] "), "{mode}");
    let parameter = ewma_series(&timestamps, &values, "alpha", 0.0, true)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        parameter.starts_with("[INVALID_EWMA_PARAMETER] "),
        "{parameter}"
    );
    let deviation = ewma_std_series(&timestamps, &values, "alpha", 1.0, true)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        deviation.starts_with("[INVALID_EWMA_PARAMETER] "),
        "{deviation}"
    );
}

#[wasm_bindgen_test]
fn expanded_features_exports_end_to_end_in_wasm() {
    // §10.11(a) lag/lead: lags [2, 1] then lead [1] over 1..=8.
    let timestamps = [0_i64, 1_000, 2_000, 3_000, 4_000, 5_000, 6_000, 7_000];
    let values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let matrix = lag_lead_features_series(&timestamps, &values, &[2, 1], &[1])
        .unwrap_or_else(|err| panic!("lag/lead features failed: {err:?}"));
    assert_eq!(&matrix[..3], &[1.0, 2.0, 4.0]);
    assert_eq!(matrix.len(), 15);
    let duplicate = lag_lead_features_series(&timestamps, &values, &[1, 1], &[])
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        duplicate.starts_with("[DUPLICATE_LAG_OFFSET] "),
        "{duplicate}"
    );

    // §10.11(b) calendar features: 2024-01-15 (Monday) 06:00 UTC.
    let calendar = calendar_features_series(&[1_705_298_400_000], "hour,dayofweek", "UTC")
        .unwrap_or_else(|err| panic!("calendar features failed: {err:?}"));
    assert_eq!(calendar, vec![6.0, 0.0]);
    let feature = calendar_features_series(&[0], "bogus", "UTC")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        feature.starts_with("[UNKNOWN_CALENDAR_FEATURE] "),
        "{feature}"
    );

    // §10.11(b) scaling / one-hot with fit-on-train semantics.
    let fit = [1.0, 10.0, 3.0, 10.0, 5.0, 20.0];
    let scaled = scale_matrix_series(&fit, &[7.0, 30.0], 2, "minmax")
        .unwrap_or_else(|err| panic!("scale matrix failed: {err:?}"));
    assert_eq!(scaled, vec![1.5, 2.0]);
    let scaler = scale_matrix_series(&fit, &fit, 2, "robust")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(scaler.starts_with("[UNKNOWN_SCALER] "), "{scaler}");
    let encoded = one_hot_encode_series(&[0.0, 1.0, 1.0, 1.0, 0.0, 2.0], &[1.0, 2.0], 2)
        .unwrap_or_else(|err| panic!("one-hot encode failed: {err:?}"));
    assert_eq!(encoded, vec![0.0, 1.0, 0.0, 1.0]);
    let unseen = one_hot_encode_series(&[0.0, 1.0], &[2.0], 1)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(unseen.starts_with("[UNKNOWN_CATEGORY] "), "{unseen}");

    // §10.11(c) selected rolling columns (time trailing + count centred).
    let small_ts = [0_i64, 1_000, 2_000, 3_000];
    let small_values = [10.0, 20.0, 30.0, 40.0];
    let selected = rolling_features_selected_series(&small_ts, &small_values, 2_000, "median,mean")
        .unwrap_or_else(|err| panic!("selected rolling features failed: {err:?}"));
    assert_eq!(
        selected,
        vec![10.0, 10.0, 15.0, 15.0, 25.0, 25.0, 35.0, 35.0]
    );
    let counted = rolling_features_window_selected_series(
        &small_ts,
        &small_values,
        "trailing_count",
        2,
        2,
        "max,mean",
    )
    .unwrap_or_else(|err| panic!("selected count features failed: {err:?}"));
    assert_eq!(counted, vec![20.0, 15.0, 30.0, 25.0, 40.0, 35.0]);
    let column = rolling_features_selected_series(&small_ts, &small_values, 2_000, "variance")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(column.starts_with("[UNKNOWN_ROLLING_FEATURE] "), "{column}");
}

#[wasm_bindgen_test]
fn spectral_expanded_exports_end_to_end_in_wasm() {
    // §10.11(d): ramp 0..7, boxcar segments of 4 with overlap 2.
    let timestamps = [0_i64, 1_000, 2_000, 3_000, 4_000, 5_000, 6_000, 7_000];
    let values = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let welch = welch_psd_series(&timestamps, &values, 1.0, "boxcar", 4, 2, "density", false)
        .unwrap_or_else(|err| panic!("welch failed: {err:?}"));
    assert_eq!(welch.len(), 6);
    assert!((welch[4] - 4.0).abs() < 1e-9, "{welch:?}");
    let spectrogram =
        spectrogram_series(&timestamps, &values, 1.0, "boxcar", 4, 2, "density", false)
            .unwrap_or_else(|err| panic!("spectrogram failed: {err:?}"));
    assert_eq!(spectrogram.len(), 15);
    assert_eq!(&spectrogram[3..6], &[2.0, 4.0, 6.0]);
    let window = welch_psd_series(&timestamps, &values, 1.0, "kaiser", 4, 2, "density", false)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(window.starts_with("[UNKNOWN_SPECTRAL_WINDOW] "), "{window}");
    let segment = welch_psd_series(&timestamps, &values, 1.0, "hann", 99, 0, "density", false)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        segment.starts_with("[INVALID_SPECTRAL_SEGMENT] "),
        "{segment}"
    );

    // Windowed dominant bin of one sine period: bin 1, phase -pi/2.
    let sine: Vec<f64> = (0..8)
        .map(|t| (2.0 * core::f64::consts::PI * t as f64 / 8.0).sin())
        .collect();
    let dominant = dominant_windowed_fft_series(&timestamps, &sine, "boxcar", false)
        .unwrap_or_else(|err| panic!("windowed dominant failed: {err:?}"));
    assert_eq!(dominant[2], 1.0);
    assert!(
        (dominant[4] + core::f64::consts::FRAC_PI_2).abs() < 1e-9,
        "{dominant:?}"
    );
    assert!((dominant[1] - 16.0).abs() < 1e-9, "{dominant:?}");
    let constant = dominant_windowed_fft_series(&timestamps, &[1.0; 8], "hann", false)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(constant.starts_with("[ZERO_VARIANCE] "), "{constant}");
}

#[wasm_bindgen_test]
fn lomb_scargle_export_end_to_end_in_wasm() {
    let timestamps = [0_i64, 1_000, 2_500, 5_000];
    let values = [1.0, 3.0, 2.0, 5.0];
    let flat = lomb_scargle_series(
        &timestamps,
        &values,
        &[0.5, 1.25, 2.0],
        0.0,
        0.0,
        0.0,
        false,
        true,
    )
    .unwrap_or_else(|err| panic!("lomb-scargle failed: {err:?}"));
    assert_eq!(flat.len(), 8);
    assert_eq!(&flat[..3], &[0.5, 1.25, 2.0]);
    assert_eq!(flat[6], 0.5);
    assert_eq!(flat[7], flat[3]);
    let ranged = lomb_scargle_series(&timestamps, &values, &[], 1.0, 3.0, 0.5, false, true)
        .unwrap_or_else(|err| panic!("lomb-scargle range failed: {err:?}"));
    let explicit = lomb_scargle_series(
        &timestamps,
        &values,
        &[1.0, 1.5, 2.0, 2.5],
        0.0,
        0.0,
        0.0,
        false,
        true,
    )
    .unwrap_or_else(|err| panic!("lomb-scargle grid failed: {err:?}"));
    assert_eq!(ranged, explicit);
    for (frequencies, start, end, step, expected) in [
        (&[][..], 0.0, 0.0, 0.0, "[EMPTY_FREQUENCY_GRID]"),
        (
            &[1.0, 1.0][..],
            0.0,
            0.0,
            0.0,
            "[TOO_FEW_DISTINCT_FREQUENCIES]",
        ),
        (
            &[][..],
            1.0,
            1.0 + f64::EPSILON,
            f64::EPSILON / 2.0,
            "[TOO_FEW_DISTINCT_FREQUENCIES]",
        ),
        (&[0.0, 1.0][..], 0.0, 0.0, 0.0, "[INVALID_FREQUENCY]"),
        (&[][..], -1.0, 1.0, 1.0, "[INVALID_FREQUENCY_RANGE]"),
    ] {
        let error = lomb_scargle_series(
            &timestamps,
            &values,
            frequencies,
            start,
            end,
            step,
            false,
            false,
        )
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
        assert!(error.starts_with(expected), "{error}");
    }
    let short = lomb_scargle_series(
        &timestamps[..1],
        &values[..1],
        &[1.0, 2.0],
        0.0,
        0.0,
        0.0,
        false,
        false,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(short.starts_with("[INSUFFICIENT_SAMPLES]"), "{short}");
    let duplicate = lomb_scargle_series(
        &[5, 5],
        &[1.0, 2.0],
        &[1.0, 2.0],
        0.0,
        0.0,
        0.0,
        false,
        false,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        duplicate.starts_with("[DUPLICATE_TIMESTAMP]"),
        "{duplicate}"
    );
    let non_finite = lomb_scargle_series(
        &timestamps,
        &[1.0, f64::NAN, 2.0, 5.0],
        &[1.0, 2.0],
        0.0,
        0.0,
        0.0,
        false,
        false,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(non_finite.starts_with("[NON_FINITE_VALUE]"), "{non_finite}");
    let long_timestamps: Vec<i64> = (0..1_000).map(|index| index * 1_000).collect();
    let long_values: Vec<f64> = (0..1_000).map(|index| (index as f64).sin()).collect();
    let budget = lomb_scargle_series(
        &long_timestamps,
        &long_values,
        &[],
        1.0,
        100.0,
        0.001,
        false,
        false,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(budget.starts_with("[TOO_MUCH_WORK]"), "{budget}");
}

#[wasm_bindgen_test]
fn theta_forecast_export_end_to_end_in_wasm() {
    let timestamps: Vec<i64> = (0..16).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..16).map(|t| 10.0 + (t % 4) as f64).collect();
    let flat = theta_forecast_series(&timestamps, &values, 4, 4, true)
        .unwrap_or_else(|err| panic!("theta failed: {err:?}"));
    assert_eq!(flat.len(), 4 + 3);
    assert!(flat.iter().all(|value| value.is_finite()));
    // Deseasonalize=false ignores the period (0 accepted).
    let raw = theta_forecast_series(&timestamps, &values, 0, 2, false)
        .unwrap_or_else(|err| panic!("theta raw failed: {err:?}"));
    assert_eq!(raw.len(), 2 + 3);
    let period = theta_forecast_series(&timestamps, &values, 1, 1, true)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(period.starts_with("[INVALID_PERIOD] "), "{period}");
    // Period 0 is rejected, never inferred, even on a regular daily axis
    // (regression: the decomposition inferred 7 and the phase divided by 0).
    let daily: Vec<i64> = (0..16).map(|i| i * 86_400_000).collect();
    let inferred = theta_forecast_series(&daily, &values, 0, 1, true)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(inferred.starts_with("[INVALID_PERIOD] "), "{inferred}");
    let constant = theta_forecast_series(&timestamps, &[3.0; 16], 0, 1, false)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(constant.starts_with("[ZERO_VARIANCE] "), "{constant}");
    let horizon = theta_forecast_series(&timestamps, &values, 0, 0, false)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(horizon.starts_with("[INVALID_HORIZON] "), "{horizon}");
}

#[wasm_bindgen_test]
fn forecast_backtest_export_end_to_end_in_wasm() {
    let timestamps: Vec<i64> = (0..24).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..24)
        .map(|t| 20.0 + (t % 4) as f64 + 0.25 * t as f64)
        .collect();
    let flat = forecast_backtest_series(&timestamps, &values, "ar", 2, "expanding", 16, 4, 0, 1)
        .unwrap_or_else(|err| panic!("backtest failed: {err:?}"));
    // Two origins (18, 22) for the end-anchored grid, each a
    // five-entry block, plus aggregates.
    assert_eq!(flat.len(), 2 * 5 + 3);
    assert!(flat.iter().all(|value| value.is_finite()));
    assert_eq!([flat[0], flat[5]], [18.0, 22.0]);
    let sliding = forecast_backtest_series(&timestamps, &values, "holt", 2, "sliding", 12, 6, 0, 1)
        .unwrap_or_else(|err| panic!("sliding backtest failed: {err:?}"));
    assert_eq!((sliding.len() - 3) % 5, 0);
    let too_short =
        forecast_backtest_series(&timestamps, &values, "ar", 2, "expanding", 30, 4, 0, 1)
            .unwrap_err()
            .as_string()
            .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        too_short.starts_with("[INSUFFICIENT_SAMPLES] "),
        "{too_short}"
    );
    let model = forecast_backtest_series(&timestamps, &values, "nope", 2, "expanding", 16, 4, 0, 1)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(model.starts_with("[UNKNOWN_OPTION] "), "{model}");
    let mode = forecast_backtest_series(&timestamps, &values, "ar", 2, "grow", 16, 4, 0, 1)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(mode.starts_with("[UNKNOWN_OPTION] "), "{mode}");
    // Fold arithmetic is 32-bit on wasm32 but must not overflow for a
    // valid huge step: the last origin (n - horizon) is the only fold.
    let huge_step = forecast_backtest_series(
        &timestamps,
        &values,
        "ar",
        2,
        "expanding",
        16,
        u32::MAX,
        0,
        1,
    )
    .unwrap_or_else(|err| panic!("huge-step backtest failed: {err:?}"));
    assert_eq!(huge_step.len(), 5 + 3);
    assert_eq!(huge_step[0], 22.0);
    // A huge initial_train is a too-short series, not an overflow.
    let huge_train = forecast_backtest_series(
        &timestamps,
        &values,
        "ar",
        2,
        "expanding",
        u32::MAX,
        1,
        0,
        1,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        huge_train.starts_with("[INSUFFICIENT_SAMPLES] "),
        "{huge_train}"
    );
    let zero_step =
        forecast_backtest_series(&timestamps, &values, "ar", 2, "expanding", 16, 0, 0, 1)
            .unwrap_err()
            .as_string()
            .unwrap_or_else(|| panic!("error should be a message"));
    assert!(zero_step.starts_with("[INVALID_FOLD_STEP] "), "{zero_step}");
    // A zero scored actual leaves MAPE unavailable (NaN) but still
    // returns every fold plus finite MAE/RMSE - never a whole-run error.
    let mut zero_values = values.clone();
    zero_values[18] = 0.0;
    let zero =
        forecast_backtest_series(&timestamps, &zero_values, "ar", 2, "expanding", 16, 4, 0, 1)
            .unwrap_or_else(|err| panic!("zero-actual backtest failed: {err:?}"));
    assert_eq!(zero.len(), 2 * 5 + 3);
    assert!(zero[..zero.len() - 1].iter().all(|value| value.is_finite()));
    assert!(zero[zero.len() - 1].is_nan());
}

#[wasm_bindgen_test]
fn ets_forecast_export_end_to_end_in_wasm() {
    let timestamps: Vec<i64> = (0..24).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..24)
        .map(|t| 10.0 + (t % 4) as f64 + 0.25 * t as f64)
        .collect();
    let flat = ets_forecast_series(&timestamps, &values, 4, 3, "AIC", 0.05)
        .unwrap_or_else(|err| panic!("ets failed: {err:?}"));
    // [forecasts (3), lower (3), upper (3), selected, aic, bic]
    assert_eq!(flat.len(), 3 * 3 + 3);
    assert!(flat.iter().all(|value| value.is_finite()));
    assert!(flat[9].fract() == 0.0 && (0.0..=11.0).contains(&flat[9]));
    for step in 0..3 {
        assert!(flat[3 + step] <= flat[step]);
        assert!(flat[step] <= flat[6 + step]);
    }
    for criterion in ["", "AICc", "BIC"] {
        let case = ets_forecast_series(&timestamps, &values, 4, 1, criterion, 0.1)
            .unwrap_or_else(|err| panic!("ets {criterion} failed: {err:?}"));
        assert_eq!(case.len(), 6);
        assert!(case.iter().all(|value| value.is_finite()));
    }
    let constant = ets_forecast_series(&timestamps, &[3.0; 24], 1, 1, "AIC", 0.05)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(constant.starts_with("[ZERO_VARIANCE] "), "{constant}");
    let short = ets_forecast_series(&timestamps[..8], &values[..8], 1, 1, "AIC", 0.05)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(short.starts_with("[INSUFFICIENT_SAMPLES] "), "{short}");
    let seasonal = ets_forecast_series(&timestamps, &values, 13, 1, "AIC", 0.05)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        seasonal.starts_with("[INSUFFICIENT_SAMPLES] "),
        "{seasonal}"
    );
    // On wasm32 `usize` is 32-bit: the seasonal minimum arithmetic for the
    // largest u32 period used to overflow and panic.
    let huge_period = ets_forecast_series(&timestamps, &values, u32::MAX, 1, "AIC", 0.05)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        huge_period.starts_with("[INSUFFICIENT_SAMPLES] "),
        "{huge_period}"
    );
    let alpha = ets_forecast_series(&timestamps, &values, 4, 1, "AIC", 2.0)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(alpha.starts_with("[INVALID_CONFINT_ALPHA] "), "{alpha}");
    let criterion = ets_forecast_series(&timestamps, &values, 4, 1, "HQIC", 0.05)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        criterion.starts_with("[UNKNOWN_FORECAST_CRITERION] "),
        "{criterion}"
    );
    let non_finite = ets_forecast_series(
        &timestamps,
        &{
            let mut bad = values.clone();
            bad[2] = f64::NAN;
            bad
        },
        4,
        1,
        "AIC",
        0.05,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        non_finite.starts_with("[NON_FINITE_VALUE] "),
        "{non_finite}"
    );
}

#[wasm_bindgen_test]
fn unobserved_components_export_end_to_end_in_wasm() {
    let timestamps: Vec<i64> = (0..48).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (0..48)
        .map(|t| 20.0 + 0.2 * t as f64 + 3.0 * ((t % 12) as f64) + (t % 5) as f64)
        .collect();
    // Local level: [forecasts (3), lower (3), upper (3), loglik, aic,
    // bic, sigma2.irregular, sigma2.level].
    let flat = unobserved_components_forecast_series(
        &timestamps,
        &values,
        "local level",
        0,
        false,
        0,
        3,
        0.05,
    )
    .unwrap_or_else(|err| panic!("uc failed: {err:?}"));
    assert_eq!(flat.len(), 3 * 3 + 3 + 2);
    assert!(flat.iter().all(|value| value.is_finite()));
    for step in 0..3 {
        assert!(flat[3 + step] <= flat[step]);
        assert!(flat[step] <= flat[6 + step]);
    }
    // Deterministic: the multi-start search has no randomness.
    let repeat = unobserved_components_forecast_series(
        &timestamps,
        &values,
        "local level",
        0,
        false,
        0,
        3,
        0.05,
    )
    .unwrap();
    assert_eq!(flat, repeat);
    // Every documented menu entry runs; the seasonal/cycle/AR options
    // append their parameters.
    for (model, seasonal, cycle, ar) in [
        ("irregular", 0, false, 0),
        ("local linear trend", 12, false, 0),
        ("smooth trend", 4, true, 0),
        ("local level", 0, false, 1),
    ] {
        let case = unobserved_components_forecast_series(
            &timestamps,
            &values,
            model,
            seasonal,
            cycle,
            ar,
            2,
            0.1,
        )
        .unwrap_or_else(|err| panic!("uc {model} failed: {err:?}"));
        assert!(case.len() > 2 * 3 + 3);
        assert!(case.iter().all(|value| value.is_finite()));
    }
    let constant = unobserved_components_forecast_series(
        &timestamps,
        &[3.0; 48],
        "local level",
        0,
        false,
        0,
        1,
        0.05,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(constant.starts_with("[ZERO_VARIANCE] "), "{constant}");
    let short = unobserved_components_forecast_series(
        &timestamps[..8],
        &values[..8],
        "local level",
        0,
        false,
        0,
        1,
        0.05,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(short.starts_with("[INSUFFICIENT_SAMPLES] "), "{short}");
    let model =
        unobserved_components_forecast_series(&timestamps, &values, "bogus", 0, false, 0, 1, 0.05)
            .unwrap_err()
            .as_string()
            .unwrap_or_else(|| panic!("error should be a message"));
    assert!(model.starts_with("[UNKNOWN_UC_MODEL] "), "{model}");
    let period = unobserved_components_forecast_series(
        &timestamps,
        &values,
        "local level",
        1,
        false,
        0,
        1,
        0.05,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(period.starts_with("[INVALID_PERIOD] "), "{period}");
    // A caller period near u32::MAX must stay a domain error: it used to
    // overflow usize on 32-bit wasm when the two-cycle rule was formed as
    // `2 * seasonal_period`.
    let huge_period = unobserved_components_forecast_series(
        &timestamps,
        &values,
        "local level",
        u32::MAX,
        false,
        0,
        1,
        0.05,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        huge_period.starts_with("[INVALID_PERIOD] "),
        "{huge_period}"
    );
    let order = unobserved_components_forecast_series(
        &timestamps,
        &values,
        "local level",
        0,
        false,
        4,
        1,
        0.05,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(order.starts_with("[INVALID_UC_AR_ORDER] "), "{order}");
    let alpha = unobserved_components_forecast_series(
        &timestamps,
        &values,
        "local level",
        0,
        false,
        0,
        1,
        2.0,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(alpha.starts_with("[INVALID_CONFINT_ALPHA] "), "{alpha}");
    let non_finite = unobserved_components_forecast_series(
        &timestamps,
        &{
            let mut bad = values.clone();
            bad[2] = f64::NAN;
            bad
        },
        "local level",
        0,
        false,
        0,
        1,
        0.05,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        non_finite.starts_with("[NON_FINITE_VALUE] "),
        "{non_finite}"
    );
}

#[wasm_bindgen_test]
fn arima_family_exports_end_to_end_in_wasm() {
    let timestamps: Vec<i64> = (0..14).map(|i| i * 1_000).collect();
    let values = [
        3.0, 5.0, 4.0, 7.0, 6.0, 9.0, 8.0, 11.0, 10.0, 13.0, 12.0, 15.0, 14.0, 17.0,
    ];
    let exog = [
        0.5, -1.0, 2.0, 0.0, 1.0, -0.5, 1.5, 0.25, -2.0, 1.0, 0.75, -1.25, 2.5, 0.1,
    ];
    let future_exog = [0.3, -0.7];
    // ARIMA(1,0,1) with 95% prediction intervals:
    // [fc(2), lower(2), upper(2), mae, rmse, mape, aic, bic, p,q,P,Q]
    let arima = arima_forecast_series(
        &timestamps,
        &values,
        1,
        0,
        1,
        0,
        0,
        0,
        0,
        2,
        "",
        0,
        &[],
        &[],
        0,
        0.05,
    )
    .unwrap_or_else(|err| panic!("arima failed: {err:?}"));
    assert_eq!(arima.len(), 2 + 4 + 3 + 2 + 4);
    assert!(arima.iter().all(|v| v.is_finite()));
    assert!(arima[2] < arima[0] && arima[0] < arima[4]);
    assert_eq!(&arima[11..], &[1.0, 1.0, 0.0, 0.0]);
    // AR with exog (recursive) and direct multi-step AR both run.
    let ar_exog = ar_exog_forecast_series(&timestamps, &values, 2, 2, &exog, 1, &future_exog, 0.0)
        .unwrap_or_else(|err| panic!("ar exog failed: {err:?}"));
    assert_eq!(ar_exog.len(), 2 + 3);
    let direct = ar_direct_forecast_series(&timestamps, &values, 2, 2, &exog, 1, &future_exog, 0.0)
        .unwrap_or_else(|err| panic!("ar direct failed: {err:?}"));
    assert_eq!(direct.len(), 2 + 3);
    // Residual diagnostics on a literal residual series.
    let residuals = [
        1.0, -2.0, 0.5, 3.0, -1.0, 2.0, -0.5, 0.0, 1.5, -2.5, 0.75, -0.25, 2.25, -1.75,
    ];
    let diagnostics = residual_diagnostics_series(&timestamps, &residuals, 5, 2)
        .unwrap_or_else(|err| panic!("diagnostics failed: {err:?}"));
    assert_eq!(diagnostics.len(), 5 + 3);
    assert_eq!(diagnostics[7], 3.0);
}

#[wasm_bindgen_test]
fn arima_family_errors_carry_stable_codes_in_wasm() {
    let timestamps: Vec<i64> = (0..10).map(|i| i * 1_000).collect();
    let values: Vec<f64> = (1..=10).map(f64::from).collect();
    let seasonal = arima_forecast_series(
        &timestamps,
        &values,
        0,
        1,
        1,
        1,
        1,
        1,
        1,
        2,
        "",
        0,
        &[],
        &[],
        0,
        0.0,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        seasonal.starts_with("[INVALID_SEASONAL_ARIMA_PERIOD] "),
        "{seasonal}"
    );
    let future = arima_forecast_series(
        &timestamps,
        &values,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        2,
        "",
        0,
        &[0.0; 10],
        &[0.0],
        1,
        0.0,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        future.starts_with("[INVALID_FUTURE_EXOG_SHAPE] "),
        "{future}"
    );
    let model_df = residual_diagnostics_series(&timestamps, &values, 5, 5)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(model_df.starts_with("[INVALID_MODEL_DF] "), "{model_df}");
    let differencing = arima_forecast_series(
        &timestamps,
        &values,
        0,
        10,
        0,
        0,
        0,
        0,
        0,
        2,
        "",
        0,
        &[],
        &[],
        0,
        0.0,
    )
    .unwrap_err()
    .as_string()
    .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        differencing.starts_with("[INVALID_DIFFERENCING_ORDER] "),
        "{differencing}"
    );
    // Regression (§10.13 review): on wasm32 `horizon + order`
    // overflowed `usize` for order = u32::MAX and surfaced as
    // ArithmeticOverflow; the exact domain code must be
    // INSUFFICIENT_OBSERVATIONS on this target too.
    let direct = ar_direct_forecast_series(&timestamps, &values, u32::MAX, 1, &[], 0, &[], 0.0)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        direct.starts_with("[INSUFFICIENT_OBSERVATIONS] "),
        "unexpected direct oversized-order error: {direct}"
    );
}

#[wasm_bindgen_test]
fn var_exports_end_to_end_in_wasm() {
    // Well-conditioned 2-series sample (10 rows); the exact literals are
    // the native VAR unit-test sample, so all four exports have enough
    // observations and a positive-definite residual covariance.
    let rows = 10_usize;
    let endog = vec![
        0.0,
        0.0,
        0.47973458497302224,
        -0.09908081203503716,
        0.7540082676581744,
        -0.10322932478698771,
        0.9315680355276239,
        -0.04356860966531286,
        1.0969171389599282,
        0.05219155637978534,
        1.2797029218812623,
        0.08423403171560537,
        1.4393951149011848,
        0.14048068744682107,
        1.5347128729487316,
        0.25365304903263663,
        1.5573279420972852,
        0.29900401192175863,
        1.5278028547583877,
        0.3192483736790569,
    ];
    let exog = vec![
        0.0,
        0.26359734839807614,
        0.5091849015348685,
        0.7207354924039483,
        0.8859689506816564,
        0.9977039788758825,
        1.054648713412841,
        1.0615429408691623,
        1.028636313317906,
        0.9705600040299336,
    ];
    let future = vec![0.2, -0.3, 0.4];

    let fit = var_fit_series(&endog, 2, &exog, 1, 1)
        .unwrap_or_else(|err| panic!("VAR fit failed: {err:?}"));
    // params (4 regressors x 2 equations) + residuals + sigma_u + 4 ICs.
    assert_eq!(fit.len(), 4 * 2 + (rows - 1) * 2 + 4 + 4);
    assert!(fit.iter().all(|value| value.is_finite()));

    let selection = var_select_order_series(&endog, 2, &[], 0, 2)
        .unwrap_or_else(|err| panic!("VAR selection failed: {err:?}"));
    assert_eq!(selection.len(), 2 * 4 + 4);
    for selected in &selection[8..] {
        assert!((1.0..=2.0).contains(selected), "selected {selected}");
    }

    let forecast = var_forecast_series(&endog, 2, &exog, 1, 1, 3, &future)
        .unwrap_or_else(|err| panic!("VAR forecast failed: {err:?}"));
    assert_eq!(forecast.len(), 6);
    assert!(forecast.iter().all(|value| value.is_finite()));

    let irf = var_irf_fevd_series(&endog, 2, &[], 0, 1, 2)
        .unwrap_or_else(|err| panic!("VAR IRF/FEVD failed: {err:?}"));
    assert_eq!(irf.len(), 3 * 4 + 2 * 2 * 2);
    assert!(irf.iter().all(|value| value.is_finite()));

    let order = var_fit_series(&endog, 2, &[], 0, 0)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(order.starts_with("[INVALID_VAR_ORDER] "), "{order}");
    let shape = var_fit_series(&endog[..7], 2, &[], 0, 1)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(shape.starts_with("[INVALID_VAR_SHAPE] "), "{shape}");
}

#[wasm_bindgen_test]
fn varmax_exports_report_documented_layouts_and_errors() {
    // A small stationary 1-series sample keeps the wasm fit fast while
    // exercising the multivariate Kalman MLE end to end.
    let mut endog = Vec::new();
    let mut state = 0.2_f64;
    for t in 0..30 {
        state = 0.5 * state + ((t * 7 % 11) as f64 - 5.0) / 10.0;
        endog.push(state);
    }
    let fit = varmax_fit_series(&endog, 1, &[], 0, 1, 0, "c")
        .unwrap_or_else(|err| panic!("VARMAX fit failed: {err:?}"));
    // k = 1, d = 1, p = 1, q = 0, e = 0: m = 3 -> params + bse + 4.
    assert_eq!(fit.len(), 2 * 3 + 4);
    assert!(fit.iter().all(|value| value.is_finite()));
    let forecast = varmax_forecast_series(&endog, 1, &[], 0, 1, 0, "c", 3, &[], 0.05)
        .unwrap_or_else(|err| panic!("VARMAX forecast failed: {err:?}"));
    assert_eq!(forecast.len(), 3 * 3);
    assert!(forecast.iter().all(|value| value.is_finite()));
    // Every documented trend spelling is accepted: ""/"n" none, "c"
    // constant, "t" linear, "ct"/"tc" both.
    for (spelling, terms) in [
        ("", 0_usize),
        ("n", 0),
        ("c", 1),
        ("t", 1),
        ("ct", 2),
        ("tc", 2),
    ] {
        let output = varmax_fit_series(&endog, 1, &[], 0, 1, 0, spelling)
            .unwrap_or_else(|err| panic!("trend {spelling:?} rejected: {err:?}"));
        // k = 1, p = 1, q = 0, e = 0: m = terms + 2.
        assert_eq!(output.len(), 2 * (terms + 2) + 4, "trend {spelling:?}");
        assert!(output.iter().all(|value| value.is_finite()));
    }
    // Rank-deficient two-step OLS start (6 points, VARMAX(3, 0)): the
    // ridge fallback keeps the fit alive instead of SINGULAR_DESIGN.
    let rank_deficient = varmax_fit_series(&[0.4, 1.1, 0.2, 1.5, 0.7, 2.0], 1, &[], 0, 3, 0, "c")
        .unwrap_or_else(|err| panic!("rank-deficient VARMAX fit failed: {err:?}"));
    assert!(rank_deficient.iter().all(|value| value.is_finite()));
    let order = varmax_fit_series(&endog, 1, &[], 0, 0, 0, "c")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(order.starts_with("[INVALID_VARMAX_ORDER] "), "{order}");
    let trend = varmax_fit_series(&endog, 1, &[], 0, 1, 0, "quadratic")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(trend.starts_with("[UNKNOWN_TREND] "), "{trend}");
    let horizon = varmax_forecast_series(&endog, 1, &[], 0, 1, 0, "c", 0, &[], 0.0)
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(horizon.starts_with("[INVALID_HORIZON] "), "{horizon}");
    let short = varmax_fit_series(&[1.0], 1, &[], 0, 1, 0, "c")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(short.starts_with("[INSUFFICIENT_OBSERVATIONS] "), "{short}");
    let empty = varmax_fit_series(&[], 1, &[], 0, 1, 0, "c")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(empty.starts_with("[EMPTY_INPUT] "), "{empty}");
    // A distinct multi-row too-short case: 3 rows pass the state-order gate
    // for VARMAX(2, 0) but not the scalar observation/parameter gate.
    let too_short = varmax_fit_series(&endog[..3], 1, &[], 0, 2, 0, "c")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        too_short.starts_with("[INSUFFICIENT_OBSERVATIONS] "),
        "{too_short}"
    );
    // A perfect linear fit leaves a singular starting covariance.
    let singular = varmax_fit_series(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 1, &[], 0, 1, 0, "c")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        singular.starts_with("[SINGULAR_RESIDUAL_COVARIANCE] "),
        "{singular}"
    );
    // An explosive series with no trend is rejected at the stationarity
    // boundary with the documented code.
    let mut explosive = vec![1.0_f64];
    for _ in 0..60 {
        let last = *explosive.last().unwrap();
        explosive.push(last * 1.05 + 0.1);
    }
    let non_stationary = varmax_fit_series(&explosive, 1, &[], 0, 1, 0, "n")
        .unwrap_err()
        .as_string()
        .unwrap_or_else(|| panic!("error should be a message"));
    assert!(
        non_stationary.starts_with("[NON_STATIONARY_SYSTEM] "),
        "{non_stationary}"
    );
}
