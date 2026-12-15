//! Special functions behind the ADF test: the regularised upper
//! incomplete gamma at `a = 1/2`, the standard normal CDF, and the
//! `MacKinnon` response-surface tables/p-values/critical values.

use crate::error::SeriesError;
use crate::validation::{finite_checked, AdfRegression};

/// Regularised upper incomplete gamma `Q(1/2, x) = erfc(sqrt(x))`, for
/// `x >= 0` (series / continued-fraction expansions in the style of
/// Numerical Recipes, specialised to `a = 1/2` so `ln Gamma(1/2)` is
/// the constant `ln(sqrt(pi))`). Accurate to near machine precision.
#[allow(
    clippy::many_single_char_names,
    reason = "single-letter names follow the Numerical Recipes continued-fraction transcription (modified Lentz: x, b, c, d, h); renaming would obscure parity with the published algorithm"
)]
pub(crate) fn gamma_q_half(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if !x.is_finite() {
        return 0.0;
    }
    let exponent = -x + 0.5 * x.ln() - 0.5 * core::f64::consts::PI.ln();
    if x < 1.5 {
        // Series for the lower regularised gamma P(1/2, x); Q = 1 - P.
        let mut ap = 0.5_f64;
        let mut sum = 2.0_f64;
        let mut delta = sum;
        for _ in 0..10_000 {
            ap += 1.0;
            delta *= x / ap;
            sum += delta;
            if delta.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        let p_value = sum * exponent.exp();
        (1.0 - p_value).clamp(0.0, 1.0)
    } else {
        // Continued fraction (modified Lentz) for Q(1/2, x) directly.
        let tiny = 1e-300_f64;
        let mut b = x + 0.5;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=10_000 {
            let index = f64::from(i);
            let an = -index * (index - 0.5);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() <= 1e-16 {
                break;
            }
        }
        (exponent.exp() * h).clamp(0.0, 1.0)
    }
}

/// Standard normal CDF `Phi(z) = 0.5 * erfc(-z / sqrt(2))`, evaluated
/// through [`gamma_q_half`] so both tails keep full precision.
pub(crate) fn normal_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    let q = gamma_q_half(0.5 * z * z);
    if z < 0.0 {
        0.5 * q
    } else {
        1.0 - 0.5 * q
    }
}

/// `MacKinnon` response-surface tables for one ADF regression type
/// (`MacKinnon` 1994 p-value surfaces; `MacKinnon` 2010 critical-value
/// surfaces), as published in statsmodels `tsa/adfvalues.py` for the
/// single-series case (`N = 1`). Coefficients are ordered by ascending
/// power: critical values are polynomials in `1 / nobs`, p-value
/// surfaces are polynomials in the test statistic.
pub(crate) struct MackinnonTables {
    pub(crate) critical_coefficients: [[f64; 4]; 3],
    pub(crate) upper_bound: f64,
    pub(crate) lower_bound: f64,
    pub(crate) star: f64,
    pub(crate) small_p: [f64; 3],
    pub(crate) large_p: [f64; 4],
}

pub(crate) const fn mackinnon_tables(regression: AdfRegression) -> MackinnonTables {
    match regression {
        AdfRegression::Constant => MackinnonTables {
            critical_coefficients: [
                [-3.430_35, -6.539_3, -16.786, -79.433],
                [-2.861_54, -2.890_3, -4.234, -40.04],
                [-2.566_77, -1.538_4, -2.809, 0.0],
            ],
            upper_bound: 2.74,
            lower_bound: -18.83,
            star: -1.61,
            small_p: [2.165_9, 1.441_2, 0.038_269],
            large_p: [1.733_9, 0.932_02, -0.127_45, -0.010_368],
        },
        AdfRegression::ConstantTrend => MackinnonTables {
            critical_coefficients: [
                [-3.958_77, -9.053_1, -28.428, -134.155],
                [-3.410_49, -4.390_4, -9.036, -45.374],
                [-3.127_05, -2.585_6, -3.925, -22.38],
            ],
            upper_bound: 0.7,
            lower_bound: -16.18,
            star: -2.89,
            small_p: [3.251_2, 1.604_7, 0.049_588],
            large_p: [2.526_1, 0.616_54, -0.379_56, -0.060_285],
        },
        AdfRegression::ConstantTrendQuadratic => MackinnonTables {
            critical_coefficients: [
                [-4.371_13, -11.588_2, -35.819, -334.047],
                [-3.832_39, -5.905_7, -12.49, -118.284],
                [-3.553_26, -3.659_6, -5.293, -63.559],
            ],
            upper_bound: 0.54,
            lower_bound: -17.17,
            star: -3.21,
            small_p: [4.000_3, 1.658, 0.048_288],
            large_p: [3.077_8, 0.495_29, -0.414_77, -0.059_359],
        },
        AdfRegression::None => MackinnonTables {
            critical_coefficients: [
                [-2.565_74, -2.235_8, -3.627, 0.0],
                [-1.941, -0.268_6, -3.365, 31.223],
                [-1.616_82, 0.265_6, -2.714, 25.364],
            ],
            upper_bound: f64::INFINITY,
            lower_bound: -19.04,
            star: -1.04,
            small_p: [0.634_4, 1.237_8, 0.032_496],
            large_p: [0.479_7, 0.935_57, -0.069_99, 0.033_066],
        },
    }
}

/// `MacKinnon` approximate p-value for an ADF t-statistic, mirroring
/// statsmodels `mackinnonp` exactly (bounds, star split, normal CDF of
/// the response-surface polynomial).
pub(crate) fn mackinnon_p_value(statistic: f64, tables: &MackinnonTables) -> f64 {
    if statistic > tables.upper_bound {
        return 1.0;
    }
    if statistic < tables.lower_bound {
        return 0.0;
    }
    let argument = if statistic <= tables.star {
        let [c0, c1, c2] = tables.small_p;
        (c2 * statistic + c1) * statistic + c0
    } else {
        let [c0, c1, c2, c3] = tables.large_p;
        ((c3 * statistic + c2) * statistic + c1) * statistic + c0
    };
    normal_cdf(argument)
}

/// `MacKinnon` finite-sample critical values at 1%, 5%, 10%
/// (`mackinnoncrit` with the ADF regression sample size as `nobs`).
pub(crate) fn mackinnon_critical_values(
    tables: &MackinnonTables,
    observations: usize,
) -> Result<[f64; 3], SeriesError> {
    #[allow(
        clippy::cast_precision_loss,
        reason = "regression sample size is far below 2^53"
    )]
    let inverse = 1.0 / observations as f64;
    let mut values = [0.0_f64; 3];
    for (slot, coefficients) in values.iter_mut().zip(&tables.critical_coefficients) {
        let [c0, c1, c2, c3] = *coefficients;
        *slot = finite_checked(((c3 * inverse + c2) * inverse + c1) * inverse + c0)?;
    }
    Ok(values)
}
