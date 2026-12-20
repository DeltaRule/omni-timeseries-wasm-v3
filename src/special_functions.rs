//! Special functions behind the ADF/Phillips-Perron tests: the
//! regularised upper incomplete gamma at `a = 1/2`, the standard
//! normal CDF, and the `MacKinnon` response-surface
//! tables/p-values/critical values.

use crate::error::SeriesError;
use crate::validation::{finite_checked, AdfRegression, PpRegression, ZaRegression};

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

/// Standard normal quantile `Phi^{-1}(p)` for `0 < p < 1` (the
/// `scipy.stats.norm.ppf` / statsmodels `norm.ppf` inverse behind the
/// ACF/PACF confidence bands).
///
/// `Acklam`'s rational approximation (absolute error about 1e-9)
/// followed by Newton refinement against [`normal_cdf`] brings the
/// result to near machine precision over the probability range the
/// confidence-band caller can supply (`p = 1 - alpha / 2` with
/// `0 < alpha < 1`, refined for general `p` here too). Callers
/// guarantee the domain; out-of-domain inputs return NaN from the
/// refinement arithmetic and are rejected by the caller's
/// finite check.
#[allow(
    clippy::float_cmp,
    reason = "exact zero check on the Newton pdf: a zero pdf means the correction would divide by zero, so refinement stops"
)]
pub(crate) fn normal_ppf(p: f64) -> f64 {
    // Acklam's coefficients: central rational in (p - 1/2)^2, tail
    // rational in sqrt(-2 ln p) (mirrored for the upper tail).
    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_984_469_534e+02,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];
    const P_LOW: f64 = 0.024_25;
    let mut z = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - P_LOW {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    // Newton refinement against the exact CDF above: two steps are
    // ample from Acklam's starting point (the iterates stop early
    // once the correction is at rounding level).
    for _ in 0..3 {
        let pdf = (-0.5 * z * z).exp() / (2.0 * core::f64::consts::PI).sqrt();
        if pdf == 0.0 || !pdf.is_finite() {
            break;
        }
        let correction = (normal_cdf(z) - p) / pdf;
        z -= correction;
        if correction.abs() <= 1e-15 * z.abs().max(1.0) {
            break;
        }
    }
    z
}

/// Natural logarithm of the gamma function for `x > 0`, by the
/// recurrence shift to `z >= 10` plus the Stirling series
/// `(z - 1/2) ln z - z + (1/2) ln(2pi) + sum_k B_{2k}/(2k(2k-1)
/// z^{2k-1})` through `z^-13` (error far below 1e-12 at `z >= 10`).
/// Callers guarantee `x > 0`; the result is used only inside
/// [`gamma_q`] exponents.
pub(crate) fn log_gamma(x: f64) -> f64 {
    let stirling = |z: f64| -> f64 {
        let inv = 1.0 / z;
        let inv2 = inv * inv;
        // Bernoulli-number terms B2..B14 of the Stirling series.
        let series = inv
            * (1.0 / 12.0
                + inv2
                    * (-1.0 / 360.0
                        + inv2
                            * (1.0 / 1_260.0
                                + inv2
                                    * (-1.0 / 1_680.0
                                        + inv2
                                            * (1.0 / 1_188.0
                                                + inv2
                                                    * (-691.0 / 360_360.0
                                                        + inv2 * (1.0 / 156.0)))))));
        (z - 0.5) * z.ln() - z + 0.5 * (2.0 * core::f64::consts::PI).ln() + series
    };
    if x >= 10.0 {
        return stirling(x);
    }
    // ln Gamma(x) = ln Gamma(x + n) - sum_{k=0}^{n-1} ln(x + k),
    // with n the smallest count lifting x to >= 10 (x > 0 here).
    let mut shifted = x;
    let mut adjustment = 0.0_f64;
    while shifted < 10.0 {
        adjustment += shifted.ln();
        shifted += 1.0;
    }
    stirling(shifted) - adjustment
}

/// Regularised upper incomplete gamma `Q(a, x)` for `a > 0`, `x >= 0`
/// (series / continued-fraction expansions in the style of Numerical
/// Recipes `gser`/`gcf`): the chi-square survival function is
/// `Q(df/2, x/2)`. Callers guarantee the domain and finite-check the
/// result; `Q(a, 0) = 1`.
#[allow(
    clippy::many_single_char_names,
    reason = "single-letter names follow the Numerical Recipes continued-fraction transcription (ap, b, c, d, h, del); renaming would obscure parity with the published algorithm"
)]
pub(crate) fn gamma_q(a: f64, x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    if !x.is_finite() || !a.is_finite() || a <= 0.0 || x < 0.0 {
        return f64::NAN;
    }
    let exponent = -x + a * x.ln() - log_gamma(a);
    if x < a + 1.0 {
        // Series for the lower regularised gamma P(a, x); Q = 1 - P.
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..10_000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        let p_value = sum * exponent.exp();
        (1.0 - p_value).clamp(0.0, 1.0)
    } else {
        // Continued fraction (modified Lentz) for Q(a, x) directly.
        let tiny = 1e-300_f64;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=10_000 {
            let index = f64::from(i);
            let an = -index * (index - a);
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
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-16 {
                break;
            }
        }
        (exponent.exp() * h).clamp(0.0, 1.0)
    }
}

/// Continued fraction for the regularised incomplete beta
/// (Numerical Recipes `betacf`, modified Lentz), evaluated at
/// `x < (a + 1) / (a + b + 2)` where it converges quickly; the
/// caller swaps `(a, b, x) -> (b, a, 1 - x)` otherwise.
#[allow(
    clippy::many_single_char_names,
    reason = "single-letter names follow the Numerical Recipes transcription (a, b, x, qab, qap, qam, c, d, h); renaming would obscure parity with the published algorithm"
)]
fn beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    const MAX_ITERATIONS: u32 = 10_000;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < TINY {
        d = TINY;
    }
    d = 1.0 / d;
    let mut h = d;
    for m_index in 1..=MAX_ITERATIONS {
        let m = f64::from(m_index);
        let m2 = 2.0 * m;
        // Even step.
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        h *= d * c;
        // Odd step.
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < TINY {
            d = TINY;
        }
        c = 1.0 + aa / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let delta = d * c;
        h *= delta;
        if (delta - 1.0).abs() <= 1e-16 {
            break;
        }
    }
    h
}

/// Regularised incomplete beta `I_x(a, b)` for `a, b > 0`, `0 <= x <= 1`
/// (Numerical Recipes `betai`): the F-distribution survival function is
/// `I_{d2/(d2 + d1 f)}(d2/2, d1/2)`. Callers guarantee the domain;
/// out-of-domain inputs return the natural boundary values.
pub(crate) fn beta_i(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let log_factor =
        log_gamma(a + b) - log_gamma(a) - log_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let factor = log_factor.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        (factor * beta_continued_fraction(a, b, x) / a).clamp(0.0, 1.0)
    } else {
        (1.0 - factor * beta_continued_fraction(b, a, 1.0 - x) / b).clamp(0.0, 1.0)
    }
}

/// Chi-square survival function `P(X > statistic)` with `degrees`
/// degrees of freedom, through [`gamma_q`] (`Q(k/2, x/2)`).
pub(crate) fn chi2_sf(statistic: f64, degrees: f64) -> f64 {
    if statistic <= 0.0 {
        return 1.0;
    }
    gamma_q(0.5 * degrees, 0.5 * statistic)
}

/// F-distribution survival function `P(F > statistic)` for
/// `degrees_1`/`degrees_2` degrees of freedom, through [`beta_i`]
/// (`I_{d2/(d2 + d1 f)}(d2/2, d1/2)`).
pub(crate) fn f_sf(statistic: f64, degrees_1: f64, degrees_2: f64) -> f64 {
    if statistic <= 0.0 {
        return 1.0;
    }
    let x = degrees_2 / (degrees_2 + degrees_1 * statistic);
    beta_i(0.5 * degrees_2, 0.5 * degrees_1, x)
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

const ZA_TABLE_C: [(f64, f64); 48] = [
    (0.001, -6.78442),
    (0.1, -5.83192),
    (0.2, -5.68139),
    (0.3, -5.58461),
    (0.4, -5.51308),
    (0.5, -5.45043),
    (0.6, -5.39924),
    (0.7, -5.36023),
    (0.8, -5.33219),
    (0.9, -5.30294),
    (1.0, -5.27644),
    (2.5, -5.0334),
    (5.0, -4.81067),
    (7.5, -4.67636),
    (10.0, -4.56618),
    (12.5, -4.4813),
    (15.0, -4.40507),
    (17.5, -4.33947),
    (20.0, -4.28155),
    (22.5, -4.22683),
    (25.0, -4.1783),
    (27.5, -4.13101),
    (30.0, -4.08586),
    (32.5, -4.04455),
    (35.0, -4.0038),
    (37.5, -3.96144),
    (40.0, -3.92078),
    (42.5, -3.88178),
    (45.0, -3.84503),
    (47.5, -3.80549),
    (50.0, -3.77031),
    (52.5, -3.73209),
    (55.0, -3.696),
    (57.5, -3.65985),
    (60.0, -3.62126),
    (65.0, -3.5458),
    (70.0, -3.46848),
    (75.0, -3.38533),
    (80.0, -3.29112),
    (85.0, -3.17832),
    (90.0, -3.04165),
    (92.5, -2.95146),
    (95.0, -2.83179),
    (96.0, -2.76465),
    (97.0, -2.68624),
    (98.0, -2.57884),
    (99.0, -2.40044),
    (99.9, -1.88932),
];

const ZA_TABLE_T: [(f64, f64); 48] = [
    (0.001, -83.9094),
    (0.1, -13.8837),
    (0.2, -9.13205),
    (0.3, -6.32564),
    (0.4, -5.60803),
    (0.5, -5.38794),
    (0.6, -5.26585),
    (0.7, -5.18734),
    (0.8, -5.12756),
    (0.9, -5.07984),
    (1.0, -5.03421),
    (2.5, -4.65634),
    (5.0, -4.4058),
    (7.5, -4.25214),
    (10.0, -4.13678),
    (12.5, -4.03765),
    (15.0, -3.95185),
    (17.5, -3.87945),
    (20.0, -3.81295),
    (22.5, -3.75273),
    (25.0, -3.69836),
    (27.5, -3.64785),
    (30.0, -3.59819),
    (32.5, -3.55146),
    (35.0, -3.50522),
    (37.5, -3.45987),
    (40.0, -3.41672),
    (42.5, -3.37465),
    (45.0, -3.33394),
    (47.5, -3.29393),
    (50.0, -3.25316),
    (52.5, -3.21244),
    (55.0, -3.17124),
    (57.5, -3.13211),
    (60.0, -3.09204),
    (65.0, -3.01135),
    (70.0, -2.92897),
    (75.0, -2.83614),
    (80.0, -2.73893),
    (85.0, -2.6284),
    (90.0, -2.49611),
    (92.5, -2.41337),
    (95.0, -2.3082),
    (96.0, -2.25797),
    (97.0, -2.19648),
    (98.0, -2.1132),
    (99.0, -1.99138),
    (99.9, -1.67466),
];

const ZA_TABLE_CT: [(f64, f64); 48] = [
    (0.001, -38.178),
    (0.1, -6.43107),
    (0.2, -6.07279),
    (0.3, -5.95496),
    (0.4, -5.86254),
    (0.5, -5.77081),
    (0.6, -5.72541),
    (0.7, -5.68406),
    (0.8, -5.65163),
    (0.9, -5.60419),
    (1.0, -5.57556),
    (2.5, -5.29704),
    (5.0, -5.07332),
    (7.5, -4.93003),
    (10.0, -4.82668),
    (12.5, -4.73711),
    (15.0, -4.6602),
    (17.5, -4.5897),
    (20.0, -4.52855),
    (22.5, -4.471),
    (25.0, -4.42011),
    (27.5, -4.37387),
    (30.0, -4.32705),
    (32.5, -4.28126),
    (35.0, -4.23793),
    (37.5, -4.19822),
    (40.0, -4.158),
    (42.5, -4.11946),
    (45.0, -4.08064),
    (47.5, -4.04286),
    (50.0, -4.00489),
    (52.5, -3.96837),
    (55.0, -3.932),
    (57.5, -3.89496),
    (60.0, -3.85577),
    (65.0, -3.77795),
    (70.0, -3.69794),
    (75.0, -3.61852),
    (80.0, -3.52485),
    (85.0, -3.41665),
    (90.0, -3.28527),
    (92.5, -3.19724),
    (95.0, -3.08769),
    (96.0, -3.03088),
    (97.0, -2.96091),
    (98.0, -2.85581),
    (99.0, -2.71015),
    (99.9, -2.28767),
];

/// Zivot-Andrews (1992) simulated quantile table for one break
/// surface, as published in statsmodels `ZivotAndrewsUnitRoot`:
/// `(percentile, test statistic)` pairs, both ascending.
pub(crate) const fn za_table(regression: ZaRegression) -> &'static [(f64, f64)] {
    match regression {
        ZaRegression::Constant => &ZA_TABLE_C,
        ZaRegression::Trend => &ZA_TABLE_T,
        ZaRegression::ConstantTrend => &ZA_TABLE_CT,
    }
}

/// `numpy.interp` for an ascending knot axis, transcribed exactly:
/// clamp below/above the knots, otherwise `slope * (x - x_lo) + y_lo`
/// with `slope = (y_hi - y_lo) / (x_hi - x_lo)`. Both slices have the
/// same non-zero length and `xs` is strictly ascending.
fn linear_interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    let last = xs.len() - 1;
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[last] {
        return ys[last];
    }
    let mut hi = 1;
    while hi < last && xs[hi] < x {
        hi += 1;
    }
    let lo = hi - 1;
    let slope = (ys[hi] - ys[lo]) / (xs[hi] - xs[lo]);
    slope * (x - xs[lo]) + ys[lo]
}

/// The table's two ascending columns, `(percentiles, statistics)`.
fn za_columns(regression: ZaRegression) -> (Vec<f64>, Vec<f64>) {
    let table = za_table(regression);
    (
        table.iter().map(|&(percent, _)| percent).collect(),
        table.iter().map(|&(_, statistic)| statistic).collect(),
    )
}

/// Zivot-Andrews interpolated p-value, exactly statsmodels
/// `_za_crit`: `numpy.interp(statistic, statistics, percentiles) /
/// 100`. The table is simulated, so the value is a piecewise-linear
/// interpolation (clamped to the first/last percentile outside it),
/// not an exact tail probability.
pub(crate) fn za_p_value(statistic: f64, regression: ZaRegression) -> f64 {
    let (percentiles, statistics) = za_columns(regression);
    linear_interp(statistic, &statistics, &percentiles) / 100.0
}

/// Zivot-Andrews critical values at 1%, 5% and 10%, exactly
/// statsmodels `_za_crit`: `numpy.interp([1, 5, 10], percentiles,
/// statistics)` (the three percentiles are table knots, so these are
/// the published simulated quantiles).
pub(crate) fn za_critical_values(regression: ZaRegression) -> [f64; 3] {
    let (percentiles, statistics) = za_columns(regression);
    [
        linear_interp(1.0, &percentiles, &statistics),
        linear_interp(5.0, &percentiles, &statistics),
        linear_interp(10.0, &percentiles, &statistics),
    ]
}

/// `MacKinnon` ADF-t response-surface table for one Phillips-Perron
/// regression type: the p-value polynomials and finite-sample
/// critical-value coefficients arch fits to its 250,000-replication
/// unit-root simulations (`arch.unitroot.critical_values.dickey_fuller`
/// `adf_t_*`, the surfaces `arch.unitroot.PhillipsPerron` uses for its
/// default `test_type="tau"`). Coefficients are ordered by ascending
/// power, as in arch.
pub(crate) struct PpMackinnonTables {
    /// Critical-value coefficients for 1%, 5% and 10%, polynomials in
    /// `1 / nobs`.
    pub(crate) critical_coefficients: [[f64; 4]; 3],
    /// Statistic below which the small-p polynomial applies.
    pub(crate) star: f64,
    /// Small-p polynomial (ascending powers), evaluated at the
    /// statistic itself.
    pub(crate) small_p: [f64; 4],
    /// Large-p polynomial (ascending powers).
    pub(crate) large_p: [f64; 4],
}

pub(crate) const fn pp_mackinnon_tables(regression: PpRegression) -> PpMackinnonTables {
    match regression {
        // arch "c": adf_t_{small_p,large_p,star,cv_approx}["c"].
        PpRegression::Constant => PpMackinnonTables {
            critical_coefficients: [
                [-3.430_3, -6.543_25, -16.790_14, -78.748_77],
                [-2.861_53, -2.883_97, -4.857_08, -26.984_94],
                [-2.566_77, -1.543_55, -1.973_03, -14.183_17],
            ],
            star: -1.702_76,
            small_p: [
                2.308_678_903,
                1.588_493_406,
                0.088_008_983_88,
                0.005_489_394_431,
            ],
            large_p: [
                1.723_152_83,
                0.985_784_982_6,
                -0.014_066_694_98,
                0.034_815_967_22,
            ],
        },
        // arch "ct".
        PpRegression::Trend => PpMackinnonTables {
            critical_coefficients: [
                [-3.958_51, -9.149_92, -23.306_56, -194.987_45],
                [-3.410_43, -4.413_28, -7.991_16, -56.543],
                [-3.127_04, -2.596_59, -3.400_84, -28.096_64],
            ],
            star: -1.927_56,
            small_p: [
                3.505_829_042,
                1.832_153_392,
                0.117_654_050_5,
                0.006_822_842_442,
            ],
            large_p: [
                2.659_007_943,
                1.008_840_017,
                -0.052_850_775_57,
                0.021_715_173_28,
            ],
        },
    }
}

/// `MacKinnon` approximate p-value for a Phillips-Perron Z-tau
/// statistic, mirroring arch `_mackinnonp(..., dist_type="adf-t")`:
/// the piecewise polynomial split at `star`, then the standard normal
/// CDF. Infinite statistics short-circuit to the 0/1 bounds (arch
/// special-cases them because the bounds are infinite).
pub(crate) fn pp_mackinnon_p_value(statistic: f64, regression: PpRegression) -> f64 {
    if statistic == f64::INFINITY {
        return 1.0;
    }
    if statistic == f64::NEG_INFINITY {
        return 0.0;
    }
    if statistic.is_nan() {
        return f64::NAN;
    }
    let tables = pp_mackinnon_tables(regression);
    let argument = if statistic <= tables.star {
        let [c0, c1, c2, c3] = tables.small_p;
        ((c3 * statistic + c2) * statistic + c1) * statistic + c0
    } else {
        let [c0, c1, c2, c3] = tables.large_p;
        ((c3 * statistic + c2) * statistic + c1) * statistic + c0
    };
    normal_cdf(argument)
}

/// `MacKinnon` finite-sample PP critical values at 1%, 5%, 10%
/// (`mackinnoncrit(..., dist_type="adf-t")` at the PP regression
/// sample size `nobs = n - 1`), returned in arch's order.
pub(crate) fn pp_mackinnon_critical_values(
    observations: usize,
    regression: PpRegression,
) -> Result<[f64; 3], SeriesError> {
    #[allow(
        clippy::cast_precision_loss,
        reason = "regression sample size is far below 2^53"
    )]
    let inverse = 1.0 / observations as f64;
    let tables = pp_mackinnon_tables(regression);
    let mut values = [0.0_f64; 3];
    for (slot, coefficients) in values.iter_mut().zip(&tables.critical_coefficients) {
        let [c0, c1, c2, c3] = *coefficients;
        *slot = finite_checked(((c3 * inverse + c2) * inverse + c1) * inverse + c0)?;
    }
    Ok(values)
}

/// Probability of the 2.5% PP critical value.
const PP_CRITICAL_2P5_PROBABILITY: f64 = 0.025;

/// The 2.5% PP critical value: arch publishes only 1/5/10% critical-value
/// surfaces, so this is the exact crossing of arch's adf-t p-value
/// surface at probability 0.025, found by bisection. The p-value surface
/// is sample-size independent, so the finite-sample 1%/5% critical
/// values do not always straddle the crossing: for short series both can
/// lie below 0.025 (e.g. `n = 10` under `"c"`). The bracket therefore
/// starts from the asymptotic 1% value (always below the crossing) and
/// widens the upper end until it is above. The result satisfies
/// `p_value(critical_2p5pct) = 0.025` to machine precision, which is the
/// defining property of a critical value; the golden fixture generator
/// computes the same crossing over arch's own surface.
#[allow(
    clippy::float_cmp,
    reason = "exact equality here is the bisection's fixed-point termination test on the interval endpoints, not a value comparison"
)]
pub(crate) fn pp_mackinnon_critical_2p5(
    observations: usize,
    regression: PpRegression,
) -> Result<f64, SeriesError> {
    let [critical_1, critical_5, _] = pp_mackinnon_critical_values(observations, regression)?;
    // Asymptotic (1/n -> 0) 1% critical value, the first table coefficient.
    let asymptotic_1 = pp_mackinnon_tables(regression).critical_coefficients[0][0];
    let mut low = critical_1.min(critical_5).min(asymptotic_1);
    let mut high = critical_1.max(critical_5);
    if !low.is_finite() || !high.is_finite() {
        return Err(SeriesError::NonFiniteResult);
    }
    let mut step = (high - low).max(1.0);
    while pp_mackinnon_p_value(high, regression) <= PP_CRITICAL_2P5_PROBABILITY {
        high = finite_checked(high + step)?;
        step *= 2.0;
    }
    for _ in 0..200 {
        let middle = f64::midpoint(low, high);
        if middle == low || middle == high {
            break;
        }
        let p_value = pp_mackinnon_p_value(middle, regression);
        if !p_value.is_finite() {
            return Err(SeriesError::NonFiniteResult);
        }
        if p_value > PP_CRITICAL_2P5_PROBABILITY {
            high = middle;
        } else {
            low = middle;
        }
    }
    finite_checked(f64::midpoint(low, high))
}
