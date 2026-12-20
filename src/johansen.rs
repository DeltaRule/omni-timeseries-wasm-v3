//! Johansen cointegration rank test over a flat multi-column matrix
//! (contract §10.18): VAR(`k_ar_diff`) auxiliary regressions by QR,
//! the product-moment matrices `S00/S01/S11/S10`, the generalized
//! eigenproblem `|lambda S11 - S10 S00^-1 S01| = 0`, and the trace /
//! maximum-eigenvalue statistics with the 90/95/99% critical values.
//!
//! The layout, validation order and work budget are documented on
//! `johansen_cointegration_series` in `src/ffi.rs` and in
//! `docs/data-contract.md` §10.18. Every numerical step mirrors
//! `statsmodels.tsa.vector_ar.vecm.coint_johansen` (pinned 0.15.0):
//! the two-stage detrending by `det_order`, the lagged-difference
//! auxiliary regressions, the moment matrices with divisor `T`, the
//! eigenproblem and the `d' S11 d = I` eigenvector normalisation. The
//! crate's finite-or-error policy replaces statsmodels' NaN/inf
//! fallbacks (singular moment matrices, eigenvalues at or above one)
//! with catchable errors.

use std::cmp::Ordering;

use crate::error::SeriesError;
use crate::limits::{
    MAX_DESIGN_ENTRIES, MAX_JOHANSEN_VISITS, MAX_MULTISERIES_ENTRIES, MAX_QR_WORK,
};
use crate::stats::least_squares_qr;
use crate::validation::{checked_work, finite_checked};
use crate::var::cholesky_lower;

/// Number of series the Johansen critical-value tables cover
/// (statsmodels `c_sja`/`c_sjt` are tabulated for `1..=12`).
const MAX_JOHANSEN_SERIES: u32 = 12;

/// Trace-statistic critical values at the 90/95/99% levels
/// (`statsmodels.tsa.coint_tables.tjcp0/1/2`, MacKinnon-Haug-Michelis
/// 1999), indexed `[det_order + 1][n_series - 1][level]`.
const TRACE_CRITICAL_VALUES: [[[f64; 3]; 12]; 3] = [
    [
        [2.9762, 4.1296, 6.9406],
        [10.4741, 12.3212, 16.364],
        [21.7781, 24.2761, 29.5147],
        [37.0339, 40.1749, 46.5716],
        [56.2839, 60.0627, 67.6367],
        [79.5329, 83.9383, 92.7136],
        [106.7351, 111.7797, 121.7375],
        [137.9954, 143.6691, 154.7977],
        [173.2292, 179.5199, 191.8122],
        [212.4721, 219.4051, 232.8291],
        [255.6732, 263.2603, 277.9962],
        [302.9054, 311.1288, 326.9716],
    ],
    [
        [2.7055, 3.8415, 6.6349],
        [13.4294, 15.4943, 19.9349],
        [27.0669, 29.7961, 35.4628],
        [44.4929, 47.8545, 54.6815],
        [65.8202, 69.8189, 77.8202],
        [91.109, 95.7542, 104.9637],
        [120.3673, 125.6185, 135.9825],
        [153.6341, 159.529, 171.0905],
        [190.8714, 197.3772, 210.0366],
        [232.103, 239.2468, 253.2526],
        [277.374, 285.1402, 300.2821],
        [326.5354, 334.9795, 351.215],
    ],
    [
        [2.7055, 3.8415, 6.6349],
        [16.1619, 18.3985, 23.1485],
        [32.0645, 35.0116, 41.0815],
        [51.6492, 55.2459, 62.5202],
        [75.1027, 79.3422, 87.7748],
        [102.4674, 107.3429, 116.9829],
        [133.7852, 139.278, 150.0778],
        [169.0618, 175.1584, 187.1891],
        [208.3582, 215.1268, 228.2226],
        [251.6293, 259.0267, 273.3838],
        [298.8836, 306.8988, 322.4264],
        [350.1125, 358.719, 375.3203],
    ],
];

/// Maximum-eigenvalue-statistic critical values at the 90/95/99%
/// levels (`statsmodels.tsa.coint_tables.ejcp0/1/2`), indexed
/// `[det_order + 1][n_series - 1][level]`.
const MAX_EIGEN_CRITICAL_VALUES: [[[f64; 3]; 12]; 3] = [
    [
        [2.9762, 4.1296, 6.9406],
        [9.4748, 11.2246, 15.0923],
        [15.7175, 17.7961, 22.2519],
        [21.837, 24.1592, 29.0609],
        [27.916, 30.4428, 35.7359],
        [33.9271, 36.6301, 42.2333],
        [39.9085, 42.7679, 48.6606],
        [45.893, 48.8795, 55.0335],
        [51.8528, 54.9629, 61.3449],
        [57.7954, 61.0404, 67.6415],
        [63.7248, 67.0756, 73.8856],
        [69.6513, 73.0946, 80.0937],
    ],
    [
        [2.7055, 3.8415, 6.6349],
        [12.2971, 14.2639, 18.52],
        [18.8928, 21.1314, 25.865],
        [25.1236, 27.5858, 32.7172],
        [31.2379, 33.8777, 39.3693],
        [37.2786, 40.0763, 45.8662],
        [43.2947, 46.2299, 52.3069],
        [49.2855, 52.3622, 58.6634],
        [55.2412, 58.4332, 64.996],
        [61.2041, 64.504, 71.2525],
        [67.1307, 70.5392, 77.4877],
        [73.0563, 76.5734, 83.7105],
    ],
    [
        [2.7055, 3.8415, 6.6349],
        [15.0006, 17.1481, 21.7465],
        [21.8731, 24.2522, 29.2631],
        [28.2398, 30.8151, 36.193],
        [34.4202, 37.1646, 42.8612],
        [40.5244, 43.4183, 49.4095],
        [46.5583, 49.5875, 55.8171],
        [52.5858, 55.7302, 62.1741],
        [58.5316, 61.8051, 68.503],
        [64.5292, 67.904, 74.7434],
        [70.463, 73.9355, 81.0678],
        [76.4081, 79.9878, 87.2395],
    ],
];

/// Convert a `u32` count to the host `usize`, erroring instead of
/// truncating on a narrower host.
fn count_to_usize(value: u32) -> Result<usize, SeriesError> {
    usize::try_from(value).map_err(|_| SeriesError::ArithmeticOverflow)
}

/// Convert a `usize` to `u128` for a work counter without a lossy cast.
fn work(value: usize) -> u128 {
    u128::try_from(value).unwrap_or(u128::MAX)
}

/// Deterministic work charge per `k x k` eigen solve, in units of
/// `k^3`: the sweep loop is hard-capped at 100 sweeps (each an
/// `O(k^3)` rotation pass) and the surrounding reduction/normalisation
/// adds a few more `k^3` solves, so 128 bounds the whole eigen stage.
const JACOBI_SWEEP_CHARGE: u128 = 128;

/// Subtract the OLS fit on `[x, 1]` (`det_order = 1`) or the mean
/// (`det_order = 0`) from every column; `-1` leaves the matrix as is
/// (statsmodels `detrend(y, order)` with `np.vander(linspace(-1, 1))`).
fn detrend_columns(
    matrix: &mut [f64],
    rows: usize,
    columns: usize,
    det_order: i32,
) -> Result<(), SeriesError> {
    if det_order == -1 {
        return Ok(());
    }
    if det_order == 0 {
        for column in 0..columns {
            let mut sum = 0.0_f64;
            for row in 0..rows {
                sum += matrix[row * columns + column];
            }
            #[allow(
                clippy::cast_precision_loss,
                reason = "row counts of an in-memory matrix are far below 2^53, so f64 is exact here"
            )]
            let mean = finite_checked(sum / rows as f64)?;
            for row in 0..rows {
                matrix[row * columns + column] -= mean;
            }
        }
        return Ok(());
    }
    // statsmodels uses np.linspace(-1, 1, rows); any affine transform
    // of the row index spans the same trend. The caller validates
    // det_order, so only 1 can reach here (rows >= 2 always).
    debug_assert_eq!(det_order, 1);
    debug_assert!(rows >= 2);
    for column in 0..columns {
        let mut augmented = vec![0.0_f64; rows * 3];
        for row in 0..rows {
            #[allow(
                clippy::cast_precision_loss,
                reason = "row counts of an in-memory matrix are far below 2^53, so f64 is exact here"
            )]
            let position = row as f64;
            #[allow(
                clippy::cast_precision_loss,
                reason = "row counts of an in-memory matrix are far below 2^53, so f64 is exact here"
            )]
            let span = (rows - 1) as f64;
            augmented[row * 3] = -1.0 + 2.0 * position / span;
            augmented[row * 3 + 1] = 1.0;
            augmented[row * 3 + 2] = matrix[row * columns + column];
        }
        let (beta, _, _) = least_squares_qr(&mut augmented, rows, 2, false)?;
        for row in 0..rows {
            #[allow(
                clippy::cast_precision_loss,
                reason = "row counts of an in-memory matrix are far below 2^53, so f64 is exact here"
            )]
            let position = row as f64;
            #[allow(
                clippy::cast_precision_loss,
                reason = "row counts of an in-memory matrix are far below 2^53, so f64 is exact here"
            )]
            let span = (rows - 1) as f64;
            let x = -1.0 + 2.0 * position / span;
            matrix[row * columns + column] =
                finite_checked(matrix[row * columns + column] - beta[0] * x - beta[1])?;
        }
    }
    Ok(())
}

/// Residuals of `target` on `design` by Householder QR (statsmodels
/// `resid(y, x)`; an empty design returns the target unchanged).
fn residualise(
    design: &[f64],
    rows: usize,
    parameters: usize,
    target: &[f64],
) -> Result<Vec<f64>, SeriesError> {
    if parameters == 0 {
        return Ok(target.to_vec());
    }
    let stride = parameters + 1;
    let mut augmented = vec![0.0_f64; rows * stride];
    for row in 0..rows {
        augmented[row * stride..row * stride + parameters]
            .copy_from_slice(&design[row * parameters..(row + 1) * parameters]);
        augmented[row * stride + parameters] = target[row];
    }
    let (beta, _, _) = least_squares_qr(&mut augmented, rows, parameters, false)?;
    let mut residual = vec![0.0_f64; rows];
    for row in 0..rows {
        let mut fitted = 0.0_f64;
        for column in 0..parameters {
            fitted += design[row * parameters + column] * beta[column];
        }
        residual[row] = finite_checked(target[row] - fitted)?;
    }
    Ok(residual)
}

/// `left' right`, row-major, checked finite.
fn cross_product(
    left: &[f64],
    right: &[f64],
    rows: usize,
    size: usize,
) -> Result<Vec<f64>, SeriesError> {
    let mut product = vec![0.0_f64; size * size];
    for row in 0..rows {
        for i in 0..size {
            let left_value = left[row * size + i];
            for j in 0..size {
                let slot = &mut product[i * size + j];
                *slot += left_value * right[row * size + j];
                if !slot.is_finite() {
                    return Err(SeriesError::NonFiniteResult);
                }
            }
        }
    }
    Ok(product)
}

/// Solve the lower-triangular system `L X = B` where `L` is
/// `size x size` and `B` is `size x columns` (both row-major); the
/// solution is `size x columns`.
fn solve_lower(
    lower: &[f64],
    size: usize,
    rhs: &[f64],
    columns: usize,
) -> Result<Vec<f64>, SeriesError> {
    let mut solution = vec![0.0_f64; size * columns];
    for column in 0..columns {
        for row in 0..size {
            let mut sum = rhs[row * columns + column];
            for inner in 0..row {
                sum -= lower[row * size + inner] * solution[inner * columns + column];
            }
            let pivot = lower[row * size + row];
            debug_assert!(pivot != 0.0, "a Cholesky factor has positive pivots");
            solution[row * columns + column] = finite_checked(sum / pivot)?;
        }
    }
    Ok(solution)
}

/// Solve the upper-triangular system `U X = B` where `U` is
/// `size x size` and `B` is `size x columns` (both row-major); the
/// solution is `size x columns`.
fn solve_upper(
    upper: &[f64],
    size: usize,
    rhs: &[f64],
    columns: usize,
) -> Result<Vec<f64>, SeriesError> {
    let mut solution = vec![0.0_f64; size * columns];
    for column in 0..columns {
        for row in (0..size).rev() {
            let mut sum = rhs[row * columns + column];
            for inner in row + 1..size {
                sum -= upper[row * size + inner] * solution[inner * columns + column];
            }
            let pivot = upper[row * size + row];
            debug_assert!(pivot != 0.0, "a Cholesky factor has positive pivots");
            solution[row * columns + column] = finite_checked(sum / pivot)?;
        }
    }
    Ok(solution)
}

/// Cyclic Jacobi eigendecomposition of a symmetric `n x n` matrix.
///
/// Returns `(eigenvalues, eigenvectors)` with the eigenvectors as
/// columns of a row-major `n x n` matrix (entry `(row, column)` at
/// `row * n + column`). Rotations converge quadratically; the sweep
/// cap is a guard, not an expected path.
#[allow(
    clippy::many_single_char_names,
    reason = "the Jacobi rotation uses the standard mathematical names (p, q, a_pq, c, s, t) from the textbook formulas; renaming them would obscure the algorithm"
)]
pub(crate) fn symmetric_eigen(m: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), SeriesError> {
    let mut a = m.to_vec();
    let mut vectors = vec![0.0_f64; n * n];
    for index in 0..n {
        vectors[index * n + index] = 1.0;
    }
    if n > 1 {
        let mut converged = false;
        for _ in 0..100 {
            let mut off_diagonal = 0.0_f64;
            let mut diagonal = 0.0_f64;
            for row in 0..n {
                diagonal += a[row * n + row] * a[row * n + row];
                for column in 0..row {
                    off_diagonal += a[row * n + column] * a[row * n + column];
                }
            }
            if !off_diagonal.is_finite() || !diagonal.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            if off_diagonal <= 1e-30 * (1.0 + diagonal) {
                converged = true;
                break;
            }
            for p in 0..n - 1 {
                for q in p + 1..n {
                    let apq = a[p * n + q];
                    if apq == 0.0 {
                        continue;
                    }
                    let app = a[p * n + p];
                    let aqq = a[q * n + q];
                    let theta = (aqq - app) / (2.0 * apq);
                    let t = if theta >= 0.0 {
                        1.0 / (theta + (1.0 + theta * theta).sqrt())
                    } else {
                        -1.0 / (-theta + (1.0 + theta * theta).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;
                    for row in 0..n {
                        if row != p && row != q {
                            let arp = a[row * n + p];
                            let arq = a[row * n + q];
                            a[row * n + p] = c * arp - s * arq;
                            a[row * n + q] = s * arp + c * arq;
                            a[p * n + row] = a[row * n + p];
                            a[q * n + row] = a[row * n + q];
                        }
                    }
                    a[p * n + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                    a[q * n + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                    a[p * n + q] = 0.0;
                    a[q * n + p] = 0.0;
                    for row in 0..n {
                        let vrp = vectors[row * n + p];
                        let vrq = vectors[row * n + q];
                        vectors[row * n + p] = c * vrp - s * vrq;
                        vectors[row * n + q] = s * vrp + c * vrq;
                    }
                }
            }
            for entry in &a {
                if !entry.is_finite() {
                    return Err(SeriesError::NonFiniteResult);
                }
            }
        }
        if !converged {
            return Err(SeriesError::NonFiniteResult);
        }
    }
    let mut eigenvalues = Vec::with_capacity(n);
    for index in 0..n {
        eigenvalues.push(finite_checked(a[index * n + index])?);
    }
    Ok((eigenvalues, vectors))
}

/// Generalized eigenproblem `S11^-1 S10 S00^-1 S01 v = lambda v`
/// solved through the symmetric reduction
/// `C = L11^-1 S10 L00^-T` (`S11 = L11 L11'`, `S00 = L00 L00'`):
/// `C C' w = lambda w` is symmetric PSD and `v = L11^-T w` satisfies
/// `v' S11 v = w' w = 1`. `S11` is `size11 x size11`, `S00` is
/// `size00 x size00` and `S10` is `size11 x size00` (the VECM's
/// cointegration block is the rectangular case; the Johansen test is
/// the square one).
///
/// Returns `(eigenvalues descending, eigenvectors as columns)`.
pub(crate) fn generalized_eigen_vectors(
    s11: &[f64],
    size11: usize,
    s10: &[f64],
    s00: &[f64],
    size00: usize,
) -> Result<(Vec<f64>, Vec<f64>), SeriesError> {
    let l11 = cholesky_lower(s11, size11)?;
    let l00 = cholesky_lower(s00, size00)?;
    // x = L11^-1 S10  (size11 x size00)
    let x = solve_lower(&l11, size11, s10, size00)?;
    // xt = x'  (size00 x size11)
    let mut x_transposed = vec![0.0_f64; size00 * size11];
    for row in 0..size11 {
        for column in 0..size00 {
            x_transposed[column * size11 + row] = x[row * size00 + column];
        }
    }
    // ct = L00^-1 x'  (size00 x size11)
    let ct = solve_lower(&l00, size00, &x_transposed, size11)?;
    // g = ct' ct = C C'
    let mut g = vec![0.0_f64; size11 * size11];
    for i in 0..size11 {
        for j in 0..size11 {
            let mut sum = 0.0_f64;
            for inner in 0..size00 {
                sum += ct[inner * size11 + i] * ct[inner * size11 + j];
            }
            g[i * size11 + j] = finite_checked(sum)?;
        }
    }
    let (eigenvalues, eigenvectors) = symmetric_eigen(&g, size11)?;
    let mut order: Vec<usize> = (0..size11).collect();
    order.sort_by(|&left, &right| {
        eigenvalues[right]
            .partial_cmp(&eigenvalues[left])
            .unwrap_or(Ordering::Equal)
    });
    let mut sorted_values = Vec::with_capacity(size11);
    let mut sorted_vectors = vec![0.0_f64; size11 * size11];
    for (position, &index) in order.iter().enumerate() {
        sorted_values.push(eigenvalues[index]);
        for row in 0..size11 {
            sorted_vectors[row * size11 + position] = eigenvectors[row * size11 + index];
        }
    }
    // v = L11^-T w (upper-triangular solve of L11^T v = w).
    let mut l11_transposed = vec![0.0_f64; size11 * size11];
    for row in 0..size11 {
        for column in 0..size11 {
            l11_transposed[row * size11 + column] = l11[column * size11 + row];
        }
    }
    let vectors = solve_upper(&l11_transposed, size11, &sorted_vectors, size11)?;
    Ok((sorted_values, vectors))
}

/// Square generalized eigenproblem wrapper for the Johansen test:
/// [`generalized_eigen_vectors`] followed by the documented per-column
/// sign pin (first non-zero entry positive). statsmodels flips only the
/// whole matrix, leaving LAPACK's per-column signs arbitrary; pinning
/// each column is a stronger deterministic rule that makes parity
/// checkable.
fn generalized_eigen(
    s11: &[f64],
    s10: &[f64],
    s00: &[f64],
    size: usize,
) -> Result<(Vec<f64>, Vec<f64>), SeriesError> {
    let (values, mut vectors) = generalized_eigen_vectors(s11, size, s10, s00, size)?;
    for column in 0..size {
        for row in 0..size {
            let value = vectors[row * size + column];
            if value != 0.0 {
                if value < 0.0 {
                    for entry in 0..size {
                        vectors[entry * size + column] = -vectors[entry * size + column];
                    }
                }
                break;
            }
        }
    }
    Ok((values, vectors))
}

/// Johansen cointegration rank test (contract §10.18).
///
/// `endog` is the flat row-major `rows x n_series` observation matrix
/// (no timestamp axis), `k_ar_diff >= 0` the number of lagged
/// differences in the auxiliary VAR, and `det_order` selects the
/// deterministic terms (`-1` none, `0` constant, `1` linear trend),
/// exactly as `statsmodels.tsa.vector_ar.vecm.coint_johansen`.
///
/// The flat output is
/// `[eig (k), evec (k*k), trace (k), max_eig (k), trace_cv (k*3),
/// max_eig_cv (k*3)]`: eigenvalues in decreasing order,
/// eigenvectors row-major with column `j` the `j`-th cointegrating
/// relation (normalised `d' S11 d = I` and sign-pinned), the two
/// statistic vectors by rank `0..k-1`, then each critical-value matrix
/// rank-major with the 90/95/99% levels.
#[allow(
    clippy::too_many_lines,
    reason = "one cohesive Johansen pipeline: validation, work accounting, two-stage detrending, auxiliary regressions, moment matrices, eigenproblem and flat output; splitting it would thread the same buffers through helpers for no reuse"
)]
pub(crate) fn compute_johansen_cointegration(
    endog: &[f64],
    n_series: u32,
    k_ar_diff: u32,
    det_order: i32,
) -> Result<Vec<f64>, SeriesError> {
    let n_series = count_to_usize(n_series)?;
    if n_series == 0 {
        return Err(SeriesError::InvalidVarShape {
            entries: endog.len(),
            n_series: 0,
        });
    }
    if endog.is_empty() {
        return Err(SeriesError::EmptyInput);
    }
    if !endog.len().is_multiple_of(n_series) {
        return Err(SeriesError::InvalidVarShape {
            entries: endog.len(),
            n_series: u32::try_from(n_series).unwrap_or(u32::MAX),
        });
    }
    for (index, value) in endog.iter().enumerate() {
        if !value.is_finite() {
            return Err(SeriesError::NonFiniteValue { index });
        }
    }
    if !(-1..=1).contains(&det_order) {
        return Err(SeriesError::InvalidDetOrder { det_order });
    }
    if n_series > usize::try_from(MAX_JOHANSEN_SERIES).unwrap_or(usize::MAX) {
        return Err(SeriesError::UnsupportedSeriesCount {
            n_series: u32::try_from(n_series).unwrap_or(u32::MAX),
            limit: MAX_JOHANSEN_SERIES,
        });
    }
    let observations = endog.len() / n_series;
    let deterministic = usize::from(det_order >= 0);
    // The lag/row arithmetic is done in u64 first so a huge
    // `k_ar_diff` gives the same INSUFFICIENT_OBSERVATIONS error on
    // 32-bit wasm and 64-bit native (instead of overflowing `usize`).
    let lag_order = u64::from(k_ar_diff);
    let observations64 = u64::try_from(observations).unwrap_or(u64::MAX);
    let series64 = u64::try_from(n_series).unwrap_or(u64::MAX);
    let parameters64 = series64
        .saturating_mul(lag_order)
        .saturating_add(u64::from(det_order >= 0));
    let rows64 = observations64.saturating_sub(lag_order.saturating_add(1));
    if rows64 == 0 || rows64 <= parameters64 {
        return Err(SeriesError::InsufficientObservations {
            observations: usize::try_from(rows64).unwrap_or(usize::MAX),
            parameters: usize::try_from(parameters64).unwrap_or(usize::MAX),
        });
    }
    let k_ar_diff = usize::try_from(lag_order).unwrap_or(usize::MAX);
    let rows = usize::try_from(rows64).unwrap_or(usize::MAX);
    let parameters = usize::try_from(parameters64).unwrap_or(usize::MAX);
    // `parameters < rows <= observations`, so this cannot overflow.
    let lag_columns = n_series * k_ar_diff;
    // Deterministic work: the level detrending, the auxiliary QR
    // regressions, the moment-matrix cross products, and the
    // eigen/normalisation sweeps.
    let qr_parameters = parameters
        .checked_add(1)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    // det_order = -1 detrends nothing; 0 is one mean pass plus one
    // subtraction per entry; 1 is a 3-column Householder QR per series
    // (the trend+intercept design) plus the update pass.
    let detrend_terms = match det_order {
        -1 => 0,
        0 => 2,
        _ => 9,
    };
    let detrend_work = work(observations)
        .checked_mul(work(n_series))
        .and_then(|value| value.checked_mul(work(detrend_terms)))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    // Every target column of both stages is residualised on the SAME
    // design, so it is factorised 2 * n_series times (each factorisation
    // is a QR of the `rows x qr_parameters` augmented design).
    let qr_work = work(2)
        .checked_mul(work(n_series))
        .and_then(|value| value.checked_mul(work(rows)))
        .and_then(|value| value.checked_mul(work(qr_parameters).pow(2)))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let moment_work = work(rows)
        .checked_mul(work(2 * n_series * n_series))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let eigen_work = work(n_series)
        .pow(3)
        .checked_mul(JACOBI_SWEEP_CHARGE)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    let total_work = detrend_work
        .checked_add(qr_work)
        .and_then(|value| value.checked_add(moment_work))
        .and_then(|value| value.checked_add(eigen_work))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    checked_work(
        "johansen_cointegration_series",
        total_work,
        MAX_JOHANSEN_VISITS,
    )?;
    // The auxiliary design is `rows x (parameters + 1)` (design plus
    // the target column), once per target.
    let design_entries = rows
        .checked_mul(qr_parameters)
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if design_entries > MAX_DESIGN_ENTRIES {
        return Err(SeriesError::DesignTooLarge {
            entries: work(design_entries),
            limit: MAX_DESIGN_ENTRIES,
        });
    }
    checked_work("johansen_cointegration_series", qr_work, MAX_QR_WORK)?;
    let output_entries = n_series
        .checked_mul(n_series)
        .and_then(|value| value.checked_add(9 * n_series))
        .ok_or(SeriesError::ArithmeticOverflow)?;
    if output_entries > MAX_MULTISERIES_ENTRIES {
        return Err(SeriesError::TooManyEntries {
            count: work(output_entries),
            limit: MAX_MULTISERIES_ENTRIES,
        });
    }

    // Stage 1: detrend the levels (statsmodels detrend(endog, det_order)).
    let mut levels = endog.to_vec();
    detrend_columns(&mut levels, observations, n_series, det_order)?;

    // First differences of the detrended levels.
    let difference_rows = observations - 1;
    let mut differences = vec![0.0_f64; difference_rows * n_series];
    for row in 0..difference_rows {
        for column in 0..n_series {
            differences[row * n_series + column] = finite_checked(
                levels[(row + 1) * n_series + column] - levels[row * n_series + column],
            )?;
        }
    }

    // Stage 2: auxiliary regressions. Regressors are the lagged
    // differences (lag 1 block first) plus the deterministic column;
    // targets are the aligned difference and the lagged level
    // (statsmodels `lagmat(dx, p)[p:]`, `dx[p:]`, `endog[:n-p][1:]`).
    let mut z = vec![0.0_f64; rows * lag_columns];
    for row in 0..rows {
        let time = k_ar_diff + row;
        for lag in 1..=k_ar_diff {
            for column in 0..n_series {
                z[row * lag_columns + (lag - 1) * n_series + column] =
                    differences[(time - lag) * n_series + column];
            }
        }
    }
    let mut dx = vec![0.0_f64; rows * n_series];
    let mut lx = vec![0.0_f64; rows * n_series];
    for row in 0..rows {
        for column in 0..n_series {
            dx[row * n_series + column] = differences[(k_ar_diff + row) * n_series + column];
            lx[row * n_series + column] = levels[(1 + row) * n_series + column];
        }
    }
    // statsmodels detrends z/dx/lx by a constant when det_order >= 0.
    // The deterministic column is appended after the detrending (a
    // demeaned constant would be all zeros): residualising on
    // `[z_demeaned, 1]` equals statsmodels' `resid(dx_demeaned, z_demeaned)`.
    let auxiliary_order = if det_order >= 0 { 0 } else { -1 };
    detrend_columns(&mut z, rows, lag_columns, auxiliary_order)?;
    detrend_columns(&mut dx, rows, n_series, auxiliary_order)?;
    detrend_columns(&mut lx, rows, n_series, auxiliary_order)?;
    let mut design = vec![0.0_f64; rows * parameters];
    for row in 0..rows {
        design[row * parameters..row * parameters + lag_columns]
            .copy_from_slice(&z[row * lag_columns..(row + 1) * lag_columns]);
        if deterministic == 1 {
            design[row * parameters + lag_columns] = 1.0;
        }
    }
    let mut r0t = vec![0.0_f64; rows * n_series];
    let mut rkt = vec![0.0_f64; rows * n_series];
    for column in 0..n_series {
        let dx_column: Vec<f64> = (0..rows).map(|row| dx[row * n_series + column]).collect();
        let lx_column: Vec<f64> = (0..rows).map(|row| lx[row * n_series + column]).collect();
        let dx_residual = residualise(&design, rows, parameters, &dx_column)?;
        let lx_residual = residualise(&design, rows, parameters, &lx_column)?;
        for row in 0..rows {
            r0t[row * n_series + column] = dx_residual[row];
            rkt[row * n_series + column] = lx_residual[row];
        }
    }

    // Stage 3: product-moment matrices with divisor T.
    #[allow(
        clippy::cast_precision_loss,
        reason = "row counts of an in-memory matrix are far below 2^53, so f64 is exact here"
    )]
    let divisor = rows as f64;
    let mut s00 = cross_product(&r0t, &r0t, rows, n_series)?;
    let mut s11 = cross_product(&rkt, &rkt, rows, n_series)?;
    let mut s10 = cross_product(&rkt, &r0t, rows, n_series)?;
    for entry in s00.iter_mut().chain(s11.iter_mut()).chain(s10.iter_mut()) {
        *entry = finite_checked(*entry / divisor)?;
    }

    // Stage 4: generalized eigenproblem and statistics.
    let (eigenvalues, eigenvectors) = generalized_eigen(&s11, &s10, &s00, n_series)?;
    let mut trace = vec![0.0_f64; n_series];
    let mut max_eigen = vec![0.0_f64; n_series];
    #[allow(
        clippy::cast_precision_loss,
        reason = "row counts of an in-memory matrix are far below 2^53, so f64 is exact here"
    )]
    let sample = rows as f64;
    for rank in 0..n_series {
        let mut cumulative = 0.0_f64;
        for value in &eigenvalues[rank..] {
            if *value >= 1.0 || !value.is_finite() {
                return Err(SeriesError::NonFiniteResult);
            }
            cumulative += (-*value).ln_1p();
        }
        trace[rank] = finite_checked(-sample * cumulative)?;
        max_eigen[rank] = finite_checked(-sample * (-eigenvalues[rank]).ln_1p())?;
    }

    // Stage 5: flat output in the documented layout.
    let table = usize::try_from(det_order + 1).unwrap_or(0);
    let mut output = Vec::with_capacity(output_entries);
    output.extend_from_slice(&eigenvalues);
    output.extend_from_slice(&eigenvectors);
    output.extend_from_slice(&trace);
    output.extend_from_slice(&max_eigen);
    for rank in 0..n_series {
        let remaining = n_series - rank;
        output.extend_from_slice(&TRACE_CRITICAL_VALUES[table][remaining - 1]);
    }
    for rank in 0..n_series {
        let remaining = n_series - rank;
        output.extend_from_slice(&MAX_EIGEN_CRITICAL_VALUES[table][remaining - 1]);
    }
    Ok(output)
}
