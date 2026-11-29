//! Sparse matrices (CSR) and a Jacobi-preconditioned conjugate-gradient solver for the
//! symmetric positive definite systems of the real scalar formulations (Laplace, F2, F4).
//!
//! Pure Rust, no dependency, deterministic (fixed summation order).
//!
//! The complex symmetric systems K + jω·M of the time-harmonic formulation F3 (K symmetric
//! positive definite, M symmetric positive semidefinite) are solved by the conjugate orthogonal
//! conjugate gradient method (COCG) with the Jacobi preconditioner, see [`solve_cocg`]. Its
//! matrix [`ComplexCsrMatrix`] stores real and imaginary parts as separate `f64` arrays on one
//! pattern, so the inner loops stay plain real arithmetic.
//!
//! References: Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM 2003,
//! Alg. 9.1 (preconditioned CG); H. A. van der Vorst, J. B. M. Melissen, "A Petrov–Galerkin
//! type method for solving Ax = b, where A is symmetric complex", IEEE Trans. Magn. 26 (1990)
//! 706–708 (COCG).

use jouleon_core::{Error, Result};

use crate::observe::{residual_fraction, unobserved, Observer, Tracker};

/// Square sparse matrix in compressed sparse row format. Entries are in the unit of the
/// assembled operator (e.g. S, F or 1/H for the stiffness matrices).
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    n: usize,
    row_ptr: Vec<usize>,
    cols: Vec<usize>,
    vals: Vec<f64>,
}

impl CsrMatrix {
    /// Builds an `n`×`n` matrix from (row, column, value) triplets; duplicates are summed.
    ///
    /// Errors ([`Error::InvalidParameter`]): an index ≥ `n` or a non-finite value.
    pub fn from_triplets(n: usize, mut triplets: Vec<(usize, usize, f64)>) -> Result<Self> {
        if let Some(&(i, j, v)) = triplets
            .iter()
            .find(|&&(i, j, v)| i >= n || j >= n || !v.is_finite())
        {
            return Err(Error::InvalidParameter(format!(
                "matrix entry ({i}, {j}) = {v} is out of range or not finite for size {n}"
            )));
        }
        triplets.sort_unstable_by_key(|a| (a.0, a.1));
        let mut row_ptr = vec![0; n + 1];
        let mut cols = Vec::with_capacity(triplets.len());
        let mut vals: Vec<f64> = Vec::with_capacity(triplets.len());
        let mut last: Option<(usize, usize)> = None;
        for (i, j, v) in triplets {
            if last == Some((i, j)) {
                *vals.last_mut().expect("entry pushed before") += v;
            } else {
                cols.push(j);
                vals.push(v);
                row_ptr[i + 1] += 1;
                last = Some((i, j));
            }
        }
        for i in 0..n {
            row_ptr[i + 1] += row_ptr[i];
        }
        Ok(Self {
            n,
            row_ptr,
            cols,
            vals,
        })
    }

    /// Number of rows (= columns).
    pub fn size(&self) -> usize {
        self.n
    }

    /// Number of stored entries.
    pub fn nnz(&self) -> usize {
        self.vals.len()
    }

    /// Entry (i, j); 0 when not stored or out of range.
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if i >= self.n {
            return 0.0;
        }
        let r = self.row_ptr[i]..self.row_ptr[i + 1];
        match self.cols[r.clone()].binary_search(&j) {
            Ok(k) => self.vals[r.start + k],
            Err(_) => 0.0,
        }
    }

    /// Stored entries of row `i` as (column, value).
    pub fn row(&self, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let r = self.row_ptr[i]..self.row_ptr[i + 1];
        self.cols[r.clone()]
            .iter()
            .copied()
            .zip(self.vals[r].iter().copied())
    }

    /// y = A·x. Errors when `x` has the wrong length.
    pub fn mul_vec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.n {
            return Err(Error::InvalidParameter(format!(
                "vector length {} does not match matrix size {}",
                x.len(),
                self.n
            )));
        }
        Ok((0..self.n)
            .map(|i| self.row(i).map(|(j, v)| v * x[j]).sum())
            .collect())
    }

    /// Quadratic form xᵀ·A·x (e.g. twice the stored energy for a stiffness matrix).
    pub fn energy(&self, x: &[f64]) -> Result<f64> {
        Ok(self.mul_vec(x)?.iter().zip(x).map(|(a, b)| a * b).sum())
    }
}

/// Options for [`solve_cg`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CgOptions {
    /// Stop when ‖b − A·x‖₂ ≤ `rel_tol`·‖b‖₂ (dimensionless, > 0). Default 1e-12.
    pub rel_tol: f64,
    /// Maximum iterations; `None`: 10·n + 100.
    pub max_iter: Option<usize>,
}

impl Default for CgOptions {
    fn default() -> Self {
        Self {
            rel_tol: 1e-12,
            max_iter: None,
        }
    }
}

/// Solves A·x = b for a symmetric positive definite `a` by conjugate gradients with the
/// Jacobi (diagonal) preconditioner, starting from x = 0.
///
/// Errors: [`Error::InvalidParameter`] for a size mismatch, non-finite `b` or a bad tolerance;
/// [`Error::SingularMatrix`] for a non-positive diagonal entry or a breakdown (pᵀAp ≤ 0, the
/// matrix is not positive definite); [`Error::NoConvergence`] when the tolerance is not
/// reached within the iteration limit.
pub fn solve_cg(a: &CsrMatrix, b: &[f64], options: &CgOptions) -> Result<Vec<f64>> {
    unobserved(1, |t| solve_cg_tracked(a, b, options, t))
}

/// [`solve_cg`] with a progress observer, called once per iteration (see
/// [`crate::observe`]); [`Control::Stop`](crate::observe::Control::Stop) ends the solve with
/// [`Error::Cancelled`].
///
/// Errors: those of [`solve_cg`], plus [`Error::Cancelled`].
pub fn solve_cg_observed(
    a: &CsrMatrix,
    b: &[f64],
    options: &CgOptions,
    observer: Observer<'_>,
) -> Result<Vec<f64>> {
    let mut t = Tracker::new(observer, 1);
    let x = solve_cg_tracked(a, b, options, &mut t)?;
    t.finish()?;
    Ok(x)
}

pub(crate) fn solve_cg_tracked(
    a: &CsrMatrix,
    b: &[f64],
    options: &CgOptions,
    tracker: &mut Tracker<'_>,
) -> Result<Vec<f64>> {
    let n = a.size();
    if b.len() != n {
        return Err(Error::InvalidParameter(format!(
            "right-hand side length {} does not match matrix size {n}",
            b.len()
        )));
    }
    if b.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidParameter(
            "right-hand side is not finite".into(),
        ));
    }
    if !(options.rel_tol > 0.0 && options.rel_tol.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "rel_tol must be > 0, got {}",
            options.rel_tol
        )));
    }
    let inv_diag: Vec<f64> = (0..n)
        .map(|i| {
            let d = a.get(i, i);
            if d > 0.0 {
                Ok(1.0 / d)
            } else {
                Err(Error::SingularMatrix)
            }
        })
        .collect::<Result<_>>()?;
    let dot = |x: &[f64], y: &[f64]| -> f64 { x.iter().zip(y).map(|(a, b)| a * b).sum() };
    let b_norm = dot(b, b).sqrt();
    let mut x = vec![0.0; n];
    if b_norm == 0.0 {
        return Ok(x);
    }
    let tol = options.rel_tol * b_norm;
    let max_iter = options.max_iter.unwrap_or(10 * n + 100);
    let mut r = b.to_vec();
    let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(r, d)| r * d).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    for it in 1..=max_iter {
        let ap = a.mul_vec(&p)?;
        let pap = dot(&p, &ap);
        if pap.is_nan() || pap <= 0.0 {
            return Err(Error::SingularMatrix);
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let r_norm = dot(&r, &r).sqrt();
        if r_norm <= tol {
            return Ok(x);
        }
        tracker.report(residual_fraction(r_norm / b_norm, options.rel_tol), it)?;
        for i in 0..n {
            z[i] = r[i] * inv_diag[i];
        }
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;
        rz = rz_new;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }
    Err(Error::NoConvergence {
        iterations: max_iter,
    })
}

/// Square complex sparse matrix A = A_re + j·A_im in CSR format with one pattern for both
/// parts. Entries are in the unit of the assembled operator (1/H for the F3 matrix
/// K + jω·M_σ of a planar model per unit length).
#[derive(Debug, Clone, PartialEq)]
pub struct ComplexCsrMatrix {
    n: usize,
    row_ptr: Vec<usize>,
    cols: Vec<usize>,
    re: Vec<f64>,
    im: Vec<f64>,
}

impl ComplexCsrMatrix {
    /// Builds an `n`×`n` matrix from (row, column, real part, imaginary part) triplets;
    /// duplicates are summed.
    ///
    /// Errors ([`Error::InvalidParameter`]): an index ≥ `n` or a non-finite value.
    pub fn from_triplets(n: usize, mut triplets: Vec<(usize, usize, f64, f64)>) -> Result<Self> {
        if let Some(&(i, j, a, b)) = triplets
            .iter()
            .find(|&&(i, j, a, b)| i >= n || j >= n || !a.is_finite() || !b.is_finite())
        {
            return Err(Error::InvalidParameter(format!(
                "matrix entry ({i}, {j}) = {a} + j{b} is out of range or not finite for size {n}"
            )));
        }
        triplets.sort_unstable_by_key(|a| (a.0, a.1));
        let mut row_ptr = vec![0; n + 1];
        let mut cols = Vec::with_capacity(triplets.len());
        let mut re: Vec<f64> = Vec::with_capacity(triplets.len());
        let mut im: Vec<f64> = Vec::with_capacity(triplets.len());
        let mut last: Option<(usize, usize)> = None;
        for (i, j, a, b) in triplets {
            if last == Some((i, j)) {
                *re.last_mut().expect("entry pushed before") += a;
                *im.last_mut().expect("entry pushed before") += b;
            } else {
                cols.push(j);
                re.push(a);
                im.push(b);
                row_ptr[i + 1] += 1;
                last = Some((i, j));
            }
        }
        for i in 0..n {
            row_ptr[i + 1] += row_ptr[i];
        }
        Ok(Self {
            n,
            row_ptr,
            cols,
            re,
            im,
        })
    }

    /// Number of rows (= columns).
    pub fn size(&self) -> usize {
        self.n
    }

    /// Number of stored entries.
    pub fn nnz(&self) -> usize {
        self.re.len()
    }

    /// Entry (i, j) as (real part, imaginary part); (0, 0) when not stored or out of range.
    pub fn get(&self, i: usize, j: usize) -> (f64, f64) {
        if i >= self.n {
            return (0.0, 0.0);
        }
        let r = self.row_ptr[i]..self.row_ptr[i + 1];
        match self.cols[r.clone()].binary_search(&j) {
            Ok(k) => (self.re[r.start + k], self.im[r.start + k]),
            Err(_) => (0.0, 0.0),
        }
    }

    /// y = A·x for x = x_re + j·x_im; returns (y_re, y_im). Errors on a length mismatch.
    pub fn mul_vec(&self, x_re: &[f64], x_im: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        if x_re.len() != self.n || x_im.len() != self.n {
            return Err(Error::InvalidParameter(format!(
                "vector length {}/{} does not match matrix size {}",
                x_re.len(),
                x_im.len(),
                self.n
            )));
        }
        let mut y_re = vec![0.0; self.n];
        let mut y_im = vec![0.0; self.n];
        self.mul_into(x_re, x_im, &mut y_re, &mut y_im);
        Ok((y_re, y_im))
    }

    fn mul_into(&self, x_re: &[f64], x_im: &[f64], y_re: &mut [f64], y_im: &mut [f64]) {
        for i in 0..self.n {
            let (mut sr, mut si) = (0.0, 0.0);
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.cols[k];
                let (a, b) = (self.re[k], self.im[k]);
                sr += a * x_re[j] - b * x_im[j];
                si += a * x_im[j] + b * x_re[j];
            }
            y_re[i] = sr;
            y_im[i] = si;
        }
    }
}

/// Result of [`solve_cocg`]: x = `re` + j·`im` and the number of iterations used.
#[derive(Debug, Clone, PartialEq)]
pub struct ComplexSolution {
    /// Real part of the solution (unit of b over the unit of A).
    pub re: Vec<f64>,
    /// Imaginary part of the solution (same unit).
    pub im: Vec<f64>,
    /// COCG iterations used.
    pub iterations: usize,
}

/// Solves A·x = b for a complex symmetric `a` (Aᵀ = A, not Hermitian) by COCG with the Jacobi
/// preconditioner, starting from x = 0. COCG is CG with the unconjugated bilinear form xᵀy;
/// for A = K + jω·M with K symmetric positive definite and M symmetric positive semidefinite
/// (the F3 matrices) it behaves like CG on K. Stopping rule: ‖b − A·x‖₂ ≤ `rel_tol`·‖b‖₂
/// (Hermitian norm of the recursively updated residual).
///
/// Errors: [`Error::InvalidParameter`] for a size mismatch, non-finite b or a bad tolerance;
/// [`Error::SingularMatrix`] for a zero diagonal entry or a breakdown (pᵀA·p = 0);
/// [`Error::NoConvergence`] when the tolerance is not reached within the iteration limit.
pub fn solve_cocg(
    a: &ComplexCsrMatrix,
    b_re: &[f64],
    b_im: &[f64],
    options: &CgOptions,
) -> Result<ComplexSolution> {
    unobserved(1, |t| solve_cocg_tracked(a, b_re, b_im, options, t))
}

/// [`solve_cocg`] with a progress observer, called once per iteration (see
/// [`crate::observe`]); [`Control::Stop`](crate::observe::Control::Stop) ends the solve with
/// [`Error::Cancelled`].
///
/// Errors: those of [`solve_cocg`], plus [`Error::Cancelled`].
pub fn solve_cocg_observed(
    a: &ComplexCsrMatrix,
    b_re: &[f64],
    b_im: &[f64],
    options: &CgOptions,
    observer: Observer<'_>,
) -> Result<ComplexSolution> {
    let mut t = Tracker::new(observer, 1);
    let x = solve_cocg_tracked(a, b_re, b_im, options, &mut t)?;
    t.finish()?;
    Ok(x)
}

pub(crate) fn solve_cocg_tracked(
    a: &ComplexCsrMatrix,
    b_re: &[f64],
    b_im: &[f64],
    options: &CgOptions,
    tracker: &mut Tracker<'_>,
) -> Result<ComplexSolution> {
    let n = a.size();
    if b_re.len() != n || b_im.len() != n {
        return Err(Error::InvalidParameter(format!(
            "right-hand side length {}/{} does not match matrix size {n}",
            b_re.len(),
            b_im.len()
        )));
    }
    if b_re.iter().chain(b_im).any(|v| !v.is_finite()) {
        return Err(Error::InvalidParameter(
            "right-hand side is not finite".into(),
        ));
    }
    if !(options.rel_tol > 0.0 && options.rel_tol.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "rel_tol must be > 0, got {}",
            options.rel_tol
        )));
    }
    // Inverse diagonal 1/d = conj(d)/|d|².
    let mut inv_re = vec![0.0; n];
    let mut inv_im = vec![0.0; n];
    for i in 0..n {
        let (dr, di) = a.get(i, i);
        let m = dr * dr + di * di;
        if !(m > 0.0 && m.is_finite()) {
            return Err(Error::SingularMatrix);
        }
        inv_re[i] = dr / m;
        inv_im[i] = -di / m;
    }
    let b_norm = norm2(b_re, b_im).sqrt();
    let mut x_re = vec![0.0; n];
    let mut x_im = vec![0.0; n];
    if b_norm == 0.0 {
        return Ok(ComplexSolution {
            re: x_re,
            im: x_im,
            iterations: 0,
        });
    }
    let tol2 = (options.rel_tol * b_norm).powi(2);
    let max_iter = options.max_iter.unwrap_or(10 * n + 100);
    let mut r_re = b_re.to_vec();
    let mut r_im = b_im.to_vec();
    let mut z_re = vec![0.0; n];
    let mut z_im = vec![0.0; n];
    let precondition = |r_re: &[f64], r_im: &[f64], z_re: &mut [f64], z_im: &mut [f64]| {
        for i in 0..n {
            z_re[i] = r_re[i] * inv_re[i] - r_im[i] * inv_im[i];
            z_im[i] = r_re[i] * inv_im[i] + r_im[i] * inv_re[i];
        }
    };
    precondition(&r_re, &r_im, &mut z_re, &mut z_im);
    let mut p_re = z_re.clone();
    let mut p_im = z_im.clone();
    let mut q_re = vec![0.0; n];
    let mut q_im = vec![0.0; n];
    let mut rho = tdot(&r_re, &r_im, &z_re, &z_im);
    for it in 1..=max_iter {
        a.mul_into(&p_re, &p_im, &mut q_re, &mut q_im);
        let pq = tdot(&p_re, &p_im, &q_re, &q_im);
        let pq_abs = pq.0.hypot(pq.1);
        if !(pq_abs > 0.0 && pq_abs.is_finite()) {
            return Err(Error::SingularMatrix);
        }
        let (ar, ai) = cdiv(rho, pq);
        for i in 0..n {
            x_re[i] += ar * p_re[i] - ai * p_im[i];
            x_im[i] += ar * p_im[i] + ai * p_re[i];
            r_re[i] -= ar * q_re[i] - ai * q_im[i];
            r_im[i] -= ar * q_im[i] + ai * q_re[i];
        }
        let r2 = norm2(&r_re, &r_im);
        if r2 <= tol2 {
            return Ok(ComplexSolution {
                re: x_re,
                im: x_im,
                iterations: it,
            });
        }
        tracker.report(residual_fraction(r2.sqrt() / b_norm, options.rel_tol), it)?;
        precondition(&r_re, &r_im, &mut z_re, &mut z_im);
        let rho_new = tdot(&r_re, &r_im, &z_re, &z_im);
        let (br, bi) = cdiv(rho_new, rho);
        if !(br.is_finite() && bi.is_finite()) {
            return Err(Error::SingularMatrix);
        }
        rho = rho_new;
        for i in 0..n {
            let (pr, pi) = (p_re[i], p_im[i]);
            p_re[i] = z_re[i] + br * pr - bi * pi;
            p_im[i] = z_im[i] + br * pi + bi * pr;
        }
    }
    Err(Error::NoConvergence {
        iterations: max_iter,
    })
}

/// Unconjugated product xᵀy = Σ x_i·y_i of complex vectors, as (re, im).
fn tdot(xr: &[f64], xi: &[f64], yr: &[f64], yi: &[f64]) -> (f64, f64) {
    let (mut sr, mut si) = (0.0, 0.0);
    for k in 0..xr.len() {
        sr += xr[k] * yr[k] - xi[k] * yi[k];
        si += xr[k] * yi[k] + xi[k] * yr[k];
    }
    (sr, si)
}

/// Squared Hermitian norm Σ |x_i|².
fn norm2(xr: &[f64], xi: &[f64]) -> f64 {
    xr.iter().zip(xi).map(|(a, b)| a * a + b * b).sum()
}

/// Complex division a/b of (re, im) pairs.
fn cdiv((ar, ai): (f64, f64), (br, bi): (f64, f64)) -> (f64, f64) {
    let m = br * br + bi * bi;
    ((ar * br + ai * bi) / m, (ai * br - ar * bi) / m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triplets_are_summed_and_sorted() {
        let a = CsrMatrix::from_triplets(
            2,
            vec![
                (1, 1, 2.0),
                (0, 0, 1.0),
                (0, 1, -1.0),
                (1, 1, 1.0),
                (1, 0, -1.0),
            ],
        )
        .unwrap();
        assert_eq!(a.nnz(), 4);
        assert_eq!(a.get(1, 1), 3.0);
        assert_eq!(a.mul_vec(&[1.0, 2.0]).unwrap(), vec![-1.0, 5.0]);
    }

    #[test]
    fn bad_triplets_are_errors() {
        assert!(CsrMatrix::from_triplets(2, vec![(2, 0, 1.0)]).is_err());
        assert!(CsrMatrix::from_triplets(2, vec![(0, 0, f64::NAN)]).is_err());
    }

    #[test]
    fn cg_solves_the_1d_laplacian_exactly() {
        // tridiag(−1, 2, −1)·x = 1 has the closed-form solution x_i = i·(n + 1 − i)/2
        // (i = 1..n): the second difference of a quadratic is exact.
        let n = 50;
        let mut t = Vec::new();
        for i in 0..n {
            t.push((i, i, 2.0));
            if i + 1 < n {
                t.push((i, i + 1, -1.0));
                t.push((i + 1, i, -1.0));
            }
        }
        let a = CsrMatrix::from_triplets(n, t).unwrap();
        let x = solve_cg(&a, &vec![1.0; n], &CgOptions::default()).unwrap();
        for (k, xi) in x.iter().enumerate() {
            let i = (k + 1) as f64;
            let exact = i * ((n + 1) as f64 - i) / 2.0;
            assert!((xi - exact).abs() < 1e-9 * exact, "{k}: {xi} vs {exact}");
        }
    }

    #[test]
    fn cg_reports_indefinite_and_non_converging_systems() {
        let a = CsrMatrix::from_triplets(2, vec![(0, 0, 1.0), (1, 1, -1.0)]).unwrap();
        assert_eq!(
            solve_cg(&a, &[1.0, 1.0], &CgOptions::default()),
            Err(Error::SingularMatrix)
        );
        let a =
            CsrMatrix::from_triplets(2, vec![(0, 0, 1.0), (0, 1, 0.9), (1, 0, 0.9), (1, 1, 1.0)])
                .unwrap();
        let opt = CgOptions {
            rel_tol: 1e-14,
            max_iter: Some(1),
        };
        assert_eq!(
            solve_cg(&a, &[1.0, 0.0], &opt),
            Err(Error::NoConvergence { iterations: 1 })
        );
    }
    #[test]
    fn cocg_solves_a_complex_symmetric_system() {
        // A = T + j·I with T = tridiag(−1, 2, −1): for x = (1 + j)·1 the product is
        // A·x = (1 + j)·(T·1) + j·(1 + j)·1 with T·1 = (1, 0, …, 0, 1), so an interior row
        // of b is j·(1 + j) = −1 + j (hand value).
        let n = 40;
        let mut t = Vec::new();
        for i in 0..n {
            t.push((i, i, 2.0, 1.0));
            if i + 1 < n {
                t.push((i, i + 1, -1.0, 0.0));
                t.push((i + 1, i, -1.0, 0.0));
            }
        }
        let a = ComplexCsrMatrix::from_triplets(n, t).unwrap();
        let (br, bi) = a.mul_vec(&vec![1.0; n], &vec![1.0; n]).unwrap();
        assert_eq!((br[5], bi[5]), (-1.0, 1.0));
        assert_eq!((br[0], bi[0]), (0.0, 2.0));
        let x = solve_cocg(&a, &br, &bi, &CgOptions::default()).unwrap();
        for i in 0..n {
            assert!((x.re[i] - 1.0).abs() < 1e-10 && (x.im[i] - 1.0).abs() < 1e-10);
        }
        assert!(x.iterations > 0);
    }

    #[test]
    fn cocg_rejects_bad_input() {
        let a = ComplexCsrMatrix::from_triplets(2, vec![(0, 0, 1.0, 0.0)]).unwrap();
        assert_eq!(
            solve_cocg(&a, &[1.0, 1.0], &[0.0, 0.0], &CgOptions::default()),
            Err(Error::SingularMatrix)
        );
        assert!(solve_cocg(&a, &[1.0], &[0.0], &CgOptions::default()).is_err());
        assert!(ComplexCsrMatrix::from_triplets(2, vec![(0, 3, 1.0, 0.0)]).is_err());
        assert!(ComplexCsrMatrix::from_triplets(2, vec![(0, 0, 1.0, f64::NAN)]).is_err());
    }
}
