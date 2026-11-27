//! Sparse matrices (CSR) and a Jacobi-preconditioned conjugate-gradient solver for the
//! symmetric positive definite systems of the real scalar formulations (Laplace, F2, F4).
//!
//! Pure Rust, no dependency, deterministic (fixed summation order). Complex and indefinite
//! systems (time-harmonic F3) need a direct solver and are added with that formulation.
//!
//! Reference: Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM 2003,
//! Alg. 9.1 (preconditioned CG).

use jouleon_core::{Error, Result};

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
    for _ in 0..max_iter {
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
        if dot(&r, &r).sqrt() <= tol {
            return Ok(x);
        }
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
}
