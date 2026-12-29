//! Sparse matrices (CSR) and a preconditioned conjugate-gradient solver for the symmetric
//! positive definite systems of the real scalar formulations (Laplace, F2, F4, F5, F6).
//!
//! Pure Rust, no dependency, deterministic (fixed summation order).
//!
//! The complex symmetric systems K + jω·M of the time-harmonic formulation F3 (K symmetric
//! positive definite, M symmetric positive semidefinite) are solved by the conjugate orthogonal
//! conjugate gradient method (COCG), see [`solve_cocg`]. Its matrix [`ComplexCsrMatrix`]
//! stores real and imaginary parts as separate `f64` arrays on one pattern, so the inner loops
//! stay plain real arithmetic.
//!
//! **Preconditioners** ([`Preconditioner`]). The default is the incomplete LDLᵀ factorisation
//! without fill-in, IC(0): L has the pattern of the strict lower triangle of A, D is diagonal,
//! and (L·D·Lᵀ)_ij = a_ij on the pattern of A (Saad §10.3.2, Alg. 10.4 in LDLᵀ form; for the
//! complex symmetric F3 matrix the same recursion without conjugation, so M = L·D·Lᵀ stays
//! complex symmetric as COCG needs). P1 stiffness matrices on meshes with obtuse angles are not
//! M-matrices and IC(0) can break down (a pivot d_i ≤ 0); the factorisation is then retried
//! with the diagonal scaled by 1 + α, α ∈ {1e-3, 1e-2, 1e-1, 1} (Manteuffel's shifted
//! incomplete Cholesky, Math. Comp. 34 (1980) 473–497), and the Jacobi (diagonal)
//! preconditioner is used when every shift fails. The preconditioner only changes the
//! iteration count, not the solution (same stopping rule on the true residual norm).
//!
//! References: Saad, *Iterative Methods for Sparse Linear Systems*, 2nd ed., SIAM 2003,
//! Alg. 9.1 (preconditioned CG), §10.3 (incomplete factorisations); H. A. van der Vorst,
//! J. B. M. Melissen, "A Petrov–Galerkin type method for solving Ax = b, where A is symmetric
//! complex", IEEE Trans. Magn. 26 (1990) 706–708 (COCG).

use std::ops::{Add, Div, Mul, Sub};
use std::sync::Arc;

use jouleon_core::{Error, Result};
use num_complex::Complex64;

use crate::direct::{Analysis, Factor, MAX_FACTOR_BYTES};
use crate::observe::{residual_fraction, unobserved, Observer, Tracker};

/// Compressed rows (row starts, columns, values) of an `n`×`n` matrix from (row, column, value)
/// contributions with indices < `n`; `add` sums duplicates in the order of the contributions.
///
/// The contributions are first distributed over the rows by counting, then every (short) row is
/// sorted: O(entries) instead of one sort over all contributions.
fn compress<V: Copy>(
    n: usize,
    entries: impl ExactSizeIterator<Item = (usize, usize, V)> + Clone,
    add: impl Fn(V, V) -> V,
) -> (Vec<usize>, Vec<usize>, Vec<V>) {
    let mut start = vec![0; n + 1];
    for (i, _, _) in entries.clone() {
        start[i + 1] += 1;
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut next = start.clone();
    let mut by_row: Vec<(usize, usize)> = vec![(0, 0); entries.len()];
    let mut values = Vec::with_capacity(entries.len());
    for (k, (i, j, v)) in entries.enumerate() {
        by_row[next[i]] = (j, k);
        next[i] += 1;
        values.push(v);
    }
    let mut row_ptr = Vec::with_capacity(n + 1);
    row_ptr.push(0);
    let mut cols: Vec<usize> = Vec::new();
    let mut vals: Vec<V> = Vec::new();
    for i in 0..n {
        let row = &mut by_row[start[i]..start[i + 1]];
        // (column, number of the contribution): the order of duplicates is kept.
        row.sort_unstable();
        let first = cols.len();
        for &(j, k) in row.iter() {
            if cols.len() > first && cols[cols.len() - 1] == j {
                let last = vals.len() - 1;
                vals[last] = add(vals[last], values[k]);
            } else {
                cols.push(j);
                vals.push(values[k]);
            }
        }
        row_ptr.push(cols.len());
    }
    (row_ptr, cols, vals)
}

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
    pub fn from_triplets(n: usize, triplets: Vec<(usize, usize, f64)>) -> Result<Self> {
        if let Some(&(i, j, v)) = triplets
            .iter()
            .find(|&&(i, j, v)| i >= n || j >= n || !v.is_finite())
        {
            return Err(Error::InvalidParameter(format!(
                "matrix entry ({i}, {j}) = {v} is out of range or not finite for size {n}"
            )));
        }
        let (row_ptr, cols, vals) = compress(n, triplets.iter().copied(), |a, b| a + b);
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
        let mut y = vec![0.0; self.n];
        self.mul_into(x, &mut y);
        Ok(y)
    }

    /// y = A·x into `y` (lengths not checked: callers pass n).
    fn mul_into(&self, x: &[f64], y: &mut [f64]) {
        for (i, yi) in y.iter_mut().enumerate() {
            let mut s = 0.0;
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                s += self.vals[k] * x[self.cols[k]];
            }
            *yi = s;
        }
    }

    /// Quadratic form xᵀ·A·x (e.g. twice the stored energy for a stiffness matrix).
    pub fn energy(&self, x: &[f64]) -> Result<f64> {
        Ok(self.mul_vec(x)?.iter().zip(x).map(|(a, b)| a * b).sum())
    }
}

/// A matrix that is assembled many times from contributions at the same places (time steps,
/// Newton steps): the places are searched once, afterwards the values are only added up.
#[derive(Debug, Clone)]
pub(crate) struct FixedPattern {
    /// Matrix with the pattern and the values 0.
    empty: CsrMatrix,
    /// Index of every contribution in the stored entries.
    places: Vec<usize>,
}

impl FixedPattern {
    /// Pattern of the contributions at the (row, column) pairs `at` of an `n`×`n` matrix.
    ///
    /// Errors ([`Error::InvalidParameter`]): an index ≥ `n`.
    pub(crate) fn new(n: usize, at: impl Iterator<Item = (usize, usize)> + Clone) -> Result<Self> {
        let empty = CsrMatrix::from_triplets(n, at.clone().map(|(i, j)| (i, j, 0.0)).collect())?;
        let places = at
            .map(|(i, j)| {
                let row = empty.row_ptr[i]..empty.row_ptr[i + 1];
                // Every pair is stored: the matrix was built from the same list.
                row.start + empty.cols[row].partition_point(|&c| c < j)
            })
            .collect();
        Ok(Self { empty, places })
    }

    /// The matrix with the contributions `values`, in the order of the pairs of
    /// [`FixedPattern::new`].
    ///
    /// Errors ([`Error::InvalidParameter`]): another number of values, a non-finite sum.
    pub(crate) fn matrix(&self, values: impl Iterator<Item = f64>) -> Result<CsrMatrix> {
        let mut a = self.empty.clone();
        let mut values = values;
        let mut count = 0;
        for (&k, v) in self.places.iter().zip(&mut values) {
            a.vals[k] += v;
            count += 1;
        }
        count += values.count();
        if count != self.places.len() || a.vals.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "matrix assembly: {count} contributions for {} places, or a value is not finite",
                self.places.len()
            )));
        }
        Ok(a)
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

/// Preconditioner of [`solve_pcg`] and [`solve_cocg_with`] (see the [module docs](self)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Preconditioner {
    /// Diagonal (Jacobi) scaling.
    Jacobi,
    /// Incomplete LDLᵀ without fill-in (IC(0)) with shifted retries and Jacobi fallback.
    #[default]
    Ic0,
}

/// Largest ‖b − A·x‖₂/‖b‖₂ of a solution whose updated residual has met its tolerance
/// (dimensionless). On a solvable system rounding errors keep the two residuals together within
/// about 1e-16 times the condition number (1e-10 on fine meshes). In a singular system, such as a
/// part of the mesh without a boundary condition, a free constant of about 1e12 times the solution
/// gets into x and the true residual is far above this limit.
const TRUE_RESIDUAL_LIMIT: f64 = 1e-6;

/// Whether the true residual `norm` = ‖b − A·x‖₂ fits a solve to `rel_tol` for ‖b‖₂ = `b_norm`.
fn residual_ok(norm: f64, b_norm: f64, rel_tol: f64) -> bool {
    norm <= TRUE_RESIDUAL_LIMIT.max(10.0 * rel_tol) * b_norm
}

/// Result of [`solve_pcg`]: the solution and the number of iterations.
#[derive(Debug, Clone, PartialEq)]
pub struct CgSolution {
    /// Solution x (unit of b over the unit of A).
    pub x: Vec<f64>,
    /// CG iterations used (count; 0 for b = 0).
    pub iterations: usize,
}

/// Field of the factorisation: f64 or Complex64.
pub(crate) trait Scalar:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    const ZERO: Self;
    /// Whether `self` is a usable pivot relative to the magnitude `reference` of a_ii.
    fn pivot_ok(self, reference: f64) -> bool;
    /// [`Scalar::pivot_ok`] for a complete factorisation of a matrix with a positive definite real
    /// part: every pivot of it has a positive real part too, so another one is a rounding error.
    fn pivot_definite(self, reference: f64) -> bool;
    fn scaled(self, f: f64) -> Self;
    fn magnitude(self) -> f64;
}

impl Scalar for f64 {
    const ZERO: Self = 0.0;
    fn pivot_ok(self, reference: f64) -> bool {
        self.is_finite() && self > 1e-12 * reference
    }
    fn pivot_definite(self, reference: f64) -> bool {
        self.pivot_ok(reference)
    }
    fn scaled(self, f: f64) -> Self {
        self * f
    }
    fn magnitude(self) -> f64 {
        self.abs()
    }
}

impl Scalar for Complex64 {
    const ZERO: Self = Complex64::new(0.0, 0.0);
    fn pivot_ok(self, reference: f64) -> bool {
        let m = self.norm();
        m.is_finite() && m > 1e-12 * reference
    }
    fn pivot_definite(self, reference: f64) -> bool {
        self.norm().is_finite() && self.re > 1e-12 * reference
    }
    fn scaled(self, f: f64) -> Self {
        self * f
    }
    fn magnitude(self) -> f64 {
        self.norm()
    }
}

/// Incomplete L·D·Lᵀ factor with the pattern of the strict lower triangle of A.
#[derive(Debug, Clone)]
pub(crate) struct Ldl0<T> {
    row_ptr: Vec<usize>,
    cols: Vec<usize>,
    l: Vec<T>,
    d: Vec<T>,
}

impl<T: Scalar> Ldl0<T> {
    /// Factorises from the strict lower rows (column-sorted) and the diagonal, with the
    /// diagonal scaled by 1 + `shift`. `None` on a breakdown.
    fn factor(lower: &[Vec<(usize, T)>], diag: &[T], shift: f64) -> Option<Self> {
        let n = diag.len();
        let mut row_ptr = Vec::with_capacity(n + 1);
        row_ptr.push(0);
        let mut cols = Vec::new();
        for row in lower {
            cols.extend(row.iter().map(|&(j, _)| j));
            row_ptr.push(cols.len());
        }
        let mut l = vec![T::ZERO; cols.len()];
        let mut d = vec![T::ZERO; n];
        for i in 0..n {
            let (s, e) = (row_ptr[i], row_ptr[i + 1]);
            for k in s..e {
                let j = cols[k];
                // Σ_{m<j} l_im·d_m·l_jm over the common pattern (sorted merge).
                let mut acc = T::ZERO;
                let (mut p, mut q) = (s, row_ptr[j]);
                let qe = row_ptr[j + 1];
                while p < k && q < qe {
                    match cols[p].cmp(&cols[q]) {
                        std::cmp::Ordering::Less => p += 1,
                        std::cmp::Ordering::Greater => q += 1,
                        std::cmp::Ordering::Equal => {
                            acc = acc + l[p] * d[cols[p]] * l[q];
                            p += 1;
                            q += 1;
                        }
                    }
                }
                l[k] = (lower[i][k - s].1 - acc) / d[j];
            }
            let mut di = diag[i].scaled(1.0 + shift);
            for k in s..e {
                di = di - l[k] * l[k] * d[cols[k]];
            }
            if !di.pivot_ok(diag[i].magnitude()) {
                return None;
            }
            d[i] = di;
        }
        Some(Self {
            row_ptr,
            cols,
            l,
            d,
        })
    }

    /// Factor with the shift sequence of the module docs; `None` if every shift fails.
    fn factor_shifted(lower: &[Vec<(usize, T)>], diag: &[T]) -> Option<Self> {
        [0.0, 1e-3, 1e-2, 1e-1, 1.0]
            .iter()
            .find_map(|&a| Self::factor(lower, diag, a))
    }

    /// x ← (L·D·Lᵀ)⁻¹·x in place.
    #[allow(clippy::needless_range_loop)]
    fn apply(&self, x: &mut [T]) {
        let n = self.d.len();
        for i in 0..n {
            let mut v = x[i];
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                v = v - self.l[k] * x[self.cols[k]];
            }
            x[i] = v;
        }
        for i in 0..n {
            x[i] = x[i] / self.d[i];
        }
        for i in (0..n).rev() {
            let xi = x[i];
            for k in self.row_ptr[i]..self.row_ptr[i + 1] {
                let j = self.cols[k];
                x[j] = x[j] - self.l[k] * xi;
            }
        }
    }
}

/// A preconditioner prepared for one real SPD matrix (reusable for many right-hand sides).
#[derive(Debug, Clone)]
pub(crate) enum RealPrecond {
    Jacobi(Vec<f64>),
    Ldl(Ldl0<f64>),
    Direct(Factor<f64>),
}

/// Share of the progress of a linear solve that the complete factorisation reports; the CG
/// iterations report the rest.
const FACTOR_SHARE: f64 = 0.9;

impl RealPrecond {
    /// Prepares `kind` for `a`. Errors: [`Error::SingularMatrix`] for a diagonal entry that
    /// is not finite and > 0.
    pub(crate) fn new(a: &CsrMatrix, kind: Preconditioner) -> Result<Self> {
        let n = a.size();
        let mut diag = Vec::with_capacity(n);
        for i in 0..n {
            let d = a.get(i, i);
            if !(d > 0.0 && d.is_finite()) {
                return Err(Error::SingularMatrix);
            }
            diag.push(d);
        }
        if kind == Preconditioner::Ic0 {
            let lower: Vec<Vec<(usize, f64)>> = (0..n)
                .map(|i| a.row(i).filter(|&(j, _)| j < i).collect())
                .collect();
            if let Some(f) = Ldl0::factor_shifted(&lower, &diag) {
                return Ok(Self::Ldl(f));
            }
        }
        Ok(Self::Jacobi(diag.iter().map(|d| 1.0 / d).collect()))
    }

    /// The complete factor of `a` ([`crate::direct`]), or the default incomplete one when the
    /// complete one would need too much memory, breaks down, or `a` is not symmetric. `cache` keeps the analysis of the
    /// pattern for the next matrix. Errors: those of [`RealPrecond::new`], a stop of the
    /// observer.
    pub(crate) fn automatic(
        a: &CsrMatrix,
        cache: &mut Option<Arc<Analysis>>,
        tracker: &mut Tracker<'_>,
    ) -> Result<Self> {
        Self::automatic_within(MAX_FACTOR_BYTES, a, cache, tracker)
    }

    /// [`RealPrecond::automatic`] with the memory limit `limit` in bytes.
    fn automatic_within(
        limit: usize,
        a: &CsrMatrix,
        cache: &mut Option<Arc<Analysis>>,
        tracker: &mut Tracker<'_>,
    ) -> Result<Self> {
        let analysis = Analysis::cached(cache, &a.row_ptr, &a.cols);
        if let Some(analysis) = analysis.filter(|x| x.bytes::<f64>() <= limit) {
            let mut report = |done, call| tracker.report(FACTOR_SHARE * done, call);
            if let Some(f) = Factor::new(&analysis, |k| a.vals[k], &mut report)? {
                return Ok(Self::Direct(f));
            }
        }
        Self::new(a, Preconditioner::default())
    }

    fn apply(&self, r: &[f64], z: &mut [f64]) {
        match self {
            Self::Direct(f) => {
                z.copy_from_slice(r);
                f.apply(z);
            }
            Self::Jacobi(inv) => {
                for i in 0..r.len() {
                    z[i] = r[i] * inv[i];
                }
            }
            Self::Ldl(f) => {
                z.copy_from_slice(r);
                f.apply(z);
            }
        }
    }
}

/// Solves A·x = b for a symmetric positive definite `a` by preconditioned conjugate
/// gradients with the default preconditioner ([`Preconditioner::Ic0`]), starting from x = 0.
///
/// Errors: [`Error::InvalidParameter`] for a size mismatch, non-finite `b` or a bad tolerance;
/// [`Error::SingularMatrix`] for a non-positive diagonal entry or a breakdown (pᵀAp ≤ 0, the
/// matrix is not positive definite) or a solution that misses b by far because the matrix is
/// singular to working precision; [`Error::NoConvergence`] when the tolerance is not
/// reached within the iteration limit.
pub fn solve_cg(a: &CsrMatrix, b: &[f64], options: &CgOptions) -> Result<Vec<f64>> {
    unobserved(1, |t| solve_cg_tracked(a, b, options, t))
}

/// As [`solve_cg`] with the preconditioner `preconditioner`; returns the iteration count too.
///
/// Errors: those of [`solve_cg`].
pub fn solve_pcg(
    a: &CsrMatrix,
    b: &[f64],
    options: &CgOptions,
    preconditioner: Preconditioner,
) -> Result<CgSolution> {
    let pre = RealPrecond::new(a, preconditioner)?;
    unobserved(1, |t| pcg_tracked(a, b, options, &pre, t))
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
    check_rhs(a.size(), b, options)?;
    let pre = RealPrecond::new(a, Preconditioner::Ic0)?;
    Ok(pcg_tracked(a, b, options, &pre, tracker)?.x)
}

/// As [`solve_cg_tracked`], with the complete factorisation where it is possible
/// ([`RealPrecond::automatic`]).
pub(crate) fn solve_spd_tracked(
    a: &CsrMatrix,
    b: &[f64],
    options: &CgOptions,
    tracker: &mut Tracker<'_>,
) -> Result<Vec<f64>> {
    check_rhs(a.size(), b, options)?;
    let pre = RealPrecond::automatic(a, &mut None, tracker)?;
    Ok(pcg_tracked(a, b, options, &pre, tracker)?.x)
}

fn check_rhs(n: usize, b: &[f64], options: &CgOptions) -> Result<()> {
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
    Ok(())
}

/// Preconditioned CG with a prepared preconditioner (Saad Alg. 9.1).
pub(crate) fn pcg_tracked(
    a: &CsrMatrix,
    b: &[f64],
    options: &CgOptions,
    pre: &RealPrecond,
    tracker: &mut Tracker<'_>,
) -> Result<CgSolution> {
    let n = a.size();
    check_rhs(n, b, options)?;
    let dot = |x: &[f64], y: &[f64]| -> f64 { x.iter().zip(y).map(|(a, b)| a * b).sum() };
    let b_norm = dot(b, b).sqrt();
    let mut x = vec![0.0; n];
    if b_norm == 0.0 {
        return Ok(CgSolution { x, iterations: 0 });
    }
    let tol = options.rel_tol * b_norm;
    let max_iter = options.max_iter.unwrap_or(10 * n + 100);
    let mut r = b.to_vec();
    let mut z = vec![0.0; n];
    pre.apply(&r, &mut z);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut ap = vec![0.0; n];
    for it in 1..=max_iter {
        a.mul_into(&p, &mut ap);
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
            a.mul_into(&x, &mut ap);
            let true_norm = b
                .iter()
                .zip(&ap)
                .map(|(b, y)| (b - y).powi(2))
                .sum::<f64>()
                .sqrt();
            if !residual_ok(true_norm, b_norm, options.rel_tol) {
                return Err(Error::SingularMatrix);
            }
            return Ok(CgSolution { x, iterations: it });
        }
        tracker.report(residual_fraction(r_norm / b_norm, options.rel_tol), it)?;
        pre.apply(&r, &mut z);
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
    pub fn from_triplets(n: usize, triplets: Vec<(usize, usize, f64, f64)>) -> Result<Self> {
        if let Some(&(i, j, a, b)) = triplets
            .iter()
            .find(|&&(i, j, a, b)| i >= n || j >= n || !a.is_finite() || !b.is_finite())
        {
            return Err(Error::InvalidParameter(format!(
                "matrix entry ({i}, {j}) = {a} + j{b} is out of range or not finite for size {n}"
            )));
        }
        let entries = triplets.iter().map(|&(i, j, a, b)| (i, j, (a, b)));
        let (row_ptr, cols, vals) = compress(n, entries, |x, y| (x.0 + y.0, x.1 + y.1));
        let (re, im) = vals.into_iter().unzip();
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

/// Solves A·x = b for a complex symmetric `a` (Aᵀ = A, not Hermitian) by COCG with the default
/// preconditioner ([`Preconditioner::Ic0`], complex symmetric IC(0)), starting from x = 0. COCG is CG with the unconjugated bilinear form xᵀy;
/// for A = K + jω·M with K symmetric positive definite and M symmetric positive semidefinite
/// (the F3 matrices) it behaves like CG on K. Stopping rule: ‖b − A·x‖₂ ≤ `rel_tol`·‖b‖₂
/// (Hermitian norm of the recursively updated residual).
///
/// Errors: [`Error::InvalidParameter`] for a size mismatch, non-finite b or a bad tolerance;
/// [`Error::SingularMatrix`] for a zero diagonal entry, a breakdown (pᵀA·p = 0) or a matrix that is
/// singular to working precision;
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
    let pre = ComplexPrecond::new(a, Preconditioner::Ic0)?;
    cocg_tracked(a, b_re, b_im, options, &pre, tracker)
}

/// As [`solve_cocg`] with the preconditioner `preconditioner`.
///
/// Errors: those of [`solve_cocg`].
pub fn solve_cocg_with(
    a: &ComplexCsrMatrix,
    b_re: &[f64],
    b_im: &[f64],
    options: &CgOptions,
    preconditioner: Preconditioner,
) -> Result<ComplexSolution> {
    let pre = ComplexPrecond::new(a, preconditioner)?;
    unobserved(1, |t| cocg_tracked(a, b_re, b_im, options, &pre, t))
}

/// A preconditioner prepared for one complex symmetric matrix.
#[derive(Debug, Clone)]
pub(crate) enum ComplexPrecond {
    /// Inverse diagonal 1/d = conj(d)/|d|², (re, im).
    Jacobi(Vec<f64>, Vec<f64>),
    Ldl(Ldl0<Complex64>),
    Direct(Factor<Complex64>),
}

impl ComplexPrecond {
    /// Errors: [`Error::SingularMatrix`] for a zero or non-finite diagonal entry.
    pub(crate) fn new(a: &ComplexCsrMatrix, kind: Preconditioner) -> Result<Self> {
        let n = a.size();
        let mut diag = Vec::with_capacity(n);
        for i in 0..n {
            let (dr, di) = a.get(i, i);
            let m = dr * dr + di * di;
            if !(m > 0.0 && m.is_finite()) {
                return Err(Error::SingularMatrix);
            }
            diag.push(Complex64::new(dr, di));
        }
        if kind == Preconditioner::Ic0 {
            let lower: Vec<Vec<(usize, Complex64)>> = (0..n)
                .map(|i| {
                    (a.row_ptr[i]..a.row_ptr[i + 1])
                        .filter(|&k| a.cols[k] < i)
                        .map(|k| (a.cols[k], Complex64::new(a.re[k], a.im[k])))
                        .collect()
                })
                .collect();
            if let Some(f) = Ldl0::factor_shifted(&lower, &diag) {
                return Ok(Self::Ldl(f));
            }
        }
        let inv: Vec<Complex64> = diag.iter().map(|d| d.inv()).collect();
        Ok(Self::Jacobi(
            inv.iter().map(|z| z.re).collect(),
            inv.iter().map(|z| z.im).collect(),
        ))
    }

    /// The complete factor of `a`, or the default incomplete one (as
    /// [`RealPrecond::automatic`]).
    pub(crate) fn automatic(
        a: &ComplexCsrMatrix,
        cache: &mut Option<Arc<Analysis>>,
        tracker: &mut Tracker<'_>,
    ) -> Result<Self> {
        Self::automatic_within(MAX_FACTOR_BYTES, a, cache, tracker)
    }

    /// [`ComplexPrecond::automatic`] with the memory limit `limit` in bytes.
    fn automatic_within(
        limit: usize,
        a: &ComplexCsrMatrix,
        cache: &mut Option<Arc<Analysis>>,
        tracker: &mut Tracker<'_>,
    ) -> Result<Self> {
        let analysis = Analysis::cached(cache, &a.row_ptr, &a.cols);
        if let Some(analysis) = analysis.filter(|x| x.bytes::<Complex64>() <= limit) {
            let mut report = |done, call| tracker.report(FACTOR_SHARE * done, call);
            let value = |k: usize| Complex64::new(a.re[k], a.im[k]);
            if let Some(f) = Factor::new(&analysis, value, &mut report)? {
                return Ok(Self::Direct(f));
            }
        }
        Self::new(a, Preconditioner::default())
    }

    fn apply(&self, r_re: &[f64], r_im: &[f64], z_re: &mut [f64], z_im: &mut [f64]) {
        let solve = |factor: &dyn Fn(&mut [Complex64]), z_re: &mut [f64], z_im: &mut [f64]| {
            let mut z: Vec<Complex64> = r_re
                .iter()
                .zip(r_im)
                .map(|(&a, &b)| Complex64::new(a, b))
                .collect();
            factor(&mut z);
            for (i, v) in z.iter().enumerate() {
                z_re[i] = v.re;
                z_im[i] = v.im;
            }
        };
        match self {
            Self::Jacobi(inv_re, inv_im) => {
                for i in 0..r_re.len() {
                    z_re[i] = r_re[i] * inv_re[i] - r_im[i] * inv_im[i];
                    z_im[i] = r_re[i] * inv_im[i] + r_im[i] * inv_re[i];
                }
            }
            Self::Ldl(f) => solve(&|z| f.apply(z), z_re, z_im),
            Self::Direct(f) => solve(&|z| f.apply(z), z_re, z_im),
        }
    }
}

pub(crate) fn cocg_tracked(
    a: &ComplexCsrMatrix,
    b_re: &[f64],
    b_im: &[f64],
    options: &CgOptions,
    pre: &ComplexPrecond,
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
    pre.apply(&r_re, &r_im, &mut z_re, &mut z_im);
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
            a.mul_into(&x_re, &x_im, &mut q_re, &mut q_im);
            for i in 0..n {
                q_re[i] -= b_re[i];
                q_im[i] -= b_im[i];
            }
            if !residual_ok(norm2(&q_re, &q_im).sqrt(), b_norm, options.rel_tol) {
                return Err(Error::SingularMatrix);
            }
            return Ok(ComplexSolution {
                re: x_re,
                im: x_im,
                iterations: it,
            });
        }
        tracker.report(residual_fraction(r2.sqrt() / b_norm, options.rel_tol), it)?;
        pre.apply(&r_re, &r_im, &mut z_re, &mut z_im);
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

    /// Two separate square grids of m×m unknowns with couplings 0.1 to 1.9; only the first one has a
    /// boundary condition (coupling 1 to a fixed value along one edge), so the constant of the
    /// second one is free and the matrix is singular.
    fn two_squares(m: usize, second_fixed: bool) -> Vec<(usize, usize, f64)> {
        let mut t = Vec::new();
        for part in 0..2 {
            let at = |i: usize, j: usize| part * m * m + i * m + j;
            for i in 0..m {
                for j in 0..m {
                    if i == 0 && (part == 0 || second_fixed) {
                        t.push((at(i, j), at(i, j), 1.0));
                    }
                    let right = (j + 1 < m).then(|| at(i, j + 1));
                    let below = (i + 1 < m).then(|| at(i + 1, j));
                    for other in [right, below].into_iter().flatten() {
                        let v = at(i, j);
                        let g = 0.1 + 0.3 * ((3 * v + other) % 7) as f64;
                        t.extend([(v, v, g), (other, other, g)]);
                        t.extend([(v, other, -g), (other, v, -g)]);
                    }
                }
            }
        }
        t
    }

    #[test]
    fn singular_systems_are_errors() {
        for m in [3, 10, 30] {
            let n = 2 * m * m;
            // Heat in every unknown: without a boundary condition it has nowhere to go. The first
            // unknowns get more, so that b is not a multiple of a grid symmetry.
            let b: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
            let options = CgOptions {
                rel_tol: 1e-11,
                max_iter: Some(200),
            };
            for fixed in [true, false] {
                let t = two_squares(m, fixed);
                let a = CsrMatrix::from_triplets(n, t.clone()).unwrap();
                let c = ComplexCsrMatrix::from_triplets(
                    n,
                    t.iter().map(|&(i, j, v)| (i, j, v, 0.0)).collect(),
                )
                .unwrap();
                let real = unobserved(1, |t| solve_spd_tracked(&a, &b, &options, t));
                let complex = unobserved(1, |t| {
                    let pre = ComplexPrecond::automatic(&c, &mut None, t)?;
                    cocg_tracked(&c, &b, &vec![0.0; n], &options, &pre, t)
                });
                if fixed {
                    assert!(real.is_ok() && complex.is_ok(), "{m}");
                    continue;
                }
                for e in [real.err(), complex.err()] {
                    assert!(
                        matches!(e, Some(Error::SingularMatrix | Error::NoConvergence { .. })),
                        "{m}: {e:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn fixed_pattern_equals_the_assembly_from_triplets() {
        // Entry (1, 1) from two contributions, entry (0, 2) with the sum 0.
        let at = [(1, 1), (0, 0), (2, 0), (1, 1), (0, 2), (2, 2)];
        let p = FixedPattern::new(3, at.iter().copied()).unwrap();
        for scale in [1.0, -2.5] {
            let v = [1.0, 2.0, 3.0, 4.0, 0.0, 6.0].map(|v| scale * v);
            let t = at.iter().zip(v).map(|(&(i, j), v)| (i, j, v)).collect();
            assert_eq!(
                p.matrix(v.into_iter()).unwrap(),
                CsrMatrix::from_triplets(3, t).unwrap()
            );
        }
        for count in [5, 7] {
            assert!(p.matrix((0..count).map(f64::from)).is_err(), "{count}");
        }
        assert!(p
            .matrix([1.0, 1.0, 1.0, 1.0, 1.0, f64::INFINITY].into_iter())
            .is_err());
        assert!(FixedPattern::new(2, at.iter().copied()).is_err());
    }

    #[test]
    fn without_a_complete_factor_the_incomplete_one_solves() {
        // Limit of 0 bytes, and an indefinite matrix, whose factorisation meets a negative pivot.
        let m = 12;
        let n = 2 * m * m;
        let t = two_squares(m, true);
        let complex = |t: &[(usize, usize, f64)]| {
            let t = t.iter().map(|&(i, j, v)| (i, j, v, 0.5 * v)).collect();
            ComplexCsrMatrix::from_triplets(n, t).unwrap()
        };
        let a = CsrMatrix::from_triplets(n, t.clone()).unwrap();
        let c = complex(&t);
        let options = CgOptions::default();
        let (b, zeros) = (vec![1.0; n], vec![0.0; n]);
        let solve = |limit| {
            unobserved(1, |t| {
                let pre = RealPrecond::automatic_within(limit, &a, &mut None, t)?;
                assert_eq!(matches!(pre, RealPrecond::Direct(_)), limit > 0);
                let x = pcg_tracked(&a, &b, &options, &pre, t)?.x;
                let pre = ComplexPrecond::automatic_within(limit, &c, &mut None, t)?;
                assert_eq!(matches!(pre, ComplexPrecond::Direct(_)), limit > 0);
                Ok((x, cocg_tracked(&c, &b, &zeros, &options, &pre, t)?))
            })
            .unwrap()
        };
        let ((x, z), (x_0, z_0)) = (solve(MAX_FACTOR_BYTES), solve(0));
        let error = |a: &[f64], b: &[f64]| -> f64 {
            let d = a.iter().zip(b).map(|(a, b)| (a - b).abs());
            d.fold(0.0, f64::max) / b.iter().fold(0.0, |m, b| b.abs().max(m))
        };
        assert!(error(&x, &x_0) < 1e-9);
        assert!(error(&z.re, &z_0.re) < 1e-9 && error(&z.im, &z_0.im) < 1e-9);

        let mut t = t;
        t.push((n - 1, n - 1, -1.0));
        let a = CsrMatrix::from_triplets(n, t.clone()).unwrap();
        let pre = unobserved(1, |o| RealPrecond::automatic(&a, &mut None, o)).unwrap();
        assert!(!matches!(pre, RealPrecond::Direct(_)));
        let c = complex(&t);
        let pre = unobserved(1, |o| ComplexPrecond::automatic(&c, &mut None, o)).unwrap();
        assert!(!matches!(pre, ComplexPrecond::Direct(_)));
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
        // Jacobi needs two iterations for this 2×2 system.
        assert_eq!(
            solve_pcg(&a, &[1.0, 0.0], &opt, Preconditioner::Jacobi),
            Err(Error::NoConvergence { iterations: 1 })
        );
        // IC(0) of a full 2×2 matrix is its exact LDLᵀ factor: one iteration suffices.
        let s = solve_pcg(&a, &[1.0, 0.0], &opt, Preconditioner::Ic0).unwrap();
        assert_eq!(s.iterations, 1);
        // Hand solution of [[1, 0.9], [0.9, 1]]·x = (1, 0): x = (1, −0.9)/0.19.
        assert!((s.x[0] - 1.0 / 0.19).abs() < 1e-12 && (s.x[1] + 0.9 / 0.19).abs() < 1e-12);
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

    /// 2D five-point Laplacian on an m×m grid plus `shift`·I (SPD).
    fn laplace_2d(m: usize, shift: f64) -> CsrMatrix {
        let n = m * m;
        let mut t = Vec::new();
        for i in 0..m {
            for j in 0..m {
                let k = i * m + j;
                t.push((k, k, 4.0 + shift));
                if i + 1 < m {
                    t.push((k, k + m, -1.0));
                    t.push((k + m, k, -1.0));
                }
                if j + 1 < m {
                    t.push((k, k + 1, -1.0));
                    t.push((k + 1, k, -1.0));
                }
            }
        }
        CsrMatrix::from_triplets(n, t).unwrap()
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn ic0_gives_the_same_solution_in_fewer_iterations() {
        // x = (1, 2, …) gives b = A·x; both preconditioners must reproduce x.
        let a = laplace_2d(30, 0.0);
        let n = a.size();
        let x_exact: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
        let b = a.mul_vec(&x_exact).unwrap();
        let opt = CgOptions::default();
        let j = solve_pcg(&a, &b, &opt, Preconditioner::Jacobi).unwrap();
        let ic = solve_pcg(&a, &b, &opt, Preconditioner::Ic0).unwrap();
        for i in 0..n {
            assert!((j.x[i] - x_exact[i]).abs() < 1e-8, "{i}");
            assert!((ic.x[i] - x_exact[i]).abs() < 1e-8, "{i}");
        }
        assert!(
            2 * ic.iterations < j.iterations,
            "IC(0) {} vs Jacobi {}",
            ic.iterations,
            j.iterations
        );
        // Complex symmetric: A + j·I.
        let mut t = Vec::new();
        for i in 0..n {
            for (c, v) in a.row(i) {
                t.push((i, c, v, if c == i { 1.0 } else { 0.0 }));
            }
        }
        let ac = ComplexCsrMatrix::from_triplets(n, t).unwrap();
        let (br, bi) = ac.mul_vec(&x_exact, &vec![0.5; n]).unwrap();
        let cj = solve_cocg_with(&ac, &br, &bi, &opt, Preconditioner::Jacobi).unwrap();
        let ci = solve_cocg_with(&ac, &br, &bi, &opt, Preconditioner::Ic0).unwrap();
        for i in 0..n {
            assert!((ci.re[i] - x_exact[i]).abs() < 1e-8 && (ci.im[i] - 0.5).abs() < 1e-8);
            assert!((cj.re[i] - x_exact[i]).abs() < 1e-8 && (cj.im[i] - 0.5).abs() < 1e-8);
        }
        assert!(
            2 * ci.iterations < cj.iterations,
            "{} vs {}",
            ci.iterations,
            cj.iterations
        );
    }

    #[test]
    fn ic0_breakdown_shifts_then_falls_back() {
        // [[1, 0.9], [0.9, 0.81 + 1e-14]]: the exact pivot d_1 = 1e-14 is below the pivot
        // threshold 1e-12·a_11, so the unshifted factor fails and the shift α = 1e-3 (both
        // diagonal entries scaled) gives d_0 = 1.001, d_1 = 1.001·(0.81 + 1e-14) − 0.81/1.001
        // ≈ 1.6e-3 (hand value).
        let lower = vec![vec![], vec![(0, 0.9)]];
        assert!(Ldl0::factor(&lower, &[1.0, 0.81 + 1e-14], 0.0).is_none());
        let f = Ldl0::factor_shifted(&lower, &[1.0, 0.81 + 1e-14]).unwrap();
        assert!((f.d[1] - (1.001 * (0.81 + 1e-14) - 0.81 / 1.001)).abs() < 1e-15);
        // [[1, 2], [2, 1]] (indefinite): d_1 = (1 + α) − 4/(1 + α) ≤ 0 for every α ≤ 1, so
        // the preconditioner falls back to Jacobi and CG reports the indefinite matrix.
        let a =
            CsrMatrix::from_triplets(2, vec![(0, 0, 1.0), (0, 1, 2.0), (1, 0, 2.0), (1, 1, 1.0)])
                .unwrap();
        assert!(matches!(
            RealPrecond::new(&a, Preconditioner::Ic0).unwrap(),
            RealPrecond::Jacobi(_)
        ));
        assert_eq!(
            solve_cg(&a, &[1.0, 0.0], &CgOptions::default()),
            Err(Error::SingularMatrix)
        );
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
