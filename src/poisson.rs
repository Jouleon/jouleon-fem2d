//! Scalar elliptic problem −∇·(k∇u) = f with Dirichlet data, P1 elements (planar models).
//!
//! This is the common kernel of the real scalar formulations: Laplace/Poisson (verification),
//! electrostatics F4 (k = ε, u = φ) and magnetostatics F2 (k = 1/μ, u = A_z), which differ
//! only in coefficient, load and post-processing.
//!
//! Weak form: find u_h in V_h with u_h = g at the Dirichlet vertices and
//! ∫ k∇u_h·∇v dA = ∫ f·v dA for every test function v that vanishes there.
//! Dirichlet values are imposed by elimination (the fixed unknowns are moved to the right-hand
//! side), so the reduced matrix stays symmetric positive definite. It is factorised (nested dissection,
//! see [`crate::sparse`]) and solved by one or two preconditioned CG iterations; very large
//! systems use [`crate::sparse::solve_cg`].
//!
//! Reference: Brenner & Scott, *The Mathematical Theory of Finite Element Methods*, 3rd ed.,
//! §0.4, §3.1, §5.4.

use jouleon_core::{Error, Result};

use crate::fe::{barycentric_point, P1Element, TRI_QUAD_DEG4};
use crate::geometry::Point2;
use crate::mesh::Mesh;
use crate::observe::{unobserved, Tracker};
use crate::sparse::{pcg_tracked, CgOptions, CsrMatrix, RealPrecond};

/// Assembles the global P1 stiffness matrix of −∇·(k∇u) with the constant coefficient
/// `coeff[t]` on triangle t (unit of the coefficient, e.g. F/m for ε). Size: number of vertices.
///
/// Errors ([`Error::InvalidParameter`]): `coeff` length differs from the number of triangles,
/// a coefficient that is not finite and > 0, a degenerate triangle.
pub fn assemble_stiffness(mesh: &Mesh, coeff: &[f64]) -> Result<CsrMatrix> {
    if coeff.len() != mesh.triangles.len() {
        return Err(Error::InvalidParameter(format!(
            "{} coefficients for {} triangles",
            coeff.len(),
            mesh.triangles.len()
        )));
    }
    let mut triplets = Vec::with_capacity(9 * mesh.triangles.len());
    for (t, &k) in coeff.iter().enumerate() {
        if !(k > 0.0 && k.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "coefficient of triangle {t} must be finite and > 0, got {k}"
            )));
        }
        let e = P1Element::of(mesh, t)?;
        let ke = e.stiffness(k);
        let tri = mesh.triangles[t];
        for i in 0..3 {
            for j in 0..3 {
                triplets.push((tri[i], tri[j], ke[i][j]));
            }
        }
    }
    CsrMatrix::from_triplets(mesh.vertices.len(), triplets)
}

/// Load vector b_i = ∫ f·λ_i dA for the source density `f(x, y)` (unit of f times m²),
/// integrated with the degree-4 rule [`TRI_QUAD_DEG4`].
///
/// Errors: degenerate triangle, non-finite source value.
pub fn assemble_load(mesh: &Mesh, f: impl Fn(Point2) -> f64) -> Result<Vec<f64>> {
    let mut b = vec![0.0; mesh.vertices.len()];
    for (t, tri) in mesh.triangles.iter().enumerate() {
        let e = P1Element::of(mesh, t)?;
        let p = tri.map(|i| mesh.vertices[i]);
        for (l, w) in TRI_QUAD_DEG4 {
            let v = f(barycentric_point(p, l));
            if !v.is_finite() {
                return Err(Error::InvalidParameter(format!(
                    "source is not finite in triangle {t}"
                )));
            }
            for i in 0..3 {
                b[tri[i]] += w * e.area * v * l[i];
            }
        }
    }
    Ok(b)
}

/// Solves K·u = b with u fixed to `values[k]` at vertex `fixed[k]` (elimination).
///
/// `k` is a symmetric positive semidefinite stiffness matrix, `b` the load vector (same size).
/// The returned vector holds all vertex values, the fixed ones exactly as given.
///
/// Errors: [`Error::InvalidParameter`] for size mismatches, an index out of range, a vertex
/// fixed twice with different values or non-finite values; [`Error::SingularMatrix`] when no
/// vertex is fixed (pure Neumann problem, the solution is not unique) or the reduced system is
/// singular (a part of the mesh without a fixed vertex); errors of [`crate::sparse::solve_cg`].
pub fn solve_dirichlet(
    k: &CsrMatrix,
    b: &[f64],
    fixed: &[usize],
    values: &[f64],
    options: &CgOptions,
) -> Result<Vec<f64>> {
    unobserved(1, |t| {
        solve_dirichlet_tracked(k, b, fixed, values, options, t)
    })
}

/// As [`solve_dirichlet`], reporting the progress to `tracker`.
pub(crate) fn solve_dirichlet_tracked(
    k: &CsrMatrix,
    b: &[f64],
    fixed: &[usize],
    values: &[f64],
    options: &CgOptions,
    tracker: &mut Tracker<'_>,
) -> Result<Vec<f64>> {
    check_sizes(k.size(), b, fixed, values)?;
    let system = DirichletSystem::new(k, fixed, tracker)?;
    Ok(system.solve(b, values, options, tracker)?.0)
}

fn check_sizes(n: usize, b: &[f64], fixed: &[usize], values: &[f64]) -> Result<()> {
    if b.len() != n || fixed.len() != values.len() {
        return Err(Error::InvalidParameter(format!(
            "size mismatch: matrix {n}, load {}, fixed {}, values {}",
            b.len(),
            fixed.len(),
            values.len()
        )));
    }
    for (&i, &v) in fixed.iter().zip(values) {
        if i >= n || !v.is_finite() {
            return Err(Error::InvalidParameter(format!(
                "Dirichlet vertex {i} (value {v}) is out of range or not finite"
            )));
        }
    }
    Ok(())
}

/// The system K·u = b with a given set of Dirichlet vertices, prepared once for any number of
/// loads and Dirichlet values (several coils or conductors, time steps).
#[derive(Debug)]
pub(crate) struct DirichletSystem<'a> {
    k: &'a CsrMatrix,
    fixed: Vec<usize>,
    /// Number among the free vertices (vertex order), `usize::MAX` for a fixed vertex.
    free_index: Vec<usize>,
    free: Vec<usize>,
    /// Matrix of the free vertices with its preconditioner; `None` when every vertex is fixed.
    reduced: Option<(CsrMatrix, RealPrecond)>,
}

impl<'a> DirichletSystem<'a> {
    /// Reduces `k` to the free vertices and factorises it.
    ///
    /// Errors: as [`solve_dirichlet`] for the matrix and the vertex list.
    pub(crate) fn new(
        k: &'a CsrMatrix,
        fixed: &[usize],
        tracker: &mut Tracker<'_>,
    ) -> Result<Self> {
        let n = k.size();
        if fixed.is_empty() {
            return Err(Error::SingularMatrix);
        }
        let mut is_fixed = vec![false; n];
        for &i in fixed {
            if i >= n {
                return Err(Error::InvalidParameter(format!(
                    "Dirichlet vertex {i} is out of range"
                )));
            }
            is_fixed[i] = true;
        }
        // Free unknowns are numbered in vertex order.
        let mut free_index = vec![usize::MAX; n];
        let mut free = Vec::new();
        for i in 0..n {
            if !is_fixed[i] {
                free_index[i] = free.len();
                free.push(i);
            }
        }
        let mut triplets = Vec::with_capacity(k.nnz());
        for (fi, &i) in free.iter().enumerate() {
            triplets.extend(
                k.row(i)
                    .filter(|&(j, _)| !is_fixed[j])
                    .map(|(j, v)| (fi, free_index[j], v)),
            );
        }
        let reduced = if free.is_empty() {
            None
        } else {
            let kf = CsrMatrix::from_triplets(free.len(), triplets)?;
            let pre = RealPrecond::automatic(&kf, &mut None, tracker)?;
            Some((kf, pre))
        };
        Ok(Self {
            k,
            fixed: fixed.to_vec(),
            free_index,
            free,
            reduced,
        })
    }

    /// The vertex values for the load `b` and the Dirichlet values `values` (in the order of the
    /// fixed vertices), and the PCG iterations (count).
    ///
    /// Errors: as [`solve_dirichlet`].
    pub(crate) fn solve(
        &self,
        b: &[f64],
        values: &[f64],
        options: &CgOptions,
        tracker: &mut Tracker<'_>,
    ) -> Result<(Vec<f64>, usize)> {
        let n = self.k.size();
        check_sizes(n, b, &self.fixed, values)?;
        let mut u = vec![0.0; n];
        let mut set = vec![false; n];
        for (&i, &v) in self.fixed.iter().zip(values) {
            if set[i] && u[i] != v {
                return Err(Error::InvalidParameter(format!(
                    "vertex {i} is fixed to two different values"
                )));
            }
            set[i] = true;
            u[i] = v;
        }
        let Some((kf, pre)) = &self.reduced else {
            return Ok((u, 0));
        };
        let rhs: Vec<f64> = self
            .free
            .iter()
            .map(|&i| {
                self.k
                    .row(i)
                    .filter(|&(j, _)| self.free_index[j] == usize::MAX)
                    .fold(b[i], |r, (j, v)| r - v * u[j])
            })
            .collect();
        let sol = pcg_tracked(kf, &rhs, options, pre, tracker)?;
        for (&i, x) in self.free.iter().zip(&sol.x) {
            u[i] = *x;
        }
        Ok((u, sol.iterations))
    }
}

/// Error norms of a P1 solution `u_h` (nodal values) against an exact solution:
/// returns (‖u − u_h‖_L2 in unit(u)·m, |u − u_h|_H1 = ‖∇(u − u_h)‖_L2 in unit(u)).
///
/// Both integrals use the degree-4 rule [`TRI_QUAD_DEG4`] on every triangle, i.e. two degrees
/// above the P1 interpolant, so nodal superconvergence cannot hide the true error.
/// `exact` returns u(x, y), `exact_grad` returns ∇u(x, y).
///
/// Errors: `u_h` length differs from the vertex count, degenerate triangle.
pub fn error_norms(
    mesh: &Mesh,
    u_h: &[f64],
    exact: impl Fn(Point2) -> f64,
    exact_grad: impl Fn(Point2) -> [f64; 2],
) -> Result<(f64, f64)> {
    if u_h.len() != mesh.vertices.len() {
        return Err(Error::InvalidParameter(format!(
            "{} nodal values for {} vertices",
            u_h.len(),
            mesh.vertices.len()
        )));
    }
    let (mut l2, mut h1) = (0.0, 0.0);
    for (t, tri) in mesh.triangles.iter().enumerate() {
        let e = P1Element::of(mesh, t)?;
        let p = tri.map(|i| mesh.vertices[i]);
        let ut = tri.map(|i| u_h[i]);
        let gh = e.gradient(ut);
        for (l, w) in TRI_QUAD_DEG4 {
            let x = barycentric_point(p, l);
            let uh = l[0] * ut[0] + l[1] * ut[1] + l[2] * ut[2];
            let g = exact_grad(x);
            l2 += w * e.area * (uh - exact(x)).powi(2);
            h1 += w * e.area * ((gh[0] - g[0]).powi(2) + (gh[1] - g[1]).powi(2));
        }
    }
    Ok((l2.sqrt(), h1.sqrt()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Geometry, MaterialId, ModelKind, Polygon, Region, RegionId};
    use crate::mesh::{mesh_geometry, MeshOptions};

    fn unit_square(max_area: f64) -> Mesh {
        let g = Geometry::new(
            ModelKind::Planar { length_z: 1.0 },
            vec![Region::new(
                RegionId(1),
                MaterialId(1),
                Polygon::rectangle(0.0, 0.0, 1.0, 1.0).unwrap(),
            )],
        )
        .unwrap();
        mesh_geometry(
            &g,
            &MeshOptions {
                max_area: Some(max_area),
                ..MeshOptions::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn linear_solution_is_reproduced_exactly() {
        // P1 contains linear functions, so u = 1 + 2x − 3y is the exact discrete solution
        // of Δu = 0 with its own Dirichlet data (patch test).
        let m = unit_square(0.01);
        let k = assemble_stiffness(&m, &vec![1.0; m.triangles.len()]).unwrap();
        let bd = m.boundary_vertices();
        let g = |p: Point2| 1.0 + 2.0 * p.x - 3.0 * p.y;
        let vals: Vec<f64> = bd.iter().map(|&i| g(m.vertices[i])).collect();
        let u = solve_dirichlet(
            &k,
            &vec![0.0; m.vertices.len()],
            &bd,
            &vals,
            &CgOptions::default(),
        )
        .unwrap();
        for (i, p) in m.vertices.iter().enumerate() {
            assert!((u[i] - g(*p)).abs() < 1e-10, "vertex {i}");
        }
        let (l2, h1) = error_norms(&m, &u, g, |_| [2.0, -3.0]).unwrap();
        assert!(l2 < 1e-10 && h1 < 1e-9);
    }

    #[test]
    fn stiffness_is_symmetric_with_zero_row_sums() {
        let m = unit_square(0.05);
        let k = assemble_stiffness(&m, &vec![2.5; m.triangles.len()]).unwrap();
        for i in 0..k.size() {
            let s: f64 = k.row(i).map(|(_, v)| v).sum();
            assert!(s.abs() < 1e-12);
            for (j, v) in k.row(i) {
                assert!((v - k.get(j, i)).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn load_vector_integrates_the_source() {
        // Σ_i b_i = ∫ f dA because Σ λ_i = 1; for f = x·y on the unit square that is 1/4.
        let m = unit_square(0.05);
        let b = assemble_load(&m, |p| p.x * p.y).unwrap();
        assert!((b.iter().sum::<f64>() - 0.25).abs() < 1e-13);
    }

    #[test]
    fn invalid_input_is_an_error() {
        let m = unit_square(0.1);
        let nt = m.triangles.len();
        assert!(assemble_stiffness(&m, &vec![1.0; nt - 1]).is_err());
        let mut c = vec![1.0; nt];
        c[0] = 0.0;
        assert!(assemble_stiffness(&m, &c).is_err());
        let k = assemble_stiffness(&m, &vec![1.0; nt]).unwrap();
        let b = vec![0.0; m.vertices.len()];
        let opt = CgOptions::default();
        assert_eq!(
            solve_dirichlet(&k, &b, &[], &[], &opt),
            Err(Error::SingularMatrix)
        );
        assert!(solve_dirichlet(&k, &b, &[0, 0], &[1.0, 2.0], &opt).is_err());
        assert!(solve_dirichlet(&k, &b, &[usize::MAX], &[1.0], &opt).is_err());
    }
}
