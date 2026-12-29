//! Non-linear magnetostatics (formulation F2 with B-H curves, planar): damped Newton–Raphson,
//! flux linkage, differential and apparent inductance (L(I) table), V20-FEM-01.
//!
//! **Field equation** as in [`crate::magnetostatics`], −∇·(ν(|B|)∇A) = J_z with ν = H(B)/B
//! from a [`BhCurve`] in the materials that have one and ν = 1/(μ0·μ_r) elsewhere. The P1
//! residual of the free vertices is r_i(A) = Σ_t area_t·ν_t·∇λ_i·∇A − b_i (b = Σ_c I_c·g_c,
//! the coil loads of [`crate::magnetostatics`]); its Jacobian (tangent stiffness) is
//! assembled from the element tangent of [`crate::bh`] and is symmetric positive definite.
//!
//! **Newton–Raphson with damping.** From the start vector A (zero or a given one): solve
//! J(A)·δ = −r(A) (complete factorisation of J, [`crate::sparse`]), then take A + α·δ with the first α in 1, ½, ¼, … (≥ 2⁻¹⁰)
//! for which ‖r(A + αδ)‖ ≤ (1 − 10⁻⁴·α)·‖r(A)‖ (Armijo backtracking on the residual norm,
//! a descent direction because rᵀJδ = −‖r‖²; C. T. Kelley, *Iterative Methods for Linear and
//! Nonlinear Equations*, SIAM 1995, §8.1). Converged when ‖r‖₂ ≤ `rel_tol`·‖b‖₂. A linear
//! B-H curve converges in one step to the linear solution.
//!
//! **Inductance.** Flux linkage per unit length of coil i: Ψ'_i = g_iᵀ·A (Wb/m, as in F2).
//! Apparent inductance L'_app = Ψ'/I; differential (incremental) inductance
//! L'_diff,ij = ∂Ψ'_i/∂I_j = g_iᵀ·J⁻¹·g_j with the tangent J at the converged field (exact
//! derivative of the discrete Ψ'(I), symmetric). Both in H/m; multiply by the model depth
//! l_z (and nothing else) for H.
//!
//! References: J. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley 2014,
//! §4.5.3 (Newton–Raphson for non-linear magnetostatics); P. P. Silvester, R. L. Ferrari,
//! *Finite Elements for Electrical Engineers*, 3rd ed., ch. 5 (non-linear magnetics);
//! D. Meeker, FEMM 4.2 manual (ν(B²) form of the B-H curve).

use std::sync::Arc;

use jouleon_core::{Error, Result};

use crate::axisymmetric::{
    axis_and_dirichlet, coil_load as axi_coil_load, psi_elements, AxisymmetricProblem,
};
use crate::bh::BhCurve;
use crate::constants::MU_0;
use crate::direct::Analysis;
use crate::fe::P1Element;
use crate::geometry::{MaterialId, RegionId};
use crate::magnetostatics::{coil_load, material_value, Coil, MagnetostaticProblem};
use crate::mesh::Mesh;
use crate::observe::unobserved;
use crate::sparse::{pcg_tracked, CgOptions, CsrMatrix, FixedPattern, RealPrecond};

/// Magnetic law of one triangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Law {
    /// Constant reluctivity ν in m/H.
    Linear(f64),
    /// Index into the curve list.
    Curve(usize),
}

/// Element residual (unscaled by A_z: Σ_j K_ij a_j), tangent and energy (J/m) of a P1
/// triangle with nodal values `a` (Wb/m).
pub(crate) fn element_tangent(
    el: &P1Element,
    law: Law,
    curves: &[BhCurve],
    a: [f64; 3],
) -> ([f64; 3], [[f64; 3]; 3], f64) {
    let g = el.gradient(a);
    let b2 = g[0] * g[0] + g[1] * g[1];
    let (nu, k, w) = match law {
        Law::Linear(nu) => (nu, 0.0, 0.5 * nu * b2),
        Law::Curve(c) => {
            let (nu, k) = curves[c].newton_terms(b2);
            (nu, k, curves[c].energy_density(b2.sqrt()))
        }
    };
    let gl: [f64; 3] = std::array::from_fn(|i| el.grads[i][0] * g[0] + el.grads[i][1] * g[1]);
    let mut r = [0.0; 3];
    let mut j = [[0.0; 3]; 3];
    for i in 0..3 {
        r[i] = el.area * nu * gl[i];
        for m in 0..3 {
            let gg = el.grads[i][0] * el.grads[m][0] + el.grads[i][1] * el.grads[m][1];
            j[i][m] = el.area * (nu * gg + k * gl[i] * gl[m]);
        }
    }
    (r, j, el.area * w)
}

/// The law of every triangle: a curve where the material has one, else ν = 1/(μ0·μ_r).
pub(crate) fn laws(
    mesh: &Mesh,
    mu_r: &[(MaterialId, f64)],
    bh: &[(MaterialId, BhCurve)],
) -> Result<(Vec<Law>, Vec<BhCurve>)> {
    let curves: Vec<BhCurve> = bh.iter().map(|(_, c)| c.clone()).collect();
    for (k, (m, _)) in bh.iter().enumerate() {
        if bh[..k].iter().any(|(o, _)| o == m) {
            return Err(Error::InvalidParameter(format!(
                "material {} has two B-H curves",
                m.0
            )));
        }
    }
    let laws = mesh
        .triangle_materials
        .iter()
        .map(|&m| match bh.iter().position(|(id, _)| *id == m) {
            Some(c) => Ok(Law::Curve(c)),
            None => material_value(mu_r, m, "mu_r").map(|mu| Law::Linear(1.0 / (MU_0 * mu))),
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((laws, curves))
}

/// Non-linear magnetostatic problem: the linear problem plus B-H curves per material. A
/// material with a curve needs no μ_r entry (an entry is ignored).
#[derive(Debug, Clone, Copy)]
pub struct NonlinearMagnetostaticProblem<'a> {
    /// Mesh, μ_r of the linear materials, coils and Dirichlet regions (see
    /// [`MagnetostaticProblem`]).
    pub linear: MagnetostaticProblem<'a>,
    /// B-H curve per non-linear material (at most one per material).
    pub bh: &'a [(MaterialId, BhCurve)],
}

/// Non-linear axisymmetric magnetostatic problem (r–z, ψ = r·A_φ, see
/// [`crate::axisymmetric`]): the linear problem plus B-H curves per material. The element
/// law uses the energy mean B̄ of |B| over each triangle (module docs of
/// [`crate::axisymmetric`]), so the tangent is the exact Hessian of the discrete energy.
#[derive(Debug, Clone, Copy)]
pub struct AxisymmetricNonlinearProblem<'a> {
    /// Mesh (x = r ≥ 0), μ_r of the linear materials, coils and Dirichlet regions; the axis
    /// is always ψ = 0.
    pub linear: AxisymmetricProblem<'a>,
    /// B-H curve per non-linear material (at most one per material).
    pub bh: &'a [(MaterialId, BhCurve)],
}

/// Options of the Newton solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NewtonOptions {
    /// Stop when ‖r‖₂ ≤ `rel_tol`·‖b‖₂ (dimensionless, finite, > 0). Default 1e-9.
    pub rel_tol: f64,
    /// Maximum Newton iterations (count, ≥ 1). Default 50.
    pub max_iter: usize,
}

impl Default for NewtonOptions {
    fn default() -> Self {
        Self {
            rel_tol: 1e-9,
            max_iter: 50,
        }
    }
}

/// Result of [`solve_nonlinear`].
#[derive(Debug, Clone, PartialEq)]
pub struct NonlinearSolution {
    /// Vector potential A_z per mesh vertex, Wb/m. Axisymmetric problems
    /// ([`solve_nonlinear_axisymmetric`]): the flux function ψ = r·A_φ, Wb/rad.
    pub a_wb_per_m: Vec<f64>,
    /// Flux linkage per unit length Ψ'_i of every coil, Wb/m (axisymmetric: Ψ_i of the
    /// whole body, Wb).
    pub flux_linkage_wb_per_m: Vec<f64>,
    /// Differential inductance matrix L'_diff,ij = ∂Ψ'_i/∂I_j at the solution, H/m
    /// (symmetric positive definite; axisymmetric: whole body, H).
    pub l_differential_h_per_m: Vec<Vec<f64>>,
    /// Stored magnetic energy per unit length W' = ∫w(B) dA, J/m (axisymmetric: whole body,
    /// W = ∫w(B) dV in J).
    pub energy_j_per_m: f64,
    /// Newton iterations used (count; 0 when the start vector already satisfies the
    /// tolerance).
    pub newton_iterations: usize,
    /// PCG iterations of all linear solves, including the inductance solves (count).
    pub cg_iterations: usize,
    /// Final relative residual ‖r‖₂/‖b‖₂ (dimensionless; 0 for zero currents).
    pub relative_residual: f64,
    /// Number of triangles with a B-H curve whose flux density |B| lies above the curve's
    /// last point ([`BhCurve::beyond_table_b`]): there the curve is extrapolated linearly,
    /// which overestimates B when the table ends before saturation (count; 0 = all inside).
    pub elements_beyond_table: usize,
}

/// One row of an L(I) table ([`inductance_curve`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InductancePoint {
    /// Coil current I in A (per turn).
    pub current_a: f64,
    /// Flux linkage per unit length Ψ'(I), Wb/m (axisymmetric
    /// [`inductance_curve_axisymmetric`]: Ψ(I) of the whole body, Wb).
    pub flux_linkage_wb_per_m: f64,
    /// Apparent inductance Ψ'/I in H/m (the differential value at I = 0; axisymmetric: H).
    pub l_apparent_h_per_m: f64,
    /// Differential inductance dΨ'/dI in H/m (axisymmetric: H).
    pub l_differential_h_per_m: f64,
    /// [`NonlinearSolution::elements_beyond_table`] of this point (count).
    pub elements_beyond_table: usize,
}

/// An L(I) table of one coil with its iteration counts.
#[derive(Debug, Clone, PartialEq)]
pub struct InductanceCurve {
    /// Rows in the order of the requested currents.
    pub points: Vec<InductancePoint>,
    /// Newton iterations of all points (count).
    pub newton_iterations: usize,
    /// PCG iterations of all points (count).
    pub cg_iterations: usize,
}

impl InductanceCurve {
    /// Differential inductance in H/m at the current `i` (A), linearly interpolated in the
    /// table (sorted by current; clamped to the end values outside). `None` for an empty
    /// table.
    pub fn l_differential_at(&self, i: f64) -> Option<f64> {
        interpolate(&self.points, i, |p| p.l_differential_h_per_m)
    }

    /// Flux linkage in Wb/m at the current `i` (A), linearly interpolated as
    /// [`InductanceCurve::l_differential_at`].
    pub fn flux_linkage_at(&self, i: f64) -> Option<f64> {
        interpolate(&self.points, i, |p| p.flux_linkage_wb_per_m)
    }
}

fn interpolate(
    points: &[InductancePoint],
    i: f64,
    f: impl Fn(&InductancePoint) -> f64,
) -> Option<f64> {
    let mut p: Vec<&InductancePoint> = points.iter().collect();
    p.sort_by(|a, b| a.current_a.total_cmp(&b.current_a));
    let first = p.first()?;
    let last = p.last()?;
    if i <= first.current_a {
        return Some(f(first));
    }
    if i >= last.current_a {
        return Some(f(last));
    }
    let k = p.partition_point(|q| q.current_a <= i).max(1);
    let (a, b) = (p[k - 1], p[k]);
    let t = (i - a.current_a) / (b.current_a - a.current_a);
    Some(f(a) + t * (f(b) - f(a)))
}

/// Assembled, current-independent data.
struct Setup {
    elements: Vec<P1Element>,
    laws: Vec<Law>,
    curves: Vec<BhCurve>,
    free: Vec<usize>,
    free_index: Vec<usize>,
    /// Places of the element tangents in the matrix of the free vertices.
    pattern: FixedPattern,
    /// Coil loads at 1 A, free entries.
    loads: Vec<Vec<f64>>,
    /// Coil loads at 1 A, all vertices.
    loads_full: Vec<Vec<f64>>,
}

fn setup(p: &NonlinearMagnetostaticProblem<'_>) -> Result<Setup> {
    let lin = &p.linear;
    setup_from(lin.mesh, lin.mu_r, lin.coils, lin.dirichlet, p.bh, false)
}

fn setup_axisymmetric(p: &AxisymmetricNonlinearProblem<'_>) -> Result<Setup> {
    let lin = &p.linear;
    setup_from(lin.mesh, lin.mu_r, lin.coils, lin.dirichlet, p.bh, true)
}

fn setup_from(
    mesh: &Mesh,
    mu_r: &[(MaterialId, f64)],
    coils: &[Coil],
    dirichlet: &[RegionId],
    bh: &[(MaterialId, BhCurve)],
    axi: bool,
) -> Result<Setup> {
    if coils.is_empty() {
        return Err(Error::InvalidParameter(
            "magnetostatics needs at least one coil".into(),
        ));
    }
    let mut used: Vec<RegionId> = Vec::new();
    for (ci, coil) in coils.iter().enumerate() {
        for part in &coil.parts {
            for r in &part.regions {
                if used.contains(r) {
                    return Err(Error::InvalidParameter(format!(
                        "region {} is used by two coil parts (coil {ci})",
                        r.0
                    )));
                }
                used.push(*r);
            }
        }
    }
    let (laws, curves) = laws(mesh, mu_r, bh)?;
    let psi = if axi { psi_elements(mesh)? } else { Vec::new() };
    let elements = if axi {
        psi.iter().map(|e| e.pseudo).collect()
    } else {
        (0..mesh.triangles.len())
            .map(|t| P1Element::of(mesh, t))
            .collect::<Result<Vec<_>>>()?
    };
    let fixed = if axi {
        axis_and_dirichlet(mesh, dirichlet)
    } else {
        mesh.region_boundary_vertices(dirichlet)
    };
    if fixed.is_empty() {
        return Err(Error::InvalidParameter(
            "no Dirichlet boundary (A = 0): the dirichlet regions have no domain-boundary edge \
             (axisymmetric: and no vertex lies on the axis)"
                .into(),
        ));
    }
    let nv = mesh.vertices.len();
    let mut is_fixed = vec![false; nv];
    for &v in &fixed {
        is_fixed[v] = true;
    }
    let mut free_index = vec![usize::MAX; nv];
    let mut free = Vec::new();
    for v in 0..nv {
        if !is_fixed[v] {
            free_index[v] = free.len();
            free.push(v);
        }
    }
    let mut loads = Vec::new();
    let mut loads_full = Vec::new();
    for (ci, coil) in coils.iter().enumerate() {
        let (g, _) = if axi {
            axi_coil_load(mesh, &psi, coil, ci)?
        } else {
            coil_load(mesh, coil, ci)?
        };
        loads.push(free.iter().map(|&v| g[v]).collect());
        loads_full.push(g);
    }
    let pattern = FixedPattern::new(
        free.len(),
        mesh.triangles.iter().flat_map(|tri| {
            let f = tri.map(|v| free_index[v]);
            let pairs = (0..9).map(move |k| (f[k / 3], f[k % 3]));
            pairs.filter(|&(i, j)| i != usize::MAX && j != usize::MAX)
        }),
    )?;
    Ok(Setup {
        pattern,
        elements,
        laws,
        curves,
        free,
        free_index,
        loads,
        loads_full,
    })
}

impl Setup {
    fn full(&self, a: &[f64]) -> Vec<f64> {
        self.free_index
            .iter()
            .map(|&f| if f == usize::MAX { 0.0 } else { a[f] })
            .collect()
    }

    /// Triangles with a curve law whose |B| = |∇A| (all vertices `af`, Wb/m) lies above the
    /// curve's last point.
    fn elements_beyond_table(&self, mesh: &Mesh, af: &[f64]) -> usize {
        mesh.triangles
            .iter()
            .enumerate()
            .filter(|(t, tri)| match self.laws[*t] {
                Law::Curve(c) => {
                    let g = self.elements[*t].gradient(tri.map(|v| af[v]));
                    self.curves[c].beyond_table_b(g[0].hypot(g[1]))
                }
                Law::Linear(_) => false,
            })
            .count()
    }

    /// The state at the vector potential `a` (free vertices).
    fn state(&self, mesh: &Mesh, a: Vec<f64>) -> State {
        let af = self.full(&a);
        let mut force = vec![0.0; self.free.len()];
        let mut tangent = Vec::with_capacity(9 * mesh.triangles.len());
        let mut energy = 0.0;
        for (t, tri) in mesh.triangles.iter().enumerate() {
            let (r, j, w) = element_tangent(
                &self.elements[t],
                self.laws[t],
                &self.curves,
                tri.map(|v| af[v]),
            );
            energy += w;
            let free = tri.map(|v| self.free_index[v]);
            for i in (0..3).filter(|&i| free[i] != usize::MAX) {
                force[free[i]] += r[i];
                tangent.extend((0..3).filter(|&m| free[m] != usize::MAX).map(|m| j[i][m]));
            }
        }
        State {
            a,
            force,
            tangent,
            energy,
        }
    }

    /// Tangent matrix (free rows and columns) of `state`.
    fn tangent(&self, state: &State) -> Result<CsrMatrix> {
        self.pattern.matrix(state.tangent.iter().copied())
    }
}

/// Element sums at one vector potential.
struct State {
    /// Vector potential of the free vertices (Wb/m; axisymmetric ψ in Wb/rad).
    a: Vec<f64>,
    /// Internal force N(A), free entries.
    force: Vec<f64>,
    /// Contributions to the tangent in the order of [`Setup::pattern`].
    tangent: Vec<f64>,
    /// Magnetic energy (J/m; axisymmetric J).
    energy: f64,
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

const LINEAR_TOL: f64 = 1e-12;

fn linear_solve(j: &CsrMatrix, pre: &RealPrecond, b: &[f64], cg: &mut usize) -> Result<Vec<f64>> {
    let s = unobserved(1, |t| {
        pcg_tracked(
            j,
            b,
            &CgOptions {
                rel_tol: LINEAR_TOL,
                max_iter: None,
            },
            pre,
            t,
        )
    })?;
    *cg += s.iterations;
    Ok(s.x)
}

/// Newton solve on the free vertices from `a`; returns the converged state, the iterations and
/// the relative residual. `analysis` keeps the elimination order of the tangent matrices.
fn newton(
    s: &Setup,
    mesh: &Mesh,
    b: &[f64],
    a: Vec<f64>,
    options: &NewtonOptions,
    cg: &mut usize,
    analysis: &mut Option<Arc<Analysis>>,
) -> Result<(State, usize, f64)> {
    let b_norm = norm(b);
    if b_norm == 0.0 {
        return Ok((s.state(mesh, vec![0.0; b.len()]), 0, 0.0));
    }
    let residual = |x: &State| -> Vec<f64> { x.force.iter().zip(b).map(|(f, b)| f - b).collect() };
    let mut state = s.state(mesh, a);
    for it in 0..=options.max_iter {
        let r = residual(&state);
        let r_norm = norm(&r);
        if !r_norm.is_finite() {
            return Err(Error::NonFinite("Newton residual of the B-H solve".into()));
        }
        if r_norm <= options.rel_tol * b_norm {
            return Ok((state, it, r_norm / b_norm));
        }
        if it == options.max_iter {
            break;
        }
        let j = s.tangent(&state)?;
        let pre = unobserved(1, |t| RealPrecond::automatic(&j, analysis, t))?;
        let neg: Vec<f64> = r.iter().map(|v| -v).collect();
        let delta = linear_solve(&j, &pre, &neg, cg)?;
        let mut alpha = 1.0;
        state = loop {
            let moved = state.a.iter().zip(&delta).map(|(x, d)| x + alpha * d);
            let trial = s.state(mesh, moved.collect());
            if norm(&residual(&trial)) <= (1.0 - 1e-4 * alpha) * r_norm || alpha < 1e-3 {
                break trial;
            }
            alpha *= 0.5;
        };
    }
    Err(Error::NoConvergence {
        iterations: options.max_iter,
    })
}

fn check_options(o: &NewtonOptions) -> Result<()> {
    if !(o.rel_tol > 0.0 && o.rel_tol.is_finite()) || o.max_iter == 0 {
        return Err(Error::InvalidParameter(format!(
            "Newton options: rel_tol must be finite and > 0 and max_iter >= 1, got {o:?}"
        )));
    }
    Ok(())
}

/// Solves the non-linear magnetostatic problem for the coil currents `currents` (A per turn,
/// one per coil, DC), starting from A = 0 (see the [module docs](self)).
///
/// Errors ([`Error::InvalidParameter`]): `currents` not one finite value per coil, bad
/// options, the input errors of [`crate::magnetostatics::inductance_matrix`] (a material
/// with a curve needs no μ_r), a material with two curves; [`Error::NoConvergence`] when
/// Newton does not reach the tolerance; errors of the linear solver.
pub fn solve_nonlinear(
    problem: &NonlinearMagnetostaticProblem<'_>,
    currents: &[f64],
    options: &NewtonOptions,
) -> Result<NonlinearSolution> {
    let s = setup(problem)?;
    solve_with(problem.linear.mesh, &s, currents, None, options, &mut None).map(|(sol, _)| sol)
}

/// [`solve_nonlinear`] for an axisymmetric problem. The result holds whole-body values:
/// `flux_linkage_wb_per_m` in Wb, `l_differential_h_per_m` in H, `energy_j_per_m` in J, and
/// `a_wb_per_m` holds the flux function ψ = r·A_φ per vertex in Wb/rad.
///
/// Errors: those of [`solve_nonlinear`], a vertex with r < 0.
pub fn solve_nonlinear_axisymmetric(
    problem: &AxisymmetricNonlinearProblem<'_>,
    currents: &[f64],
    options: &NewtonOptions,
) -> Result<NonlinearSolution> {
    let s = setup_axisymmetric(problem)?;
    solve_with(problem.linear.mesh, &s, currents, None, options, &mut None).map(|(sol, _)| sol)
}

/// The solution and, per coil, the tangent dA/dI on the free vertices at this state.
#[allow(clippy::needless_range_loop)]
fn solve_with(
    mesh: &Mesh,
    s: &Setup,
    currents: &[f64],
    start: Option<Vec<f64>>,
    options: &NewtonOptions,
    analysis: &mut Option<Arc<Analysis>>,
) -> Result<(NonlinearSolution, Vec<Vec<f64>>)> {
    check_options(options)?;
    let nc = s.loads.len();
    if currents.len() != nc || currents.iter().any(|c| !c.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "need one finite current in A per coil ({nc} coils), got {currents:?}"
        )));
    }
    let nf = s.free.len();
    let mut b = vec![0.0; nf];
    for (g, &i) in s.loads.iter().zip(currents) {
        for (bv, gv) in b.iter_mut().zip(g) {
            *bv += i * gv;
        }
    }
    let mut cg = 0;
    let a0 = start.unwrap_or_else(|| vec![0.0; nf]);
    let (state, iterations, rel) = newton(s, mesh, &b, a0, options, &mut cg, analysis)?;
    let jac = s.tangent(&state)?;
    let pre = unobserved(1, |t| RealPrecond::automatic(&jac, analysis, t))?;
    let mut l = vec![vec![0.0; nc]; nc];
    let mut tangents = Vec::with_capacity(nc);
    for j in 0..nc {
        let x = linear_solve(&jac, &pre, &s.loads[j], &mut cg)?;
        for i in 0..nc {
            l[i][j] = dot(&s.loads[i], &x);
        }
        tangents.push(x);
    }
    for i in 0..nc {
        for j in 0..i {
            let m = 0.5 * (l[i][j] + l[j][i]);
            l[i][j] = m;
            l[j][i] = m;
        }
    }
    let af = s.full(&state.a);
    let elements_beyond_table = s.elements_beyond_table(mesh, &af);
    let solution = NonlinearSolution {
        flux_linkage_wb_per_m: s.loads_full.iter().map(|g| dot(g, &af)).collect(),
        a_wb_per_m: af,
        l_differential_h_per_m: l,
        energy_j_per_m: state.energy,
        newton_iterations: iterations,
        cg_iterations: cg,
        relative_residual: rel,
        elements_beyond_table,
    };
    Ok((solution, tangents))
}

/// L(I) table of coil `coil` (index into the coils of the problem) at the currents
/// `currents` (A per turn, finite), the other coils carrying no current. Each point starts
/// Newton from the previous solution moved along its tangent dA/dI (continuation with a tangent predictor, E. L.
/// Allgower, K. Georg, "Numerical Continuation Methods", Springer 1990, ch. 2).
///
/// Errors ([`Error::InvalidParameter`]): no current, a non-finite current, `coil` out of
/// range, and the errors of [`solve_nonlinear`].
pub fn inductance_curve(
    problem: &NonlinearMagnetostaticProblem<'_>,
    coil: usize,
    currents: &[f64],
    options: &NewtonOptions,
) -> Result<InductanceCurve> {
    let s = setup(problem)?;
    curve_with(problem.linear.mesh, &s, coil, currents, options)
}

/// [`inductance_curve`] for an axisymmetric problem; flux linkages in Wb and inductances in H
/// of the whole body (the `_per_m` fields, see [`solve_nonlinear_axisymmetric`]).
///
/// Errors: those of [`inductance_curve`], a vertex with r < 0.
pub fn inductance_curve_axisymmetric(
    problem: &AxisymmetricNonlinearProblem<'_>,
    coil: usize,
    currents: &[f64],
    options: &NewtonOptions,
) -> Result<InductanceCurve> {
    let s = setup_axisymmetric(problem)?;
    curve_with(problem.linear.mesh, &s, coil, currents, options)
}

fn curve_with(
    mesh: &Mesh,
    s: &Setup,
    coil: usize,
    currents: &[f64],
    options: &NewtonOptions,
) -> Result<InductanceCurve> {
    let nc = s.loads.len();
    if coil >= nc || currents.is_empty() || currents.iter().any(|c| !c.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "inductance_curve: coil {coil} of {nc} and at least one finite current in A, got \
             {currents:?}"
        )));
    }
    let mut out = InductanceCurve {
        points: Vec::with_capacity(currents.len()),
        newton_iterations: 0,
        cg_iterations: 0,
    };
    // Current, solution and tangent dA/dI of the previous point.
    let mut prev: Option<(f64, Vec<f64>, Vec<f64>)> = None;
    let mut analysis = None;
    for &i in currents {
        let mut c = vec![0.0; nc];
        c[coil] = i;
        let start = prev.as_ref().map(|(ip, a, d)| -> Vec<f64> {
            if *ip != 0.0 && i / ip < 0.5 {
                // Far back towards 0 A or beyond it: the field is odd in the current, so scaling is closer.
                a.iter().map(|a| a * i / ip).collect()
            } else {
                a.iter().zip(d).map(|(a, d)| a + (i - ip) * d).collect()
            }
        });
        let (sol, mut tangents) = solve_with(mesh, s, &c, start, options, &mut analysis)?;
        out.newton_iterations += sol.newton_iterations;
        out.cg_iterations += sol.cg_iterations;
        let psi = sol.flux_linkage_wb_per_m[coil];
        let l_diff = sol.l_differential_h_per_m[coil][coil];
        out.points.push(InductancePoint {
            current_a: i,
            flux_linkage_wb_per_m: psi,
            l_apparent_h_per_m: if i != 0.0 { psi / i } else { l_diff },
            l_differential_h_per_m: l_diff,
            elements_beyond_table: sol.elements_beyond_table,
        });
        let a = s.free.iter().map(|&v| sol.a_wb_per_m[v]).collect();
        prev = Some((i, a, tangents.swap_remove(coil)));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::magnetostatics::{inductance_matrix, vector_potential, Coil, CoilPart};
    use crate::templates::toroid_top_view;

    /// Issue #194 acceptance 1: a linear B-H curve (straight line through the origin,
    /// μ_r = 500) reproduces the linear F2 solution of the same model to 1e-10.
    #[test]
    fn linear_curve_gives_the_linear_solution() {
        let model = toroid_top_view(0.01, 0.015, 0.005, 0.001, 20.0, 500.0, 1.0).unwrap();
        let mesh = crate::mesh::mesh_geometry(&model.geometry, &model.mesh_options).unwrap();
        let lin = MagnetostaticProblem {
            mesh: &mesh,
            mu_r: &model.mu_r,
            coils: &model.coils,
            dirichlet: &model.dirichlet,
        };
        let mu = MU_0 * 500.0;
        let curve = BhCurve::new(&[[1000.0, 1000.0 * mu], [5000.0, 5000.0 * mu]]).unwrap();
        let bh = [(MaterialId(1), curve)];
        let p = NonlinearMagnetostaticProblem {
            linear: lin,
            bh: &bh,
        };
        let i = 3.0;
        let a_lin = vector_potential(&lin, &[i]).unwrap();
        let sol = solve_nonlinear(&p, &[i], &NewtonOptions::default()).unwrap();
        let scale = a_lin.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (x, y) in sol.a_wb_per_m.iter().zip(&a_lin) {
            assert!((x - y).abs() <= 1e-10 * scale, "{x} vs {y}");
        }
        assert_eq!(sol.newton_iterations, 1);
        let lm = inductance_matrix(&lin).unwrap();
        assert!(lm.cg_iterations > 0);
        let l = lm.l[0][0];
        assert!((sol.l_differential_h_per_m[0][0] / l - 1.0).abs() < 1e-10);
        assert!((sol.flux_linkage_wb_per_m[0] / (l * i) - 1.0).abs() < 1e-10);
        // Energy ½·L'·I² of the linear field.
        assert!((sol.energy_j_per_m / (0.5 * l * i * i) - 1.0).abs() < 1e-9);
    }

    /// Review #201 finding 7: elements above the last B-H point are counted. Ideal toroid
    /// (r1 = 10 mm, r2 = 15 mm, N = 20), Ampère: H(r) = N·I/(2π·r) in the core, independent of
    /// the material. Straight-line curve (μ_r = 500) with its last point at H = 200 A/m:
    /// I = 0.5 A gives H ≤ 159 A/m everywhere (no element beyond), I = 3 A gives H ≥ 637 A/m
    /// everywhere (every core element beyond), I = 0.8 A splits the core at r = 12.7 mm.
    #[test]
    fn elements_beyond_the_table_are_counted() {
        let model = toroid_top_view(0.01, 0.015, 0.005, 0.001, 20.0, 500.0, 1.0).unwrap();
        let mesh = crate::mesh::mesh_geometry(&model.geometry, &model.mesh_options).unwrap();
        let lin = MagnetostaticProblem {
            mesh: &mesh,
            mu_r: &model.mu_r,
            coils: &model.coils,
            dirichlet: &model.dirichlet,
        };
        let mu = MU_0 * 500.0;
        let curve = BhCurve::new(&[[100.0, 100.0 * mu], [200.0, 200.0 * mu]]).unwrap();
        let bh = [(MaterialId(1), curve)];
        let p = NonlinearMagnetostaticProblem {
            linear: lin,
            bh: &bh,
        };
        let core = setup(&p)
            .unwrap()
            .laws
            .iter()
            .filter(|l| matches!(l, Law::Curve(_)))
            .count();
        assert!(core > 0);
        let o = NewtonOptions::default();
        let count = |i: f64| solve_nonlinear(&p, &[i], &o).unwrap().elements_beyond_table;
        assert_eq!(count(0.5), 0);
        assert_eq!(count(3.0), core);
        let split = count(0.8);
        assert!(split > 0 && split < core, "{split} of {core}");
        let c = inductance_curve(&p, 0, &[0.5, 3.0], &o).unwrap();
        assert_eq!(c.points[0].elements_beyond_table, 0);
        assert_eq!(c.points[1].elements_beyond_table, core);
    }

    #[test]
    fn input_errors() {
        let model = toroid_top_view(0.01, 0.015, 0.005, 0.001, 20.0, 500.0, 1.0).unwrap();
        let mesh = crate::mesh::mesh_geometry(&model.geometry, &model.mesh_options).unwrap();
        let lin = MagnetostaticProblem {
            mesh: &mesh,
            mu_r: &model.mu_r,
            coils: &model.coils,
            dirichlet: &model.dirichlet,
        };
        let curve = BhCurve::new(&[[100.0, 1.0], [1000.0, 1.5]]).unwrap();
        let bh = [(MaterialId(1), curve.clone())];
        let p = NonlinearMagnetostaticProblem {
            linear: lin,
            bh: &bh,
        };
        let o = NewtonOptions::default();
        assert!(solve_nonlinear(&p, &[1.0, 2.0], &o).is_err());
        assert!(solve_nonlinear(&p, &[f64::NAN], &o).is_err());
        let bad = NewtonOptions { rel_tol: 0.0, ..o };
        assert!(solve_nonlinear(&p, &[1.0], &bad).is_err());
        let twice = [(MaterialId(1), curve.clone()), (MaterialId(1), curve)];
        assert!(solve_nonlinear(
            &NonlinearMagnetostaticProblem {
                linear: lin,
                bh: &twice
            },
            &[1.0],
            &o
        )
        .is_err());
        assert!(inductance_curve(&p, 1, &[1.0], &o).is_err());
        assert!(inductance_curve(&p, 0, &[], &o).is_err());
        let z = solve_nonlinear(&p, &[0.0], &o).unwrap();
        assert!(z.a_wb_per_m.iter().all(|&v| v == 0.0));
        let few = NewtonOptions { max_iter: 1, ..o };
        assert!(matches!(
            solve_nonlinear(&p, &[50.0], &few),
            Err(Error::NoConvergence { .. })
        ));
        // A part without turns is rejected as in the linear solver.
        let coils = [Coil {
            parts: vec![CoilPart {
                regions: vec![RegionId(0)],
                turns: 0.0,
                positive: true,
            }],
        }];
        let p2 = NonlinearMagnetostaticProblem {
            linear: MagnetostaticProblem {
                coils: &coils,
                ..lin
            },
            bh: &bh,
        };
        assert!(solve_nonlinear(&p2, &[1.0], &o).is_err());
    }
}
