//! Axisymmetric magnetostatics (formulation F2 on the r–z plane, linear materials) with
//! current-driven coils and the inductance matrix.
//!
//! **Formulation.** Unknown: the azimuthal vector potential A_φ(r, z) (Wb/m = T·m), not r·A_φ.
//! With B = ∇×(A_φ·φ̂): B_r = −∂A_φ/∂z, B_z = (1/r)·∂(r·A_φ)/∂r = ∂A_φ/∂r + A_φ/r. The field
//! equation ∇×(ν∇×A) = J_φ (ν = 1/(μ0·μ_r)) has the weak form
//!
//! ∫ 2π·ν·[∂_z A·∂_z w + (∂_r A + A/r)·(∂_r w + w/r)]·r dr dz = ∫ 2π·J_φ·w·r dr dz,
//!
//! i.e. the weighting is the volume element 2π·r of the body of revolution, and the energy is
//! W = ½·AᵀKA = ∫ |B|²/(2μ) dV (J). P1 shape functions λ_i; the element matrix
//! K_ij = 2π·ν·∫ (∂_zλ_i·∂_zλ_j + β_i·β_j)·r dA, β_i = ∂_rλ_i + λ_i/r, is integrated with the
//! degree-4 rule [`TRI_QUAD_DEG4`] (interior points only, so r > 0 at every point; the
//! integrand is rational because of 1/r, the quadrature error is of higher order than the P1
//! discretisation error).
//!
//! **Axis.** By symmetry A_φ = 0 on r = 0 (also required for finite energy: B_z contains A/r).
//! Every vertex with r = 0 is fixed to A = 0. For the free vertices the integrand stays bounded
//! on triangles that touch the axis: on a triangle with an edge on the axis λ_i = r/r_i, so
//! β_i = 2/r_i; with only one vertex on the axis λ_i/r is bounded by the triangle shape.
//!
//! **Coils.** As in [`crate::magnetostatics`]: a coil is a set of parts in series; part k has
//! area S_k (m², the meshed r–z cross-section), N_k turns and the direction d_k = ±1 (+φ or
//! −φ), uniform current density J_φ = d_k·N_k·I/S_k (stranded, fill factor 1). The flux
//! linkage is the turn average of the loop flux 2π·r·A_φ:
//! Ψ_i = Σ_k d_k·N_k/S_k·∫_{S_k} 2π·r·A_φ dA = g_iᵀ·A, with the load vector g_i of coil i at
//! I_i = 1 A, so L_ij = g_iᵀ·K⁻¹·g_j (H, whole body of revolution) and L_ii = 2·W_i/I².
//!
//! References: J. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley 2014,
//! §4.6 (axisymmetric problems); P. P. Silvester, R. L. Ferrari, *Finite Elements for
//! Electrical Engineers*, 3rd ed., Cambridge 1996, §4.5 (axisymmetric vector potential).

use jouleon_core::{Error, Result};

use crate::constants::MU_0;
use crate::electrostatics::{dot, symmetrize};
use crate::fe::{barycentric_point, P1Element, TRI_QUAD_DEG4};
use crate::geometry::{MaterialId, RegionId};
use crate::magnetostatics::{check_part, material_value, Coil};
use crate::mesh::Mesh;
use crate::poisson::solve_dirichlet;
use crate::sparse::{CgOptions, CsrMatrix};

/// Axisymmetric magnetostatic problem.
#[derive(Debug, Clone, Copy)]
pub struct AxisymmetricProblem<'a> {
    /// The mesh on the r–z half plane (x = r ≥ 0 in m, y = z in m).
    pub mesh: &'a Mesh,
    /// Relative permeability μ_r (dimensionless, finite and > 0) per material; every material
    /// of the mesh needs an entry.
    pub mu_r: &'a [(MaterialId, f64)],
    /// Coils in matrix order; `CoilPart::positive` = current along +φ.
    pub coils: &'a [Coil],
    /// Regions whose domain-boundary edges carry A_φ = 0 (outer truncation boundary, see
    /// [`Mesh::region_boundary_vertices`]). The axis r = 0 is always A_φ = 0 in addition.
    pub dirichlet: &'a [RegionId],
}

/// Result of [`axisymmetric_inductance_matrix`].
#[derive(Debug, Clone, PartialEq)]
pub struct AxisymmetricInductance {
    /// Inductance matrix L_ij in H (whole body of revolution), coil order as in
    /// [`AxisymmetricProblem::coils`]. Symmetric positive definite.
    pub l_h: Vec<Vec<f64>>,
    /// Stored energy W_i = ½·A_iᵀKA_i in J for coil i at 1 A. Cross-check: 2·W_i = L_ii.
    pub energy_j: Vec<f64>,
    /// Meshed r–z cross-section area S_k of every part, m², per coil.
    pub part_areas_m2: Vec<Vec<f64>>,
    /// Number of mesh vertices.
    pub vertices: usize,
    /// Number of mesh triangles.
    pub triangles: usize,
}

/// Assembles the axisymmetric stiffness matrix K (unit A/Wb = 1/H, see the module docs) for
/// the reluctivity ν (m/H, finite and > 0) per triangle.
pub(crate) fn assemble_axisymmetric(mesh: &Mesh, nu: &[f64]) -> Result<CsrMatrix> {
    let mut triplets = Vec::with_capacity(9 * mesh.triangles.len());
    for (t, tri) in mesh.triangles.iter().enumerate() {
        let e = P1Element::of(mesh, t)?;
        let p = tri.map(|i| mesh.vertices[i]);
        let mut ke = [[0.0; 3]; 3];
        for (l, w) in TRI_QUAD_DEG4 {
            let r = barycentric_point(p, l).x;
            let beta: [f64; 3] = std::array::from_fn(|i| e.grads[i][0] + l[i] / r);
            let f = 2.0 * std::f64::consts::PI * nu[t] * w * e.area * r;
            for i in 0..3 {
                for j in 0..3 {
                    ke[i][j] += f * (e.grads[i][1] * e.grads[j][1] + beta[i] * beta[j]);
                }
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                triplets.push((tri[i], tri[j], ke[i][j]));
            }
        }
    }
    CsrMatrix::from_triplets(mesh.vertices.len(), triplets)
}

/// Load vector of `coil` at I = 1 A: g_v = Σ_k d_k·N_k/S_k·2π·∫ λ_v·r dA with the exact
/// P1 integral ∫ λ_v·r dA = A_t/12·(r_1 + r_2 + r_3 + r_v) (unit A·m = Wb per (Wb/m)).
pub(crate) fn coil_load(mesh: &Mesh, coil: &Coil, ci: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if coil.parts.is_empty() {
        return Err(Error::InvalidParameter(format!("coil {ci} has no parts")));
    }
    let mut g = vec![0.0; mesh.vertices.len()];
    let mut areas = Vec::with_capacity(coil.parts.len());
    for (k, part) in coil.parts.iter().enumerate() {
        let s = check_part(mesh, part, ci, k)?;
        areas.push(s);
        let j = if part.positive { 1.0 } else { -1.0 } * part.turns / s;
        for (t, tri) in mesh.triangles.iter().enumerate() {
            if part.regions.contains(&mesh.triangle_regions[t]) {
                let a = P1Element::of(mesh, t)?.area;
                let sum_r: f64 = tri.iter().map(|&v| mesh.vertices[v].x).sum();
                for &v in tri {
                    g[v] +=
                        j * 2.0 * std::f64::consts::PI * a / 12.0 * (sum_r + mesh.vertices[v].x);
                }
            }
        }
    }
    Ok((g, areas))
}

/// Computes the inductance matrix (H) of an axisymmetric problem.
///
/// Errors ([`Error::InvalidParameter`]): a vertex with r < 0, no coil, a coil without parts, a
/// part without triangles or with turns not finite and > 0, two parts sharing a region, a
/// material without μ_r or with μ_r not finite and > 0, no vertex on the axis or the
/// Dirichlet boundary. Errors of the solver.
pub fn axisymmetric_inductance_matrix(
    problem: &AxisymmetricProblem<'_>,
) -> Result<AxisymmetricInductance> {
    let mesh = problem.mesh;
    if let Some(p) = mesh.vertices.iter().find(|p| p.x < 0.0 || p.x.is_nan()) {
        return Err(Error::InvalidParameter(format!(
            "axisymmetric mesh has a vertex with r = {} m < 0",
            p.x
        )));
    }
    if problem.coils.is_empty() {
        return Err(Error::InvalidParameter(
            "magnetostatics needs at least one coil".into(),
        ));
    }
    let mut used: Vec<RegionId> = Vec::new();
    for (ci, coil) in problem.coils.iter().enumerate() {
        for r in coil.parts.iter().flat_map(|p| &p.regions) {
            if used.contains(r) {
                return Err(Error::InvalidParameter(format!(
                    "region {} is used by two coil parts (coil {ci})",
                    r.0
                )));
            }
            used.push(*r);
        }
    }
    let nu = mesh
        .triangle_materials
        .iter()
        .map(|&m| material_value(problem.mu_r, m, "mu_r").map(|mu_r| 1.0 / (MU_0 * mu_r)))
        .collect::<Result<Vec<f64>>>()?;
    let k = assemble_axisymmetric(mesh, &nu)?;
    let mut fixed = mesh.region_boundary_vertices(problem.dirichlet);
    fixed.extend(
        mesh.vertices
            .iter()
            .enumerate()
            .filter(|(_, p)| p.x == 0.0)
            .map(|(i, _)| i),
    );
    fixed.sort_unstable();
    fixed.dedup();
    if fixed.is_empty() {
        return Err(Error::InvalidParameter(
            "no vertex with A_phi = 0 (neither on the axis nor on the Dirichlet boundary)".into(),
        ));
    }
    let zeros = vec![0.0; fixed.len()];
    let nc = problem.coils.len();
    let mut loads = Vec::with_capacity(nc);
    let mut part_areas = Vec::with_capacity(nc);
    for (ci, coil) in problem.coils.iter().enumerate() {
        let (g, a) = coil_load(mesh, coil, ci)?;
        loads.push(g);
        part_areas.push(a);
    }
    let mut l = vec![vec![0.0; nc]; nc];
    let mut energy = Vec::with_capacity(nc);
    let options = CgOptions::default();
    for j in 0..nc {
        let a = solve_dirichlet(&k, &loads[j], &fixed, &zeros, &options)?;
        for i in 0..nc {
            l[i][j] = dot(&loads[i], &a);
        }
        energy.push(0.5 * k.energy(&a)?);
    }
    symmetrize(&mut l);
    Ok(AxisymmetricInductance {
        l_h: l,
        energy_j: energy,
        part_areas_m2: part_areas,
        vertices: mesh.vertices.len(),
        triangles: mesh.triangles.len(),
    })
}
