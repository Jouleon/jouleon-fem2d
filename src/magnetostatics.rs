//! Magnetostatics (formulation F2, planar, linear materials; B-H curves in
//! [`crate::nonlinear`]) with current-driven conductors,
//! inductance matrix and DC resistance.
//!
//! Field equation for the z-component of the magnetic vector potential A (Wb/m = T·m):
//! −∇·(ν∇A) = J_z, ν = 1/(μ0·μ_r) per material, B = ∇×(A·ẑ) = (∂A/∂y, −∂A/∂x).
//! Dirichlet A = 0 on the domain-boundary edges of the regions in
//! [`MagnetostaticProblem::dirichlet`] (flux wall: B tangential to that boundary, no flux
//! crosses it); every other boundary edge is natural (∂A/∂n = 0: B normal to the boundary,
//! e.g. a field-free hole or an ideal magnetic wall).
//!
//! **Coils.** A coil is a set of conductor parts in series. Part k occupies region(s) of area
//! S_k (m², the meshed area), has N_k turns and the current direction d_k = ±1 (+z or −z);
//! with the coil current I (A per turn) the part carries the uniform current density
//! J_z = d_k·N_k·I/S_k. A solid conductor at DC is a part with N_k = 1; a stranded winding has
//! N_k turns spread uniformly over the part (fill factor 1, no eddy currents: both exact at
//! DC, the frequency-dependent case is F3).
//!
//! **Inductance.** The flux linkage per unit length of coil i is
//! Ψ'_i = Σ_k d_k·N_k/S_k·∫_{S_k} A dA (average of A over each turn, times the turns). With the
//! load vector g_i of coil i at I_i = 1 A (b = Σ_i I_i·g_i) the discrete flux linkage is
//! Ψ'_i = g_iᵀ·A and L'_ij = g_iᵀ·K⁻¹·g_j: symmetric, positive definite and equal to the energy
//! expression L'_ii = 2W'_i/I², W' = ½·AᵀKA (planar, per unit length; ×length_z for H). For P1
//! elements it converges as O(h²) (energy-type quantity).
//!
//! **DC resistance.** Part k with N_k turns of equal area S_k/N_k in series has
//! R'_k = N_k²/(σ_k·S_k) (Ω/m); the coil resistance is the sum over its parts.
//!
//! Reference: J. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley 2014,
//! §4.5 (2D magnetostatics in A_z); P. P. Silvester, R. L. Ferrari, *Finite Elements for
//! Electrical Engineers*, 3rd ed., Cambridge 1996, ch. 3 (flux linkage of stranded
//! conductors, energy and inductance).

use jouleon_core::{Error, Result};

use crate::constants::MU_0;
use crate::electrostatics::{dot, symmetrize};
use crate::fe::P1Element;
use crate::geometry::{MaterialId, RegionId};
use crate::mesh::Mesh;
use crate::observe::{unobserved, Tracker};
use crate::poisson::{assemble_stiffness, solve_dirichlet_tracked, DirichletSystem};
use crate::sparse::CgOptions;

/// One series part of a coil: a conductor area with a number of turns and a direction.
#[derive(Debug, Clone, PartialEq)]
pub struct CoilPart {
    /// Regions of the part (their union is the conductor area S_k).
    pub regions: Vec<RegionId>,
    /// Number of turns N_k in this part (dimensionless, finite and > 0; 1 for a solid
    /// conductor; may be non-integer for a part of a winding).
    pub turns: f64,
    /// Current direction: `true` = +z, `false` = −z (return conductor).
    pub positive: bool,
}

/// A coil (circuit): parts in series carrying the same current I.
#[derive(Debug, Clone, PartialEq)]
pub struct Coil {
    /// Series parts.
    pub parts: Vec<CoilPart>,
}

/// Magnetostatic problem on a planar mesh.
#[derive(Debug, Clone, Copy)]
pub struct MagnetostaticProblem<'a> {
    /// The mesh (planar model, coordinates in m).
    pub mesh: &'a Mesh,
    /// Relative permeability μ_r (dimensionless, finite and > 0) per material; every material
    /// of the mesh needs an entry.
    pub mu_r: &'a [(MaterialId, f64)],
    /// Coils in matrix order.
    pub coils: &'a [Coil],
    /// Regions whose domain-boundary edges carry A = 0 (see
    /// [`Mesh::region_boundary_vertices`]); at least one vertex must result.
    pub dirichlet: &'a [RegionId],
}

/// Result of [`inductance_matrix`].
#[derive(Debug, Clone, PartialEq)]
pub struct InductanceMatrix {
    /// Inductance matrix L'_ij in H/m (per unit length of the planar model), coil order as in
    /// [`MagnetostaticProblem::coils`]. Symmetric positive definite.
    pub l: Vec<Vec<f64>>,
    /// Stored energy per unit length W'_i = ½·A_iᵀKA_i for coil i at 1 A, J/m. Cross-check:
    /// 2·W'_i equals L'_ii up to solver rounding.
    pub energy_j_per_m: Vec<f64>,
    /// Meshed conductor area S_k of every part, m², per coil.
    pub part_areas_m2: Vec<Vec<f64>>,
    /// Number of mesh vertices.
    pub vertices: usize,
    /// Number of mesh triangles.
    pub triangles: usize,
    /// PCG iterations of all coil solves (count; diagnostic).
    pub cg_iterations: usize,
}

pub(crate) fn material_value(
    table: &[(MaterialId, f64)],
    m: MaterialId,
    what: &str,
) -> Result<f64> {
    let v = table
        .iter()
        .find(|(id, _)| *id == m)
        .map(|&(_, v)| v)
        .ok_or_else(|| Error::InvalidParameter(format!("no {what} for material {}", m.0)))?;
    if !(v > 0.0 && v.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "{what} of material {} must be finite and > 0, got {v}",
            m.0
        )));
    }
    Ok(v)
}

pub(crate) fn check_part(mesh: &Mesh, part: &CoilPart, ci: usize, k: usize) -> Result<f64> {
    if !(part.turns > 0.0 && part.turns.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "coil {ci} part {k}: turns must be finite and > 0, got {}",
            part.turns
        )));
    }
    let s: f64 = part.regions.iter().map(|&r| mesh.region_area(r)).sum();
    if s <= 0.0 {
        return Err(Error::InvalidParameter(format!(
            "coil {ci} part {k}: regions {:?} have no triangles",
            part.regions.iter().map(|r| r.0).collect::<Vec<_>>()
        )));
    }
    Ok(s)
}

/// Load vector of `coil` at I = 1 A: g_v = Σ_k d_k·N_k/S_k·∫_{S_k} λ_v dA = d_k·N_k/S_k·A_t/3
/// per triangle vertex (A/m² · m² = A). Also returns the part areas in m².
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
                for &v in tri {
                    g[v] += j * a / 3.0;
                }
            }
        }
    }
    Ok((g, areas))
}

/// Computes the inductance matrix of `problem` (planar, H/m).
///
/// Errors ([`Error::InvalidParameter`]): no coil, a coil without parts, a part without
/// triangles or with turns not finite and > 0, two coils or parts sharing a region, a material
/// without μ_r or with μ_r not finite and > 0, no Dirichlet vertex. Errors of the solver.
pub fn inductance_matrix(problem: &MagnetostaticProblem<'_>) -> Result<InductanceMatrix> {
    let mesh = problem.mesh;
    let (k, fixed, loads, part_areas) = setup(problem)?;
    let zeros = vec![0.0; fixed.len()];
    let nc = problem.coils.len();
    let mut l = vec![vec![0.0; nc]; nc];
    let mut energy = Vec::with_capacity(nc);
    let options = CgOptions::default();
    let mut cg_iterations = 0;
    let system = unobserved(1, |t| DirichletSystem::new(&k, &fixed, t))?;
    for j in 0..nc {
        let (a, it) = unobserved(1, |t| system.solve(&loads[j], &zeros, &options, t))?;
        cg_iterations += it;
        for i in 0..nc {
            l[i][j] = dot(&loads[i], &a);
        }
        energy.push(0.5 * k.energy(&a)?);
    }
    symmetrize(&mut l);
    Ok(InductanceMatrix {
        l,
        energy_j_per_m: energy,
        part_areas_m2: part_areas,
        vertices: mesh.vertices.len(),
        triangles: mesh.triangles.len(),
        cg_iterations,
    })
}

type Setup = (
    crate::sparse::CsrMatrix,
    Vec<usize>,
    Vec<Vec<f64>>,
    Vec<Vec<f64>>,
);

/// Checks `problem` and assembles the stiffness matrix, the Dirichlet vertices, the load
/// vector of every coil at 1 A and the part areas (m²).
fn setup(problem: &MagnetostaticProblem<'_>) -> Result<Setup> {
    let mesh = problem.mesh;
    if problem.coils.is_empty() {
        return Err(Error::InvalidParameter(
            "magnetostatics needs at least one coil".into(),
        ));
    }
    let mut used: Vec<RegionId> = Vec::new();
    for (ci, coil) in problem.coils.iter().enumerate() {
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
    let coeff = mesh
        .triangle_materials
        .iter()
        .map(|&m| material_value(problem.mu_r, m, "mu_r").map(|mu_r| 1.0 / (MU_0 * mu_r)))
        .collect::<Result<Vec<f64>>>()?;
    let k = assemble_stiffness(mesh, &coeff)?;
    let fixed = mesh.region_boundary_vertices(problem.dirichlet);
    if fixed.is_empty() {
        return Err(Error::InvalidParameter(
            "no Dirichlet boundary (A = 0): the dirichlet regions have no domain-boundary edge"
                .into(),
        ));
    }
    let mut loads = Vec::with_capacity(problem.coils.len());
    let mut part_areas = Vec::with_capacity(problem.coils.len());
    for (ci, coil) in problem.coils.iter().enumerate() {
        let (g, a) = coil_load(mesh, coil, ci)?;
        loads.push(g);
        part_areas.push(a);
    }
    Ok((k, fixed, loads, part_areas))
}

/// Vector potential A_z per mesh vertex in Wb/m for the coil currents `currents` (A per turn,
/// one per coil of `problem`, DC), the superposition Σ_i I_i·A_i of the solves of
/// [`inductance_matrix`]. B = (∂A/∂y, −∂A/∂x); field maps via
/// [`crate::field_map::magnetostatic_field_map`].
///
/// Errors ([`Error::InvalidParameter`]): `currents` not one finite value per coil, the errors
/// of [`inductance_matrix`].
pub fn vector_potential(problem: &MagnetostaticProblem<'_>, currents: &[f64]) -> Result<Vec<f64>> {
    unobserved(1, |t| vector_potential_tracked(problem, currents, t))
}

/// As [`vector_potential`], reporting the CG iterations to `tracker`.
pub(crate) fn vector_potential_tracked(
    problem: &MagnetostaticProblem<'_>,
    currents: &[f64],
    tracker: &mut Tracker<'_>,
) -> Result<Vec<f64>> {
    if currents.len() != problem.coils.len() || currents.iter().any(|c| !c.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "need one finite current in A per coil ({} coils), got {currents:?}",
            problem.coils.len()
        )));
    }
    let (k, fixed, loads, _) = setup(problem)?;
    let n = problem.mesh.vertices.len();
    let mut b = vec![0.0; n];
    for (g, &i) in loads.iter().zip(currents) {
        for (bv, gv) in b.iter_mut().zip(g) {
            *bv += i * gv;
        }
    }
    solve_dirichlet_tracked(
        &k,
        &b,
        &fixed,
        &vec![0.0; fixed.len()],
        &CgOptions::default(),
        tracker,
    )
}

/// DC resistance per unit length of `coil`, Ω/m: Σ_k N_k²/(σ_k·S_k) over its parts, with the
/// meshed part area S_k (m²) and the conductivity σ (S/m, finite and > 0) of the part's
/// material (every triangle of a part must have the same material).
///
/// Errors ([`Error::InvalidParameter`]): as for the coil in [`inductance_matrix`], a missing or
/// invalid σ, a part with mixed materials.
pub fn coil_dc_resistance(mesh: &Mesh, coil: &Coil, sigma: &[(MaterialId, f64)]) -> Result<f64> {
    if coil.parts.is_empty() {
        return Err(Error::InvalidParameter("coil has no parts".into()));
    }
    let mut r = 0.0;
    for (k, part) in coil.parts.iter().enumerate() {
        let s = check_part(mesh, part, 0, k)?;
        let mut mat: Option<MaterialId> = None;
        for (t, reg) in mesh.triangle_regions.iter().enumerate() {
            if part.regions.contains(reg) {
                let m = mesh.triangle_materials[t];
                match mat {
                    None => mat = Some(m),
                    Some(m0) if m0 == m => {}
                    Some(_) => {
                        return Err(Error::InvalidParameter(format!(
                            "coil part {k} has more than one material"
                        )))
                    }
                }
            }
        }
        let m = mat.ok_or_else(|| Error::InvalidParameter(format!("coil part {k} is empty")))?;
        let sig = material_value(sigma, m, "sigma")?;
        r += part.turns * part.turns / (sig * s);
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Geometry, ModelKind, Polygon, Region};
    use crate::mesh::{mesh_geometry, MeshOptions};

    /// Two current sheets (0..a, +I and a+g..2a+g, −I) with an air gap, height H. Used for the
    /// input checks and the DC resistance; the inductance is verified against closed forms in
    /// the template tests (coax, toroid).
    fn slab(mu_gap: f64) -> (Mesh, Vec<(MaterialId, f64)>) {
        let (a, g, h) = (0.001, 0.002, 0.004);
        let regions = vec![
            Region::new(
                RegionId(0),
                MaterialId(0),
                Polygon::rectangle(0.0, 0.0, a, h).unwrap(),
            ),
            Region::new(
                RegionId(1),
                MaterialId(1),
                Polygon::rectangle(a, 0.0, a + g, h).unwrap(),
            ),
            Region::new(
                RegionId(2),
                MaterialId(0),
                Polygon::rectangle(a + g, 0.0, 2.0 * a + g, h).unwrap(),
            ),
        ];
        let geo = Geometry::new(ModelKind::Planar { length_z: 1.0 }, regions).unwrap();
        let mesh = mesh_geometry(
            &geo,
            &MeshOptions {
                max_area: Some(2e-9),
                ..MeshOptions::default()
            },
        )
        .unwrap();
        (mesh, vec![(MaterialId(0), 1.0), (MaterialId(1), mu_gap)])
    }

    fn slab_coil() -> Coil {
        Coil {
            parts: vec![
                CoilPart {
                    regions: vec![RegionId(0)],
                    turns: 1.0,
                    positive: true,
                },
                CoilPart {
                    regions: vec![RegionId(2)],
                    turns: 1.0,
                    positive: false,
                },
            ],
        }
    }

    #[test]
    fn rejects_bad_problems() {
        let (mesh, mu) = slab(1.0);
        let coils = [slab_coil()];
        let base = MagnetostaticProblem {
            mesh: &mesh,
            mu_r: &mu,
            coils: &coils,
            dirichlet: &[RegionId(1)],
        };
        assert!(inductance_matrix(&base).is_ok());
        let p = MagnetostaticProblem {
            mu_r: &mu[..1],
            ..base
        };
        assert!(inductance_matrix(&p).is_err());
        let p = MagnetostaticProblem { coils: &[], ..base };
        assert!(inductance_matrix(&p).is_err());
        let p = MagnetostaticProblem {
            dirichlet: &[RegionId(42)],
            ..base
        };
        assert!(inductance_matrix(&p).is_err());
        let twice = [slab_coil(), slab_coil()];
        let p = MagnetostaticProblem {
            coils: &twice,
            ..base
        };
        assert!(inductance_matrix(&p).is_err());
        let bad = [Coil {
            parts: vec![CoilPart {
                regions: vec![RegionId(0)],
                turns: 0.0,
                positive: true,
            }],
        }];
        let p = MagnetostaticProblem {
            coils: &bad,
            ..base
        };
        assert!(inductance_matrix(&p).is_err());
    }

    #[test]
    fn dc_resistance_of_two_sheets() {
        // R' = 1/(σ·S1) + 1/(σ·S2), S = a·H = 4e-6 m² each (rectangles are meshed exactly).
        let (mesh, _) = slab(1.0);
        let sigma = [(MaterialId(0), 5.8e7)];
        let r = coil_dc_resistance(&mesh, &slab_coil(), &sigma).unwrap();
        let exact = 2.0 / (5.8e7 * 4e-6);
        assert!((r / exact - 1.0).abs() < 1e-12, "{r}");
        assert!(coil_dc_resistance(&mesh, &slab_coil(), &[]).is_err());
    }
}
