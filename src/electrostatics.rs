//! Electrostatics (formulation F4, planar) and the Maxwell capacitance matrix.
//!
//! Field equation: −∇·(ε∇φ) = 0 in the dielectric, ε = ε0·ε_r per material, φ in V.
//! Conductors are regions of the mesh whose vertices are all fixed to the conductor potential
//! (perfect conductors: the field inside is zero, so their ε does not matter). Ground is one or
//! more regions fixed to 0 V. Boundary edges of the domain that belong to no conductor are
//! natural (Neumann, ∂φ/∂n = 0: no flux leaves, e.g. an insulating side or a symmetry plane).
//!
//! **Capacitance matrix.** For conductor j at 1 V and all others (and ground) at 0 V the charge
//! per unit length on conductor i is Q'_i = C'_ij (Maxwell or short-circuit matrix,
//! Q'_i = Σ_j C'_ij·V_j, F/m). The charge is taken by the *residual method*: Q'_i is the sum of
//! the residual (K·φ_j)_v over the vertices v of conductor i, i.e. the discrete flux
//! −∮ ε ∂φ/∂n out of the conductor. Writing the solution as φ_j = e_j + w_j with the indicator
//! vector e_j of conductor j and w_j zero on every fixed vertex, and using (K·φ_j)_v = 0 at
//! every free vertex, gives C'_ij = e_iᵀ·K·φ_j = φ_iᵀ·K·φ_j: the discrete matrix is exactly
//! symmetric and its diagonal equals the energy expression C'_jj = 2W'_j/V², W' = ½·φᵀKφ.
//! For P1 elements both converge as O(h²) (energy-type quantity).
//!
//! **Axisymmetric models** ([`axisymmetric_capacitance_matrix`], [`axisymmetric_potential`];
//! mesh x = r ≥ 0, y = z, the body of revolution about the axis r = 0): the field equation
//! is −(1/r)·∂_r(r·ε·∂_rφ) − ∂_z(ε·∂_zφ) = 0, whose weak form carries the weight 2π·r,
//! ∫ε·∇φ·∇v·2πr dA. For P1 elements ∇λ_i·∇λ_j is constant per triangle, so the element matrix
//! is the planar one times 2π·r̄ with the centroid radius r̄ (∫r dA = A·r̄, exact). The axis
//! needs no condition: the weight vanishes there, and the natural condition ∂φ/∂r = 0 is the
//! symmetry of the field. Charges, the capacitance matrix and the energy are then those of
//! the whole body: C_ij in F, W_j in J. Conductors and ground are rings, discs, cylinders or
//! spheres (regions touching the axis are solid bodies). The truncated domain boundary is
//! natural as in the planar case (no flux leaves); an open problem needs a grounded outer
//! boundary far away, or the error of the truncation in the result.
//!
//! Reference: J. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley 2014,
//! §4.4 (electrostatics, energy and charge extraction), §4.6 (axisymmetric problems); C. R. Paul, *Analysis of
//! Multiconductor Transmission Lines*, 2nd ed., Wiley 2008, §3.2 (Maxwell capacitance matrix,
//! symmetry, diagonal dominance).

use jouleon_core::{Error, Result};

use crate::constants::EPSILON_0;
use crate::geometry::{MaterialId, RegionId};
use crate::mesh::Mesh;
use crate::observe::{unobserved, Tracker};
use crate::poisson::{assemble_stiffness, solve_dirichlet_tracked, DirichletSystem};
use crate::sparse::CgOptions;

/// Electrostatic problem on a planar mesh.
#[derive(Debug, Clone, Copy)]
pub struct ElectrostaticProblem<'a> {
    /// The mesh (planar model, coordinates in m).
    pub mesh: &'a Mesh,
    /// Relative permittivity ε_r (dimensionless, finite and > 0) per material of every
    /// dielectric triangle. Triangles of conductor and ground regions need no entry.
    pub eps_r: &'a [(MaterialId, f64)],
    /// Conductors in matrix order; each conductor is the union of its regions.
    pub conductors: &'a [Vec<RegionId>],
    /// Ground (0 V reference) regions; at least one is required.
    pub ground: &'a [RegionId],
}

/// Result of [`capacitance_matrix`].
#[derive(Debug, Clone, PartialEq)]
pub struct CapacitanceMatrix {
    /// Maxwell capacitance matrix C'_ij in F/m (per unit length of the planar model; in F for
    /// the whole body from [`axisymmetric_capacitance_matrix`]), conductor
    /// order as in [`ElectrostaticProblem::conductors`]. Symmetric (exactly, by construction)
    /// and C'_ii > 0. C'_ij ≤ 0 for i ≠ j and row sums ≥ 0 (row sum = partial capacitance to
    /// ground) hold for the exact field and, up to discretisation, for the FEM result (strictly
    /// only on meshes with a discrete maximum principle, e.g. Delaunay without obtuse angles
    /// opposite interface edges).
    pub c: Vec<Vec<f64>>,
    /// Stored energy per unit length W'_j = ½·φ_jᵀKφ_j for conductor j at 1 V, J/m (J for the
    /// whole body of an axisymmetric model). Cross-check: 2·W'_j equals C'_jj up to solver
    /// rounding.
    pub energy_j_per_m: Vec<f64>,
    /// Number of mesh vertices.
    pub vertices: usize,
    /// Number of mesh triangles.
    pub triangles: usize,
}

/// Computes the Maxwell capacitance matrix of `problem` (planar, F/m).
///
/// Errors ([`Error::InvalidParameter`]): no conductor or no ground region, a conductor or
/// ground region without triangles, two conductors (or a conductor and ground) that touch
/// (shared vertex), a dielectric material without ε_r, an ε_r that is not finite and > 0.
/// [`Error::SingularMatrix`] when a dielectric part touches no fixed region; errors of the
/// solver.
pub fn capacitance_matrix(problem: &ElectrostaticProblem<'_>) -> Result<CapacitanceMatrix> {
    capacitance_in(problem, false)
}

/// Computes the Maxwell capacitance matrix of `problem` as an axisymmetric model (mesh
/// x = r ≥ 0 in m, y = z in m; module docs): C_ij in F and the energies in J of the whole
/// body of revolution.
///
/// Errors: those of [`capacitance_matrix`], and [`Error::InvalidParameter`] for a mesh vertex
/// with r < 0 or not finite.
pub fn axisymmetric_capacitance_matrix(
    problem: &ElectrostaticProblem<'_>,
) -> Result<CapacitanceMatrix> {
    capacitance_in(problem, true)
}

#[allow(clippy::needless_range_loop)] // matrix index notation C[i][j]
fn capacitance_in(
    problem: &ElectrostaticProblem<'_>,
    axisymmetric: bool,
) -> Result<CapacitanceMatrix> {
    let mesh = problem.mesh;
    let n = mesh.vertices.len();
    let (k, owner, conductor_vertices) = setup(problem, axisymmetric)?;

    let fixed: Vec<usize> = (0..n).filter(|&v| owner[v].is_some()).collect();
    let b = vec![0.0; n];
    let nc = problem.conductors.len();
    let mut c = vec![vec![0.0; nc]; nc];
    let mut energy = Vec::with_capacity(nc);
    let options = CgOptions::default();
    let system = unobserved(1, |t| DirichletSystem::new(&k, &fixed, t))?;
    for j in 0..nc {
        let values: Vec<f64> = fixed
            .iter()
            .map(|&v| if owner[v] == Some(j) { 1.0 } else { 0.0 })
            .collect();
        let (phi, _) = unobserved(1, |t| system.solve(&b, &values, &options, t))?;
        let r = k.mul_vec(&phi)?;
        for (i, verts) in conductor_vertices.iter().enumerate() {
            c[i][j] = verts.iter().map(|&v| r[v]).sum();
        }
        energy.push(0.5 * dot(&phi, &r));
    }
    // The residual method is symmetric in exact arithmetic; average away the solver rounding.
    symmetrize(&mut c);
    Ok(CapacitanceMatrix {
        c,
        energy_j_per_m: energy,
        vertices: n,
        triangles: mesh.triangles.len(),
    })
}

type Setup = (
    crate::sparse::CsrMatrix,
    Vec<Option<usize>>,
    Vec<Vec<usize>>,
);

/// Owner tag of a ground vertex in [`setup`].
const GROUND: usize = usize::MAX;

/// Checks `problem` and assembles the stiffness matrix (with the weight 2π·r̄ per triangle
/// when `axisymmetric`, module docs); returns it, the owner of every vertex
/// (None = free, Some(k) = conductor k, Some([`GROUND`]) = ground) and the vertices of every
/// conductor.
fn setup(problem: &ElectrostaticProblem<'_>, axisymmetric: bool) -> Result<Setup> {
    let mesh = problem.mesh;
    if axisymmetric {
        if let Some(p) = mesh
            .vertices
            .iter()
            .find(|p| !(p.x >= 0.0 && p.x.is_finite()))
        {
            return Err(Error::InvalidParameter(format!(
                "axisymmetric mesh has a vertex with r = {} m (needs r >= 0)",
                p.x
            )));
        }
    }
    if problem.conductors.is_empty() {
        return Err(Error::InvalidParameter(
            "electrostatics needs at least one conductor".into(),
        ));
    }
    if problem.ground.is_empty() {
        return Err(Error::InvalidParameter(
            "electrostatics needs at least one ground region (0 V reference)".into(),
        ));
    }
    let n = mesh.vertices.len();
    let mut owner: Vec<Option<usize>> = vec![None; n];
    let mut fixed_regions: Vec<RegionId> = problem.ground.to_vec();
    let mut claim = |ids: &[RegionId], tag: usize, what: &str| -> Result<Vec<usize>> {
        let verts = mesh.region_vertices(ids);
        if verts.is_empty() {
            return Err(Error::InvalidParameter(format!(
                "{what} has no triangles in the mesh (regions {:?})",
                ids.iter().map(|r| r.0).collect::<Vec<_>>()
            )));
        }
        for &v in &verts {
            match owner[v] {
                None => owner[v] = Some(tag),
                Some(t) if t == tag => {}
                Some(_) => {
                    let p = mesh.vertices[v];
                    return Err(Error::InvalidParameter(format!(
                        "{what} touches another conductor or ground at ({}, {}) m; \
                         separate them by a dielectric",
                        p.x, p.y
                    )));
                }
            }
        }
        Ok(verts)
    };
    claim(problem.ground, GROUND, "ground")?;
    let mut conductor_vertices = Vec::with_capacity(problem.conductors.len());
    for (k, c) in problem.conductors.iter().enumerate() {
        conductor_vertices.push(claim(c, k, &format!("conductor {k}"))?);
        fixed_regions.extend_from_slice(c);
    }

    // ε per triangle; conductor triangles get ε0 (their vertices are all at one potential, so
    // the element contributes nothing).
    let mut coeff = Vec::with_capacity(mesh.triangles.len());
    for (t, (&r, &m)) in mesh
        .triangle_regions
        .iter()
        .zip(&mesh.triangle_materials)
        .enumerate()
    {
        if fixed_regions.contains(&r) {
            coeff.push(EPSILON_0);
            continue;
        }
        let eps_r = problem
            .eps_r
            .iter()
            .find(|(id, _)| *id == m)
            .map(|&(_, e)| e)
            .ok_or_else(|| {
                Error::InvalidParameter(format!(
                    "no eps_r for material {} (triangle {t}, region {})",
                    m.0, r.0
                ))
            })?;
        if !(eps_r > 0.0 && eps_r.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "eps_r of material {} must be finite and > 0, got {eps_r}",
                m.0
            )));
        }
        coeff.push(EPSILON_0 * eps_r);
    }
    if axisymmetric {
        // ∫ε·∇λ_i·∇λ_j·2πr dA = 2π·r̄·(planar element matrix), r̄ the centroid radius.
        for (c, tri) in coeff.iter_mut().zip(&mesh.triangles) {
            let r_bar = tri.iter().map(|&v| mesh.vertices[v].x).sum::<f64>() / 3.0;
            *c *= 2.0 * std::f64::consts::PI * r_bar;
        }
    }
    let k = assemble_stiffness(mesh, &coeff)?;
    Ok((k, owner, conductor_vertices))
}

/// Potential φ per mesh vertex in V with conductor i at `voltages[i]` (V, one finite value
/// per conductor of `problem`) and ground at 0 V. E = −∇φ; field maps via
/// [`crate::field_map::electrostatic_field_map`].
///
/// Errors ([`Error::InvalidParameter`]): `voltages` not one finite value per conductor, the
/// errors of [`capacitance_matrix`].
pub fn potential(problem: &ElectrostaticProblem<'_>, voltages: &[f64]) -> Result<Vec<f64>> {
    unobserved(1, |t| potential_in(problem, voltages, false, t))
}

/// [`potential`] of the axisymmetric model (mesh x = r, y = z; module docs). E = −∇φ with
/// E_r = −∂φ/∂r, E_z = −∂φ/∂z.
///
/// Errors: those of [`potential`] and of [`axisymmetric_capacitance_matrix`].
pub fn axisymmetric_potential(
    problem: &ElectrostaticProblem<'_>,
    voltages: &[f64],
) -> Result<Vec<f64>> {
    unobserved(1, |t| potential_in(problem, voltages, true, t))
}

/// As [`potential`], reporting the CG iterations to `tracker`.
pub(crate) fn potential_tracked(
    problem: &ElectrostaticProblem<'_>,
    voltages: &[f64],
    tracker: &mut Tracker<'_>,
) -> Result<Vec<f64>> {
    potential_in(problem, voltages, false, tracker)
}

fn potential_in(
    problem: &ElectrostaticProblem<'_>,
    voltages: &[f64],
    axisymmetric: bool,
    tracker: &mut Tracker<'_>,
) -> Result<Vec<f64>> {
    if voltages.len() != problem.conductors.len() || voltages.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "need one finite voltage in V per conductor ({} conductors), got {voltages:?}",
            problem.conductors.len()
        )));
    }
    let (k, owner, _) = setup(problem, axisymmetric)?;
    let n = problem.mesh.vertices.len();
    let fixed: Vec<usize> = (0..n).filter(|&v| owner[v].is_some()).collect();
    let values: Vec<f64> = fixed
        .iter()
        .map(|&v| match owner[v] {
            Some(c) if c != GROUND => voltages[c],
            _ => 0.0,
        })
        .collect();
    solve_dirichlet_tracked(
        &k,
        &vec![0.0; n],
        &fixed,
        &values,
        &CgOptions::default(),
        tracker,
    )
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[allow(clippy::needless_range_loop)]
pub(crate) fn symmetrize(m: &mut [Vec<f64>]) {
    let n = m.len();
    for i in 0..n {
        for j in i + 1..n {
            let s = 0.5 * (m[i][j] + m[j][i]);
            m[i][j] = s;
            m[j][i] = s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Geometry, ModelKind, Polygon, Region};
    use crate::mesh::{mesh_geometry, MeshOptions};

    /// Dielectric square 0..w × 0..d between a ground plate below and a conductor plate above.
    fn plate_mesh(eps_regions: usize) -> Mesh {
        let (w, d, t) = (0.01, 0.001, 0.0002);
        let mut regions = vec![
            Region::new(
                RegionId(0),
                MaterialId(0),
                Polygon::rectangle(0.0, -t, w, 0.0).unwrap(),
            ),
            Region::new(
                RegionId(1),
                MaterialId(0),
                Polygon::rectangle(0.0, d, w, d + t).unwrap(),
            ),
        ];
        let dy = d / eps_regions as f64;
        for k in 0..eps_regions {
            regions.push(Region::new(
                RegionId(2 + k as u32),
                MaterialId(1 + k as u32),
                Polygon::rectangle(0.0, k as f64 * dy, w, (k + 1) as f64 * dy).unwrap(),
            ));
        }
        let g = Geometry::new(ModelKind::Planar { length_z: 1.0 }, regions).unwrap();
        mesh_geometry(
            &g,
            &MeshOptions {
                max_area: Some(2e-8),
                ..MeshOptions::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn parallel_plate_is_exact_and_energy_matches_charge() {
        // C' = ε0·ε_r·w/d with Neumann sides; P1 reproduces the linear potential exactly.
        let mesh = plate_mesh(1);
        let p = ElectrostaticProblem {
            mesh: &mesh,
            eps_r: &[(MaterialId(1), 4.4)],
            conductors: &[vec![RegionId(1)]],
            ground: &[RegionId(0)],
        };
        let r = capacitance_matrix(&p).unwrap();
        let exact = EPSILON_0 * 4.4 * 0.01 / 0.001;
        assert!((r.c[0][0] / exact - 1.0).abs() < 1e-9, "{}", r.c[0][0]);
        assert!((2.0 * r.energy_j_per_m[0] / r.c[0][0] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn layered_plate_is_series_capacitance() {
        // Two layers of equal thickness d/2: 1/C' = (d/2)/(ε1 w) + (d/2)/(ε2 w).
        let mesh = plate_mesh(2);
        let p = ElectrostaticProblem {
            mesh: &mesh,
            eps_r: &[(MaterialId(1), 2.0), (MaterialId(2), 8.0)],
            conductors: &[vec![RegionId(1)]],
            ground: &[RegionId(0)],
        };
        let r = capacitance_matrix(&p).unwrap();
        let (w, h) = (0.01, 0.0005);
        let exact = 1.0 / (h / (EPSILON_0 * 2.0 * w) + h / (EPSILON_0 * 8.0 * w));
        assert!((r.c[0][0] / exact - 1.0).abs() < 1e-9, "{}", r.c[0][0]);
    }

    #[test]
    fn rejects_bad_problems() {
        let mesh = plate_mesh(1);
        let base = ElectrostaticProblem {
            mesh: &mesh,
            eps_r: &[(MaterialId(1), 4.4)],
            conductors: &[vec![RegionId(1)]],
            ground: &[RegionId(0)],
        };
        // Missing ε_r.
        let p = ElectrostaticProblem { eps_r: &[], ..base };
        assert!(capacitance_matrix(&p).is_err());
        // Bad ε_r.
        let p = ElectrostaticProblem {
            eps_r: &[(MaterialId(1), -1.0)],
            ..base
        };
        assert!(capacitance_matrix(&p).is_err());
        // No ground.
        let p = ElectrostaticProblem {
            ground: &[],
            ..base
        };
        assert!(capacitance_matrix(&p).is_err());
        // Conductor = ground region (touching).
        let p = ElectrostaticProblem {
            conductors: &[vec![RegionId(0)]],
            ..base
        };
        assert!(capacitance_matrix(&p).is_err());
        // Unknown region.
        let p = ElectrostaticProblem {
            conductors: &[vec![RegionId(99)]],
            ..base
        };
        assert!(capacitance_matrix(&p).is_err());
    }
}
