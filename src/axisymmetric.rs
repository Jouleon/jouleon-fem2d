//! Axisymmetric magnetostatics (formulation F2 on the r–z plane, linear materials) with
//! current-driven coils and the inductance matrix.
//!
//! **Formulation** (v2.9.0). Unknown: the flux function ψ = r·A_φ (Wb/rad; 2π·ψ(r, z) is the
//! flux through the circle of radius r at height z), discretised with P1 elements on the
//! triangles mapped to the (s = r², z) plane (J. B. M. Melissen, J. Simkin, "A new coordinate
//! transform for the finite element solution of axisymmetric problems in magnetostatics",
//! IEEE Trans. Magn. 26(2), 1990, doi 10.1109/20.106336). With B_z = (1/r)·∂ψ/∂r = 2·∂_sψ,
//! B_r = −(1/r)·∂ψ/∂z and dV = 2π·r dr dz = π ds dz, the energy is
//!
//! W = ½·∫ ν·(4·(∂_sψ)² + (∂_zψ)²/s)·π ds dz (J), ν = 1/(μ0·μ_r),
//!
//! so per triangle (area Â in the (s, z) plane, constant gradients (gs_i, gz_i) of λ_i)
//! K_ij = π·ν·Â·(4·gs_i·gs_j + m·gz_i·gz_j) with m = ω0/Â, ω0 = ∫ 1/s ds dz by the degree-4
//! rule [`TRI_QUAD_DEG4`] (interior points only, so s > 0 at every point). A uniform field
//! (ψ = B·s/2) and a field-free region (ψ = const) are represented exactly. The former
//! unknown A_φ (until v2.8.0) could not represent A = c/r and locked next to high-μ_r cores
//! (an infinite solenoid with a μ_r = 1000 core: −44 % at h = 1 mm); the slanted triangle edges
//! are straight in (s, z), i.e. slightly curved in (r, z), an O(h²) change of the geometry.
//! Every element is stored as a pseudo P1 element (area π·Â, gradients [2·gs_i, √m·gz_i]),
//! whose gradient of ψ is (B_z, B̄_r) with |·|² the energy mean of |B|² over the element.
//!
//! **Axis.** ψ = 0 on r = 0. On a triangle with an edge on the axis ∫ 1/s diverges, but the
//! free vertex has λ = s/s_v, so its gz = 0 and the divergent term never multiplies a free
//! value.
//!
//! **Coils.** As in [`crate::magnetostatics`]: a coil is a set of parts in series; part k has
//! area S_k (m², the meshed r–z cross-section), N_k turns and the direction d_k = ±1 (+φ or
//! −φ), uniform current density J_φ = d_k·N_k·I/S_k (stranded, fill factor 1). The flux
//! linkage is the turn average of the loop flux 2π·ψ:
//! Ψ_i = Σ_k d_k·N_k/S_k·∫_{S_k} 2π·ψ dr dz = Σ_k d_k·N_k/S_k·π·∫ ψ/√s ds dz = g_iᵀ·ψ, with the
//! load vector g_i of coil i at I_i = 1 A (quadrature as above; S_k = ∫ ds dz/(2√s)), so
//! L_ij = g_iᵀ·K⁻¹·g_j (H, whole body of revolution) and L_ii = 2·W_i/I².
//!
//! References: J. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley 2014,
//! §4.6 (axisymmetric problems); P. P. Silvester, R. L. Ferrari, *Finite Elements for
//! Electrical Engineers*, 3rd ed., Cambridge 1996, §4.5 (axisymmetric vector potential).

use jouleon_core::{Error, Result};

use crate::constants::MU_0;
use crate::electrostatics::{dot, symmetrize};
use std::f64::consts::PI;

use crate::fe::{barycentric_point, P1Element, TRI_QUAD_DEG4};
use crate::field_map::{FieldMap, FieldMaps, FieldQuantity, NodalField};
use crate::geometry::{MaterialId, Point2, RegionId};
use crate::magnetostatics::{check_part, material_value, Coil};
use crate::mesh::Mesh;
use crate::observe::unobserved;
use crate::poisson::{solve_dirichlet, DirichletSystem};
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

/// Element data of the ψ = r·A_φ formulation (module docs) for one mesh triangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PsiElement {
    /// Pseudo P1 element: area π·Â (m³, the element volume ∫dV) and gradients
    /// [2·∂_sλ_i, √m·∂_zλ_i] (1/m²), so that `stiffness(ν)`, `gradient(ψ)` (= (B_z, B̄_r) in
    /// T, |·| = B̄) and the B-H element tangent of [`crate::nonlinear`] apply unchanged.
    pub pseudo: P1Element,
    /// Area Â of the triangle in the (s = r², z) plane, m³.
    pub area_hat: f64,
    /// ω0 = ∫ 1/s ds dz (m), quadrature.
    pub omega0: f64,
    /// ω_i = ∫ λ_i/s ds dz (m), quadrature.
    pub omega: [f64; 3],
    /// ω_ij = ∫ λ_iλ_j/s ds dz (m), quadrature.
    pub omega2: [[f64; 3]; 3],
    /// Load of a uniform J_φ = 1 A/m²: ∫ J·(λ_i/r)·dV = π·∫ λ_i/√s ds dz (m²), quadrature.
    pub load: [f64; 3],
    /// r–z area ∫ dr dz = ∫ ds dz/(2√s) of the (s, z) triangle, m², quadrature.
    pub area_rz: f64,
}

impl PsiElement {
    /// Element `t` of the r–z mesh `mesh` (x = r ≥ 0, y = z).
    ///
    /// Errors ([`Error::InvalidParameter`]): a degenerate triangle in the (s, z) plane.
    pub(crate) fn of(mesh: &Mesh, t: usize) -> Result<Self> {
        let tri = mesh.triangles[t];
        let p = tri.map(|i| {
            let v = mesh.vertices[i];
            Point2::new(v.x * v.x, v.y)
        });
        let e = P1Element::new(p)?;
        let a = e.area;
        let mut omega0 = 0.0;
        let mut omega = [0.0; 3];
        let mut omega2 = [[0.0; 3]; 3];
        let mut load = [0.0; 3];
        let mut area_rz = 0.0;
        for (l, w) in TRI_QUAD_DEG4 {
            let s = barycentric_point(p, l).x;
            let inv_s = w * a / s;
            let inv_sqrt = w * a / s.sqrt();
            omega0 += inv_s;
            area_rz += 0.5 * inv_sqrt;
            for i in 0..3 {
                omega[i] += inv_s * l[i];
                load[i] += PI * inv_sqrt * l[i];
                for j in 0..3 {
                    omega2[i][j] += inv_s * l[i] * l[j];
                }
            }
        }
        // A triangle with an edge on the axis: s = s_v·λ_v with the free vertex v, and
        // 1/√s is singular along a whole edge, which the rule above under-integrates by 18 %
        // (first-order error of the coil area and load of a winding that touches the axis).
        // Exact moments over the reference simplex (∫ f dA = 2Â·∫∫ f dλ):
        // ∫ 1/√s = (8/3)·Â/√s_v, ∫ λ_v/√s = (8/15)·Â/√s_v and (16/15)·Â/√s_v for each axis
        // vertex. The 1/s moments that multiply the free value (ω_v = Â/s_v, ω_vv = Â/(3s_v))
        // are polynomials there and exact in the rule; the divergent ω0 only meets the fixed
        // axis values (ψ = 0) or solid conductors, which may not touch the axis.
        let on_axis: Vec<usize> = (0..3).filter(|&i| p[i].x == 0.0).collect();
        if on_axis.len() == 2 {
            let v = (0..3).find(|i| !on_axis.contains(i)).unwrap_or(0);
            let r = a / p[v].x.sqrt();
            area_rz = 0.5 * 8.0 / 3.0 * r;
            for (i, l) in load.iter_mut().enumerate() {
                *l = PI * if i == v { 8.0 / 15.0 } else { 16.0 / 15.0 } * r;
            }
        }
        let m = omega0 / a;
        let grads = e.grads.map(|g| [2.0 * g[0], m.sqrt() * g[1]]);
        Ok(Self {
            pseudo: P1Element {
                area: PI * a,
                grads,
            },
            area_hat: a,
            omega0,
            omega,
            omega2,
            load,
            area_rz,
        })
    }
}

/// [`PsiElement`] of every triangle of `mesh`, after checking that no vertex has r < 0.
///
/// Errors ([`Error::InvalidParameter`]): a vertex with r < 0 or not finite, a degenerate
/// triangle.
pub(crate) fn psi_elements(mesh: &Mesh) -> Result<Vec<PsiElement>> {
    if let Some(p) = mesh.vertices.iter().find(|p| p.x < 0.0 || !p.x.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "axisymmetric mesh has a vertex with r = {} m < 0",
            p.x
        )));
    }
    (0..mesh.triangles.len())
        .map(|t| PsiElement::of(mesh, t))
        .collect()
}

/// Assembles the axisymmetric stiffness matrix K of ψ (unit 1/H, see the module docs) for
/// the reluctivity ν (m/H, finite and > 0) per triangle.
pub(crate) fn assemble_axisymmetric(
    mesh: &Mesh,
    elements: &[PsiElement],
    nu: &[f64],
) -> Result<CsrMatrix> {
    let mut triplets = Vec::with_capacity(9 * mesh.triangles.len());
    for (t, tri) in mesh.triangles.iter().enumerate() {
        let ke = elements[t].pseudo.stiffness(nu[t]);
        for i in 0..3 {
            for j in 0..3 {
                triplets.push((tri[i], tri[j], ke[i][j]));
            }
        }
    }
    CsrMatrix::from_triplets(mesh.vertices.len(), triplets)
}

/// Meshed r–z area of `regions` (m², the quadrature of [`PsiElement::area_rz`]).
pub(crate) fn region_area_rz(mesh: &Mesh, elements: &[PsiElement], regions: &[RegionId]) -> f64 {
    (0..mesh.triangles.len())
        .filter(|&t| regions.contains(&mesh.triangle_regions[t]))
        .map(|t| elements[t].area_rz)
        .sum()
}

/// Load vector of `coil` at I = 1 A: g_v = Σ_k d_k·N_k/S_k·π·∫ λ_v/√s ds dz (m), with the
/// r–z area S_k of [`region_area_rz`]; Ψ = gᵀψ is the coil's flux linkage in Wb. Also
/// returns the part areas in m².
pub(crate) fn coil_load(
    mesh: &Mesh,
    elements: &[PsiElement],
    coil: &Coil,
    ci: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if coil.parts.is_empty() {
        return Err(Error::InvalidParameter(format!("coil {ci} has no parts")));
    }
    let mut g = vec![0.0; mesh.vertices.len()];
    let mut areas = Vec::with_capacity(coil.parts.len());
    for (k, part) in coil.parts.iter().enumerate() {
        check_part(mesh, part, ci, k)?;
        let s = region_area_rz(mesh, elements, &part.regions);
        areas.push(s);
        let j = if part.positive { 1.0 } else { -1.0 } * part.turns / s;
        for (t, tri) in mesh.triangles.iter().enumerate() {
            if part.regions.contains(&mesh.triangle_regions[t]) {
                for (i, &v) in tri.iter().enumerate() {
                    g[v] += j * elements[t].load[i];
                }
            }
        }
    }
    Ok((g, areas))
}

/// Vertices with ψ = 0: the axis r = 0 and the domain-boundary vertices of the `dirichlet`
/// regions (sorted, unique).
pub(crate) fn axis_and_dirichlet(mesh: &Mesh, dirichlet: &[RegionId]) -> Vec<usize> {
    let mut fixed = mesh.region_boundary_vertices(dirichlet);
    fixed.extend(
        mesh.vertices
            .iter()
            .enumerate()
            .filter(|(_, p)| p.x == 0.0)
            .map(|(i, _)| i),
    );
    fixed.sort_unstable();
    fixed.dedup();
    fixed
}

/// Checked data of an axisymmetric magnetostatic problem: elements, reluctivity per
/// triangle, stiffness matrix, fixed vertices and coil loads.
struct Prepared {
    k: CsrMatrix,
    fixed: Vec<usize>,
    loads: Vec<Vec<f64>>,
    part_areas: Vec<Vec<f64>>,
}

fn prepare(problem: &AxisymmetricProblem<'_>) -> Result<Prepared> {
    let mesh = problem.mesh;
    let elements = psi_elements(mesh)?;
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
    let k = assemble_axisymmetric(mesh, &elements, &nu)?;
    let fixed = axis_and_dirichlet(mesh, problem.dirichlet);
    if fixed.is_empty() {
        return Err(Error::InvalidParameter(
            "no vertex with A_phi = 0 (neither on the axis nor on the Dirichlet boundary)".into(),
        ));
    }
    let nc = problem.coils.len();
    let mut loads = Vec::with_capacity(nc);
    let mut part_areas = Vec::with_capacity(nc);
    for (ci, coil) in problem.coils.iter().enumerate() {
        let (g, a) = coil_load(mesh, &elements, coil, ci)?;
        loads.push(g);
        part_areas.push(a);
    }
    Ok(Prepared {
        k,
        fixed,
        loads,
        part_areas,
    })
}

/// Computes the inductance matrix (H) of an axisymmetric problem.
///
/// Errors ([`Error::InvalidParameter`]): a vertex with r < 0, no coil, a coil without parts, a
/// part without triangles or with turns not finite and > 0, two parts sharing a region, a
/// material without μ_r or with μ_r not finite and > 0, no vertex on the axis or the
/// Dirichlet boundary. Errors of the solver.
#[allow(clippy::needless_range_loop)]
pub fn axisymmetric_inductance_matrix(
    problem: &AxisymmetricProblem<'_>,
) -> Result<AxisymmetricInductance> {
    let mesh = problem.mesh;
    let p = prepare(problem)?;
    let zeros = vec![0.0; p.fixed.len()];
    let nc = problem.coils.len();
    let mut l = vec![vec![0.0; nc]; nc];
    let mut energy = Vec::with_capacity(nc);
    let options = CgOptions::default();
    let system = unobserved(1, |t| DirichletSystem::new(&p.k, &p.fixed, t))?;
    for j in 0..nc {
        let (psi, _) = unobserved(1, |t| system.solve(&p.loads[j], &zeros, &options, t))?;
        for i in 0..nc {
            l[i][j] = dot(&p.loads[i], &psi);
        }
        energy.push(0.5 * p.k.energy(&psi)?);
    }
    symmetrize(&mut l);
    Ok(AxisymmetricInductance {
        l_h: l,
        energy_j: energy,
        part_areas_m2: p.part_areas,
        vertices: mesh.vertices.len(),
        triangles: mesh.triangles.len(),
    })
}

/// The flux function ψ = r·A_φ (Wb/rad, i.e. the flux through the circle of radius r at
/// height z is 2π·ψ in Wb) per mesh vertex for the coil currents `currents` (A, one per coil,
/// finite).
///
/// Errors: those of [`axisymmetric_inductance_matrix`], a wrong number of currents or a
/// non-finite current.
pub fn axisymmetric_flux_function(
    problem: &AxisymmetricProblem<'_>,
    currents: &[f64],
) -> Result<Vec<f64>> {
    if currents.len() != problem.coils.len() || currents.iter().any(|i| !i.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "need {} finite coil currents in A, got {currents:?}",
            problem.coils.len()
        )));
    }
    let p = prepare(problem)?;
    let mut b = vec![0.0; problem.mesh.vertices.len()];
    for (g, i) in p.loads.iter().zip(currents) {
        for (bv, gv) in b.iter_mut().zip(g) {
            *bv += i * gv;
        }
    }
    let zeros = vec![0.0; p.fixed.len()];
    solve_dirichlet(&p.k, &b, &p.fixed, &zeros, &CgOptions::default())
}

/// |B| per triangle in T of the flux function `psi` (per vertex, Wb/rad, from
/// [`axisymmetric_flux_function`]): the energy mean B̄ = √(4·(∂_sψ)² + m·(∂_zψ)²) of the
/// module docs, with B̄²/(2μ)·dV the exact element energy.
///
/// Errors ([`Error::InvalidParameter`]): `psi` not one value per vertex, a vertex with r < 0,
/// a degenerate triangle.
pub fn axisymmetric_flux_density(mesh: &Mesh, psi: &[f64]) -> Result<Vec<f64>> {
    if psi.len() != mesh.vertices.len() {
        return Err(Error::InvalidParameter(format!(
            "need one flux-function value per vertex ({}), got {}",
            mesh.vertices.len(),
            psi.len()
        )));
    }
    let elements = psi_elements(mesh)?;
    Ok(mesh
        .triangles
        .iter()
        .zip(&elements)
        .map(|(tri, e)| {
            let g = e.pseudo.gradient(tri.map(|v| psi[v]));
            g[0].hypot(g[1])
        })
        .collect())
}

/// Field maps of a flux function `psi` (per vertex, Wb/rad) on the r–z `mesh`: the per
/// triangle map of `quantity` ([`FieldQuantity::FluxDensity`]: B̄ of
/// [`axisymmetric_flux_density`] in T; [`FieldQuantity::MagneticFlux`]: the triangle mean of
/// Φ = 2π·ψ in Wb) and the nodal flux Φ = 2π·ψ (contours are flux lines).
/// `refinement_levels` as in [`FieldMap::new`].
///
/// Errors ([`Error::InvalidParameter`]): another quantity, the errors of
/// [`axisymmetric_flux_density`], [`FieldMap::new`] and [`NodalField::new`].
pub fn axisymmetric_field_maps(
    mesh: &Mesh,
    psi: &[f64],
    quantity: FieldQuantity,
    refinement_levels: u32,
) -> Result<FieldMaps> {
    let b = axisymmetric_flux_density(mesh, psi)?;
    let flux: Vec<f64> = psi.iter().map(|p| 2.0 * PI * p).collect();
    let values = match quantity {
        FieldQuantity::FluxDensity => b,
        FieldQuantity::MagneticFlux => mesh
            .triangles
            .iter()
            .map(|t| t.iter().map(|&v| flux[v]).sum::<f64>() / 3.0)
            .collect(),
        q => {
            return Err(Error::InvalidParameter(format!(
                "axisymmetric magnetics has no map of {q:?} (use FluxDensity or MagneticFlux)"
            )))
        }
    };
    Ok(FieldMaps {
        map: FieldMap::new(mesh, quantity, values, refinement_levels)?,
        nodal: NodalField::new(mesh, FieldQuantity::MagneticFlux, flux, refinement_levels)?,
    })
}

#[cfg(test)]
mod tests {
    //! The ψ formulation against closed forms of an infinitely long solenoid with a magnetic
    //! core (natural boundary on the top and bottom: B_r = 0, so the field is that of the
    //! infinite solenoid). Expected values are closed forms, never results of this code.

    use super::*;
    use crate::magnetostatics::CoilPart;
    use crate::mesh::Mesh;

    /// Structured r–z grid on [0, r_out] × [0, height] with vertical grid lines at `rs`
    /// (increasing, starting at 0) and `nz` cells in z; region of a cell from `region(r_mid)`.
    fn grid(rs: &[f64], height: f64, nz: usize, region: impl Fn(f64) -> u32) -> Mesh {
        let nr = rs.len();
        let mut vertices = Vec::new();
        for k in 0..=nz {
            for &r in rs {
                vertices.push(Point2::new(r, height * k as f64 / nz as f64));
            }
        }
        let mut triangles = Vec::new();
        let mut regions = Vec::new();
        for k in 0..nz {
            for i in 0..nr - 1 {
                let v00 = k * nr + i;
                let v10 = v00 + 1;
                let v01 = v00 + nr;
                let v11 = v01 + 1;
                let reg = region(0.5 * (rs[i] + rs[i + 1]));
                triangles.push([v00, v10, v11]);
                triangles.push([v00, v11, v01]);
                regions.push(reg);
                regions.push(reg);
            }
        }
        Mesh {
            vertices,
            triangles,
            triangle_regions: regions.iter().map(|&r| RegionId(r)).collect(),
            triangle_materials: regions.iter().map(|&r| MaterialId(r)).collect(),
            segment_edges: Vec::new(),
        }
    }

    fn lines(a: f64, b: f64, r_out: f64, h: f64) -> Vec<f64> {
        let mut rs = Vec::new();
        let mut push = |lo: f64, hi: f64, first: bool| {
            let n = ((hi - lo) / h).ceil().max(1.0) as usize;
            for i in usize::from(!first)..=n {
                rs.push(lo + (hi - lo) * i as f64 / n as f64);
            }
        };
        push(0.0, a, true);
        push(a, b, false);
        push(b, r_out, false);
        rs
    }

    /// L of an infinite solenoid per height H: core r < a (μ_r), winding a … b (N turns,
    /// uniform J), air outside: L = μ0·N²/H·[μ_r·π·a² + I1],
    /// I1 = 2π/(b − a)²·[b·((b³ − a³)/6 − a²(b − a)/2) − ((b⁴ − a⁴)/12 − a³(b − a)/3)].
    fn solenoid_l(a: f64, b: f64, height: f64, n: f64, mu_r: f64) -> f64 {
        let i1 = 2.0 * PI / (b - a).powi(2)
            * (b * ((b.powi(3) - a.powi(3)) / 6.0 - a * a * (b - a) / 2.0)
                - ((b.powi(4) - a.powi(4)) / 12.0 - a.powi(3) * (b - a) / 3.0));
        MU_0 * n * n / height * (mu_r * PI * a * a + i1)
    }

    fn solenoid(mu_r: f64, h: f64) -> (f64, f64) {
        let (a, b, height, n) = (5e-3, 7e-3, 4e-3, 10.0);
        let rs = lines(a, b, 12e-3, h);
        let nz = (height / h).ceil() as usize;
        let mesh = grid(&rs, height, nz, |r| {
            if r < a {
                0
            } else if r < b {
                1
            } else {
                2
            }
        });
        let coils = [Coil {
            parts: vec![CoilPart {
                regions: vec![RegionId(1)],
                turns: n,
                positive: true,
            }],
        }];
        let mu = [
            (MaterialId(0), mu_r),
            (MaterialId(1), 1.0),
            (MaterialId(2), 1.0),
        ];
        let l = axisymmetric_inductance_matrix(&AxisymmetricProblem {
            mesh: &mesh,
            mu_r: &mu,
            coils: &coils,
            dirichlet: &[],
        })
        .unwrap()
        .l_h[0][0];
        (l, solenoid_l(a, b, height, n, mu_r))
    }

    #[test]
    fn winding_on_the_axis_converges_at_second_order() {
        // Stranded winding 0 ≤ r ≤ b (touching the axis), air to 12 mm: L = μ0·N²/H·π·b²/6
        // (the closed form with a = 0). Triangles with an edge on the axis use the exact
        // 1/√s moments; with the quadrature alone the error was +3.0 % at h = 1 mm and only
        // first order (physics review v2.9.0).
        let (b, height, n) = (5e-3, 4e-3, 10.0);
        let err: Vec<f64> = [0.5e-3_f64, 0.25e-3]
            .iter()
            .map(|&h| {
                let all: Vec<f64> = (0..=(12e-3_f64 / h).round() as usize)
                    .map(|i| i as f64 * h)
                    .collect();
                let mesh = grid(&all, height, (height / h).ceil() as usize, |r| {
                    if r < b {
                        1
                    } else {
                        2
                    }
                });
                let coils = [Coil {
                    parts: vec![CoilPart {
                        regions: vec![RegionId(1)],
                        turns: n,
                        positive: true,
                    }],
                }];
                let mu = [(MaterialId(1), 1.0), (MaterialId(2), 1.0)];
                let l = axisymmetric_inductance_matrix(&AxisymmetricProblem {
                    mesh: &mesh,
                    mu_r: &mu,
                    coils: &coils,
                    dirichlet: &[],
                })
                .unwrap()
                .l_h[0][0];
                l / (MU_0 * n * n / height * PI * b * b / 6.0) - 1.0
            })
            .collect();
        // Measured −4.4e-3 and −9.8e-4 (order 2.2); before the exact moments +1.9 % at
        // h = 0.5 mm (order 0.6 between 1 and 0.5 mm).
        assert!(
            err[0].abs() < 6e-3 && err[1].abs() < 1.5e-3,
            "errors {err:?}"
        );
        let order = (err[0] / err[1]).log2();
        assert!((1.8..2.3).contains(&order), "order {order}, errors {err:?}");
    }

    #[test]
    fn solenoid_with_high_permeability_core_matches_closed_form() {
        // The A_φ formulation locked here (−44 % at h = 1 mm for μ_r = 1000); ψ = r·A_φ
        // represents both the uniform core field and the field-free outside exactly, so the
        // only error is the cubic ψ in the winding (O(h²), relatively small with a core).
        for mu_r in [1000.0, 1e4] {
            let (l, expected) = solenoid(mu_r, 1e-3);
            assert!(
                (l / expected - 1.0).abs() < 1e-4,
                "mu_r = {mu_r}: L = {l}, expected {expected}"
            );
        }
    }

    #[test]
    fn air_solenoid_converges_at_second_order() {
        // Without a core the winding term dominates: error ∝ h² (measured −3.8e-3 at
        // h = 0.5 mm with two cells across the winding at h = 1 mm).
        let e: Vec<f64> = [0.5e-3, 0.25e-3]
            .iter()
            .map(|&h| {
                let (l, expected) = solenoid(1.0, h);
                l / expected - 1.0
            })
            .collect();
        assert!(e[0].abs() < 5e-3 && e[1].abs() < 1.5e-3, "errors {e:?}");
        let order = (e[0] / e[1]).log2();
        assert!((1.8..2.2).contains(&order), "order {order}");
    }

    #[test]
    fn solenoid_flux_density_is_uniform_in_the_core() {
        // B_z = μ0·μ_r·N·I/H inside the core, 0 outside the winding.
        let (a, b, height, n, mu_r) = (5e-3, 7e-3, 4e-3, 10.0, 1000.0);
        let rs = lines(a, b, 12e-3, 0.5e-3);
        let mesh = grid(&rs, height, 8, |r| u32::from(r >= a) + u32::from(r >= b));
        let coils = [Coil {
            parts: vec![CoilPart {
                regions: vec![RegionId(1)],
                turns: n,
                positive: true,
            }],
        }];
        let mu = [
            (MaterialId(0), mu_r),
            (MaterialId(1), 1.0),
            (MaterialId(2), 1.0),
        ];
        let p = AxisymmetricProblem {
            mesh: &mesh,
            mu_r: &mu,
            coils: &coils,
            dirichlet: &[],
        };
        let psi = axisymmetric_flux_function(&p, &[2.0]).unwrap();
        let bmag = axisymmetric_flux_density(&mesh, &psi).unwrap();
        let b_core = MU_0 * mu_r * n * 2.0 / height;
        for (t, &bt) in bmag.iter().enumerate() {
            match mesh.triangle_regions[t].0 {
                0 => assert!((bt / b_core - 1.0).abs() < 1e-4, "core B = {bt}"),
                2 => assert!(bt < 1e-4 * b_core, "air B = {bt}"),
                _ => {}
            }
        }
        // Flux through the core: 2π·ψ(a) = B·π·a².
        let v = mesh
            .vertices
            .iter()
            .position(|p| (p.x - a).abs() < 1e-12)
            .unwrap();
        assert!((2.0 * PI * psi[v] / (b_core * PI * a * a) - 1.0).abs() < 1e-4);
        // The maps: |B| per triangle and the nodal flux Φ = 2π·ψ (flux lines).
        let maps = axisymmetric_field_maps(&mesh, &psi, FieldQuantity::FluxDensity, 0).unwrap();
        assert_eq!(maps.map.values, bmag);
        assert_eq!(maps.nodal.quantity, FieldQuantity::MagneticFlux);
        assert!((maps.nodal.values[v] / (b_core * PI * a * a) - 1.0).abs() < 1e-4);
        let flux = axisymmetric_field_maps(&mesh, &psi, FieldQuantity::MagneticFlux, 0).unwrap();
        assert_eq!(flux.map.unit, "Wb");
        assert!(axisymmetric_field_maps(&mesh, &psi, FieldQuantity::VectorPotential, 0).is_err());
    }
}
