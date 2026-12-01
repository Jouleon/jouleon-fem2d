//! Transient (F5, planar) templates for the reference cases of [`crate::transient`]: a
//! stranded coax loop (closed-form inductance) and a solid round wire with a coaxial return
//! (closed-form impedance Z'(ω) in sinusoidal steady state).

use jouleon_core::Result;

use super::{eddy::round_wire, inductance::coax_inductance, positive};
use crate::eddy::DirichletBoundary;
use crate::geometry::{Geometry, MaterialId, Point2};
use crate::magnetostatics::CoilPart;
use crate::mesh::{mesh_geometry, Mesh, MeshOptions};
use crate::transient::{TransientProblem, Winding};

/// A ready-to-run transient model (planar).
#[derive(Debug, Clone, PartialEq)]
pub struct TransientModel {
    /// Geometry (planar).
    pub geometry: Geometry,
    /// μ_r (dimensionless) per material.
    pub mu_r: Vec<(MaterialId, f64)>,
    /// σ in S/m per conducting material.
    pub sigma: Vec<(MaterialId, f64)>,
    /// Windings (ports) in port order.
    pub windings: Vec<Winding>,
    /// Boundary with A = 0.
    pub dirichlet: DirichletBoundary,
    /// Mesh options of the template at the requested fineness.
    pub mesh_options: MeshOptions,
    /// Physical circles as (centre in m, radius in m), kept exact under refinement
    /// ([`super::refine_uniform_on_circles`]).
    pub circles: Vec<(Point2, f64)>,
    /// Model depth l_z in m.
    pub length_z: f64,
}

impl TransientModel {
    /// The template mesh after `refinements` uniform refinements on the true circles
    /// ([`super::refine_uniform_on_circles`]; 0 = the template mesh).
    ///
    /// Errors: meshing errors and those of [`super::refine_uniform_on_circles`].
    pub fn mesh(&self, refinements: u32) -> Result<Mesh> {
        let mesh = mesh_geometry(&self.geometry, &self.mesh_options)?;
        super::refine_uniform_on_circles(&mesh, &self.circles, refinements)
    }

    /// The transient problem of this model on `mesh` (a mesh of [`TransientModel::mesh`]).
    pub fn problem<'a>(&'a self, mesh: &'a Mesh) -> TransientProblem<'a> {
        TransientProblem {
            mesh,
            mu_r: &self.mu_r,
            sigma: &self.sigma,
            windings: &self.windings,
            dirichlet: &self.dirichlet,
            length_z: self.length_z,
        }
    }
}

/// Stranded coax loop: inner conductor r < `r_inner` (+N turns) and return conductor
/// `r_outer_inner` … `r_outer_outer` (−N turns), radii in m, both stranded with `turns` N
/// (finite, > 0) and uniform current density, one winding with DC resistance `r_dc` (Ω,
/// finite, ≥ 0), model depth `length_z` (m, finite, > 0), μ_r = 1 everywhere, A = 0 on the
/// outer surface; mesh `fineness` (dimensionless, (0, 16]) as for
/// [`super::coax_inductance`].
///
/// Closed form (no eddy currents, uniform J): L = N²·l_z·L' with
/// L' = μ0/(8π) + μ0/(2π)·ln(b/a) + μ0/(2π)·[c⁴·ln(c/b)/(c² − b²)² − (3c² − b²)/(4(c² − b²))]
/// (a = r_inner, b = r_outer_inner, c = r_outer_outer), so a voltage step V on the winding in
/// series with R gives i(t) = V/(R + R_s)·(1 − e^(−t/τ)), τ = L/(R + R_s).
///
/// Errors ([`jouleon_core::Error::InvalidParameter`]): radii not strictly increasing, N,
/// r_dc, length_z or fineness out of range.
pub fn stranded_coax_loop(
    r_inner: f64,
    r_outer_inner: f64,
    r_outer_outer: f64,
    turns: f64,
    r_dc: f64,
    length_z: f64,
    fineness: f64,
) -> Result<TransientModel> {
    positive(turns, "turns")?;
    positive(length_z, "length_z in m")?;
    if !(r_dc >= 0.0 && r_dc.is_finite()) {
        return Err(jouleon_core::Error::InvalidParameter(format!(
            "r_dc must be finite and >= 0 Ω, got {r_dc}"
        )));
    }
    let m = coax_inductance(r_inner, r_outer_inner, r_outer_outer, 1.0, 1.0, fineness)?;
    let stranded = m
        .coils
        .iter()
        .flat_map(|c| c.parts.iter())
        .map(|p| CoilPart {
            regions: p.regions.clone(),
            turns,
            positive: p.positive,
        })
        .collect();
    Ok(TransientModel {
        geometry: m.geometry,
        mu_r: m.mu_r,
        sigma: Vec::new(),
        windings: vec![Winding {
            solid: Vec::new(),
            stranded,
            r_dc,
            r_lead: 0.0,
        }],
        dirichlet: DirichletBoundary::Regions(m.dirichlet),
        mesh_options: m.mesh_options,
        circles: m.circles,
        length_z,
    })
}

/// Solid round wire of radius `radius` (m) with a coaxial return at `r_return` (m, A = 0
/// there), conductivity `sigma` (S/m), relative permeability `mu_r`, model depth `length_z`
/// (m, finite, > 0): the geometry and skin-depth graded mesh of [`super::round_wire`] at the
/// design frequency `f_mesh` (Hz, finite, ≥ 0; the mesh resolves δ(f_mesh)), mesh `fineness`
/// (dimensionless, (0, 16]). One winding (the wire, +z) with r_dc = 0 (its resistance comes
/// from the field).
///
/// Closed form in sinusoidal steady state at ω (Lammeraner & Štafl ch. 4; round-wire-skin
/// case): with k = (1 − j)/δ, Z' = k·J0(k·a)/(2π·a·σ·J1(k·a)) + jω·μ0/(2π)·ln(b/a), and
/// v = l_z·Z'·i.
///
/// Errors ([`jouleon_core::Error::InvalidParameter`]): not 0 < radius < r_return, σ, μ_r,
/// f_mesh, length_z or fineness out of range.
pub fn solid_round_wire(
    radius: f64,
    r_return: f64,
    sigma: f64,
    mu_r: f64,
    f_mesh: f64,
    length_z: f64,
    fineness: f64,
) -> Result<TransientModel> {
    positive(length_z, "length_z in m")?;
    let d = round_wire(radius, r_return, sigma, mu_r, fineness)?.discretize(f_mesh)?;
    Ok(TransientModel {
        geometry: d.geometry,
        mu_r: d.mu_r,
        sigma: d.sigma,
        windings: vec![Winding {
            solid: d.conductors,
            stranded: Vec::new(),
            r_dc: 0.0,
            r_lead: 0.0,
        }],
        dirichlet: d.dirichlet,
        mesh_options: d.mesh_options,
        circles: d.circles.iter().map(|&(c, r, _)| (c, r)).collect(),
        length_z,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn templates_check_their_inputs() {
        assert!(stranded_coax_loop(1e-3, 3e-3, 4e-3, 10.0, 0.5, 1.0, 1.0).is_ok());
        assert!(stranded_coax_loop(1e-3, 3e-3, 4e-3, 0.0, 0.5, 1.0, 1.0).is_err());
        assert!(stranded_coax_loop(1e-3, 3e-3, 4e-3, 10.0, -1.0, 1.0, 1.0).is_err());
        assert!(stranded_coax_loop(3e-3, 1e-3, 4e-3, 10.0, 0.5, 1.0, 1.0).is_err());
        assert!(solid_round_wire(1e-3, 1e-2, 5.8e7, 1.0, 1e4, 1.0, 1.0).is_ok());
        assert!(solid_round_wire(1e-3, 1e-2, 5.8e7, 1.0, -1.0, 1.0, 1.0).is_err());
        assert!(solid_round_wire(1e-3, 1e-2, 5.8e7, 1.0, 1e4, 0.0, 1.0).is_err());
    }
}
