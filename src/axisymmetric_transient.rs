//! Axisymmetric transient magnetodynamics (formulation F5 on the r–z plane, backward Euler)
//! with solid rings and stranded coils, current driven (V20-FEM-02): a convenience front end
//! of the axisymmetric field-circuit device [`crate::transient::FieldCircuitDevice::new_axisymmetric`]
//! (since v2.9.0, which also offers circuit coupling, closed rings and B-H curves).
//!
//! **Field equation** for the flux function ψ = r·A_φ (Wb/rad, see [`crate::axisymmetric`]):
//! ∇×(ν∇×A) = J_φ with, in a solid conductor k, J_φ = σ_k·(u_k/(2π·r) − ∂A_φ/∂t): u_k (V) is
//! the loop voltage applied around the ring (one unknown per conductor), so the DC current
//! density falls off as 1/r. A stranded part p of a winding has N_p turns spread uniformly
//! over its r–z area S_p (no eddy currents); its resistance is the winding's R_s. The
//! discrete quantities (stiffness, σ-mass, ring conductance G_k, loads) are those of the
//! module docs of [`crate::transient`] ("Axisymmetric models"); for a rectangular section
//! r_1 … r_2 of height b the ring conductance is G = σ·b·ln(r_2/r_1)/(2π) up to the
//! quadrature of 1/r.
//!
//! The port voltage of winding w (passive sign) is v_w = Σ_{k∈w} ±u_k + R_s,w·i_w + dψ_w/dt
//! with the stranded flux linkage ψ_w. For a slow current ramp i = k·t the response
//! approaches v = R_dc·i + L_dc·k, R_dc = 1/G for a single ring and L_dc its DC inductance.
//!
//! **Start.** The field starts de-energised (A = 0, i = 0 at t = 0). Only the listed
//! conductors conduct here (σ of [`AxiSolidConductor`]); for closed rings (conducting regions
//! in no winding) use the device directly.
//!
//! References: J. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley 2014,
//! §4.6 and ch. 9; P. Dular et al., IEEE Trans. Magn. 34(5), 1998 (circuit coupling of solid
//! and stranded conductors); F. W. Grover, *Inductance Calculations*, Dover 1946/2004, ch. 13
//! (single-turn circular loop).

use jouleon_core::{Error, Result};

use crate::eddy::{DirichletBoundary, EddyConductor};
use crate::geometry::{MaterialId, RegionId};
use crate::magnetostatics::CoilPart;
use crate::mesh::Mesh;
use crate::transient::{drive, AxiFieldProblem, FieldCircuitDevice, Winding};

/// A solid ring conductor (eddy currents) of an axisymmetric winding.
#[derive(Debug, Clone, PartialEq)]
pub struct AxiSolidConductor {
    /// Regions of the conductor's r–z cross-section (all at r > 0).
    pub regions: Vec<RegionId>,
    /// Conductivity σ in S/m (finite, > 0).
    pub sigma: f64,
    /// Current direction: `true` = +φ.
    pub positive: bool,
}

/// One winding (circuit port) of the axisymmetric model: solid rings and stranded parts in
/// series.
#[derive(Debug, Clone, PartialEq)]
pub struct AxiWinding {
    /// Solid rings (each carries the winding current along ±φ).
    pub solid: Vec<AxiSolidConductor>,
    /// Stranded parts (N turns each, uniform current density, no eddy currents).
    pub stranded: Vec<CoilPart>,
    /// DC resistance R_s of the stranded parts and leads in Ω (finite, ≥ 0).
    pub r_dc: f64,
    /// Part of `r_dc` outside the modelled winding (leads), Ω (0 ≤ r_lead ≤ r_dc): not heat
    /// in the stranded volume.
    pub r_lead: f64,
}

/// Axisymmetric transient problem.
#[derive(Debug, Clone, Copy)]
pub struct AxisymmetricTransientProblem<'a> {
    /// The mesh on the r–z half plane (x = r ≥ 0 in m, y = z in m).
    pub mesh: &'a Mesh,
    /// Relative permeability μ_r (dimensionless, finite and > 0) per material; every material
    /// of the mesh needs an entry.
    pub mu_r: &'a [(MaterialId, f64)],
    /// The windings (ports), at least one, each with at least one solid ring or stranded part.
    pub windings: &'a [AxiWinding],
    /// Regions whose domain-boundary edges carry A_φ = 0 (truncation boundary); the axis
    /// r = 0 is always A_φ = 0.
    pub dirichlet: &'a [RegionId],
}

/// Waveforms of [`run_axisymmetric_current_driven`], sampled at t_k = k·h.
#[derive(Debug, Clone, PartialEq)]
pub struct AxisymmetricTransientResult {
    /// Time points in s, starting at 0.
    pub times_s: Vec<f64>,
    /// `currents_a[w][k]`: current of winding w in A.
    pub currents_a: Vec<Vec<f64>>,
    /// `voltages_v[w][k]`: port voltage of winding w in V (0 at t = 0).
    pub voltages_v: Vec<Vec<f64>>,
    /// Ohmic loss in W of the step ending at t_k (rings ∫σ·E² dV plus Σ R_s·i²).
    pub p_ohm_w: Vec<f64>,
    /// Magnetic energy ½·ψᵀKψ in J at t_k.
    pub w_mag_j: Vec<f64>,
    /// Time-averaged loss density per triangle over the run, W/m³: rings the volume mean of
    /// σ·E², stranded parts (R_s − R_lead)·i²/V_w uniform over the stranded volume V_w of the
    /// winding; 0 elsewhere.
    pub loss_density_w_per_m3: Vec<f64>,
    /// A_φ per vertex at the last time point, Wb/m.
    pub a_wb_per_m: Vec<f64>,
}

/// Runs the current-driven transient: `currents[k][w]` (A, finite) of winding w at
/// t = (k + 1)·h (`h` in s, finite and > 0); the port voltages, losses and energies follow.
///
/// Errors ([`Error::InvalidParameter`]): a vertex with r < 0, no winding, a winding without
/// conductors, r_dc or r_lead out of range, a solid ring with σ not finite and > 0, without
/// triangles or touching the axis, a stranded part with bad turns or without triangles, a
/// region in two conductors, a material without valid μ_r, no Dirichlet vertex, h not finite
/// and > 0, no step or a step without one finite current per winding. Solver errors.
pub fn run_axisymmetric_current_driven(
    problem: &AxisymmetricTransientProblem<'_>,
    h: f64,
    currents: &[Vec<f64>],
) -> Result<AxisymmetricTransientResult> {
    let src = problem.mesh;
    if problem.windings.is_empty() {
        return Err(Error::InvalidParameter(
            "the axisymmetric transient needs at least one winding".into(),
        ));
    }
    // σ belongs to the conductor, not to the material: give every solid ring its own material
    // (with the μ_r of the material it replaces) so that only the listed rings conduct.
    let mut mesh = src.clone();
    let mut mu_r: Vec<(MaterialId, f64)> = problem.mu_r.to_vec();
    let mut sigma: Vec<(MaterialId, f64)> = Vec::new();
    let mut next = src
        .triangle_materials
        .iter()
        .chain(problem.mu_r.iter().map(|(m, _)| m))
        .map(|m| m.0)
        .max()
        .unwrap_or(0)
        + 1;
    let mut windings = Vec::with_capacity(problem.windings.len());
    for (wi, w) in problem.windings.iter().enumerate() {
        let mut solid = Vec::with_capacity(w.solid.len());
        for (k, c) in w.solid.iter().enumerate() {
            if !(c.sigma > 0.0 && c.sigma.is_finite()) {
                return Err(Error::InvalidParameter(format!(
                    "winding {wi} solid ring {k}: sigma must be finite and > 0 S/m, got {}",
                    c.sigma
                )));
            }
            for t in 0..mesh.triangles.len() {
                if c.regions.contains(&mesh.triangle_regions[t]) {
                    let old = src.triangle_materials[t];
                    let id = MaterialId(next);
                    if let Some(&(_, mu)) = problem.mu_r.iter().find(|(m, _)| *m == old) {
                        if !mu_r.iter().any(|(m, _)| *m == id) {
                            mu_r.push((id, mu));
                        }
                    }
                    mesh.triangle_materials[t] = id;
                }
            }
            sigma.push((MaterialId(next), c.sigma));
            next += 1;
            solid.push(EddyConductor {
                regions: c.regions.clone(),
                positive: c.positive,
            });
        }
        windings.push(Winding {
            solid,
            stranded: w.stranded.clone(),
            r_dc: w.r_dc,
            r_lead: w.r_lead,
        });
    }
    let dirichlet = DirichletBoundary::Regions(problem.dirichlet.to_vec());
    let mut dev = FieldCircuitDevice::new_axisymmetric(
        &AxiFieldProblem {
            mesh: &mesh,
            mu_r: &mu_r,
            sigma: &sigma,
            windings: &windings,
            dirichlet: if problem.dirichlet.is_empty() {
                None
            } else {
                Some(&dirichlet)
            },
        },
        &[],
        0.0,
    )?;
    let r = drive(&mut dev, h, currents)?;
    Ok(AxisymmetricTransientResult {
        times_s: r.times_s,
        currents_a: r.currents_a,
        voltages_v: r.voltages_v,
        p_ohm_w: r.p_ohm_w,
        w_mag_j: r.w_mag_j,
        loss_density_w_per_m3: r.loss_density_w_per_m3,
        a_wb_per_m: r.a_wb_per_m,
    })
}
