//! Transient magnetodynamics (formulation F5, planar, linear materials or B-H curves, backward
//! Euler) with
//! solid conductors, stranded windings and floating conductors, as a field-circuit device of
//! the `jouleon-core` MNA solver ([`jouleon_core::circuit::CompanionDevice`], V12-FEM-02).
//!
//! **Field equation** for the z-component of the magnetic vector potential A (Wb/m), planar:
//!
//! −∇·(ν∇A) + σ·∂A/∂t = σ·u_k in solid conductor k, −∇·(ν∇A) = J_s in stranded parts,
//! −∇·(ν∇A) = 0 elsewhere,
//!
//! with ν = 1/(μ0·μ_r), the applied field u_k = −∂V/∂z (V/m, one unknown per solid conductor,
//! constant over its cross-section) and the current density of a solid conductor
//! J = σ·(u_k − ∂A/∂t) (A/m²). Boundaries as in F3 ([`crate::eddy`]): A = 0 on the selected
//! boundary ([`DirichletBoundary`]), natural ∂A/∂n = 0 on every other boundary edge.
//!
//! **Windings.** A winding is one circuit port: a series loop of solid conductors (each
//! carrying ±i, `positive` = +z) and stranded parts. A stranded part p has N_p turns spread
//! uniformly over its meshed area S_p (fill factor 1, no eddy currents in the strands): the
//! uniform current density J_s = ±N_p·i/S_p. Its resistance is not computed from the mesh but
//! given as the winding's DC resistance R_s (Ω, also any lead resistance); stranded regions
//! are non-conducting in the field even if their material has a σ. Conducting regions
//! (σ > 0) that are in no winding are floating conductors: each region carries zero net
//! current and has its own u (as in F3).
//!
//! **Discretisation.** P1 elements on the mesh, consistent mass matrix, backward Euler with
//! step h (s). With K the stiffness matrix of ν, M_σ the σ-weighted mass matrix (free
//! vertices), c_k the load vector of solid conductor k (c_k,v = ∫σ·λ_v dA), G_k = ∫_{S_k} σ dA
//! and d_w the stranded load vector of winding w at i = 1 A (d_w,v = Σ_p ±N_p/S_p·∫_{S_p} λ_v dA):
//!
//! K·A + M_σ·(A − A_old)/h = Σ_k c_k·u_k + Σ_w d_w·i_w,
//! G_k·u_k − c_kᵀ·(A − A_old)/h = i_k (i_k = ±i_w of its winding, 0 if floating).
//!
//! **Schur complement** (as F3, [`crate::eddy`]). S = K + M_σ/h is symmetric positive
//! definite. Per step size the conductor solves X_k = S⁻¹c_k and Y_w = S⁻¹d_w are computed
//! from one factorisation of S per step size ([`crate::sparse`]); per step one
//! more solve gives the history
//! A_h = S⁻¹·M_σ·A_old/h. Then A = A_h + Σ X_k·u_k + Σ Y_w·i_w, and the constraints become
//! the small dense system Q·u = E·i + (C·Y/h)·i + Cᵀ(A_h − A_old)/h with
//! Q_kj = G_k·δ_kj − c_kᵀX_j/h, so u is affine in the port currents.
//!
//! **Port voltage** (passive sign: i flows into the + terminal, v = v_+ − v_−) of winding w
//! with model depth l_z (m):
//!
//! v_w = l_z·Σ_{k∈w} ±u_k + R_s,w·i_w + l_z·(d_wᵀA − d_wᵀA_old)/h,
//!
//! the last term is dψ/dt of the stranded flux linkage ψ_w = l_z·Σ_p ±N_p/S_p·∫_{S_p} A dA.
//! Since u and A are affine in i, v = R_eq(h)·i + v_hist: the companion of
//! [`jouleon_core::circuit::CompanionDevice`] with a constant R_eq per h.
//!
//! **Energy balance** (discrete identity of backward Euler, exact for P1 with the consistent
//! mass matrix): per step Σ_w v_w·i_w·h = W(t) − W(t − h) + P(t)·h + D(t), with
//! W = ½·l_z·AᵀKA the magnetic energy (J), P = l_z·∫σ·|u − (A − A_old)/h|² dA + Σ R_s·i² the
//! ohmic loss (W, in BE the loss of the whole step) and D = ½·l_z·ΔAᵀKΔA ≥ 0 the numerical
//! dissipation of backward Euler (J, O(h) per unit time).
//!
//! **B-H curves** ([`FieldCircuitDevice::new_nonlinear`], V20-FEM-01): every step is solved by
//! Newton–Raphson together with the circuit ([`CompanionDevice::linearize`] and the Newton loop
//! of [`jouleon_core::circuit::Circuit::transient_coupled`]). At the iterate A* the B-H
//! triangles contribute their tangent J_nl(A*) ([`crate::bh`]) to S_T = K_lin + J_nl + M_σ/h,
//! and the history right-hand side gains J_nl(A*)·A* − N_nl(A*) (N_nl: their internal force
//! ∫ν(|B|)∇A·∇λ dA); the Schur complement above with S_T gives the tangent companion
//! (R_eq, v_hist), and the next iterate is A(i) for the new port currents. R_eq then changes
//! from iteration to iteration, so the circuit is refactorised per Newton solve. The energy
//! balance above is exact only for linear materials.
//!
//! **Damping** (v2.9.0). For frozen port currents i the step equations are the stationarity
//! conditions of the convex step energy
//!
//! Φ(A; i) = ½·AᵀK_lin·A + W_nl(A) + (A − A_old)ᵀM_σ(A − A_old)/(2h) − (h/2)·Σ G_k·u_k(A, i)²
//! − Σ i_w·d_wᵀA, u_k(A, i) = (i_k + c_kᵀ(A − A_old)/h)/G_k
//!
//! (W_nl the energy of the B-H triangles; convex because (c_kᵀx)² ≤ G_k·xᵀM_σ,k·x by
//! Cauchy–Schwarz). The first [`FULL_NEWTON_STEPS`] linearisations of a step take the full
//! Newton update A* ← A(i); later ones move A* by α·(A(i) − A*) with α ∈ (0, 1] from a line
//! search on dΦ/dα (regula falsi, stopped at |Φ'(α)| ≤ 0.1·|Φ'(0)|). A sparse B-H table with a
//! sharp knee and a jump from deep saturation back to the knee needs this (until v2.8.0 such
//! a step ended with `NoConvergence`). The Newton cap of the coupled solver is
//! [`MAX_NEWTON_ITERATIONS`].
//!
//! **Axisymmetric models** ([`FieldCircuitDevice::new_axisymmetric`], v2.9.0): the unknown is
//! the flux function ψ = r·A_φ on the (s = r², z) plane of [`crate::axisymmetric`] (moments
//! ω0, ω_i, ω_ij of 1/s per triangle, element volume π·Â). With the pseudo elements of that
//! module the stiffness, the B-H tangent and the energies above apply unchanged, and
//! M_σ,ij = π·σ·ω_ij, c_k,i = σ·ω_i/2, G_k = Σ σ·ω0/(4π) (the ring conductance ∫σ/(2πr) dr dz),
//! d_w,i = ±N_p/S_p·π·∫ λ_i/√s ds dz (S_p the r–z area), l_z = 1. u_k is the loop voltage (V)
//! across the gap of a ring with terminals; a solid winding conductor must not touch the axis.
//! The current of conductor k is G_k·u_k − c_kᵀΔψ/h, the port voltage
//! v_w = Σ ±u_k + R_s·i_w + d_wᵀΔψ/h, the loss of a triangle
//! P_t = π·σ·[(u/2π)²·ω0 − 2·(u/2π)·Σ ω_i·ψ̇_i + Σ ω_ij·ψ̇_i·ψ̇_j] (ψ̇ = Δψ/h). A conducting
//! region in no winding is a *closed ring*: its potential is single-valued, so u = 0 and it
//! carries the free current −c_ringᵀΔψ/h (recorded in
//! [`TransientFieldResult::ring_currents_a`]); in the planar model such a region is a floating
//! conductor with zero net current instead. ψ = 0 on the axis and on the optional Dirichlet
//! boundary. The backward-Euler energy identity above holds with these quantities, since G,
//! c, M_σ and P share the quadrature weights of 1/s.
//!
//! **Start.** The field starts de-energised (A = 0, i = 0 at t = 0).
//!
//! References: J. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley 2014,
//! §8.3 and ch. 9 (time-domain eddy currents); P. P. Silvester, R. L. Ferrari, *Finite Elements
//! for Electrical Engineers*, 3rd ed., Cambridge 1996, ch. 9 (current-driven conductors);
//! P. Dular et al., "A natural method for coupling circuit equations with magnetodynamic
//! finite element models", IEEE Trans. Magn. 34(5), 1998 (stranded and solid conductors in a
//! circuit); Vlach & Singhal, *Computer Methods for Circuit Analysis and Design*, 2nd ed.,
//! ch. 13 (companion models).

use std::sync::Arc;

use jouleon_core::circuit::{CompanionDevice, Linearization, MAX_NEWTON_ITERATIONS};
use jouleon_core::{Error, Result};

use crate::axisymmetric::{psi_elements, PsiElement};
use crate::bh::BhCurve;
use crate::direct::Analysis;
use crate::eddy::{DirichletBoundary, EddyConductor};
use crate::fe::P1Element;
use crate::geometry::{MaterialId, RegionId};
use crate::magnetostatics::CoilPart;
use crate::mesh::Mesh;
use crate::nonlinear::{element_tangent, laws, Law};
use crate::observe::{unobserved, Observer, Tracker};
use crate::sparse::{pcg_tracked, CgOptions, CsrMatrix, FixedPattern, Preconditioner, RealPrecond};

/// Relative residual of every PCG solve of the transient (dimensionless).
const CG_TOL: f64 = 1e-11;

/// One winding (circuit port): solid conductors and stranded parts in series.
#[derive(Debug, Clone, PartialEq)]
pub struct Winding {
    /// Solid conductors of the loop (eddy currents, one u per conductor); each carries the
    /// winding current in +z (`positive`) or −z. Every triangle must have σ > 0.
    pub solid: Vec<EddyConductor>,
    /// Stranded parts (N turns each, uniform current density, no eddy currents).
    pub stranded: Vec<CoilPart>,
    /// DC resistance R_s of the stranded parts and leads in Ω (finite, ≥ 0), for the whole
    /// model depth l_z; the resistance of solid conductors comes from the field.
    pub r_dc: f64,
    /// Part of `r_dc` that lies outside the modelled winding (leads, terminations), Ω (finite,
    /// 0 ≤ r_lead ≤ r_dc). It counts in the port voltage and in the ohmic loss
    /// [`TransientFieldResult::p_ohm_w`], but not as heat in the stranded area
    /// ([`TransientFieldResult::loss_density_w_per_m3`] uses r_dc − r_lead).
    pub r_lead: f64,
}

/// Transient magnetodynamic problem on a planar mesh.
#[derive(Debug, Clone, Copy)]
pub struct TransientProblem<'a> {
    /// The mesh (planar model, coordinates in m).
    pub mesh: &'a Mesh,
    /// Relative permeability μ_r (dimensionless, finite and > 0) per material; every material
    /// of the mesh needs an entry.
    pub mu_r: &'a [(MaterialId, f64)],
    /// Conductivity σ in S/m (finite and ≥ 0) per material; a material without an entry is
    /// non-conducting.
    pub sigma: &'a [(MaterialId, f64)],
    /// The windings (ports), at least one; each has at least one solid conductor or stranded
    /// part.
    pub windings: &'a [Winding],
    /// Boundary with A = 0 (at least one vertex must result).
    pub dirichlet: &'a DirichletBoundary,
    /// Model depth l_z in m (finite, > 0): voltages, energies and losses are for this length.
    pub length_z: f64,
}

/// Transient magnetodynamic problem on an axisymmetric mesh (x = r ≥ 0, y = z, m), solved
/// for the flux function ψ = r·A_φ (see the module docs, "Axisymmetric models").
#[derive(Debug, Clone, Copy)]
pub struct AxiFieldProblem<'a> {
    /// The mesh on the r–z half plane (m).
    pub mesh: &'a Mesh,
    /// Relative permeability μ_r (dimensionless, finite and > 0) per material; every material
    /// without a B-H curve needs an entry.
    pub mu_r: &'a [(MaterialId, f64)],
    /// Conductivity σ in S/m (finite and ≥ 0) per material; a material without an entry is
    /// non-conducting.
    pub sigma: &'a [(MaterialId, f64)],
    /// The windings (ports), at least one. A solid conductor is a ring with a gap whose
    /// terminals are in the winding (loop voltage u_k); it must not touch the axis.
    /// Conducting regions in no winding are closed rings (u = 0, free ring current).
    pub windings: &'a [Winding],
    /// Boundary with ψ = 0 in addition to the axis r = 0 (`None`: only the axis).
    pub dirichlet: Option<&'a DirichletBoundary>,
}

/// Waveforms of a transient field run (device record), sampled at t_k = k·h.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TransientFieldResult {
    /// Time points in s, starting at 0.
    pub times_s: Vec<f64>,
    /// `currents_a[w][k]`: current of winding w in A (into its + terminal).
    pub currents_a: Vec<Vec<f64>>,
    /// `voltages_v[w][k]`: port voltage of winding w in V (0 at t = 0).
    pub voltages_v: Vec<Vec<f64>>,
    /// Ohmic loss P in W of the step ending at t_k (solid, floating and stranded conductors
    /// with R_s); 0 at t = 0.
    pub p_ohm_w: Vec<f64>,
    /// Magnetic energy W = ½·l_z·AᵀKA in J at t_k.
    pub w_mag_j: Vec<f64>,
    /// Cumulative numerical dissipation of backward Euler Σ ½·l_z·ΔAᵀKΔA in J up to t_k
    /// (see the energy balance in the module docs).
    pub w_num_j: Vec<f64>,
    /// Time-averaged loss density per mesh triangle in W/m³ over the steps with
    /// t_k > `average_from` (input of a thermal model, F6): solid and floating conductors
    /// σ·|J/σ|² averaged over the triangle, stranded parts (R_s − R_lead)·i²/(l_z·S_w) uniform
    /// over the stranded area S_w of the winding; 0 elsewhere. All zeros before the first such step.
    pub loss_density_w_per_m3: Vec<f64>,
    /// Vector potential A per mesh vertex at the last time point, Wb/m (axisymmetric: A_φ =
    /// ψ/r, 0 on the axis).
    pub a_wb_per_m: Vec<f64>,
    /// Axisymmetric models: the flux function ψ = r·A_φ per vertex at the last time point,
    /// Wb/rad (2π·ψ is the flux through the circle of radius r, contours are flux lines);
    /// empty for planar models.
    pub psi_wb_per_rad: Vec<f64>,
    /// Axisymmetric models: `ring_currents_a[k][j]` is the current in A (along +φ) of closed
    /// ring k (a conducting region in no winding, in the order of [`Self::ring_regions`]) at
    /// t_j; empty for planar models (floating conductors there carry no net current).
    pub ring_currents_a: Vec<Vec<f64>>,
    /// Axisymmetric models: the mesh region of closed ring k of [`Self::ring_currents_a`]
    /// (order of the first triangle of each region in the mesh); empty for planar models.
    pub ring_regions: Vec<RegionId>,
    /// Number of mesh vertices.
    pub vertices: usize,
    /// Number of mesh triangles.
    pub triangles: usize,
    /// Number of PCG solves of the run (conductor solves per step size, or per Newton
    /// linearisation of a non-linear device, plus one history solve per step or
    /// linearisation that was not already converged from its start vector; diagnostic).
    pub pcg_solves: usize,
    /// PCG iterations of all solves of the run (count; diagnostic).
    pub cg_iterations: usize,
    /// Newton linearisations of a non-linear device (count, including the one of
    /// [`FieldCircuitDevice::companion_resistance`]; 0 for a linear device).
    pub newton_iterations: usize,
}

/// Assembled data that does not depend on h.
#[derive(Debug, Clone)]
struct Assembly {
    /// Axisymmetric (ψ = r·A_φ) instead of planar.
    axi: bool,
    /// ψ-element data per triangle (axisymmetric only).
    psi: Vec<PsiElement>,
    /// r of every vertex in m (axisymmetric only), for A_φ = ψ/r.
    radius: Vec<f64>,
    /// Closed ring per triangle (axisymmetric only).
    ring_owner: Vec<Option<usize>>,
    /// c of every closed ring (free entries), S: ring current = −cᵀ·Δψ/h.
    ring_c: Vec<Vec<f64>>,
    /// Mesh region of every closed ring.
    rings: Vec<RegionId>,
    /// Volume measure of the stranded part per winding (planar: m², times l_z; axisymmetric:
    /// m³), for the loss density.
    stranded_measure: Vec<f64>,
    triangles: Vec<[usize; 3]>,
    elements: Vec<P1Element>,
    /// Magnetic law per triangle (ν or a B-H curve).
    law: Vec<Law>,
    curves: Vec<BhCurve>,
    /// Some triangle has a B-H curve.
    nonlinear: bool,
    /// σ per triangle in S/m (0 in stranded parts).
    sig: Vec<f64>,
    /// Solid conductor per triangle (listed first, then floating).
    owner: Vec<Option<usize>>,
    /// Winding of the stranded part per triangle.
    stranded_owner: Vec<Option<usize>>,
    free: Vec<usize>,
    free_index: Vec<usize>,
    k_trip: Vec<(usize, usize, f64)>,
    m_trip: Vec<(usize, usize, f64)>,
    m_mat: CsrMatrix,
    /// c_k (free entries), S/m·m² = S.
    c: Vec<Vec<f64>>,
    /// G_k in S.
    g: Vec<f64>,
    /// d_w (free entries), turns (dimensionless).
    d: Vec<Vec<f64>>,
    /// E[k][w]: current of conductor k per A of winding w (±1 or 0).
    e: Vec<Vec<f64>>,
    r_dc: Vec<f64>,
    /// Winding part r_dc − r_lead per winding, Ω (heat in the stranded area).
    r_winding: Vec<f64>,
    length_z: f64,
    nv: usize,
}

/// Data for one step size h.
#[derive(Debug, Clone)]
struct StepData {
    h: f64,
    s: CsrMatrix,
    pre: RealPrecond,
    x: Vec<Vec<f64>>,
    y: Vec<Vec<f64>>,
    q_inv: Vec<Vec<f64>>,
    /// u = u_i·i + u_0, nc × nw.
    u_i: Vec<Vec<f64>>,
    /// d_wᵀX_k, nw × nc.
    dx: Vec<Vec<f64>>,
    /// R_eq, row-major nw × nw, Ω.
    r_eq: Vec<f64>,
}

/// History of the current step (cached until `accept`).
#[derive(Debug, Clone)]
struct Pending {
    t: f64,
    h: f64,
    a_h: Vec<f64>,
    u0: Vec<f64>,
    v_hist: Vec<f64>,
}

fn lookup(table: &[(MaterialId, f64)], m: MaterialId) -> Option<f64> {
    table.iter().find(|(id, _)| *id == m).map(|&(_, v)| v)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The geometry-independent description of a problem (planar or axisymmetric).
struct Spec<'a> {
    mesh: &'a Mesh,
    mu_r: &'a [(MaterialId, f64)],
    sigma: &'a [(MaterialId, f64)],
    windings: &'a [Winding],
    dirichlet: Option<&'a DirichletBoundary>,
    /// Model depth in m (1 for axisymmetric models).
    length_z: f64,
    axi: bool,
}

impl<'a> Spec<'a> {
    fn planar(p: &TransientProblem<'a>) -> Self {
        Self {
            mesh: p.mesh,
            mu_r: p.mu_r,
            sigma: p.sigma,
            windings: p.windings,
            dirichlet: Some(p.dirichlet),
            length_z: p.length_z,
            axi: false,
        }
    }

    fn axisymmetric(p: &AxiFieldProblem<'a>) -> Self {
        Self {
            mesh: p.mesh,
            mu_r: p.mu_r,
            sigma: p.sigma,
            windings: p.windings,
            dirichlet: p.dirichlet,
            length_z: 1.0,
            axi: true,
        }
    }
}

fn assemble(p: &Spec<'_>, bh: &[(MaterialId, BhCurve)]) -> Result<Assembly> {
    let mesh = p.mesh;
    if !(p.length_z > 0.0 && p.length_z.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "length_z must be finite and > 0 m, got {}",
            p.length_z
        )));
    }
    if p.windings.is_empty() {
        return Err(Error::InvalidParameter(
            "the transient problem needs at least one winding".into(),
        ));
    }
    let nt = mesh.triangles.len();
    let nv = mesh.vertices.len();
    let nw = p.windings.len();
    let (law, curves) = laws(mesh, p.mu_r, bh)?;
    let mut sig = Vec::with_capacity(nt);
    for &m in &mesh.triangle_materials {
        let s = lookup(p.sigma, m).unwrap_or(0.0);
        if !(s >= 0.0 && s.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "sigma of material {} must be finite and >= 0 S/m, got {s}",
                m.0
            )));
        }
        sig.push(s);
    }
    let nonlinear = law.iter().any(|l| matches!(l, Law::Curve(_)));
    let psi = if p.axi {
        psi_elements(mesh)?
    } else {
        Vec::new()
    };
    let elements: Vec<P1Element> = if p.axi {
        psi.iter().map(|e| e.pseudo).collect()
    } else {
        (0..nt)
            .map(|t| P1Element::of(mesh, t))
            .collect::<Result<_>>()?
    };
    // r–z (planar: x–y) area of a triangle, m².
    let area_2d = |t: usize| {
        if p.axi {
            psi[t].area_rz
        } else {
            elements[t].area
        }
    };

    // Regions: each in at most one conductor or part.
    let mut used: Vec<RegionId> = Vec::new();
    let mut use_region = |r: RegionId| -> Result<()> {
        if used.contains(&r) {
            return Err(Error::InvalidParameter(format!(
                "region {} is used by two conductors or parts",
                r.0
            )));
        }
        used.push(r);
        Ok(())
    };
    // Stranded parts first: their triangles are non-conducting in the field.
    let mut stranded_owner: Vec<Option<usize>> = vec![None; nt];
    let mut stranded_area = vec![0.0; nw];
    let mut stranded_measure = vec![0.0; nw];
    let mut d_full = vec![vec![0.0; nv]; nw];
    for (w, wd) in p.windings.iter().enumerate() {
        if wd.solid.is_empty() && wd.stranded.is_empty() {
            return Err(Error::InvalidParameter(format!(
                "winding {w} has no solid conductor and no stranded part"
            )));
        }
        if !(wd.r_lead >= 0.0 && wd.r_lead <= wd.r_dc) {
            return Err(Error::InvalidParameter(format!(
                "winding {w}: r_lead must be finite and 0 <= r_lead <= r_dc Ω, got {} Ω",
                wd.r_lead
            )));
        }
        if !(wd.r_dc >= 0.0 && wd.r_dc.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "winding {w}: r_dc must be finite and >= 0 Ω, got {}",
                wd.r_dc
            )));
        }
        for (k, part) in wd.stranded.iter().enumerate() {
            if !(part.turns > 0.0 && part.turns.is_finite()) {
                return Err(Error::InvalidParameter(format!(
                    "winding {w} stranded part {k}: turns must be finite and > 0, got {}",
                    part.turns
                )));
            }
            for &r in &part.regions {
                use_region(r)?;
            }
            let ts: Vec<usize> = (0..nt)
                .filter(|&t| part.regions.contains(&mesh.triangle_regions[t]))
                .collect();
            let s: f64 = ts.iter().map(|&t| area_2d(t)).sum();
            if ts.is_empty() || s <= 0.0 {
                return Err(Error::InvalidParameter(format!(
                    "winding {w} stranded part {k}: regions {:?} have no triangles",
                    part.regions.iter().map(|r| r.0).collect::<Vec<_>>()
                )));
            }
            stranded_area[w] += s;
            stranded_measure[w] += ts.iter().map(|&t| elements[t].area).sum::<f64>();
            let j = if part.positive { 1.0 } else { -1.0 } * part.turns / s;
            for t in ts {
                stranded_owner[t] = Some(w);
                sig[t] = 0.0;
                for (i, &v) in mesh.triangles[t].iter().enumerate() {
                    d_full[w][v] += if p.axi {
                        j * psi[t].load[i]
                    } else {
                        j * elements[t].area / 3.0
                    };
                }
            }
        }
    }
    // Solid conductors, then floating ones.
    let mut owner: Vec<Option<usize>> = vec![None; nt];
    let mut e: Vec<Vec<f64>> = Vec::new();
    for (w, wd) in p.windings.iter().enumerate() {
        for (k, c) in wd.solid.iter().enumerate() {
            for &r in &c.regions {
                use_region(r)?;
            }
            let idx = e.len();
            let mut any = false;
            for t in 0..nt {
                if c.regions.contains(&mesh.triangle_regions[t]) {
                    if sig[t] <= 0.0 {
                        return Err(Error::InvalidParameter(format!(
                            "winding {w} solid conductor {k}: region {} is not conducting \
                             (sigma = 0)",
                            mesh.triangle_regions[t].0
                        )));
                    }
                    if p.axi && mesh.triangles[t].iter().any(|&v| mesh.vertices[v].x <= 0.0) {
                        return Err(Error::InvalidParameter(format!(
                            "winding {w} solid conductor {k}: region {} touches the axis r = 0 \
                             (a ring with terminals needs r > 0)",
                            mesh.triangle_regions[t].0
                        )));
                    }
                    owner[t] = Some(idx);
                    any = true;
                }
            }
            if !any {
                return Err(Error::InvalidParameter(format!(
                    "winding {w} solid conductor {k}: regions {:?} have no triangles",
                    c.regions.iter().map(|r| r.0).collect::<Vec<_>>()
                )));
            }
            let mut row = vec![0.0; nw];
            row[w] = if c.positive { 1.0 } else { -1.0 };
            e.push(row);
        }
    }
    let mut floating: Vec<RegionId> = Vec::new();
    let nl = e.len();
    let mut ring_owner: Vec<Option<usize>> = vec![None; nt];
    let mut rings: Vec<RegionId> = Vec::new();
    for t in 0..nt {
        if p.axi && owner[t].is_none() && sig[t] > 0.0 {
            // Closed ring: u = 0, no constraint (module docs).
            let r = mesh.triangle_regions[t];
            let k = match rings.iter().position(|&x| x == r) {
                Some(i) => i,
                None => {
                    rings.push(r);
                    rings.len() - 1
                }
            };
            ring_owner[t] = Some(k);
            continue;
        }
        if owner[t].is_none() && sig[t] > 0.0 {
            let r = mesh.triangle_regions[t];
            let k = match floating.iter().position(|&x| x == r) {
                Some(i) => i,
                None => {
                    floating.push(r);
                    e.push(vec![0.0; nw]);
                    floating.len() - 1
                }
            };
            owner[t] = Some(nl + k);
        }
    }
    let nc = e.len();

    // Free numbering.
    let mut fixed = p.dirichlet.map(|d| d.vertices(mesh)).unwrap_or_default();
    if p.axi {
        fixed.extend((0..nv).filter(|&v| mesh.vertices[v].x == 0.0));
        fixed.sort_unstable();
        fixed.dedup();
    }
    if fixed.is_empty() {
        return Err(Error::InvalidParameter(
            "no Dirichlet boundary (A = 0): the selection has no domain-boundary vertex \
             (axisymmetric: and no vertex on the axis)"
                .into(),
        ));
    }
    let mut is_fixed = vec![false; nv];
    for &v in &fixed {
        is_fixed[v] = true;
    }
    let mut free_index = vec![usize::MAX; nv];
    let mut free = Vec::with_capacity(nv);
    for v in 0..nv {
        if !is_fixed[v] {
            free_index[v] = free.len();
            free.push(v);
        }
    }
    let nf = free.len();

    let mut k_trip = Vec::with_capacity(9 * nt);
    let mut m_trip = Vec::new();
    let mut c_full = vec![vec![0.0; nv]; nc];
    let mut ring_c_full = vec![vec![0.0; nv]; rings.len()];
    let mut g = vec![0.0; nc];
    for t in 0..nt {
        let el = &elements[t];
        // B-H triangles enter the system matrix through the Newton tangent only.
        let ke = match law[t] {
            Law::Linear(nu) => Some(el.stiffness(nu)),
            Law::Curve(_) => None,
        };
        let tri = mesh.triangles[t];
        let ms = sig[t] * el.area / 12.0;
        // Mass entry M_σ,ij: planar σ·A/12·(1 + δ_ij), axisymmetric π·σ·ω_ij.
        let mass = |i: usize, j: usize| {
            if p.axi {
                std::f64::consts::PI * sig[t] * psi[t].omega2[i][j]
            } else if i == j {
                2.0 * ms
            } else {
                ms
            }
        };
        for i in 0..3 {
            let fi = free_index[tri[i]];
            if fi == usize::MAX {
                continue;
            }
            for j in 0..3 {
                let fj = free_index[tri[j]];
                if fj == usize::MAX {
                    continue;
                }
                if let Some(ke) = &ke {
                    k_trip.push((fi, fj, ke[i][j]));
                }
                if sig[t] > 0.0 {
                    m_trip.push((fi, fj, mass(i, j)));
                }
            }
        }
        // c_v: planar σ·A/3, axisymmetric σ·ω_v/2 (S); G: planar σ·A, axisymmetric
        // σ·ω0/(4π) (S).
        let c_of = |i: usize| {
            if p.axi {
                0.5 * sig[t] * psi[t].omega[i]
            } else {
                sig[t] * el.area / 3.0
            }
        };
        if let Some(k) = owner[t] {
            g[k] += if p.axi {
                sig[t] * psi[t].omega0 / (4.0 * std::f64::consts::PI)
            } else {
                sig[t] * el.area
            };
            for (i, &v) in tri.iter().enumerate() {
                c_full[k][v] += c_of(i);
            }
        }
        if let Some(k) = ring_owner[t] {
            for (i, &v) in tri.iter().enumerate() {
                ring_c_full[k][v] += c_of(i);
            }
        }
    }
    let m_mat = CsrMatrix::from_triplets(nf, m_trip.clone())?;
    let restrict = |full: &Vec<f64>| -> Vec<f64> { free.iter().map(|&v| full[v]).collect() };
    let c = c_full.iter().map(restrict).collect();
    let d = d_full.iter().map(restrict).collect();
    let ring_c = ring_c_full.iter().map(restrict).collect();
    Ok(Assembly {
        axi: p.axi,
        psi,
        radius: if p.axi {
            mesh.vertices.iter().map(|v| v.x).collect()
        } else {
            Vec::new()
        },
        ring_owner,
        ring_c,
        rings,
        stranded_measure,
        triangles: mesh.triangles.clone(),
        elements,
        law,
        curves,
        nonlinear,
        sig,
        owner,
        stranded_owner,
        free,
        free_index,
        k_trip,
        m_trip,
        m_mat,
        c,
        g,
        d,
        e,
        r_dc: p.windings.iter().map(|w| w.r_dc).collect(),
        r_winding: p.windings.iter().map(|w| w.r_dc - w.r_lead).collect(),
        length_z: p.length_z,
        nv,
    })
}

/// Dense real solve with partial pivoting: returns M⁻¹·B for the columns `b` (each length n).
#[allow(clippy::needless_range_loop)]
fn dense_solve(mut m: Vec<Vec<f64>>, mut b: Vec<Vec<f64>>) -> Result<Vec<Vec<f64>>> {
    let n = m.len();
    let scale = m
        .iter()
        .flatten()
        .fold(0.0_f64, |a, v| a.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    for col in 0..n {
        let p = (col..n)
            .max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs()))
            .unwrap_or(col);
        let piv = m[p][col];
        if !(piv.abs() > 1e-14 * scale && piv.is_finite()) {
            return Err(Error::SingularMatrix);
        }
        m.swap(col, p);
        for rhs in b.iter_mut() {
            rhs.swap(col, p);
        }
        for r in col + 1..n {
            let fac = m[r][col] / piv;
            for c in col..n {
                let v = m[col][c];
                m[r][c] -= fac * v;
            }
            for rhs in b.iter_mut() {
                let v = rhs[col];
                rhs[r] -= fac * v;
            }
        }
    }
    for rhs in b.iter_mut() {
        for r in (0..n).rev() {
            let mut s = rhs[r];
            for c in r + 1..n {
                s -= m[r][c] * rhs[c];
            }
            rhs[r] = s / m[r][r];
        }
    }
    Ok(b)
}

/// PCG solve of S·x = b from the start vector `guess` (the correction is solved, with the
/// tolerance relative to ‖b‖). Returns the solution, the number of PCG solves (0 or 1) and
/// the PCG iterations.
fn solve_from(
    s: &CsrMatrix,
    pre: &RealPrecond,
    b: &[f64],
    guess: Option<&[f64]>,
    tracker: &mut Tracker<'_>,
) -> Result<(Vec<f64>, usize, usize)> {
    let b_norm = dot(b, b).sqrt();
    if b_norm == 0.0 {
        return Ok((vec![0.0; b.len()], 0, 0));
    }
    let Some(x0) = guess else {
        let sol = pcg_tracked(
            s,
            b,
            &CgOptions {
                rel_tol: CG_TOL,
                max_iter: None,
            },
            pre,
            tracker,
        )?;
        return Ok((sol.x, 1, sol.iterations));
    };
    let sx = s.mul_vec(x0)?;
    let r: Vec<f64> = b.iter().zip(&sx).map(|(b, v)| b - v).collect();
    let r_norm = dot(&r, &r).sqrt();
    if r_norm <= CG_TOL * b_norm {
        return Ok((x0.to_vec(), 0, 0));
    }
    let dx = pcg_tracked(
        s,
        &r,
        &CgOptions {
            rel_tol: (CG_TOL * b_norm / r_norm).min(0.5),
            max_iter: None,
        },
        pre,
        tracker,
    )?;
    Ok((
        x0.iter().zip(&dx.x).map(|(a, b)| a + b).collect(),
        1,
        dx.iterations,
    ))
}

/// Runs `f` with the device's tracker, or with a tracker that never stops.
fn track<'t, T>(
    tracker: &mut Option<Tracker<'t>>,
    f: impl FnOnce(&mut Tracker<'_>) -> Result<T>,
) -> Result<T> {
    match tracker {
        Some(t) => f(t),
        None => unobserved(1, f),
    }
}

/// Solve counters of one call (PCG solves, PCG iterations).
#[derive(Debug, Clone, Copy, Default)]
struct Counts {
    solves: usize,
    iterations: usize,
}

/// How the systems S·x = b of a device are solved.
#[derive(Debug, Clone, Default)]
struct LinearSolver {
    /// Preconditioner chosen by the caller; `None`: complete factorisation where possible
    /// ([`RealPrecond::automatic`]).
    preconditioner: Option<Preconditioner>,
    /// Elimination order of the pattern of S (the same for every h and Newton step).
    analysis: Option<Arc<Analysis>>,
    /// Places of the contributions K, J_nl and M_σ/h in S.
    pattern: Option<FixedPattern>,
}

impl LinearSolver {
    /// S = K_lin + J_nl + M_σ/h (free vertices); `tangent` holds the triplets of J_nl (empty
    /// for a linear device; the places are the same in every call).
    fn system(
        &mut self,
        asm: &Assembly,
        tangent: &[(usize, usize, f64)],
        h: f64,
    ) -> Result<CsrMatrix> {
        let at = |t: &(usize, usize, f64)| (t.0, t.1);
        let pattern = match self.pattern.take() {
            Some(p) => p,
            None => FixedPattern::new(
                asm.free.len(),
                asm.k_trip.iter().chain(tangent).chain(&asm.m_trip).map(at),
            )?,
        };
        let stiffness = asm.k_trip.iter().chain(tangent).map(|t| t.2);
        let s = pattern.matrix(stiffness.chain(asm.m_trip.iter().map(|t| t.2 / h)));
        self.pattern = Some(pattern);
        s
    }
}

/// Conductor solves and the companion for the system matrix `s` (S = K + M_σ/h, or its
/// Newton tangent) of step size `h`.
fn step_data(
    asm: &Assembly,
    tracker: &mut Option<Tracker<'_>>,
    first_step: bool,
    h: f64,
    s: CsrMatrix,
    solver: &mut LinearSolver,
    counts: &mut Counts,
) -> Result<StepData> {
    let nc = asm.c.len();
    let nw = asm.d.len();
    let lz = asm.length_z;
    let (pre, x, y) = track(tracker, |t| {
        if first_step {
            t.begin_step(0)?;
        }
        let n = nc + nw + 1;
        let pre = t.part(0, n, |t| match solver.preconditioner {
            Some(kind) => RealPrecond::new(&s, kind),
            None => RealPrecond::automatic(&s, &mut solver.analysis, t),
        })?;
        let mut x = Vec::with_capacity(nc);
        for (k, c) in asm.c.iter().enumerate() {
            let (v, so, it) = t.part(1 + k, n, |t| solve_from(&s, &pre, c, None, t))?;
            counts.solves += so;
            counts.iterations += it;
            x.push(v);
        }
        let mut y = Vec::with_capacity(nw);
        for (w, d) in asm.d.iter().enumerate() {
            let (v, so, it) = t.part(1 + nc + w, n, |t| solve_from(&s, &pre, d, None, t))?;
            counts.solves += so;
            counts.iterations += it;
            y.push(v);
        }
        Ok((pre, x, y))
    })?;
    // Q_kj = G_k δ_kj − c_kᵀX_j/h.
    let q: Vec<Vec<f64>> = (0..nc)
        .map(|i| {
            (0..nc)
                .map(|j| -dot(&asm.c[i], &x[j]) / h + if i == j { asm.g[i] } else { 0.0 })
                .collect()
        })
        .collect();
    let ident: Vec<Vec<f64>> = (0..nc)
        .map(|j| (0..nc).map(|i| if i == j { 1.0 } else { 0.0 }).collect())
        .collect();
    // Columns of Q⁻¹ (q_inv[j] = column j).
    let q_inv = if nc > 0 {
        dense_solve(q, ident)?
    } else {
        Vec::new()
    };
    // u_i = Q⁻¹(E + C·Y/h), column w: rhs_k = E_kw + c_kᵀY_w/h.
    let mut u_i = vec![vec![0.0; nw]; nc];
    for w in 0..nw {
        let rhs: Vec<f64> = (0..nc)
            .map(|k| asm.e[k][w] + dot(&asm.c[k], &y[w]) / h)
            .collect();
        for k in 0..nc {
            u_i[k][w] = (0..nc).map(|j| q_inv[j][k] * rhs[j]).sum();
        }
    }
    let dx: Vec<Vec<f64>> = (0..nw)
        .map(|w| (0..nc).map(|k| dot(&asm.d[w], &x[k])).collect())
        .collect();
    let mut r_eq = vec![0.0; nw * nw];
    for w in 0..nw {
        for v in 0..nw {
            let mut r = 0.0;
            for k in 0..nc {
                r += lz * asm.e[k][w] * u_i[k][v] + lz / h * dx[w][k] * u_i[k][v];
            }
            r += lz / h * dot(&asm.d[w], &y[v]);
            if w == v {
                r += asm.r_dc[w];
            }
            r_eq[w * nw + v] = r;
        }
    }
    if r_eq.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite("field companion resistance R_eq".into()));
    }
    Ok(StepData {
        h,
        s,
        pre,
        x,
        y,
        q_inv,
        u_i,
        dx,
        r_eq,
    })
}

/// History of the step ending at `t` for the right-hand side `b` = M_σ·A_old/h (+ the Newton
/// terms): A_h = S⁻¹b, u_0 and v_hist (module docs).
#[allow(clippy::too_many_arguments)]
fn history_of(
    asm: &Assembly,
    st: &StepData,
    tracker: &mut Option<Tracker<'_>>,
    step_index: usize,
    t: f64,
    a_old: &[f64],
    b: &[f64],
    guess: Option<&[f64]>,
    counts: &mut Counts,
) -> Result<Pending> {
    let h = st.h;
    let nc = asm.c.len();
    let nw = asm.d.len();
    let lz = asm.length_z;
    let (a_h, so, it) = track(tracker, |tr| {
        tr.begin_step(step_index)?;
        solve_from(&st.s, &st.pre, b, guess, tr)
    })?;
    counts.solves += so;
    counts.iterations += it;
    let diff: Vec<f64> = a_h.iter().zip(a_old).map(|(a, o)| a - o).collect();
    let bc: Vec<f64> = (0..nc).map(|k| dot(&asm.c[k], &diff) / h).collect();
    let u0: Vec<f64> = (0..nc)
        .map(|k| (0..nc).map(|j| st.q_inv[j][k] * bc[j]).sum())
        .collect();
    let v_hist: Vec<f64> = (0..nw)
        .map(|w| {
            let mut v = lz / h * dot(&asm.d[w], &diff);
            for (k, u0k) in u0.iter().enumerate() {
                v += lz * asm.e[k][w] * u0k + lz / h * st.dx[w][k] * u0k;
            }
            v
        })
        .collect();
    if v_hist.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite("field history voltage v_hist".into()));
    }
    Ok(Pending {
        t,
        h,
        a_h,
        u0,
        v_hist,
    })
}

/// Applied fields u (V/m) and vector potential A (free vertices, Wb/m) of the linearised
/// step for the winding currents `i` (A): u = u_0 + U_i·i, A = A_h + Σ X_k·u_k + Σ Y_w·i_w.
fn field_at(st: &StepData, pd: &Pending, i: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let nc = st.x.len();
    let u: Vec<f64> = (0..nc)
        .map(|k| {
            pd.u0[k]
                + i.iter()
                    .enumerate()
                    .map(|(w, iw)| st.u_i[k][w] * iw)
                    .sum::<f64>()
        })
        .collect();
    let mut a = pd.a_h.clone();
    for (k, xk) in st.x.iter().enumerate() {
        for (av, xv) in a.iter_mut().zip(xk) {
            *av += xv * u[k];
        }
    }
    for (w, yw) in st.y.iter().enumerate() {
        for (av, yv) in a.iter_mut().zip(yw) {
            *av += yv * i[w];
        }
    }
    (u, a)
}

/// Relative change of the Newton iterate of the field (max norm) below which a non-linear
/// step counts as converged (dimensionless).
const NEWTON_TOL: f64 = 1e-9;

/// Regula-falsi iterations of the line search (count).
const LINE_SEARCH_ITERATIONS: usize = 30;

/// Newton linearisations of one step with full updates; from the next one on, the update is
/// damped by the energy line search of [`FieldCircuitDevice`] (module docs, "Damping").
const FULL_NEWTON_STEPS: usize = 20;

/// The F5 field region as an n-port of the MNA transient solver: one port per winding
/// ([`Winding`]), implementing [`CompanionDevice`] (see the module docs for the equations and
/// the sign convention). It records the waveforms of every accepted step
/// ([`FieldCircuitDevice::result`]).
pub struct FieldCircuitDevice<'a> {
    asm: Assembly,
    step: Option<StepData>,
    /// A at the last accepted step (free vertices), Wb/m.
    a_old: Vec<f64>,
    /// History solutions A_h of the last two steps (start vector of the next PCG solve).
    a_h_prev: Vec<Vec<f64>>,
    pending: Option<Pending>,
    rec: TransientFieldResult,
    /// Sum of h·p per triangle and of h over the averaging window.
    loss_sum: Vec<f64>,
    loss_time: f64,
    average_from: f64,
    tracker: Option<Tracker<'a>>,
    accepted: usize,
    solver: LinearSolver,
    /// Newton iterate of the field (free vertices, Wb/m) of a non-linear device.
    a_star: Vec<f64>,
    /// Linearisations of the current step (non-linear device).
    step_linearizations: usize,
    /// Linear stiffness K_lin (free vertices), for the line search.
    k_lin: Option<CsrMatrix>,
}

impl std::fmt::Debug for FieldCircuitDevice<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FieldCircuitDevice")
            .field("windings", &self.asm.r_dc.len())
            .field("vertices", &self.asm.nv)
            .field("accepted", &self.accepted)
            .field("nonlinear", &self.asm.nonlinear)
            .finish_non_exhaustive()
    }
}

impl<'a> FieldCircuitDevice<'a> {
    /// Assembles the device for `problem`. `average_from` (s, finite) starts the window of
    /// the time-averaged loss density ([`TransientFieldResult::loss_density_w_per_m3`]):
    /// steps with t > `average_from` count (0 = the whole run).
    ///
    /// Errors ([`Error::InvalidParameter`]): no winding, a winding without conductors or with
    /// r_dc not finite and ≥ 0, a stranded part with turns not finite and > 0 or without
    /// triangles, a solid conductor without triangles or with a non-conducting triangle, a
    /// region in two conductors or parts, a material without μ_r or with μ_r not finite
    /// and positive, σ not finite and ≥ 0, length_z not finite and > 0, no Dirichlet vertex, a
    /// degenerate triangle, a non-finite `average_from`.
    pub fn new(problem: &TransientProblem<'_>, average_from: f64) -> Result<Self> {
        Self::new_nonlinear(problem, &[], average_from)
    }

    /// As [`FieldCircuitDevice::new`] with B-H curves (V20-FEM-01): a material in `bh` uses
    /// its curve instead of μ_r (its μ_r entry may be missing; one curve per material). Every
    /// step is then solved by Newton–Raphson ([`CompanionDevice::linearize`], the tangent
    /// S_T = K + J_nl(A*) + M_σ/h replaces S in the module docs and the right-hand side gains
    /// J_nl(A*)·A* − N_nl(A*)); a step is converged when the field update is below 1e-9 of
    /// max |A|. With an empty `bh` this is [`FieldCircuitDevice::new`]. Energies and the
    /// numerical dissipation of the record use w(B) of the curve.
    ///
    /// Errors: those of [`FieldCircuitDevice::new`], a material with two curves.
    pub fn new_nonlinear(
        problem: &TransientProblem<'_>,
        bh: &[(MaterialId, BhCurve)],
        average_from: f64,
    ) -> Result<Self> {
        Self::from_spec(&Spec::planar(problem), bh, average_from)
    }

    /// The axisymmetric device (module docs, "Axisymmetric models"): ports, losses and
    /// energies of the whole body of revolution, with B-H curves as in
    /// [`FieldCircuitDevice::new_nonlinear`] (empty `bh`: linear). Conducting regions in no
    /// winding are closed rings; their currents are recorded in
    /// [`TransientFieldResult::ring_currents_a`].
    ///
    /// Errors: those of [`FieldCircuitDevice::new_nonlinear`] (without length_z), a vertex
    /// with r < 0, a solid winding conductor that touches the axis.
    pub fn new_axisymmetric(
        problem: &AxiFieldProblem<'_>,
        bh: &[(MaterialId, BhCurve)],
        average_from: f64,
    ) -> Result<Self> {
        Self::from_spec(&Spec::axisymmetric(problem), bh, average_from)
    }

    fn from_spec(
        problem: &Spec<'_>,
        bh: &[(MaterialId, BhCurve)],
        average_from: f64,
    ) -> Result<Self> {
        if !average_from.is_finite() {
            return Err(Error::InvalidParameter(format!(
                "average_from must be finite s, got {average_from}"
            )));
        }
        let asm = assemble(problem, bh)?;
        let nw = asm.r_dc.len();
        let nt = asm.triangles.len();
        let nf = asm.free.len();
        let rec = TransientFieldResult {
            times_s: vec![0.0],
            currents_a: vec![vec![0.0]; nw],
            voltages_v: vec![vec![0.0]; nw],
            p_ohm_w: vec![0.0],
            w_mag_j: vec![0.0],
            w_num_j: vec![0.0],
            loss_density_w_per_m3: vec![0.0; nt],
            a_wb_per_m: vec![0.0; asm.nv],
            psi_wb_per_rad: if asm.axi {
                vec![0.0; asm.nv]
            } else {
                Vec::new()
            },
            ring_currents_a: vec![vec![0.0]; asm.ring_c.len()],
            ring_regions: asm.rings.clone(),
            vertices: asm.nv,
            triangles: nt,
            pcg_solves: 0,
            cg_iterations: 0,
            newton_iterations: 0,
        };
        Ok(Self {
            asm,
            step: None,
            a_old: vec![0.0; nf],
            a_h_prev: Vec::new(),
            pending: None,
            rec,
            loss_sum: vec![0.0; nt],
            loss_time: 0.0,
            average_from,
            tracker: None,
            accepted: 0,
            solver: LinearSolver::default(),
            a_star: vec![0.0; nf],
            step_linearizations: 0,
            k_lin: None,
        })
    }

    /// As [`FieldCircuitDevice::new`], with a progress observer ([`crate::observe`]) for a
    /// run of `steps` time steps (count, ≥ 1): step k of the observer is the k-th time step
    /// (the conductor solves of a new step size count to the current one), called inside
    /// every PCG solve. [`crate::observe::Control::Stop`] makes the next call of the device
    /// fail with [`Error::Cancelled`] (which ends [`jouleon_core::circuit::Circuit::transient_coupled`]).
    ///
    /// Errors: those of [`FieldCircuitDevice::new`].
    pub fn with_observer(
        problem: &TransientProblem<'_>,
        average_from: f64,
        observer: Observer<'a>,
        steps: usize,
    ) -> Result<Self> {
        let mut d = Self::new(problem, average_from)?;
        d.tracker = Some(Tracker::new(observer, steps));
        Ok(d)
    }

    /// Attaches a progress observer for a run of `steps` time steps (as
    /// [`FieldCircuitDevice::with_observer`]), e.g. to a device of
    /// [`FieldCircuitDevice::new_nonlinear`].
    pub fn observe(mut self, observer: Observer<'a>, steps: usize) -> Self {
        self.tracker = Some(Tracker::new(observer, steps));
        self
    }

    /// Solves iteratively with this PCG preconditioner instead of the complete factorisation
    /// (the default, one per step size, with IC(0) as the fallback for very large meshes); it
    /// changes the iteration count, not the result. Takes effect at the next step size.
    pub fn set_preconditioner(&mut self, preconditioner: Preconditioner) {
        if self.solver.preconditioner != Some(preconditioner) {
            self.solver.preconditioner = Some(preconditioner);
            self.step = None;
            self.pending = None;
        }
    }

    /// Whether the device has B-H curves (Newton per step).
    pub fn is_nonlinear(&self) -> bool {
        self.asm.nonlinear
    }

    /// Reports the end of the run (fraction 1) to the observer, if there is one.
    ///
    /// Errors: [`Error::Cancelled`] when the observer asks to stop.
    pub fn finish(&mut self) -> Result<()> {
        match self.tracker.as_mut() {
            Some(t) => t.finish(),
            None => Ok(()),
        }
    }

    /// Number of windings (ports).
    pub fn windings(&self) -> usize {
        self.asm.r_dc.len()
    }

    /// The waveforms of all accepted steps so far (t = 0 included), the time-averaged loss
    /// density and the last vector potential.
    pub fn result(&self) -> TransientFieldResult {
        let mut r = self.rec.clone();
        if self.loss_time > 0.0 {
            r.loss_density_w_per_m3 = self.loss_sum.iter().map(|s| s / self.loss_time).collect();
        }
        r
    }

    fn check_h(h: f64) -> Result<()> {
        if !(h > 0.0 && h.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "h must be finite and > 0 s, got {h}"
            )));
        }
        Ok(())
    }

    fn add_counts(&mut self, c: Counts) {
        self.rec.pcg_solves += c.solves;
        self.rec.cg_iterations += c.iterations;
    }

    /// Linear device: conductor solves for the step size h (once per h).
    fn prepare(&mut self, h: f64) -> Result<()> {
        Self::check_h(h)?;
        if self.step.as_ref().is_some_and(|s| s.h == h) {
            return Ok(());
        }
        let s = self.solver.system(&self.asm, &[], h)?;
        let mut counts = Counts::default();
        let st = step_data(
            &self.asm,
            &mut self.tracker,
            self.accepted == 0,
            h,
            s,
            &mut self.solver,
            &mut counts,
        )?;
        self.add_counts(counts);
        self.step = Some(st);
        self.pending = None;
        Ok(())
    }

    /// Start vector of the history solve: linear extrapolation of the last two A_h.
    fn history_guess(&self) -> Option<Vec<f64>> {
        match self.a_h_prev.as_slice() {
            [.., p1, p2] => Some(p1.iter().zip(p2).map(|(a, b)| 2.0 * b - a).collect()),
            [p] => Some(p.clone()),
            [] => None,
        }
    }

    fn compute_history(&mut self, t: f64, h: f64) -> Result<Vec<f64>> {
        if self.asm.nonlinear {
            return Ok(self.linearize_step(t, h, None)?.v_hist);
        }
        self.prepare(h)?;
        if let Some(p) = &self.pending {
            if p.t == t && p.h == h {
                return Ok(p.v_hist.clone());
            }
        }
        let Some(st) = self.step.as_ref() else {
            return Err(Error::InvalidParameter("no step data".into()));
        };
        let mut b = self.asm.m_mat.mul_vec(&self.a_old)?;
        b.iter_mut().for_each(|v| *v /= h);
        let guess = self.history_guess();
        let mut counts = Counts::default();
        let pd = history_of(
            &self.asm,
            st,
            &mut self.tracker,
            self.accepted,
            t,
            &self.a_old,
            &b,
            guess.as_deref(),
            &mut counts,
        )?;
        self.add_counts(counts);
        let v_hist = pd.v_hist.clone();
        self.pending = Some(pd);
        Ok(v_hist)
    }

    /// Non-linear device: tangent companion at the iterate `self.a_star` for the step ending
    /// at `t` (`t` NaN: no history, only R_eq).
    fn relinearize(&mut self, t: f64, h: f64) -> Result<()> {
        let asm = &self.asm;
        let (ja, force, jtrip) = nonlinear_terms(asm, &self.a_star);
        let s = self.solver.system(asm, &jtrip, h)?;
        let mut counts = Counts::default();
        let st = step_data(
            asm,
            &mut self.tracker,
            self.accepted == 0,
            h,
            s,
            &mut self.solver,
            &mut counts,
        )?;
        self.rec.newton_iterations += 1;
        if t.is_nan() {
            self.add_counts(counts);
            self.step = Some(st);
            self.pending = None;
            return Ok(());
        }
        let mut b = asm.m_mat.mul_vec(&self.a_old)?;
        for ((bv, j), f) in b.iter_mut().zip(&ja).zip(&force) {
            *bv = *bv / h + j - f;
        }
        let guess = match &self.pending {
            Some(p) if p.t == t && p.h == h => Some(p.a_h.clone()),
            _ => self.history_guess(),
        };
        let pd = history_of(
            asm,
            &st,
            &mut self.tracker,
            self.accepted,
            t,
            &self.a_old,
            &b,
            guess.as_deref(),
            &mut counts,
        )?;
        self.add_counts(counts);
        self.step = Some(st);
        self.pending = Some(pd);
        Ok(())
    }

    /// Newton linearisation of the step ending at `t` (see
    /// [`CompanionDevice::linearize`]).
    fn linearize_step(
        &mut self,
        t: f64,
        h: f64,
        currents: Option<&[f64]>,
    ) -> Result<Linearization> {
        Self::check_h(h)?;
        if !self.asm.nonlinear {
            let r_eq = self.companion_resistance(h)?;
            let v_hist = self.compute_history(t, h)?;
            return Ok(Linearization {
                r_eq,
                v_hist,
                converged: true,
            });
        }
        let current_lin = |s: &Self| -> Result<Linearization> {
            match (&s.step, &s.pending) {
                (Some(st), Some(pd)) => Ok(Linearization {
                    r_eq: st.r_eq.clone(),
                    v_hist: pd.v_hist.clone(),
                    converged: true,
                }),
                _ => Err(Error::InvalidParameter("no linearisation".into())),
            }
        };
        match currents {
            None => {
                self.a_star = self.a_old.clone();
                self.step_linearizations = 0;
                self.relinearize(t, h)?;
                let mut lin = current_lin(self)?;
                lin.converged = false;
                Ok(lin)
            }
            Some(i) => {
                let nw = self.windings();
                if i.len() != nw || i.iter().any(|x| !x.is_finite()) {
                    return Err(Error::InvalidParameter(format!(
                        "linearize needs {nw} finite currents in A, got {i:?}"
                    )));
                }
                let pending_ok = self.pending.as_ref().is_some_and(|p| p.t == t && p.h == h);
                if !pending_ok {
                    return self.linearize_step(t, h, None);
                }
                let (Some(st), Some(pd)) = (&self.step, &self.pending) else {
                    return Err(Error::InvalidParameter("no linearisation".into()));
                };
                let (_, a_new) = field_at(st, pd, i);
                let scale = a_new.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                let change = a_new
                    .iter()
                    .zip(&self.a_star)
                    .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
                if change <= NEWTON_TOL * scale {
                    return current_lin(self);
                }
                self.step_linearizations += 1;
                if self.step_linearizations > FULL_NEWTON_STEPS {
                    let alpha = self.line_search(h, i, &a_new)?;
                    let delta: Vec<f64> =
                        a_new.iter().zip(&self.a_star).map(|(n, o)| n - o).collect();
                    for (a, d) in self.a_star.iter_mut().zip(&delta) {
                        *a += alpha * d;
                    }
                } else {
                    self.a_star = a_new;
                }
                self.relinearize(t, h)?;
                let mut lin = current_lin(self)?;
                lin.converged = false;
                Ok(lin)
            }
        }
    }

    fn accept_step(&mut self, t: f64, h: f64, i: &[f64], v: &[f64]) -> Result<()> {
        let nw = self.windings();
        if i.len() != nw || v.len() != nw || i.iter().chain(v).any(|x| !x.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "accept needs {nw} finite currents (A) and voltages (V)"
            )));
        }
        let pending_ok = self.pending.as_ref().is_some_and(|p| p.t == t && p.h == h);
        if !pending_ok {
            self.compute_history(t, h)?;
        }
        let (Some(st), Some(pd)) = (self.step.as_ref(), self.pending.take()) else {
            return Err(Error::InvalidParameter("no history for this step".into()));
        };
        let asm = &self.asm;
        let lz = asm.length_z;
        let (u, a) = field_at(st, &pd, i);
        // Full-vertex values of A and ΔA.
        let full = |x: &[f64]| -> Vec<f64> {
            asm.free_index
                .iter()
                .map(|&f| if f == usize::MAX { 0.0 } else { x[f] })
                .collect()
        };
        let a_f = full(&a);
        let a_old_f = full(&self.a_old);
        let mut w_mag = 0.0;
        let mut w_num = 0.0;
        let mut p_field = 0.0;
        let window = t > self.average_from;
        let stranded_p: Vec<f64> = (0..nw)
            .map(|w| {
                if asm.stranded_measure[w] > 0.0 {
                    asm.r_winding[w] * i[w] * i[w] / (lz * asm.stranded_measure[w])
                } else {
                    0.0
                }
            })
            .collect();
        for (tix, (el, tri)) in asm.elements.iter().zip(&asm.triangles).enumerate() {
            // Written out: this loop runs over all triangles in every step, and `tri.map` is not
            // inlined reliably (measured: 1.6 times the run time of a stranded winding).
            let av = [a_f[tri[0]], a_f[tri[1]], a_f[tri[2]]];
            let dv = [
                av[0] - a_old_f[tri[0]],
                av[1] - a_old_f[tri[1]],
                av[2] - a_old_f[tri[2]],
            ];
            let gd = el.gradient(dv);
            match asm.law[tix] {
                Law::Linear(nu) => {
                    let ga = el.gradient(av);
                    w_mag += 0.5 * nu * el.area * (ga[0] * ga[0] + ga[1] * ga[1]);
                    w_num += 0.5 * nu * el.area * (gd[0] * gd[0] + gd[1] * gd[1]);
                }
                Law::Curve(_) => {
                    let (_, _, w) = element_tangent(el, asm.law[tix], &asm.curves, av);
                    w_mag += w;
                    // Dissipation estimate with the secant reluctivity of the new state.
                    let ga = el.gradient(av);
                    let nu = match asm.law[tix] {
                        Law::Curve(c) => asm.curves[c].nu(ga[0].hypot(ga[1])),
                        Law::Linear(nu) => nu,
                    };
                    w_num += 0.5 * nu * el.area * (gd[0] * gd[0] + gd[1] * gd[1]);
                }
            }
            let u_t = match (asm.owner[tix], asm.ring_owner[tix]) {
                (Some(k), _) => Some(u[k]),
                (None, Some(_)) => Some(0.0),
                _ => None,
            };
            let p = if let Some(uk) = u_t {
                if asm.axi {
                    // P_t = π·σ·[(u/2π)²·ω0 − 2·(u/2π)·Σω_i·ψ̇_i + Σω_ij·ψ̇_i·ψ̇_j] over the
                    // element volume π·Â (module docs).
                    let e = &asm.psi[tix];
                    let ud = uk / (2.0 * std::f64::consts::PI);
                    let pd = dv.map(|d| d / h);
                    let mut q = if uk == 0.0 { 0.0 } else { ud * ud * e.omega0 };
                    for a in 0..3 {
                        q -= 2.0 * ud * e.omega[a] * pd[a];
                        for b in 0..3 {
                            q += e.omega2[a][b] * pd[a] * pd[b];
                        }
                    }
                    asm.sig[tix] * q / e.area_hat
                } else {
                    // w = J/σ = u_k − ΔA/h (P1); mean of w² = (Σw_i² + (Σw_i)²)/12.
                    let wv = dv.map(|d| uk - d / h);
                    let s2: f64 = wv.iter().map(|x| x * x).sum();
                    let s = wv[0] + wv[1] + wv[2];
                    asm.sig[tix] * (s2 + s * s) / 12.0
                }
            } else if let Some(w) = asm.stranded_owner[tix] {
                stranded_p[w]
            } else {
                0.0
            };
            if u_t.is_some() {
                p_field += p * el.area;
            }
            if window {
                self.loss_sum[tix] += p * h;
            }
        }
        if window {
            self.loss_time += h;
        }
        let p_ohm = lz * p_field + (0..nw).map(|w| asm.r_dc[w] * i[w] * i[w]).sum::<f64>();
        let rec = &mut self.rec;
        rec.times_s.push(t);
        for w in 0..nw {
            rec.currents_a[w].push(i[w]);
            rec.voltages_v[w].push(v[w]);
        }
        rec.p_ohm_w.push(p_ohm);
        rec.w_mag_j.push(lz * w_mag);
        let last = rec.w_num_j.last().copied().unwrap_or(0.0);
        rec.w_num_j.push(last + lz * w_num);
        // Ring currents −cᵀ·Δψ/h (axisymmetric closed rings).
        for (k, c) in asm.ring_c.iter().enumerate() {
            let di: f64 = c
                .iter()
                .zip(a.iter().zip(&self.a_old))
                .map(|(cv, (an, ao))| cv * (an - ao))
                .sum();
            rec.ring_currents_a[k].push(-di / h);
        }
        if asm.axi {
            rec.a_wb_per_m = a_f
                .iter()
                .zip(&asm.radius)
                .map(|(psi, r)| if *r > 0.0 { psi / r } else { 0.0 })
                .collect();
            rec.psi_wb_per_rad = a_f;
        } else {
            rec.a_wb_per_m = a_f;
        }
        if self.a_h_prev.len() == 2 {
            self.a_h_prev.remove(0);
        }
        self.a_h_prev.push(pd.a_h);
        self.a_old = a.clone();
        self.a_star = a;
        self.accepted += 1;
        Ok(())
    }

    /// Gradient of the step energy Φ(a; i) of the module docs ("Damping") at the field `a`
    /// (free vertices) for the frozen winding currents `i`: K_lin·a + N_nl(a) + M_σ·Δa/h −
    /// Σ c_k·u_k(a, i) − Σ d_w·i_w, with u_k = (i_k + c_kᵀΔa/h)/G_k.
    fn energy_gradient(&mut self, h: f64, i: &[f64], a: &[f64]) -> Result<Vec<f64>> {
        if self.k_lin.is_none() {
            self.k_lin = Some(CsrMatrix::from_triplets(
                self.asm.free.len(),
                self.asm.k_trip.clone(),
            )?);
        }
        let asm = &self.asm;
        let Some(k_lin) = self.k_lin.as_ref() else {
            return Err(Error::InvalidParameter("no stiffness matrix".into()));
        };
        let mut g = k_lin.mul_vec(a)?;
        let (_, force, _) = nonlinear_terms(asm, a);
        let da: Vec<f64> = a.iter().zip(&self.a_old).map(|(x, o)| x - o).collect();
        let m_da = asm.m_mat.mul_vec(&da)?;
        for ((gv, f), m) in g.iter_mut().zip(&force).zip(&m_da) {
            *gv += f + m / h;
        }
        for (k, c) in asm.c.iter().enumerate() {
            let ik: f64 = asm.e[k].iter().zip(i).map(|(e, iw)| e * iw).sum();
            let u = (ik + dot(c, &da) / h) / asm.g[k];
            for (gv, cv) in g.iter_mut().zip(c) {
                *gv -= cv * u;
            }
        }
        for (d, iw) in asm.d.iter().zip(i) {
            for (gv, dv) in g.iter_mut().zip(d) {
                *gv -= dv * iw;
            }
        }
        Ok(g)
    }

    /// Step length α ∈ (0, 1] towards the Newton iterate `a_new` that minimises the convex
    /// step energy Φ(a* + α·δ; i), δ = a_new − a* (module docs, "Damping"): α = 1 when Φ still
    /// decreases there, else the root of dΦ/dα by the Illinois variant of regula falsi.
    fn line_search(&mut self, h: f64, i: &[f64], a_new: &[f64]) -> Result<f64> {
        let delta: Vec<f64> = a_new.iter().zip(&self.a_star).map(|(n, o)| n - o).collect();
        let a0 = self.a_star.clone();
        let slope = |alpha: f64, dev: &mut Self| -> Result<f64> {
            let a: Vec<f64> = a0.iter().zip(&delta).map(|(x, d)| x + alpha * d).collect();
            Ok(dot(&delta, &dev.energy_gradient(h, i, &a)?))
        };
        let (mut lo, mut hi) = (0.0, 1.0);
        let (mut f_lo, mut f_hi) = (slope(0.0, self)?, slope(1.0, self)?);
        if f_lo.is_nan() || f_lo >= 0.0 || f_hi <= 0.0 {
            return Ok(1.0);
        }
        // Stop at the strong-Wolfe curvature condition |φ'(α)| ≤ 0.1·|φ'(0)|.
        let tol = 0.1 * f_lo.abs();
        let mut side = 0;
        let mut alpha = 1.0;
        for _ in 0..LINE_SEARCH_ITERATIONS {
            alpha = (lo * f_hi - hi * f_lo) / (f_hi - f_lo);
            let f = slope(alpha, self)?;
            if f.abs() <= tol {
                break;
            }
            if f < 0.0 {
                lo = alpha;
                f_lo = f;
                if side == -1 {
                    f_hi *= 0.5;
                }
                side = -1;
            } else {
                hi = alpha;
                f_hi = f;
                if side == 1 {
                    f_lo *= 0.5;
                }
                side = 1;
            }
        }
        Ok(alpha.clamp(1e-6, 1.0))
    }

    /// Companion R_eq(h) of the field region (row-major, windings × windings, Ω); the same as
    /// [`CompanionDevice::resistance`]. For a non-linear device the tangent at the last
    /// accepted state.
    ///
    /// Errors: those of [`CompanionDevice::resistance`].
    pub fn companion_resistance(&mut self, h: f64) -> Result<Vec<f64>> {
        if self.asm.nonlinear {
            Self::check_h(h)?;
            self.a_star = self.a_old.clone();
            self.relinearize(f64::NAN, h)?;
        } else {
            self.prepare(h)?;
        }
        match &self.step {
            Some(s) => Ok(s.r_eq.clone()),
            None => Err(Error::InvalidParameter("no step data".into())),
        }
    }
}

/// Newton terms of the B-H triangles at the iterate `a` (free vertices): J_nl·a, the internal
/// force N_nl(a) and the tangent triplets (free rows and columns).
#[allow(clippy::type_complexity)]
fn nonlinear_terms(asm: &Assembly, a: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<(usize, usize, f64)>) {
    let nf = asm.free.len();
    let mut ja = vec![0.0; nf];
    let mut force = vec![0.0; nf];
    let mut trip = Vec::new();
    for (t, tri) in asm.triangles.iter().enumerate() {
        if !matches!(asm.law[t], Law::Curve(_)) {
            continue;
        }
        let fi = tri.map(|v| asm.free_index[v]);
        let av = fi.map(|f| if f == usize::MAX { 0.0 } else { a[f] });
        let (r, j, _) = element_tangent(&asm.elements[t], asm.law[t], &asm.curves, av);
        for p in 0..3 {
            if fi[p] == usize::MAX {
                continue;
            }
            force[fi[p]] += r[p];
            for q in 0..3 {
                ja[fi[p]] += j[p][q] * av[q];
                if fi[q] != usize::MAX {
                    trip.push((fi[p], fi[q], j[p][q]));
                }
            }
        }
    }
    (ja, force, trip)
}

impl CompanionDevice for FieldCircuitDevice<'_> {
    fn ports(&self) -> usize {
        self.windings()
    }

    /// Errors: h not finite and > 0 ([`Error::InvalidParameter`]), solver errors
    /// ([`Error::SingularMatrix`], [`Error::NoConvergence`]), [`Error::Cancelled`].
    fn resistance(&mut self, h: f64) -> Result<Vec<f64>> {
        self.companion_resistance(h)
    }

    fn history(&mut self, t: f64, h: f64) -> Result<Vec<f64>> {
        self.compute_history(t, h)
    }

    fn accept(&mut self, t: f64, h: f64, currents: &[f64], voltages: &[f64]) -> Result<()> {
        self.accept_step(t, h, currents, voltages)
    }

    fn is_nonlinear(&self) -> bool {
        self.asm.nonlinear
    }

    fn linearize(&mut self, t: f64, h: f64, currents: Option<&[f64]>) -> Result<Linearization> {
        self.linearize_step(t, h, currents)
    }
}

/// Current-driven run: the winding currents are prescribed, `currents[k][w]` (A) of winding w
/// at t = (k + 1)·h (s, `h` finite and > 0; the run starts de-energised at t = 0 with i = 0).
/// The port voltages follow from the companion, v = R_eq·i + v_hist. `average_from` (s) as in
/// [`FieldCircuitDevice::new`].
///
/// Errors ([`Error::InvalidParameter`]): no step, a step without one finite current per
/// winding, the errors of [`FieldCircuitDevice::new`] and of the solver.
pub fn run_current_driven(
    problem: &TransientProblem<'_>,
    h: f64,
    currents: &[Vec<f64>],
    average_from: f64,
) -> Result<TransientFieldResult> {
    let mut dev = FieldCircuitDevice::new(problem, average_from)?;
    drive(&mut dev, h, currents)
}

/// [`run_current_driven`] with a progress observer ([`crate::observe`], one observer step per
/// time step); [`crate::observe::Control::Stop`] ends the run with [`Error::Cancelled`].
///
/// Errors: those of [`run_current_driven`], plus [`Error::Cancelled`].
pub fn run_current_driven_observed(
    problem: &TransientProblem<'_>,
    h: f64,
    currents: &[Vec<f64>],
    average_from: f64,
    observer: Observer<'_>,
) -> Result<TransientFieldResult> {
    let mut dev =
        FieldCircuitDevice::with_observer(problem, average_from, observer, currents.len())?;
    let r = drive(&mut dev, h, currents)?;
    dev.finish()?;
    Ok(r)
}

/// Current-driven run of `dev` (linear or non-linear, see [`run_current_driven`]): each step
/// of a non-linear device is iterated by Newton at the prescribed currents.
///
/// Errors: those of [`run_current_driven`]; [`Error::NoConvergence`] when a non-linear step
/// does not converge in [`jouleon_core::circuit::MAX_NEWTON_ITERATIONS`] linearisations.
pub fn drive(
    dev: &mut FieldCircuitDevice<'_>,
    h: f64,
    currents: &[Vec<f64>],
) -> Result<TransientFieldResult> {
    let nw = dev.windings();
    if currents.is_empty() {
        return Err(Error::InvalidParameter(
            "a current-driven run needs at least one step".into(),
        ));
    }
    let r_eq_linear = dev.companion_resistance(h)?;
    for (k, i) in currents.iter().enumerate() {
        if i.len() != nw || i.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "step {k}: need {nw} finite winding currents in A, got {i:?}"
            )));
        }
        let t = (k + 1) as f64 * h;
        let (r_eq, v_hist) = if dev.is_nonlinear() {
            let mut lin = dev.linearize_step(t, h, None)?;
            let mut n = 0;
            while !lin.converged {
                n += 1;
                if n > MAX_NEWTON_ITERATIONS {
                    return Err(Error::NoConvergence {
                        iterations: MAX_NEWTON_ITERATIONS,
                    });
                }
                lin = dev.linearize_step(t, h, Some(i))?;
            }
            (lin.r_eq, lin.v_hist)
        } else {
            (r_eq_linear.clone(), dev.compute_history(t, h)?)
        };
        let v: Vec<f64> = (0..nw)
            .map(|w| v_hist[w] + (0..nw).map(|q| r_eq[w * nw + q] * i[q]).sum::<f64>())
            .collect();
        dev.accept_step(t, h, i, &v)?;
    }
    Ok(dev.result())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Geometry, ModelKind, Polygon, Region};
    use crate::mesh::{mesh_geometry, MeshOptions};

    type Table = Vec<(MaterialId, f64)>;

    /// Copper strip 2 mm × 4 mm under an air layer, A = 0 on the top edge, plus a second
    /// copper strip (floating unless listed) and a stranded block.
    fn strips() -> (Mesh, Table, Table) {
        let regions = vec![
            Region::new(
                RegionId(0),
                MaterialId(0),
                Polygon::rectangle(0.0, 0.0, 0.002, 0.004).unwrap(),
            ),
            Region::new(
                RegionId(1),
                MaterialId(1),
                Polygon::rectangle(0.0, 0.004, 0.006, 0.005).unwrap(),
            ),
            Region::new(
                RegionId(2),
                MaterialId(0),
                Polygon::rectangle(0.002, 0.0, 0.004, 0.004).unwrap(),
            ),
            Region::new(
                RegionId(3),
                MaterialId(0),
                Polygon::rectangle(0.004, 0.0, 0.006, 0.004).unwrap(),
            ),
        ];
        let geo = Geometry::new(ModelKind::Planar { length_z: 1.0 }, regions).unwrap();
        let mesh = mesh_geometry(
            &geo,
            &MeshOptions {
                max_area: Some(2e-8),
                ..MeshOptions::default()
            },
        )
        .unwrap();
        (
            mesh,
            vec![(MaterialId(0), 1.0), (MaterialId(1), 1.0)],
            vec![(MaterialId(0), 5.8e7)],
        )
    }

    fn top() -> DirichletBoundary {
        DirichletBoundary::Segment {
            from: Point2::new(0.0, 0.005),
            to: Point2::new(0.006, 0.005),
        }
    }

    use crate::geometry::Point2;

    #[test]
    fn energy_identity_and_reciprocity_with_two_windings() {
        // Winding 0: solid strip 0; winding 1: stranded block 3 (5 turns, 0.1 Ω);
        // strip 2 floats. The discrete BE identity Σ v·i·h = ΔW + P·h + D holds per step
        // (module docs), R_eq is symmetric (reciprocity of the linear field), and the
        // floating strip carries zero net current: G·u − cᵀΔA/h = 0.
        let (mesh, mu, sigma) = strips();
        let windings = vec![
            Winding {
                solid: vec![EddyConductor {
                    regions: vec![RegionId(0)],
                    positive: true,
                }],
                stranded: vec![],
                r_dc: 0.0,
                r_lead: 0.0,
            },
            Winding {
                solid: vec![],
                stranded: vec![CoilPart {
                    regions: vec![RegionId(3)],
                    turns: 5.0,
                    positive: false,
                }],
                r_dc: 0.1,
                r_lead: 0.0,
            },
        ];
        let d = top();
        let p = TransientProblem {
            mesh: &mesh,
            mu_r: &mu,
            sigma: &sigma,
            windings: &windings,
            dirichlet: &d,
            length_z: 0.5,
        };
        let h = 2e-5;
        let currents: Vec<Vec<f64>> = (1..=40)
            .map(|k| {
                let t = k as f64 * h;
                vec![(2e3 * t).sin() * 10.0, 3.0 * (1.0 - (-t / 2e-4).exp())]
            })
            .collect();
        let mut dev = FieldCircuitDevice::new(&p, 0.0).unwrap();
        let r = dev.companion_resistance(h).unwrap();
        assert!((r[1] / r[2] - 1.0).abs() < 1e-8, "{r:?}");
        let res = run_current_driven(&p, h, &currents, 0.0).unwrap();
        for k in 1..res.times_s.len() {
            let vi: f64 = (0..2)
                .map(|w| res.voltages_v[w][k] * res.currents_a[w][k])
                .sum::<f64>()
                * h;
            let rhs = res.w_mag_j[k] - res.w_mag_j[k - 1]
                + res.p_ohm_w[k] * h
                + (res.w_num_j[k] - res.w_num_j[k - 1]);
            let scale = vi.abs().max(rhs.abs()).max(1e-30);
            assert!((vi - rhs).abs() < 1e-8 * scale, "step {k}: {vi} vs {rhs}");
        }
        // The loss density integrates to the mean loss (l_z·∫p dA = mean P).
        let mean_p: f64 = res.p_ohm_w[1..].iter().sum::<f64>() / 40.0;
        let int: f64 = res
            .loss_density_w_per_m3
            .iter()
            .enumerate()
            .map(|(t, pd)| pd * mesh.triangle_area(t) * 0.5)
            .sum();
        assert!((int / mean_p - 1.0).abs() < 1e-9, "{int} vs {mean_p}");
        // The floating strip has eddy losses (it sees the changing field).
        let floating: f64 = (0..mesh.triangles.len())
            .filter(|&t| mesh.triangle_regions[t] == RegionId(2))
            .map(|t| res.loss_density_w_per_m3[t])
            .sum();
        assert!(floating > 0.0);
    }

    #[test]
    fn input_errors() {
        let (mesh, mu, sigma) = strips();
        let good = vec![Winding {
            solid: vec![EddyConductor {
                regions: vec![RegionId(0)],
                positive: true,
            }],
            stranded: vec![],
            r_dc: 0.0,
            r_lead: 0.0,
        }];
        let d = top();
        let p = TransientProblem {
            mesh: &mesh,
            mu_r: &mu,
            sigma: &sigma,
            windings: &good,
            dirichlet: &d,
            length_z: 1.0,
        };
        assert!(FieldCircuitDevice::new(&p, 0.0).is_ok());
        assert!(FieldCircuitDevice::new(&p, f64::NAN).is_err());
        assert!(FieldCircuitDevice::new(&TransientProblem { length_z: 0.0, ..p }, 0.0).is_err());
        assert!(FieldCircuitDevice::new(&TransientProblem { windings: &[], ..p }, 0.0).is_err());
        let air = vec![Winding {
            solid: vec![EddyConductor {
                regions: vec![RegionId(1)],
                positive: true,
            }],
            stranded: vec![],
            r_dc: 0.0,
            r_lead: 0.0,
        }];
        assert!(FieldCircuitDevice::new(
            &TransientProblem {
                windings: &air,
                ..p
            },
            0.0
        )
        .is_err());
        let twice = vec![Winding {
            solid: vec![EddyConductor {
                regions: vec![RegionId(0)],
                positive: true,
            }],
            stranded: vec![CoilPart {
                regions: vec![RegionId(0)],
                turns: 1.0,
                positive: true,
            }],
            r_dc: 0.0,
            r_lead: 0.0,
        }];
        assert!(FieldCircuitDevice::new(
            &TransientProblem {
                windings: &twice,
                ..p
            },
            0.0
        )
        .is_err());
        let none = DirichletBoundary::Regions(vec![RegionId(9)]);
        assert!(FieldCircuitDevice::new(
            &TransientProblem {
                dirichlet: &none,
                ..p
            },
            0.0
        )
        .is_err());
        assert!(run_current_driven(&p, 0.0, &[vec![1.0]], 0.0).is_err());
        assert!(run_current_driven(&p, 1e-5, &[vec![1.0, 2.0]], 0.0).is_err());
        assert!(run_current_driven(&p, 1e-5, &[], 0.0).is_err());
        // Cancellation.
        let mut stop = |_: crate::observe::SolveProgress| crate::observe::Control::Stop;
        assert_eq!(
            run_current_driven_observed(&p, 1e-5, &[vec![1.0]], 0.0, &mut stop).unwrap_err(),
            Error::Cancelled
        );
        let mut fr = Vec::new();
        let mut go = |s: crate::observe::SolveProgress| {
            fr.push(s.fraction);
            crate::observe::Control::Continue
        };
        run_current_driven_observed(&p, 1e-5, &[vec![1.0], vec![2.0]], 0.0, &mut go).unwrap();
        assert!(fr.windows(2).all(|w| w[1] >= w[0]));
        assert_eq!(fr.last(), Some(&1.0));
    }
}
