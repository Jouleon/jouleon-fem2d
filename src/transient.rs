//! Transient magnetodynamics (formulation F5, planar, linear materials, backward Euler) with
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
//! with the Jacobi-PCG solver ([`crate::sparse`]); per step one more solve gives the history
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
//! **Start.** The field starts de-energised (A = 0, i = 0 at t = 0).
//!
//! References: J. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley 2014,
//! §8.3 and ch. 9 (time-domain eddy currents); P. P. Silvester, R. L. Ferrari, *Finite Elements
//! for Electrical Engineers*, 3rd ed., Cambridge 1996, ch. 9 (current-driven conductors);
//! P. Dular et al., "A natural method for coupling circuit equations with magnetodynamic
//! finite element models", IEEE Trans. Magn. 34(5), 1998 (stranded and solid conductors in a
//! circuit); Vlach & Singhal, *Computer Methods for Circuit Analysis and Design*, 2nd ed.,
//! ch. 13 (companion models).

use jouleon_core::circuit::CompanionDevice;
use jouleon_core::{Error, Result};

use crate::constants::MU_0;
use crate::eddy::{DirichletBoundary, EddyConductor};
use crate::fe::P1Element;
use crate::geometry::{MaterialId, RegionId};
use crate::magnetostatics::CoilPart;
use crate::mesh::Mesh;
use crate::observe::{unobserved, Observer, Tracker};
use crate::sparse::{solve_cg_tracked, CgOptions, CsrMatrix};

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
    /// Vector potential A per mesh vertex at the last time point, Wb/m.
    pub a_wb_per_m: Vec<f64>,
    /// Number of mesh vertices.
    pub vertices: usize,
    /// Number of mesh triangles.
    pub triangles: usize,
    /// Number of PCG solves of the run (conductor solves per step size plus one history solve
    /// per step that was not already converged from its start vector; diagnostic).
    pub pcg_solves: usize,
}

/// Assembled data that does not depend on h.
#[derive(Debug, Clone)]
struct Assembly {
    triangles: Vec<[usize; 3]>,
    elements: Vec<P1Element>,
    nu: Vec<f64>,
    /// σ per triangle in S/m (0 in stranded parts).
    sig: Vec<f64>,
    /// Solid conductor per triangle (listed first, then floating).
    owner: Vec<Option<usize>>,
    /// Winding of the stranded part per triangle.
    stranded_owner: Vec<Option<usize>>,
    /// Stranded area per winding in m².
    stranded_area: Vec<f64>,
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

fn assemble(p: &TransientProblem<'_>) -> Result<Assembly> {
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
    let mut nu = Vec::with_capacity(nt);
    let mut sig = Vec::with_capacity(nt);
    for &m in &mesh.triangle_materials {
        let mu_r = lookup(p.mu_r, m)
            .ok_or_else(|| Error::InvalidParameter(format!("no mu_r for material {}", m.0)))?;
        if !(mu_r > 0.0 && mu_r.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "mu_r of material {} must be finite and > 0, got {mu_r}",
                m.0
            )));
        }
        let s = lookup(p.sigma, m).unwrap_or(0.0);
        if !(s >= 0.0 && s.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "sigma of material {} must be finite and >= 0 S/m, got {s}",
                m.0
            )));
        }
        nu.push(1.0 / (MU_0 * mu_r));
        sig.push(s);
    }
    let mut elements = Vec::with_capacity(nt);
    for t in 0..nt {
        elements.push(P1Element::of(mesh, t)?);
    }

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
            let s: f64 = ts.iter().map(|&t| elements[t].area).sum();
            if ts.is_empty() || s <= 0.0 {
                return Err(Error::InvalidParameter(format!(
                    "winding {w} stranded part {k}: regions {:?} have no triangles",
                    part.regions.iter().map(|r| r.0).collect::<Vec<_>>()
                )));
            }
            stranded_area[w] += s;
            let j = if part.positive { 1.0 } else { -1.0 } * part.turns / s;
            for t in ts {
                stranded_owner[t] = Some(w);
                sig[t] = 0.0;
                for &v in &mesh.triangles[t] {
                    d_full[w][v] += j * elements[t].area / 3.0;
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
    for t in 0..nt {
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
    let fixed = p.dirichlet.vertices(mesh);
    if fixed.is_empty() {
        return Err(Error::InvalidParameter(
            "no Dirichlet boundary (A = 0): the selection has no domain-boundary vertex".into(),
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
    let mut g = vec![0.0; nc];
    for t in 0..nt {
        let el = &elements[t];
        let ke = el.stiffness(nu[t]);
        let tri = mesh.triangles[t];
        let ms = sig[t] * el.area / 12.0;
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
                k_trip.push((fi, fj, ke[i][j]));
                if ms > 0.0 {
                    m_trip.push((fi, fj, if i == j { 2.0 * ms } else { ms }));
                }
            }
        }
        if let Some(k) = owner[t] {
            g[k] += sig[t] * el.area;
            for &v in &tri {
                c_full[k][v] += sig[t] * el.area / 3.0;
            }
        }
    }
    let m_mat = CsrMatrix::from_triplets(nf, m_trip.clone())?;
    let restrict = |full: &Vec<f64>| -> Vec<f64> { free.iter().map(|&v| full[v]).collect() };
    let c = c_full.iter().map(restrict).collect();
    let d = d_full.iter().map(restrict).collect();
    Ok(Assembly {
        triangles: mesh.triangles.clone(),
        elements,
        nu,
        sig,
        owner,
        stranded_owner,
        stranded_area,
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
/// tolerance relative to ‖b‖). Returns the solution and the iteration count.
fn solve_from(
    s: &CsrMatrix,
    b: &[f64],
    guess: Option<&[f64]>,
    tracker: &mut Tracker<'_>,
) -> Result<(Vec<f64>, usize)> {
    let b_norm = dot(b, b).sqrt();
    if b_norm == 0.0 {
        return Ok((vec![0.0; b.len()], 0));
    }
    let Some(x0) = guess else {
        let x = solve_cg_tracked(
            s,
            b,
            &CgOptions {
                rel_tol: CG_TOL,
                max_iter: None,
            },
            tracker,
        )?;
        return Ok((x, 1));
    };
    let sx = s.mul_vec(x0)?;
    let r: Vec<f64> = b.iter().zip(&sx).map(|(b, v)| b - v).collect();
    let r_norm = dot(&r, &r).sqrt();
    if r_norm <= CG_TOL * b_norm {
        return Ok((x0.to_vec(), 0));
    }
    let dx = solve_cg_tracked(
        s,
        &r,
        &CgOptions {
            rel_tol: (CG_TOL * b_norm / r_norm).min(0.5),
            max_iter: None,
        },
        tracker,
    )?;
    Ok((x0.iter().zip(&dx).map(|(a, b)| a + b).collect(), 1))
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
}

impl std::fmt::Debug for FieldCircuitDevice<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FieldCircuitDevice")
            .field("windings", &self.asm.r_dc.len())
            .field("vertices", &self.asm.nv)
            .field("accepted", &self.accepted)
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
        if !average_from.is_finite() {
            return Err(Error::InvalidParameter(format!(
                "average_from must be finite s, got {average_from}"
            )));
        }
        let asm = assemble(problem)?;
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
            vertices: asm.nv,
            triangles: nt,
            pcg_solves: 0,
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

    fn prepare(&mut self, h: f64) -> Result<()> {
        if !(h > 0.0 && h.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "h must be finite and > 0 s, got {h}"
            )));
        }
        if self.step.as_ref().is_some_and(|s| s.h == h) {
            return Ok(());
        }
        let asm = &self.asm;
        let nf = asm.free.len();
        let nc = asm.c.len();
        let nw = asm.d.len();
        let lz = asm.length_z;
        let mut trip = asm.k_trip.clone();
        trip.extend(asm.m_trip.iter().map(|&(i, j, m)| (i, j, m / h)));
        let s = CsrMatrix::from_triplets(nf, trip)?;
        let mut iterations = 0;
        let (x, y) = track(&mut self.tracker, |t| {
            if self.accepted == 0 {
                t.begin_step(0)?;
            }
            let n = nc + nw;
            let mut x = Vec::with_capacity(nc);
            for (k, c) in asm.c.iter().enumerate() {
                let (v, it) = t.part(k, n, |t| solve_from(&s, c, None, t))?;
                iterations += it;
                x.push(v);
            }
            let mut y = Vec::with_capacity(nw);
            for (w, d) in asm.d.iter().enumerate() {
                let (v, it) = t.part(nc + w, n, |t| solve_from(&s, d, None, t))?;
                iterations += it;
                y.push(v);
            }
            Ok((x, y))
        })?;
        self.rec.pcg_solves += iterations;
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
        self.step = Some(StepData {
            h,
            s,
            x,
            y,
            q_inv,
            u_i,
            dx,
            r_eq,
        });
        self.pending = None;
        Ok(())
    }

    fn compute_history(&mut self, t: f64, h: f64) -> Result<Vec<f64>> {
        self.prepare(h)?;
        if let Some(p) = &self.pending {
            if p.t == t && p.h == h {
                return Ok(p.v_hist.clone());
            }
        }
        let Some(st) = self.step.as_ref() else {
            return Err(Error::InvalidParameter("no step data".into()));
        };
        let asm = &self.asm;
        let nc = asm.c.len();
        let nw = asm.d.len();
        let lz = asm.length_z;
        let mut b = asm.m_mat.mul_vec(&self.a_old)?;
        b.iter_mut().for_each(|v| *v /= h);
        // Start vector: linear extrapolation of the last two history solutions.
        let guess: Option<Vec<f64>> = match self.a_h_prev.as_slice() {
            [.., p1, p2] => Some(p1.iter().zip(p2).map(|(a, b)| 2.0 * b - a).collect()),
            [p] => Some(p.clone()),
            [] => None,
        };
        let step_index = self.accepted;
        let (a_h, it) = track(&mut self.tracker, |tr| {
            tr.begin_step(step_index)?;
            solve_from(&st.s, &b, guess.as_deref(), tr)
        })?;
        self.rec.pcg_solves += it;
        let diff: Vec<f64> = a_h.iter().zip(&self.a_old).map(|(a, o)| a - o).collect();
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
        self.pending = Some(Pending {
            t,
            h,
            a_h,
            u0,
            v_hist: v_hist.clone(),
        });
        Ok(v_hist)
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
        let nc = asm.c.len();
        let lz = asm.length_z;
        let u: Vec<f64> = (0..nc)
            .map(|k| pd.u0[k] + (0..nw).map(|w| st.u_i[k][w] * i[w]).sum::<f64>())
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
                if asm.stranded_area[w] > 0.0 {
                    asm.r_winding[w] * i[w] * i[w] / (lz * asm.stranded_area[w])
                } else {
                    0.0
                }
            })
            .collect();
        for (tix, (el, tri)) in asm.elements.iter().zip(&asm.triangles).enumerate() {
            let av = tri.map(|v| a_f[v]);
            let dv = tri.map(|v| a_f[v] - a_old_f[v]);
            let ga = el.gradient(av);
            let gd = el.gradient(dv);
            w_mag += 0.5 * asm.nu[tix] * el.area * (ga[0] * ga[0] + ga[1] * ga[1]);
            w_num += 0.5 * asm.nu[tix] * el.area * (gd[0] * gd[0] + gd[1] * gd[1]);
            let p = if let Some(k) = asm.owner[tix] {
                // w = J/σ = u_k − ΔA/h (P1); mean of w² = (Σw_i² + (Σw_i)²)/12.
                let wv = dv.map(|d| u[k] - d / h);
                let s2: f64 = wv.iter().map(|x| x * x).sum();
                let s = wv[0] + wv[1] + wv[2];
                asm.sig[tix] * (s2 + s * s) / 12.0
            } else if let Some(w) = asm.stranded_owner[tix] {
                stranded_p[w]
            } else {
                0.0
            };
            if asm.owner[tix].is_some() {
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
        rec.a_wb_per_m = a_f;
        if self.a_h_prev.len() == 2 {
            self.a_h_prev.remove(0);
        }
        self.a_h_prev.push(pd.a_h);
        self.a_old = a;
        self.accepted += 1;
        Ok(())
    }

    /// Companion R_eq(h) of the field region (row-major, windings × windings, Ω); the same as
    /// [`CompanionDevice::resistance`].
    ///
    /// Errors: those of [`CompanionDevice::resistance`].
    pub fn companion_resistance(&mut self, h: f64) -> Result<Vec<f64>> {
        self.prepare(h)?;
        match &self.step {
            Some(s) => Ok(s.r_eq.clone()),
            None => Err(Error::InvalidParameter("no step data".into())),
        }
    }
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

fn drive(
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
    let r_eq = dev.companion_resistance(h)?;
    for (k, i) in currents.iter().enumerate() {
        if i.len() != nw || i.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "step {k}: need {nw} finite winding currents in A, got {i:?}"
            )));
        }
        let t = (k + 1) as f64 * h;
        let v_hist = dev.compute_history(t, h)?;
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
