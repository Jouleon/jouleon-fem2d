//! Axisymmetric transient magnetodynamics (formulation F5 on the r–z plane, linear materials,
//! backward Euler) with solid rings and stranded coils, current driven (V20-FEM-02).
//!
//! **Field equation** for the azimuthal vector potential A_φ(r, z) (Wb/m), as in
//! [`crate::axisymmetric`]: ∇×(ν∇×A) = J_φ with, in a solid conductor k,
//! J_φ = σ_k·(u_k/(2π·r) − ∂A/∂t): u_k (V) is the loop voltage applied around the ring (one
//! unknown per conductor, E_φ = u_k/(2π·r)), so the DC current density falls off as 1/r. A
//! stranded part p of a winding has N_p turns spread uniformly over its meshed r–z area S_p
//! (J_φ = ±N_p·i/S_p, no eddy currents); its resistance is the winding's R_s.
//!
//! **Discretisation.** P1 elements with the 2π·r weighting: K the axisymmetric stiffness of
//! [`crate::axisymmetric`], M_σ = 2π∫σ·λ_iλ_j·r dA (consistent mass), c_k,v = ∫_{S_k} σ·λ_v dA
//! (the 2π·r of the volume cancels the 1/(2π·r) of E_φ), the ring conductance
//! G_k = ∫_{S_k} σ/(2π·r) dA (S, degree-4 quadrature; for a rectangular section
//! r_1 … r_2 of height b: G = σ·b·ln(r_2/r_1)/(2π)) and the stranded load d_w,v =
//! Σ_p ±N_p/S_p·2π∫_{S_p} λ_v·r dA. Backward Euler with step h:
//!
//! (K + M_σ/h)·A = M_σ·A_old/h + Σ_k c_k·u_k + Σ_w d_w·i_w,
//! G_k·u_k − c_kᵀ·(A − A_old)/h = ±i_w (the current of conductor k's winding).
//!
//! A = 0 on the axis and on the Dirichlet boundary. The conductor unknowns are eliminated by
//! the Schur complement as in [`crate::transient`] (X_k = S⁻¹c_k, Y_w = S⁻¹d_w once, one
//! history solve per step). The port voltage of winding w (passive sign) is
//!
//! v_w = Σ_{k∈w} ±u_k + R_s,w·i_w + d_wᵀ(A − A_old)/h,
//!
//! the last term dψ/dt of the stranded flux linkage ψ_w = d_wᵀA (whole body). For a slow
//! current ramp i = k·t the response approaches v = R_dc·i + L_dc·k, R_dc = 1/G for a single
//! ring and L_dc its DC inductance.
//!
//! **Start.** The field starts de-energised (A = 0, i = 0 at t = 0). Floating conductors
//! (conducting regions in no winding) are not supported in the axisymmetric model.
//!
//! References: J. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley 2014,
//! §4.6 and ch. 9; P. Dular et al., IEEE Trans. Magn. 34(5), 1998 (circuit coupling of solid
//! and stranded conductors); F. W. Grover, *Inductance Calculations*, Dover 1946/2004, ch. 13
//! (single-turn circular loop).

use std::f64::consts::PI;

use jouleon_core::{Error, Result};

use crate::axisymmetric::{assemble_axisymmetric, coil_load};
use crate::constants::MU_0;
use crate::electrostatics::dot;
use crate::fe::{barycentric_point, P1Element, TRI_QUAD_DEG4};
use crate::geometry::{MaterialId, RegionId};
use crate::magnetostatics::{material_value, Coil, CoilPart};
use crate::mesh::Mesh;
use crate::poisson::solve_dirichlet;
use crate::sparse::CgOptions;
use crate::thermal::{add_scaled, ThermalGeometry, Weights};

/// Relative residual of every PCG solve (dimensionless).
const CG_TOL: f64 = 1e-11;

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
    /// Ohmic loss in W of the step ending at t_k (rings ∫σ·E²·2πr dA plus Σ R_s·i²).
    pub p_ohm_w: Vec<f64>,
    /// Magnetic energy ½·AᵀKA in J at t_k.
    pub w_mag_j: Vec<f64>,
    /// Time-averaged loss density per triangle over the run, W/m³: rings the volume mean of
    /// σ·E², stranded parts (R_s − R_lead)·i²/V_w uniform over the stranded volume V_w of the
    /// winding; 0 elsewhere.
    pub loss_density_w_per_m3: Vec<f64>,
    /// A_φ per vertex at the last time point, Wb/m.
    pub a_wb_per_m: Vec<f64>,
}

/// Small dense solve with partial pivoting.
fn solve_small(mut m: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let p = (c..n)
            .max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs()))
            .unwrap_or(c);
        if !(m[p][c].abs() > 0.0 && m[p][c].is_finite()) {
            return Err(Error::SingularMatrix);
        }
        m.swap(c, p);
        b.swap(c, p);
        let pivot = m[c].clone();
        for r in c + 1..n {
            let f = m[r][c] / pivot[c];
            for (x, pk) in m[r].iter_mut().zip(&pivot).skip(c) {
                *x -= f * pk;
            }
            b[r] -= f * b[c];
        }
    }
    let mut x = vec![0.0; n];
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|k| m[c][k] * x[k]).sum();
        x[c] = (b[c] - s) / m[c][c];
    }
    Ok(x)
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
    let mesh = problem.mesh;
    let (nv, nt) = (mesh.vertices.len(), mesh.triangles.len());
    let nw = problem.windings.len();
    if nw == 0 {
        return Err(Error::InvalidParameter(
            "the axisymmetric transient needs at least one winding".into(),
        ));
    }
    if !(h > 0.0 && h.is_finite()) || currents.is_empty() {
        return Err(Error::InvalidParameter(format!(
            "need a finite step h > 0 s and at least one step, got h = {h} s"
        )));
    }
    let w = Weights::new(mesh, ThermalGeometry::Axisymmetric)?;
    let nu = mesh
        .triangle_materials
        .iter()
        .map(|&m| material_value(problem.mu_r, m, "mu_r").map(|mu_r| 1.0 / (MU_0 * mu_r)))
        .collect::<Result<Vec<f64>>>()?;
    let k_mat = assemble_axisymmetric(mesh, &nu)?;

    // Conductors.
    let mut used: Vec<RegionId> = Vec::new();
    let mut claim = |r: RegionId| -> Result<()> {
        if used.contains(&r) {
            return Err(Error::InvalidParameter(format!(
                "region {} is used by two conductors",
                r.0
            )));
        }
        used.push(r);
        Ok(())
    };
    let mut sigma_t = vec![0.0; nt];
    let mut owner: Vec<Option<usize>> = vec![None; nt];
    let mut c_vec: Vec<Vec<f64>> = Vec::new();
    let mut g_k: Vec<f64> = Vec::new();
    let mut cond_of: Vec<(usize, f64)> = Vec::new(); // (winding, ±1)
    let mut d_vec: Vec<Vec<f64>> = Vec::with_capacity(nw);
    let mut strand_owner: Vec<Option<usize>> = vec![None; nt];
    let mut strand_volume = vec![0.0; nw];
    for (wi, wd) in problem.windings.iter().enumerate() {
        if wd.solid.is_empty() && wd.stranded.is_empty() {
            return Err(Error::InvalidParameter(format!(
                "winding {wi} has no conductor"
            )));
        }
        if !(wd.r_dc >= 0.0 && wd.r_dc.is_finite() && wd.r_lead >= 0.0 && wd.r_lead <= wd.r_dc) {
            return Err(Error::InvalidParameter(format!(
                "winding {wi}: need finite 0 <= r_lead <= r_dc Ω, got r_dc = {}, r_lead = {}",
                wd.r_dc, wd.r_lead
            )));
        }
        for sc in &wd.solid {
            if !(sc.sigma > 0.0 && sc.sigma.is_finite()) {
                return Err(Error::InvalidParameter(format!(
                    "winding {wi}: ring sigma must be finite and > 0 S/m, got {}",
                    sc.sigma
                )));
            }
            for &r in &sc.regions {
                claim(r)?;
            }
            let k = c_vec.len();
            let mut c = vec![0.0; nv];
            let mut g = 0.0;
            for (t, tri) in mesh.triangles.iter().enumerate() {
                if !sc.regions.contains(&mesh.triangle_regions[t]) {
                    continue;
                }
                let p = tri.map(|v| mesh.vertices[v]);
                if p.iter().any(|q| q.x <= 0.0) {
                    return Err(Error::InvalidParameter(format!(
                        "winding {wi}: a solid ring must lie at r > 0 (region {})",
                        mesh.triangle_regions[t].0
                    )));
                }
                let a = P1Element::of(mesh, t)?.area;
                for &v in tri {
                    c[v] += sc.sigma * a / 3.0;
                }
                g += TRI_QUAD_DEG4
                    .iter()
                    .map(|(l, wq)| wq * a * sc.sigma / (2.0 * PI * barycentric_point(p, *l).x))
                    .sum::<f64>();
                sigma_t[t] = sc.sigma;
                owner[t] = Some(k);
            }
            if g <= 0.0 {
                return Err(Error::InvalidParameter(format!(
                    "winding {wi}: a solid ring has no triangles"
                )));
            }
            c_vec.push(c);
            g_k.push(g);
            cond_of.push((wi, if sc.positive { 1.0 } else { -1.0 }));
        }
        if wd.stranded.is_empty() {
            d_vec.push(vec![0.0; nv]);
        } else {
            for p in &wd.stranded {
                for &r in &p.regions {
                    claim(r)?;
                }
            }
            let (d, _) = coil_load(
                mesh,
                &Coil {
                    parts: wd.stranded.clone(),
                },
                wi,
            )?;
            d_vec.push(d);
            for (t, &r) in mesh.triangle_regions.iter().enumerate() {
                if wd.stranded.iter().any(|p| p.regions.contains(&r)) {
                    strand_owner[t] = Some(wi);
                    strand_volume[wi] += w.measure(t);
                }
            }
        }
    }
    let nc = c_vec.len();

    // Fixed vertices: Dirichlet boundary and axis.
    let mut fixed = mesh.region_boundary_vertices(problem.dirichlet);
    fixed.extend((0..nv).filter(|&v| mesh.vertices[v].x == 0.0));
    fixed.sort_unstable();
    fixed.dedup();
    if fixed.is_empty() {
        return Err(Error::InvalidParameter(
            "no vertex with A_phi = 0 (neither on the axis nor on the Dirichlet boundary)".into(),
        ));
    }
    let zeros = vec![0.0; fixed.len()];
    let is_fixed = {
        let mut f = vec![false; nv];
        for &v in &fixed {
            f[v] = true;
        }
        f
    };
    let m_mat = w.mass(mesh, &sigma_t)?;
    let s_mat = add_scaled(nv, &[(1.0, &k_mat), (1.0 / h, &m_mat)])?;
    let cg = CgOptions {
        rel_tol: CG_TOL,
        max_iter: None,
    };
    let solve = |b: &[f64]| -> Result<Vec<f64>> {
        if b.iter().enumerate().all(|(v, x)| is_fixed[v] || *x == 0.0) {
            return Ok(vec![0.0; nv]);
        }
        solve_dirichlet(&s_mat, b, &fixed, &zeros, &cg)
    };
    let x: Vec<Vec<f64>> = c_vec.iter().map(|c| solve(c)).collect::<Result<_>>()?;
    let y: Vec<Vec<f64>> = d_vec.iter().map(|d| solve(d)).collect::<Result<_>>()?;
    let q_mat: Vec<Vec<f64>> = (0..nc)
        .map(|k| {
            (0..nc)
                .map(|j| (if k == j { g_k[k] } else { 0.0 }) - dot(&c_vec[k], &x[j]) / h)
                .collect()
        })
        .collect();

    let mut res = AxisymmetricTransientResult {
        times_s: vec![0.0],
        currents_a: vec![vec![0.0]; nw],
        voltages_v: vec![vec![0.0]; nw],
        p_ohm_w: vec![0.0],
        w_mag_j: vec![0.0],
        loss_density_w_per_m3: vec![0.0; nt],
        a_wb_per_m: vec![0.0; nv],
    };
    let mut a_old = vec![0.0; nv];
    let mut loss_sum = vec![0.0; nt];
    for (step, i) in currents.iter().enumerate() {
        if i.len() != nw || i.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "step {step}: need {nw} finite winding currents in A, got {i:?}"
            )));
        }
        let hist: Vec<f64> = m_mat.mul_vec(&a_old)?.iter().map(|x| x / h).collect();
        let a_h = solve(&hist)?;
        // A without the conductor terms: A_h + Σ Y_w·i_w.
        let mut a0 = a_h;
        for (yw, iw) in y.iter().zip(i) {
            for (a, yv) in a0.iter_mut().zip(yw) {
                *a += yv * iw;
            }
        }
        let diff0: Vec<f64> = a0.iter().zip(&a_old).map(|(a, b)| a - b).collect();
        let rhs: Vec<f64> = (0..nc)
            .map(|k| cond_of[k].1 * i[cond_of[k].0] + dot(&c_vec[k], &diff0) / h)
            .collect();
        let u = if nc > 0 {
            solve_small(q_mat.clone(), rhs)?
        } else {
            Vec::new()
        };
        let mut a = a0;
        for (xk, uk) in x.iter().zip(&u) {
            for (av, xv) in a.iter_mut().zip(xk) {
                *av += xv * uk;
            }
        }
        if let Some(v) = a.iter().position(|x| !x.is_finite()) {
            return Err(Error::NonFinite(format!("A_phi of vertex {v}")));
        }
        let da: Vec<f64> = a.iter().zip(&a_old).map(|(p, q)| (p - q) / h).collect();
        // Port voltages.
        for wi in 0..nw {
            let mut v = problem.windings[wi].r_dc * i[wi] + dot(&d_vec[wi], &da);
            for k in 0..nc {
                if cond_of[k].0 == wi {
                    v += cond_of[k].1 * u[k];
                }
            }
            res.voltages_v[wi].push(v);
            res.currents_a[wi].push(i[wi]);
        }
        // Losses.
        let mut p_ring = 0.0;
        for (t, tri) in mesh.triangles.iter().enumerate() {
            let p_t = if let Some(k) = owner[t] {
                let pts = tri.map(|v| mesh.vertices[v]);
                let area = P1Element::of(mesh, t)?.area;
                let p: f64 = TRI_QUAD_DEG4
                    .iter()
                    .map(|(l, wq)| {
                        let r = barycentric_point(pts, *l).x;
                        let dat = l[0] * da[tri[0]] + l[1] * da[tri[1]] + l[2] * da[tri[2]];
                        let e = u[k] / (2.0 * PI * r) - dat;
                        wq * area * sigma_t[t] * e * e * 2.0 * PI * r
                    })
                    .sum();
                p_ring += p;
                p / w.measure(t)
            } else if let Some(wi) = strand_owner[t] {
                let wd = &problem.windings[wi];
                (wd.r_dc - wd.r_lead) * i[wi] * i[wi] / strand_volume[wi]
            } else {
                0.0
            };
            loss_sum[t] += p_t * h;
        }
        let p_strand: f64 = (0..nw)
            .map(|wi| problem.windings[wi].r_dc * i[wi] * i[wi])
            .sum();
        res.p_ohm_w.push(p_ring + p_strand);
        res.w_mag_j.push(0.5 * k_mat.energy(&a)?);
        res.times_s.push((step + 1) as f64 * h);
        a_old = a;
    }
    let t_total = currents.len() as f64 * h;
    res.loss_density_w_per_m3 = loss_sum.iter().map(|s| s / t_total).collect();
    res.a_wb_per_m = a_old;
    Ok(res)
}
