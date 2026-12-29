//! Time-harmonic magnetic field with eddy currents (formulation F3, planar, linear materials):
//! skin and proximity effect, R_ac(f) and L(f) of solid conductors with an imposed current.
//!
//! **Phasors are peak values**, e^{jωt} convention: a(t) = Re(â·e^{jωt}). Time-averaged
//! powers and energies from peak phasors carry the factor ½: P = ½·∫|J|²/σ dA and
//! W = ¼·∫ν·|∇A|² dA.
//!
//! Field equation for the z-component of the magnetic vector potential A (Wb/m), planar:
//!
//! −∇·(ν∇A) + jωσ·A = σ·u_k in conductor k, −∇·(ν∇A) = 0 elsewhere,
//!
//! with ν = 1/(μ0·μ_r) and the applied field u_k = −∂V/∂z (V/m), one complex unknown per solid
//! conductor (constant over its cross-section). The current density is J = σ·(u_k − jω·A).
//! Each conductor's total current is imposed by the circuit constraint
//! ∫_{S_k} J dA = σ·S_k·u_k − jω·∫σ·A dA = I_k. Boundaries as in F2 ([`crate::magnetostatics`]):
//! Dirichlet A = 0 on the selected boundary ([`DirichletBoundary`]), natural ∂A/∂n = 0 (ideal
//! magnetic wall, tangential H = 0) on every other boundary edge.
//!
//! **Discretisation.** P1 elements, consistent mass matrix. With K the stiffness matrix of
//! ν, M_σ the σ-weighted mass matrix and c_k the load vector of conductor k
//! (c_k,v = ∫_{S_k} σ·λ_v dA), the system is (K + jω·M_σ)·A = Σ_k c_k·u_k. It is solved by a
//! Schur complement on the conductor unknowns: X_k = (K + jω·M_σ)⁻¹·c_k (complete
//! factorisation with COCG as residual test and fallback, [`crate::sparse`]), then the small dense system
//! Σ_k (G_i·δ_ik − jω·c_iᵀ·X_k)·u_k = I_i with G_i = ∫σ dA over conductor i, and
//! A = Σ_k X_k·u_k.
//!
//! **Extraction.** All listed conductors are in series in one loop with the loop current
//! I = 1 A (peak); conductor k carries ±I. Then
//! R' = 2P'/|I|², L' = 4W'/|I|² (= Im Z'/ω), Z' = Σ_k ±u_k/I.
//! The discrete identity Σ_k u_k·I_k* = 2P' + jω·4W' holds exactly for P1 with the consistent
//! mass matrix (test of the energy balance). At f = 0 the same equations give the static
//! solution: uniform J = I_k/S_k (R' = Σ 1/(σ·S_k)) and the F2 inductance.
//!
//! Conducting regions (σ > 0) that belong to no listed conductor are floating conductors:
//! each region carries zero net current (an isolated long conductor), with its own u.
//!
//! References: J. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley 2014,
//! §8.3 (2D eddy currents in A_z); P. P. Silvester, R. L. Ferrari, *Finite Elements for
//! Electrical Engineers*, 3rd ed., Cambridge 1996, ch. 9 (current-driven conductors);
//! J. Lammeraner, M. Štafl, *Eddy Currents*, Iliffe 1964, ch. 2 and 4 (closed forms).

use jouleon_core::{Error, Result};
use num_complex::Complex64;

use crate::constants::MU_0;
use crate::fe::{P1Element, TRI_QUAD_DEG4};
use crate::field_map::{FieldMap, FieldQuantity, NodalField};
use crate::geometry::{MaterialId, Point2, RegionId};
use crate::mesh::Mesh;
use crate::observe::{unobserved, Observer, Tracker};
use crate::sparse::{cocg_tracked, CgOptions, ComplexCsrMatrix, ComplexPrecond, Preconditioner};

/// A solid conductor (one series part of the loop): a set of regions with one applied
/// field u (V/m), carrying the loop current in +z (`positive`) or −z.
#[derive(Debug, Clone, PartialEq)]
pub struct EddyConductor {
    /// Regions of the conductor (their union is its cross-section S_k); every triangle must
    /// have σ > 0.
    pub regions: Vec<RegionId>,
    /// Current direction: `true` = +z, `false` = −z (return conductor).
    pub positive: bool,
}

/// Where A = 0 is imposed.
#[derive(Debug, Clone, PartialEq)]
pub enum DirichletBoundary {
    /// The domain-boundary edges of these regions (see [`Mesh::region_boundary_vertices`]).
    Regions(Vec<RegionId>),
    /// The domain-boundary vertices on the straight segment from `from` to `to` (m), within
    /// 1e-9 of the segment length.
    Segment {
        /// Start point in m.
        from: Point2,
        /// End point in m.
        to: Point2,
    },
}

impl DirichletBoundary {
    /// Vertices with A = 0 (sorted, unique).
    pub fn vertices(&self, mesh: &Mesh) -> Vec<usize> {
        match self {
            Self::Regions(ids) => mesh.region_boundary_vertices(ids),
            Self::Segment { from, to } => {
                let (dx, dy) = (to.x - from.x, to.y - from.y);
                let len2 = dx * dx + dy * dy;
                let tol = 1e-9 * len2.sqrt();
                mesh.boundary_vertices()
                    .into_iter()
                    .filter(|&v| {
                        let p = mesh.vertices[v];
                        let t = ((p.x - from.x) * dx + (p.y - from.y) * dy) / len2;
                        let t = t.clamp(0.0, 1.0);
                        let (qx, qy) = (from.x + t * dx, from.y + t * dy);
                        ((p.x - qx).powi(2) + (p.y - qy).powi(2)).sqrt() <= tol
                    })
                    .collect()
            }
        }
    }
}

/// Time-harmonic eddy-current problem on a planar mesh at one frequency.
#[derive(Debug, Clone, Copy)]
pub struct EddyCurrentProblem<'a> {
    /// The mesh (planar model, coordinates in m).
    pub mesh: &'a Mesh,
    /// Relative permeability μ_r (dimensionless, finite and > 0) per material; every material
    /// of the mesh needs an entry.
    pub mu_r: &'a [(MaterialId, f64)],
    /// Conductivity σ in S/m (finite and ≥ 0) per material; a material without an entry is
    /// non-conducting (σ = 0).
    pub sigma: &'a [(MaterialId, f64)],
    /// The solid conductors of the loop (at least one), in series with the loop current.
    pub conductors: &'a [EddyConductor],
    /// Boundary with A = 0 (at least one vertex must result).
    pub dirichlet: &'a DirichletBoundary,
    /// Frequency f in Hz (finite, ≥ 0; 0 = static solution).
    pub frequency: f64,
}

/// Result of [`solve_eddy_current`] for the loop current I = 1 A (peak phasor, phase 0).
#[derive(Debug, Clone, PartialEq)]
pub struct EddyCurrentSolution {
    /// Frequency in Hz.
    pub frequency_hz: f64,
    /// Vector potential A per mesh vertex, peak phasor in Wb/m (for I = 1 A).
    pub a: Vec<Complex64>,
    /// Applied field u_k = −∂V/∂z per listed conductor, peak phasor in V/m (for I = 1 A).
    pub u: Vec<Complex64>,
    /// Loop impedance per unit length Z' = Σ_k ±u_k/I, Ω/m.
    pub z_ohm_per_m: Complex64,
    /// Time-averaged ohmic loss per unit length P' = ½·∫|J|²/σ dA, W/m (all conductors,
    /// including floating ones).
    pub power_w_per_m: f64,
    /// Time-averaged magnetic energy per unit length W' = ¼·∫ν|∇A|² dA, J/m.
    pub energy_j_per_m: f64,
    /// R' = 2P'/|I|², Ω/m.
    pub r_ohm_per_m: f64,
    /// L' = 4W'/|I|², H/m (all energy inside the domain).
    pub l_h_per_m: f64,
    /// Meshed cross-section S_k of every listed conductor, m².
    pub conductor_areas_m2: Vec<f64>,
    /// Number of mesh vertices.
    pub vertices: usize,
    /// Number of mesh triangles.
    pub triangles: usize,
    /// Total COCG iterations of all conductor solves.
    pub iterations: usize,
}

/// Skin depth δ = √(2/(ω·μ0·μ_r·σ)) in m for the frequency `f` (Hz), conductivity `sigma`
/// (S/m) and relative permeability `mu_r`; +∞ at f = 0. Reference: Lammeraner & Štafl,
/// *Eddy Currents*, 1964, ch. 1.
pub fn skin_depth(f: f64, sigma: f64, mu_r: f64) -> f64 {
    let w = 2.0 * std::f64::consts::PI * f;
    (2.0 / (w * MU_0 * mu_r * sigma)).sqrt()
}

fn lookup(table: &[(MaterialId, f64)], m: MaterialId) -> Option<f64> {
    table.iter().find(|(id, _)| *id == m).map(|&(_, v)| v)
}

/// Solves the F3 problem and extracts R', L' and Z' of the loop.
///
/// Errors ([`Error::InvalidParameter`]): no conductor, a negative or non-finite frequency, a
/// material without μ_r or with μ_r not finite and > 0, σ not finite and ≥ 0, a conductor
/// without triangles or with a non-conducting triangle, a region in two conductors, no
/// Dirichlet vertex. Errors of the solver ([`Error::SingularMatrix`],
/// [`Error::NoConvergence`]).
pub fn solve_eddy_current(problem: &EddyCurrentProblem<'_>) -> Result<EddyCurrentSolution> {
    unobserved(1, |t| solve_eddy_current_tracked(problem, t))
}

/// [`solve_eddy_current`] with a progress observer ([`crate::observe`]), called during
/// the factorisation and inside every solve (one per conductor); [`crate::observe::Control::Stop`] ends the solve with
/// [`Error::Cancelled`].
///
/// Errors: those of [`solve_eddy_current`], plus [`Error::Cancelled`].
pub fn solve_eddy_current_observed(
    problem: &EddyCurrentProblem<'_>,
    observer: Observer<'_>,
) -> Result<EddyCurrentSolution> {
    let mut t = Tracker::new(observer, 1);
    let s = solve_eddy_current_tracked(problem, &mut t)?;
    t.finish()?;
    Ok(s)
}

/// [`solve_eddy_current`] solved iteratively with the COCG preconditioner `preconditioner`
/// instead of the complete factorisation (the default); it changes
/// [`EddyCurrentSolution::iterations`], not the result.
///
/// Errors: those of [`solve_eddy_current`].
pub fn solve_eddy_current_with(
    problem: &EddyCurrentProblem<'_>,
    preconditioner: Preconditioner,
) -> Result<EddyCurrentSolution> {
    unobserved(1, |t| solve_tracked_with(problem, Some(preconditioner), t))
}

pub(crate) fn solve_eddy_current_tracked(
    problem: &EddyCurrentProblem<'_>,
    tracker: &mut Tracker<'_>,
) -> Result<EddyCurrentSolution> {
    solve_tracked_with(problem, None, tracker)
}

fn solve_tracked_with(
    problem: &EddyCurrentProblem<'_>,
    preconditioner: Option<Preconditioner>,
    tracker: &mut Tracker<'_>,
) -> Result<EddyCurrentSolution> {
    let mesh = problem.mesh;
    let f = problem.frequency;
    if !(f >= 0.0 && f.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "frequency must be finite and >= 0 Hz, got {f}"
        )));
    }
    if problem.conductors.is_empty() {
        return Err(Error::InvalidParameter(
            "the eddy-current problem needs at least one conductor".into(),
        ));
    }
    let omega = 2.0 * std::f64::consts::PI * f;
    let nt = mesh.triangles.len();
    let nv = mesh.vertices.len();

    // Material data per triangle.
    let mut nu = Vec::with_capacity(nt);
    let mut sig = Vec::with_capacity(nt);
    for &m in &mesh.triangle_materials {
        let mu_r = lookup(problem.mu_r, m)
            .ok_or_else(|| Error::InvalidParameter(format!("no mu_r for material {}", m.0)))?;
        if !(mu_r > 0.0 && mu_r.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "mu_r of material {} must be finite and > 0, got {mu_r}",
                m.0
            )));
        }
        let s = lookup(problem.sigma, m).unwrap_or(0.0);
        if !(s >= 0.0 && s.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "sigma of material {} must be finite and >= 0 S/m, got {s}",
                m.0
            )));
        }
        nu.push(1.0 / (MU_0 * mu_r));
        sig.push(s);
    }

    // Conductor index per triangle: listed conductors first, then one floating conductor per
    // remaining conducting region.
    let nl = problem.conductors.len();
    let mut owner: Vec<Option<usize>> = vec![None; nt];
    let mut used: Vec<RegionId> = Vec::new();
    for (k, c) in problem.conductors.iter().enumerate() {
        for r in &c.regions {
            if used.contains(r) {
                return Err(Error::InvalidParameter(format!(
                    "region {} is used by two conductors",
                    r.0
                )));
            }
            used.push(*r);
        }
        let mut any = false;
        for t in 0..nt {
            if c.regions.contains(&mesh.triangle_regions[t]) {
                if sig[t] <= 0.0 {
                    return Err(Error::InvalidParameter(format!(
                        "conductor {k}: region {} is not conducting (sigma = 0)",
                        mesh.triangle_regions[t].0
                    )));
                }
                owner[t] = Some(k);
                any = true;
            }
        }
        if !any {
            return Err(Error::InvalidParameter(format!(
                "conductor {k}: regions {:?} have no triangles",
                c.regions.iter().map(|r| r.0).collect::<Vec<_>>()
            )));
        }
    }
    let mut floating: Vec<RegionId> = Vec::new();
    for t in 0..nt {
        if owner[t].is_none() && sig[t] > 0.0 {
            let r = mesh.triangle_regions[t];
            let k = match floating.iter().position(|&x| x == r) {
                Some(i) => i,
                None => {
                    floating.push(r);
                    floating.len() - 1
                }
            };
            owner[t] = Some(nl + k);
        }
    }
    let nc = nl + floating.len();
    let currents: Vec<f64> = (0..nc)
        .map(|k| match problem.conductors.get(k) {
            Some(c) if c.positive => 1.0,
            Some(_) => -1.0,
            None => 0.0,
        })
        .collect();

    // Dirichlet vertices and the free numbering.
    let fixed = problem.dirichlet.vertices(mesh);
    if fixed.is_empty() {
        return Err(Error::InvalidParameter(
            "no Dirichlet boundary (A = 0): the selection has no domain-boundary vertex".into(),
        ));
    }
    let mut free_index = vec![usize::MAX; nv];
    let mut free = Vec::with_capacity(nv);
    {
        let mut is_fixed = vec![false; nv];
        for &v in &fixed {
            is_fixed[v] = true;
        }
        for v in 0..nv {
            if !is_fixed[v] {
                free_index[v] = free.len();
                free.push(v);
            }
        }
    }
    let nf = free.len();

    // Assembly of K + jω·M_σ (free rows and columns), the conductor loads c_k and G_k.
    let mut elements = Vec::with_capacity(nt);
    let mut triplets = Vec::with_capacity(9 * nt);
    let mut loads = vec![vec![0.0; nv]; nc];
    let mut g = vec![0.0; nc];
    for t in 0..nt {
        let e = P1Element::of(mesh, t)?;
        let ke = e.stiffness(nu[t]);
        let tri = mesh.triangles[t];
        let ms = sig[t] * e.area / 12.0;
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
                let m = if i == j { 2.0 * ms } else { ms };
                triplets.push((fi, fj, ke[i][j], omega * m));
            }
        }
        if let Some(k) = owner[t] {
            g[k] += sig[t] * e.area;
            for &v in &tri {
                loads[k][v] += sig[t] * e.area / 3.0;
            }
        }
        elements.push(e);
    }
    let a_mat = ComplexCsrMatrix::from_triplets(nf, triplets)?;

    // X_k = (K + jωM)⁻¹·c_k.
    let options = CgOptions {
        rel_tol: 1e-11,
        max_iter: None,
    };
    let zeros = vec![0.0; nf];
    let pre = match preconditioner {
        Some(kind) => ComplexPrecond::new(&a_mat, kind)?,
        None => tracker.part(0, nc + 1, |t| {
            t.report(0.0, 0)?;
            ComplexPrecond::automatic(&a_mat, &mut None, t)
        })?,
    };
    let mut x: Vec<Vec<Complex64>> = Vec::with_capacity(nc);
    let mut iterations = 0;
    for (k, load) in loads.iter().enumerate() {
        let b: Vec<f64> = free.iter().map(|&v| load[v]).collect();
        let s = tracker.part(k + 1, nc + 1, |t| {
            t.report(0.0, 0)?;
            cocg_tracked(&a_mat, &b, &zeros, &options, &pre, t)
        })?;
        iterations += s.iterations;
        let mut full = vec![Complex64::new(0.0, 0.0); nv];
        for (fi, &v) in free.iter().enumerate() {
            full[v] = Complex64::new(s.re[fi], s.im[fi]);
        }
        x.push(full);
    }

    // Circuit constraints: Y·u = I, Y_ik = G_i·δ_ik − jω·c_iᵀX_k.
    let jw = Complex64::new(0.0, omega);
    let mut y = vec![vec![Complex64::new(0.0, 0.0); nc]; nc];
    for i in 0..nc {
        for k in 0..nc {
            let cx: Complex64 = loads[i].iter().zip(&x[k]).map(|(c, xv)| xv * *c).sum();
            y[i][k] = -jw * cx;
        }
        y[i][i] += g[i];
    }
    let rhs: Vec<Complex64> = currents.iter().map(|&c| Complex64::new(c, 0.0)).collect();
    let u = solve_dense(y, rhs)?;
    let mut a = vec![Complex64::new(0.0, 0.0); nv];
    for k in 0..nc {
        for v in 0..nv {
            a[v] += x[k][v] * u[k];
        }
    }

    // Loss and energy.
    let mut power = 0.0;
    let mut energy = 0.0;
    for (t, e) in elements.iter().enumerate() {
        let tri = mesh.triangles[t];
        let av = tri.map(|v| a[v]);
        let gr = e.gradient(av.map(|z| z.re));
        let gi = e.gradient(av.map(|z| z.im));
        energy +=
            0.25 * nu[t] * e.area * (gr[0].powi(2) + gr[1].powi(2) + gi[0].powi(2) + gi[1].powi(2));
        if let Some(k) = owner[t] {
            // w = J/σ = u_k − jωA (P1); ∫|w|² = A/12·(Σ|w_i|² + |Σ w_i|²).
            let w = av.map(|z| u[k] - jw * z);
            let s2: f64 = w.iter().map(|z| z.norm_sqr()).sum();
            let sum = w[0] + w[1] + w[2];
            power += 0.5 * sig[t] * e.area / 12.0 * (s2 + sum.norm_sqr());
        }
    }
    let z: Complex64 = (0..nl).map(|k| u[k] * currents[k]).sum();
    let mut areas = vec![0.0; nl];
    for t in 0..nt {
        if let Some(k) = owner[t] {
            if k < nl {
                areas[k] += elements[t].area;
            }
        }
    }
    Ok(EddyCurrentSolution {
        frequency_hz: f,
        a,
        u: u[..nl].to_vec(),
        z_ohm_per_m: z,
        power_w_per_m: power,
        energy_j_per_m: energy,
        r_ohm_per_m: 2.0 * power,
        l_h_per_m: 4.0 * energy,
        conductor_areas_m2: areas,
        vertices: nv,
        triangles: nt,
        iterations,
    })
}

/// Nodal vector potential of an eddy-current solution for the loop current `current_peak`
/// (A, peak amplitude, finite): the instantaneous value A_z(ωt = 0) = Re(Â)·I in Wb/m at every
/// vertex ([`FieldQuantity::VectorPotential`]); its contours are the flux lines at that
/// instant (at f = 0 the static flux lines). `refinement_levels` as in [`FieldMap::new`].
///
/// Errors ([`Error::InvalidParameter`]): a non-finite current, a solution with another vertex
/// count than the mesh, errors of [`NodalField::new`].
pub fn eddy_vector_potential(
    problem: &EddyCurrentProblem<'_>,
    solution: &EddyCurrentSolution,
    current_peak: f64,
    refinement_levels: u32,
) -> Result<NodalField> {
    if !current_peak.is_finite() {
        return Err(Error::InvalidParameter(format!(
            "current must be finite, got {current_peak} A"
        )));
    }
    if solution.a.len() != problem.mesh.vertices.len() {
        return Err(Error::InvalidParameter(
            "the eddy-current solution does not belong to this problem".into(),
        ));
    }
    NodalField::new(
        problem.mesh,
        FieldQuantity::VectorPotential,
        solution.a.iter().map(|a| a.re * current_peak).collect(),
        refinement_levels,
    )
}

/// Field map of an eddy-current solution ([`solve_eddy_current`] of the same `problem`) for
/// the loop current `current_peak` (A, peak amplitude, finite; the solution is for 1 A and
/// scales linearly):
///
/// - [`FieldQuantity::CurrentDensity`]: triangle mean of |Ĵ| in A/m² (peak amplitude),
///   Ĵ = σ·(u_k − jω·A) (P1 in A, constant u_k per conductor), by the degree-4 rule
///   [`crate::fe::TRI_QUAD_DEG4`]; 0 in non-conducting triangles.
/// - [`FieldQuantity::LossDensity`]: exact triangle mean of the time-averaged loss density
///   p = ½·|Ĵ|²/σ in W/m³, so ∫ p dA = ½·|Î|²·R' (W/m; = I_rms²·R'), the loss of the solve.
/// - [`FieldQuantity::FluxDensity`]: |B̂| = √(|B̂_x|² + |B̂_y|²) in T (peak amplitudes), constant per
///   triangle (|∇Â| of P1), everywhere.
///
/// Floating conductors (conducting regions outside every listed conductor) use their own u,
/// recovered from the zero-net-current constraint u = jω·∫σA dA / ∫σ dA (the circuit equation
/// of the solve). `refinement_levels` as in [`FieldMap::new`].
///
/// Errors ([`Error::InvalidParameter`]): another quantity, a non-finite current, a solution
/// that does not belong to the problem (vertex count, frequency, conductor count), the input
/// errors of [`solve_eddy_current`], errors of [`FieldMap::new`].
pub fn eddy_field_map(
    problem: &EddyCurrentProblem<'_>,
    solution: &EddyCurrentSolution,
    quantity: FieldQuantity,
    current_peak: f64,
    refinement_levels: u32,
) -> Result<FieldMap> {
    let mesh = problem.mesh;
    if !current_peak.is_finite() {
        return Err(Error::InvalidParameter(format!(
            "current must be finite, got {current_peak} A"
        )));
    }
    if !matches!(
        quantity,
        FieldQuantity::CurrentDensity | FieldQuantity::LossDensity | FieldQuantity::FluxDensity
    ) {
        return Err(Error::InvalidParameter(format!(
            "eddy currents have no field map of {quantity:?} (use CurrentDensity, LossDensity \
             or FluxDensity)"
        )));
    }
    if solution.a.len() != mesh.vertices.len()
        || solution.u.len() != problem.conductors.len()
        || solution.frequency_hz != problem.frequency
    {
        return Err(Error::InvalidParameter(
            "the eddy-current solution does not belong to this problem".into(),
        ));
    }
    let nt = mesh.triangles.len();
    if quantity == FieldQuantity::FluxDensity {
        let values = (0..nt).map(|t| {
            let e = P1Element::of(mesh, t)?;
            let [re, im] = [|z: Complex64| z.re, |z: Complex64| z.im]
                .map(|part| e.gradient(mesh.triangles[t].map(|v| part(solution.a[v]))));
            Ok(re[0].hypot(re[1]).hypot(im[0].hypot(im[1])) * current_peak.abs())
        });
        let values = values.collect::<Result<Vec<f64>>>()?;
        return FieldMap::new(mesh, quantity, values, refinement_levels);
    }
    let jw = Complex64::new(0.0, 2.0 * std::f64::consts::PI * problem.frequency);
    let mut sig = Vec::with_capacity(nt);
    for &m in &mesh.triangle_materials {
        let s = lookup(problem.sigma, m).unwrap_or(0.0);
        if !(s >= 0.0 && s.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "sigma of material {} must be finite and >= 0 S/m, got {s}",
                m.0
            )));
        }
        sig.push(s);
    }
    // u per triangle: listed conductors from the solution, floating regions from their
    // zero-current constraint.
    let mut u_t: Vec<Option<Complex64>> = vec![None; nt];
    let mut floating: Vec<(RegionId, Complex64, f64, Vec<usize>)> = Vec::new();
    for t in 0..nt {
        if sig[t] <= 0.0 {
            continue;
        }
        let r = mesh.triangle_regions[t];
        if let Some(k) = problem
            .conductors
            .iter()
            .position(|c| c.regions.contains(&r))
        {
            u_t[t] = Some(solution.u[k]);
            continue;
        }
        let e = P1Element::of(mesh, t)?;
        let a_mean = mesh.triangles[t]
            .iter()
            .map(|&v| solution.a[v])
            .sum::<Complex64>()
            / 3.0;
        let i = match floating.iter().position(|f| f.0 == r) {
            Some(i) => i,
            None => {
                floating.push((r, Complex64::new(0.0, 0.0), 0.0, Vec::new()));
                floating.len() - 1
            }
        };
        let f = &mut floating[i];
        f.1 += a_mean * sig[t] * e.area;
        f.2 += sig[t] * e.area;
        f.3.push(t);
    }
    for (_, sa, g, ts) in &floating {
        let u = jw * sa / *g;
        for &t in ts {
            u_t[t] = Some(u);
        }
    }
    let mut values = Vec::with_capacity(nt);
    for t in 0..nt {
        let Some(u) = u_t[t] else {
            values.push(0.0);
            continue;
        };
        let w = mesh.triangles[t].map(|v| (u - jw * solution.a[v]) * current_peak);
        let v = match quantity {
            FieldQuantity::CurrentDensity => {
                TRI_QUAD_DEG4
                    .iter()
                    .map(|(l, wq)| (w[0] * l[0] + w[1] * l[1] + w[2] * l[2]).norm() * wq)
                    .sum::<f64>()
                    * sig[t]
            }
            _ => {
                // Mean of |w|² over a triangle = (Σ|w_i|² + |Σw_i|²)/12 (P1, exact).
                let s2: f64 = w.iter().map(|z| z.norm_sqr()).sum();
                let sum = w[0] + w[1] + w[2];
                0.5 * sig[t] * (s2 + sum.norm_sqr()) / 12.0
            }
        };
        values.push(v);
    }
    FieldMap::new(mesh, quantity, values, refinement_levels)
}

/// Gaussian elimination with partial pivoting for a small dense complex system.
#[allow(clippy::needless_range_loop)]
fn solve_dense(mut m: Vec<Vec<Complex64>>, mut b: Vec<Complex64>) -> Result<Vec<Complex64>> {
    let n = b.len();
    for col in 0..n {
        let p = (col..n)
            .max_by(|&i, &j| m[i][col].norm().total_cmp(&m[j][col].norm()))
            .unwrap_or(col);
        let piv = m[p][col];
        if !(piv.norm() > 0.0 && piv.norm().is_finite()) {
            return Err(Error::SingularMatrix);
        }
        m.swap(col, p);
        b.swap(col, p);
        for r in col + 1..n {
            let fac = m[r][col] / piv;
            for c in col..n {
                let v = m[col][c];
                m[r][c] -= fac * v;
            }
            let v = b[col];
            b[r] -= fac * v;
        }
    }
    let mut x = vec![Complex64::new(0.0, 0.0); n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for c in r + 1..n {
            s -= m[r][c] * x[c];
        }
        x[r] = s / m[r][r];
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Geometry, ModelKind, Polygon, Region};
    use crate::mesh::{mesh_geometry, MeshOptions};

    #[test]
    fn skin_depth_of_copper() {
        // δ = √(2/(ωμ0σ)) = 2.0898 mm for copper at 1 kHz (round-wire-skin README: 2.09 mm),
        // hand value √(2/(2π·1e3·1.25663706212e-6·5.8e7)) = 2.089807e-3 m.
        let d = skin_depth(1e3, 5.8e7, 1.0);
        assert!((d / 2.089_807e-3 - 1.0).abs() < 1e-6, "{d}");
        assert!(skin_depth(0.0, 5.8e7, 1.0).is_infinite());
    }

    type Table = Vec<(MaterialId, f64)>;

    fn strip() -> (Mesh, Table, Table) {
        let regions = vec![
            Region::new(
                RegionId(0),
                MaterialId(0),
                Polygon::rectangle(0.0, 0.0, 0.002, 0.004).unwrap(),
            ),
            Region::new(
                RegionId(1),
                MaterialId(1),
                Polygon::rectangle(0.0, 0.004, 0.002, 0.005).unwrap(),
            ),
        ];
        let geo = Geometry::new(ModelKind::Planar { length_z: 1.0 }, regions).unwrap();
        let mesh = mesh_geometry(
            &geo,
            &MeshOptions {
                max_area: Some(1e-8),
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

    #[test]
    fn energy_balance_and_input_checks() {
        // Σ u_k·I_k* = 2P' + jω·4W' (discrete Poynting identity, see the module docs).
        let (mesh, mu, sigma) = strip();
        let cond = [EddyConductor {
            regions: vec![RegionId(0)],
            positive: true,
        }];
        let top = DirichletBoundary::Segment {
            from: Point2::new(0.0, 0.005),
            to: Point2::new(0.002, 0.005),
        };
        let p = EddyCurrentProblem {
            mesh: &mesh,
            mu_r: &mu,
            sigma: &sigma,
            conductors: &cond,
            dirichlet: &top,
            frequency: 2e3,
        };
        let s = solve_eddy_current(&p).unwrap();
        let w = 2.0 * std::f64::consts::PI * 2e3;
        assert!((s.z_ohm_per_m.re / s.r_ohm_per_m - 1.0).abs() < 1e-8);
        assert!((s.z_ohm_per_m.im / (w * s.l_h_per_m) - 1.0).abs() < 1e-8);
        // A non-conducting conductor, no Dirichlet vertex, bad frequency.
        let air = [EddyConductor {
            regions: vec![RegionId(1)],
            positive: true,
        }];
        assert!(solve_eddy_current(&EddyCurrentProblem {
            conductors: &air,
            ..p
        })
        .is_err());
        let none = DirichletBoundary::Regions(vec![RegionId(7)]);
        assert!(solve_eddy_current(&EddyCurrentProblem {
            dirichlet: &none,
            ..p
        })
        .is_err());
        assert!(solve_eddy_current(&EddyCurrentProblem {
            frequency: -1.0,
            ..p
        })
        .is_err());
        assert!(solve_eddy_current(&EddyCurrentProblem {
            conductors: &[],
            ..p
        })
        .is_err());
    }
}
