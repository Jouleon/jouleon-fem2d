//! Steady-state heat conduction (formulation F6, planar) and electro-thermal coupling with
//! the eddy-current formulation F3 (V12-FEM-01).
//!
//! **Field equation.** Temperature T (°C) in a planar cross-section, per unit length:
//!
//! −∇·(λ∇T) = q in the domain,
//!
//! with the thermal conductivity λ in W/(m·K) per material and the heat source density q in
//! W/m³ (per material and/or per triangle, e.g. the time-averaged loss density of F3). Boundary
//! conditions on the domain boundary:
//!
//! - fixed temperature T = T_s (°C, Dirichlet, e.g. a heat sink),
//! - convection −λ·∂T/∂n = h·(T − T_amb) (Robin) with the heat transfer coefficient h in
//!   W/(m²·K) and the ambient temperature T_amb (°C),
//! - adiabatic ∂T/∂n = 0 (natural condition) on every edge that no boundary selects.
//!
//! **Discretisation.** P1 elements on the mesh of [`crate::mesh`]: the stiffness matrix of λ
//! ([`crate::fe::P1Element::stiffness`]), the source load b_i = q_t·A_t/3 per triangle
//! (q constant per triangle, so Σ_i b_i = ∫q dA exactly), and on every convective edge of
//! length L the boundary mass matrix h·∫λ_iλ_j ds = h·L/6·[[2, 1], [1, 2]] with the load
//! h·T_amb·∫λ_i ds = h·T_amb·L/2. Fixed temperatures are eliminated
//! ([`crate::poisson::solve_dirichlet`]); the system matrix is symmetric positive definite and
//! is solved by Jacobi-preconditioned CG ([`crate::sparse::solve_cg`]). Temperatures enter
//! the equations only through differences, so solving in °C is exact.
//!
//! **Heat flow.** The heat leaving the domain through a convective boundary is
//! ∫h·(T − T_amb) ds (exact for P1 per edge), through a fixed-temperature boundary the
//! residual (reaction) −(A·T − b)_i summed over its vertices, where A and b include the
//! convective terms. With that definition Σ heat out = ∫q dA holds up to the residual of the
//! linear solve; [`ThermalSolution::energy_balance_error_w_per_m`] reports the difference.
//!
//! **Electro-thermal coupling.** [`solve_electro_thermal`] iterates F3 (or DC, f = 0) loss →
//! F6 temperature → σ(T) = σ_20/(1 + α·(T − 20 °C)) per conductor material, with the area mean
//! temperature of that material (strategy §6.4 item 3), as the damped fixed-point iteration of
//! `jouleon_core::coupling::solve_network_coupled` with the same runaway tests.
//!
//! References: F. P. Incropera, D. P. DeWitt, *Fundamentals of Heat and Mass Transfer*, 6th ed.,
//! Wiley 2007, §3.3 (cylindrical wall, R' = ln(r2/r1)/(2πλ)), §3.5 (uniform generation,
//! T(0) = T_s + q·R²/(4λ)); Brenner & Scott, *The Mathematical Theory of Finite Element
//! Methods*, 3rd ed., Springer 2008, §5.4 (Robin conditions); J. Jin, *The Finite Element
//! Method in Electromagnetics*, 3rd ed., Wiley 2014, §4.2 (boundary edge mass matrix).

use jouleon_core::{Error, Result};

use crate::eddy::{
    eddy_field_map, solve_eddy_current_tracked, DirichletBoundary, EddyConductor,
    EddyCurrentProblem, EddyCurrentSolution,
};
use crate::fe::P1Element;
use crate::field_map::{FieldMap, FieldMaps, FieldQuantity, NodalField};
use crate::geometry::{MaterialId, Point2, RegionId};
use crate::mesh::Mesh;
use crate::observe::{unobserved, Observer, Tracker};
use crate::poisson::solve_dirichlet_tracked;
use crate::sparse::{solve_cg_tracked, CgOptions, CsrMatrix};

/// Reference temperature of σ_20 in °C.
pub const T_REF_C: f64 = 20.0;

/// Absolute zero in °C (lower bound of every temperature input).
const ABSOLUTE_ZERO_C: f64 = -273.15;

/// Consecutive iterations of the growth test before [`Error::ThermalRunaway`] (as in
/// `jouleon_core::coupling`).
const RUNAWAY_GROWTH_ITERATIONS: usize = 5;

/// Which domain-boundary edges (edges of exactly one triangle) a boundary condition acts on.
#[derive(Debug, Clone, PartialEq)]
pub enum BoundarySelection {
    /// The domain-boundary edges of the triangles of these regions (as
    /// [`Mesh::region_boundary_vertices`]: interfaces between two regions are not included).
    Regions(Vec<RegionId>),
    /// The domain-boundary edges whose two end points lie on the straight segment from `from`
    /// to `to` (m), within 1e-9 of the segment length.
    Segment {
        /// Start point in m.
        from: Point2,
        /// End point in m.
        to: Point2,
    },
}

impl BoundarySelection {
    /// The selected domain-boundary edges as vertex pairs (smaller index first, sorted,
    /// unique). Empty when nothing matches.
    pub fn edges(&self, mesh: &Mesh) -> Vec<[usize; 2]> {
        let all = boundary_edges(mesh);
        match self {
            Self::Regions(ids) => all
                .into_iter()
                .filter(|&(_, t)| ids.contains(&mesh.triangle_regions[t]))
                .map(|(e, _)| e)
                .collect(),
            Self::Segment { from, to } => {
                let (dx, dy) = (to.x - from.x, to.y - from.y);
                let len2 = dx * dx + dy * dy;
                if !(len2 > 0.0 && len2.is_finite()) {
                    return Vec::new();
                }
                let tol = 1e-9 * len2.sqrt();
                let on = |v: usize| {
                    let p = mesh.vertices[v];
                    let s = (((p.x - from.x) * dx + (p.y - from.y) * dy) / len2).clamp(0.0, 1.0);
                    let (qx, qy) = (from.x + s * dx, from.y + s * dy);
                    (p.x - qx).hypot(p.y - qy) <= tol
                };
                all.into_iter()
                    .filter(|&(e, _)| on(e[0]) && on(e[1]))
                    .map(|(e, _)| e)
                    .collect()
            }
        }
    }
}

/// Domain-boundary edges (sorted) with their one triangle.
fn boundary_edges(mesh: &Mesh) -> Vec<([usize; 2], usize)> {
    let mut edges: Vec<([usize; 2], usize)> = Vec::with_capacity(3 * mesh.triangles.len());
    for (t, tri) in mesh.triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            edges.push(([a.min(b), a.max(b)], t));
        }
    }
    edges.sort_unstable();
    let mut out = Vec::new();
    let mut i = 0;
    while i < edges.len() {
        let mut j = i + 1;
        while j < edges.len() && edges[j].0 == edges[i].0 {
            j += 1;
        }
        if j - i == 1 {
            out.push(edges[i]);
        }
        i = j;
    }
    out
}

/// A thermal boundary condition (adiabatic, the default, needs no entry).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThermalCondition {
    /// Fixed temperature T = `t_c` (°C, finite, above −273.15 °C), e.g. a heat sink.
    FixedTemperature {
        /// Temperature in °C.
        t_c: f64,
    },
    /// Convection −λ·∂T/∂n = h·(T − T_amb) (Robin).
    Convection {
        /// Heat transfer coefficient h in W/(m²·K) (finite, > 0).
        h: f64,
        /// Ambient (fluid) temperature T_amb in °C (finite, above −273.15 °C).
        t_amb_c: f64,
    },
}

/// A boundary condition on a set of domain-boundary edges.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalBoundary {
    /// The edges (must select at least one domain-boundary edge).
    pub selection: BoundarySelection,
    /// The condition on these edges.
    pub condition: ThermalCondition,
}

/// Steady-state heat-conduction problem on a planar mesh (per unit length).
#[derive(Debug, Clone, Copy)]
pub struct ThermalProblem<'a> {
    /// The mesh (planar model, coordinates in m).
    pub mesh: &'a Mesh,
    /// Thermal conductivity λ in W/(m·K) (finite, > 0) per material; every material of the
    /// mesh needs an entry.
    pub lambda: &'a [(MaterialId, f64)],
    /// Heat source density q in W/m³ (finite) per material; a material without an entry has
    /// no source.
    pub q: &'a [(MaterialId, f64)],
    /// Additional heat source density per triangle in W/m³ (finite, one per triangle), e.g.
    /// [`eddy_heat_source`]; added to `q`.
    pub q_triangle: Option<&'a [f64]>,
    /// The boundary conditions (at least one). An edge selected by several boundaries belongs
    /// to the first of them in this list.
    pub boundaries: &'a [ThermalBoundary],
}

/// Result of [`solve_thermal`].
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalSolution {
    /// Temperature per mesh vertex in °C.
    pub t_c: Vec<f64>,
    /// Largest vertex temperature in °C.
    pub t_max_c: f64,
    /// Smallest vertex temperature in °C.
    pub t_min_c: f64,
    /// Area mean temperature (1/A·∫T dA, exact for P1) per region in °C, sorted by region id.
    pub region_mean_t_c: Vec<(RegionId, f64)>,
    /// Heat flow out of the domain through each boundary of the problem, in the order of
    /// [`ThermalProblem::boundaries`], W/m (positive: leaving). A vertex shared by two
    /// fixed-temperature boundaries counts for the first of them.
    pub boundary_heat_w_per_m: Vec<f64>,
    /// Total heat source ∫q dA in W/m.
    pub source_w_per_m: f64,
    /// Energy balance ∫q dA − Σ boundary heat in W/m (solver residual; ≈ 0).
    pub energy_balance_error_w_per_m: f64,
    /// Heat source density per triangle actually used, W/m³.
    pub q_w_per_m3: Vec<f64>,
}

impl ThermalSolution {
    /// Temperature in °C at the point `p` (m), linear interpolation in the triangle that
    /// contains it (P1).
    ///
    /// Errors ([`Error::InvalidParameter`]): a solution with another vertex count than `mesh`,
    /// a point outside the mesh (tolerance 1e-9 in barycentric coordinates), a degenerate
    /// triangle.
    pub fn temperature_at(&self, mesh: &Mesh, p: Point2) -> Result<f64> {
        if self.t_c.len() != mesh.vertices.len() {
            return Err(Error::InvalidParameter(
                "the thermal solution does not belong to this mesh".into(),
            ));
        }
        for tri in &mesh.triangles {
            let [a, b, c] = tri.map(|i| mesh.vertices[i]);
            let det = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
            if det == 0.0 || !det.is_finite() {
                continue;
            }
            let l1 = ((p.x - a.x) * (c.y - a.y) - (c.x - a.x) * (p.y - a.y)) / det;
            let l2 = ((b.x - a.x) * (p.y - a.y) - (p.x - a.x) * (b.y - a.y)) / det;
            let l0 = 1.0 - l1 - l2;
            if l0 >= -1e-9 && l1 >= -1e-9 && l2 >= -1e-9 {
                return Ok(l0 * self.t_c[tri[0]] + l1 * self.t_c[tri[1]] + l2 * self.t_c[tri[2]]);
            }
        }
        Err(Error::InvalidParameter(format!(
            "point ({}, {}) m lies outside the mesh",
            p.x, p.y
        )))
    }

    /// Area mean temperature of region `id` in °C, `None` if the region has no triangles.
    pub fn region_mean(&self, id: RegionId) -> Option<f64> {
        self.region_mean_t_c
            .iter()
            .find(|(r, _)| *r == id)
            .map(|&(_, t)| t)
    }
}

fn lookup(table: &[(MaterialId, f64)], m: MaterialId) -> Option<f64> {
    table.iter().find(|(id, _)| *id == m).map(|&(_, v)| v)
}

fn check_temperature(t: f64, what: &str) -> Result<()> {
    if t.is_finite() && t > ABSOLUTE_ZERO_C {
        Ok(())
    } else {
        Err(Error::InvalidParameter(format!(
            "{what} must be finite and above -273.15 °C, got {t}"
        )))
    }
}

/// Solves the F6 problem: temperature per vertex, extremes, region means, heat flow per
/// boundary and the energy balance.
///
/// Errors ([`Error::InvalidParameter`]): a material without λ or λ not finite and > 0, a
/// non-finite source, `q_triangle` not one value per triangle, no boundary, a boundary that
/// selects no domain-boundary edge, h not finite and > 0, a temperature not finite or below
/// −273.15 °C, a vertex fixed to two different temperatures, a degenerate triangle. Errors of
/// the solver ([`Error::SingularMatrix`] e.g. for a part of the mesh without a fixed or
/// convective boundary, [`Error::NoConvergence`]).
pub fn solve_thermal(problem: &ThermalProblem<'_>) -> Result<ThermalSolution> {
    unobserved(1, |t| solve_thermal_tracked(problem, t))
}

/// [`solve_thermal`] with a progress observer ([`crate::observe`]), called inside the CG
/// solve; [`crate::observe::Control::Stop`] ends the solve with [`Error::Cancelled`].
///
/// Errors: those of [`solve_thermal`], plus [`Error::Cancelled`].
pub fn solve_thermal_observed(
    problem: &ThermalProblem<'_>,
    observer: Observer<'_>,
) -> Result<ThermalSolution> {
    let mut t = Tracker::new(observer, 1);
    let s = solve_thermal_tracked(problem, &mut t)?;
    t.finish()?;
    Ok(s)
}

pub(crate) fn solve_thermal_tracked(
    problem: &ThermalProblem<'_>,
    tracker: &mut Tracker<'_>,
) -> Result<ThermalSolution> {
    let mesh = problem.mesh;
    let nt = mesh.triangles.len();
    let nv = mesh.vertices.len();
    if nt == 0 {
        return Err(Error::InvalidParameter(
            "thermal problem on an empty mesh".into(),
        ));
    }

    // Material data and sources per triangle.
    let mut lam = Vec::with_capacity(nt);
    let mut q = Vec::with_capacity(nt);
    if let Some(qt) = problem.q_triangle {
        if qt.len() != nt {
            return Err(Error::InvalidParameter(format!(
                "{} triangle heat sources for {nt} triangles",
                qt.len()
            )));
        }
    }
    for (t, &m) in mesh.triangle_materials.iter().enumerate() {
        let l = lookup(problem.lambda, m).ok_or_else(|| {
            Error::InvalidParameter(format!("no thermal conductivity for material {}", m.0))
        })?;
        if !(l > 0.0 && l.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "thermal conductivity of material {} must be finite and > 0 W/(m·K), got {l}",
                m.0
            )));
        }
        let qv = lookup(problem.q, m).unwrap_or(0.0) + problem.q_triangle.map_or(0.0, |s| s[t]);
        if !qv.is_finite() {
            return Err(Error::InvalidParameter(format!(
                "heat source of triangle {t} is not finite: {qv} W/m^3"
            )));
        }
        lam.push(l);
        q.push(qv);
    }

    // Boundary edges: the first boundary that selects an edge owns it.
    if problem.boundaries.is_empty() {
        return Err(Error::InvalidParameter(
            "the thermal problem needs at least one fixed-temperature or convective boundary"
                .into(),
        ));
    }
    let mut owned: Vec<[usize; 2]> = Vec::new();
    let mut edges_of: Vec<Vec<[usize; 2]>> = Vec::with_capacity(problem.boundaries.len());
    for (k, bc) in problem.boundaries.iter().enumerate() {
        match bc.condition {
            ThermalCondition::FixedTemperature { t_c } => {
                check_temperature(t_c, &format!("fixed temperature of boundary {k}"))?
            }
            ThermalCondition::Convection { h, t_amb_c } => {
                if !(h > 0.0 && h.is_finite()) {
                    return Err(Error::InvalidParameter(format!(
                        "heat transfer coefficient of boundary {k} must be finite and > 0 \
                         W/(m^2·K), got {h}"
                    )));
                }
                check_temperature(t_amb_c, &format!("ambient temperature of boundary {k}"))?;
            }
        }
        let sel = bc.selection.edges(mesh);
        if sel.is_empty() {
            return Err(Error::InvalidParameter(format!(
                "thermal boundary {k} selects no domain-boundary edge"
            )));
        }
        let mine: Vec<[usize; 2]> = sel
            .into_iter()
            .filter(|e| owned.binary_search(e).is_err())
            .collect();
        owned.extend_from_slice(&mine);
        owned.sort_unstable();
        edges_of.push(mine);
    }

    // Fixed vertices (first fixed boundary owns a shared vertex).
    let mut fixed_value: Vec<Option<f64>> = vec![None; nv];
    let mut fixed_owner = vec![usize::MAX; nv];
    for (k, (bc, edges)) in problem.boundaries.iter().zip(&edges_of).enumerate() {
        if let ThermalCondition::FixedTemperature { t_c } = bc.condition {
            for &v in edges.iter().flatten() {
                match fixed_value[v] {
                    Some(x) if x != t_c => {
                        return Err(Error::InvalidParameter(format!(
                            "vertex {v} is fixed to two temperatures ({x} °C and {t_c} °C)"
                        )));
                    }
                    Some(_) => {}
                    None => {
                        fixed_value[v] = Some(t_c);
                        fixed_owner[v] = k;
                    }
                }
            }
        }
    }

    // Assembly of A = K + R and b.
    let mut triplets = Vec::with_capacity(9 * nt);
    let mut b = vec![0.0; nv];
    let mut areas = Vec::with_capacity(nt);
    for t in 0..nt {
        let e = P1Element::of(mesh, t)?;
        let ke = e.stiffness(lam[t]);
        let tri = mesh.triangles[t];
        for i in 0..3 {
            for j in 0..3 {
                triplets.push((tri[i], tri[j], ke[i][j]));
            }
            b[tri[i]] += q[t] * e.area / 3.0;
        }
        areas.push(e.area);
    }
    let edge_len = |e: [usize; 2]| {
        let (p, r) = (mesh.vertices[e[0]], mesh.vertices[e[1]]);
        (r.x - p.x).hypot(r.y - p.y)
    };
    for (bc, edges) in problem.boundaries.iter().zip(&edges_of) {
        if let ThermalCondition::Convection { h, t_amb_c } = bc.condition {
            for &e in edges {
                let l = edge_len(e);
                let (d, o) = (h * l / 3.0, h * l / 6.0);
                triplets.push((e[0], e[0], d));
                triplets.push((e[1], e[1], d));
                triplets.push((e[0], e[1], o));
                triplets.push((e[1], e[0], o));
                b[e[0]] += 0.5 * h * t_amb_c * l;
                b[e[1]] += 0.5 * h * t_amb_c * l;
            }
        }
    }
    let a = CsrMatrix::from_triplets(nv, triplets)?;
    let options = CgOptions::default();
    let fixed: Vec<usize> = (0..nv).filter(|&v| fixed_value[v].is_some()).collect();
    let temps = if fixed.is_empty() {
        solve_cg_tracked(&a, &b, &options, tracker)?
    } else {
        let values: Vec<f64> = fixed.iter().filter_map(|&v| fixed_value[v]).collect();
        solve_dirichlet_tracked(&a, &b, &fixed, &values, &options, tracker)?
    };
    if let Some(v) = temps.iter().position(|x| !x.is_finite()) {
        return Err(Error::NonFinite(format!("temperature of vertex {v}")));
    }

    // Heat flow per boundary.
    let at = a.mul_vec(&temps)?;
    let mut heat = vec![0.0; problem.boundaries.len()];
    for &v in &fixed {
        heat[fixed_owner[v]] -= at[v] - b[v];
    }
    for (k, (bc, edges)) in problem.boundaries.iter().zip(&edges_of).enumerate() {
        if let ThermalCondition::Convection { h, t_amb_c } = bc.condition {
            heat[k] = edges
                .iter()
                .map(|&e| h * edge_len(e) * (0.5 * (temps[e[0]] + temps[e[1]]) - t_amb_c))
                .sum();
        }
    }
    let source: f64 = q.iter().zip(&areas).map(|(q, a)| q * a).sum();

    // Region means.
    let mut regions: Vec<(RegionId, f64, f64)> = Vec::new();
    for ((tri, &r), &area) in mesh
        .triangles
        .iter()
        .zip(&mesh.triangle_regions)
        .zip(&areas)
    {
        let mean = tri.iter().map(|&v| temps[v]).sum::<f64>() / 3.0;
        match regions.iter_mut().find(|x| x.0 == r) {
            Some(x) => {
                x.1 += mean * area;
                x.2 += area;
            }
            None => regions.push((r, mean * area, area)),
        }
    }
    regions.sort_by_key(|x| x.0);
    Ok(ThermalSolution {
        t_max_c: temps.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        t_min_c: temps.iter().copied().fold(f64::INFINITY, f64::min),
        region_mean_t_c: regions.iter().map(|&(r, s, a)| (r, s / a)).collect(),
        energy_balance_error_w_per_m: source - heat.iter().sum::<f64>(),
        boundary_heat_w_per_m: heat,
        source_w_per_m: source,
        q_w_per_m3: q,
        t_c: temps,
    })
}

/// Field maps of a thermal solution on its `mesh`: the per-triangle mean temperature and the
/// nodal temperature (both [`FieldQuantity::Temperature`], °C; contours of the nodal field are
/// isotherms). `refinement_levels` as in [`FieldMap::new`].
///
/// Errors: a solution with another vertex count than `mesh` ([`Error::InvalidParameter`]),
/// errors of [`FieldMap::new`] and [`NodalField::new`].
pub fn thermal_field_maps(
    mesh: &Mesh,
    solution: &ThermalSolution,
    refinement_levels: u32,
) -> Result<FieldMaps> {
    if solution.t_c.len() != mesh.vertices.len() {
        return Err(Error::InvalidParameter(
            "the thermal solution does not belong to this mesh".into(),
        ));
    }
    let means = mesh
        .triangles
        .iter()
        .map(|t| t.iter().map(|&v| solution.t_c[v]).sum::<f64>() / 3.0)
        .collect();
    Ok(FieldMaps {
        map: FieldMap::new(mesh, FieldQuantity::Temperature, means, refinement_levels)?,
        nodal: NodalField::new(
            mesh,
            FieldQuantity::Temperature,
            solution.t_c.clone(),
            refinement_levels,
        )?,
    })
}

/// One-way coupling F3 → F6: the time-averaged ohmic loss density per triangle in W/m³ of
/// an eddy-current solution ([`crate::eddy::solve_eddy_current`] of the same `problem`, which
/// is solved for the loop current 1 A peak) for the RMS loop current `current_rms` (A, finite;
/// at f = 0 the DC current), to be used as [`ThermalProblem::q_triangle`].
///
/// The value is the exact triangle mean of p = ½·|Ĵ|²/σ with the peak phasor
/// Î = √2·I_rms ([`crate::eddy::eddy_field_map`], [`FieldQuantity::LossDensity`]), so
/// ∫p dA = I_rms²·R' (W/m). At f = 0 the eddy solution is the static one and the same
/// expression gives the DC loss density J²/σ with J = I_dc/S (the phasor ½ and the √2 cancel).
///
/// Errors: those of [`crate::eddy::eddy_field_map`].
pub fn eddy_heat_source(
    problem: &EddyCurrentProblem<'_>,
    solution: &EddyCurrentSolution,
    current_rms: f64,
) -> Result<Vec<f64>> {
    if !current_rms.is_finite() {
        return Err(Error::InvalidParameter(format!(
            "current must be finite, got {current_rms} A"
        )));
    }
    Ok(eddy_field_map(
        problem,
        solution,
        FieldQuantity::LossDensity,
        std::f64::consts::SQRT_2 * current_rms,
        0,
    )?
    .values)
}

/// Temperature-dependent conductivity of one conductor material:
/// σ(T) = σ_20/(1 + α·(T − 20 °C)) (linear resistivity, IEC 60228 convention).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConductorMaterial {
    /// The material.
    pub material: MaterialId,
    /// Conductivity at 20 °C in S/m (finite, > 0), e.g. 5.8e7 for copper.
    pub sigma_20: f64,
    /// Temperature coefficient of the resistivity at 20 °C in 1/K (finite), e.g. 3.93e-3 for
    /// copper.
    pub alpha: f64,
}

impl ConductorMaterial {
    /// σ(T) in S/m at the temperature `t_c` (°C).
    ///
    /// Errors ([`Error::InvalidParameter`]): 1 + α·(T − 20 °C) not finite and > 0 (the
    /// resistivity model has no meaning there).
    pub fn sigma_at(&self, t_c: f64) -> Result<f64> {
        let f = 1.0 + self.alpha * (t_c - T_REF_C);
        if f > 0.0 && f.is_finite() {
            Ok(self.sigma_20 / f)
        } else {
            Err(Error::InvalidParameter(format!(
                "material {}: 1 + alpha·(T − 20 °C) = {f} at T = {t_c} °C is not > 0",
                self.material.0
            )))
        }
    }
}

/// Options of [`solve_electro_thermal`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElectroThermalOptions {
    /// Stop when the mean temperature of every conductor material changes by less than `tol`
    /// in one undamped step, K (finite, > 0). Default 1e-3 K.
    pub tol: f64,
    /// Maximum fixed-point iterations (≥ 1; each one F3 + F6 solve). Default 50.
    pub max_iter: usize,
    /// Damping λ of the update T ← T + λ·(F(T) − T), dimensionless in (0, 1]. Default 1.
    pub damping: f64,
    /// Runaway limit in °C (finite, above every boundary temperature): a rising conductor
    /// mean temperature above it is [`Error::ThermalRunaway`]. Default 1000 °C.
    pub t_max_c: f64,
}

impl Default for ElectroThermalOptions {
    fn default() -> Self {
        Self {
            tol: 1e-3,
            max_iter: 50,
            damping: 1.0,
            t_max_c: 1000.0,
        }
    }
}

/// Electro-thermal problem: F3 (or DC at f = 0) losses of a current-driven loop heat the
/// conductors (F6), whose conductivity follows their mean temperature.
#[derive(Debug, Clone, Copy)]
pub struct ElectroThermalProblem<'a> {
    /// The mesh (planar, m), shared by both formulations.
    pub mesh: &'a Mesh,
    /// Thermal conductivity λ in W/(m·K) per material (every material).
    pub lambda: &'a [(MaterialId, f64)],
    /// Additional, temperature-independent heat sources in W/m³ per material.
    pub q: &'a [(MaterialId, f64)],
    /// Thermal boundary conditions (as [`ThermalProblem::boundaries`]).
    pub boundaries: &'a [ThermalBoundary],
    /// Relative permeability per material (every material), as
    /// [`EddyCurrentProblem::mu_r`].
    pub mu_r: &'a [(MaterialId, f64)],
    /// The conducting materials with σ(T) (at least one; each must occur in the mesh); every
    /// other material is non-conducting.
    pub conductor_materials: &'a [ConductorMaterial],
    /// The conductors of the loop, as [`EddyCurrentProblem::conductors`].
    pub conductors: &'a [EddyConductor],
    /// Boundary with A = 0 of the F3 problem.
    pub dirichlet: &'a DirichletBoundary,
    /// Frequency in Hz (finite, ≥ 0; 0 = DC).
    pub frequency: f64,
    /// RMS loop current in A (finite; at f = 0 the DC current). The loss is I_rms²·R'(T).
    pub current_rms: f64,
}

/// Result of [`solve_electro_thermal`] at the converged fixed point.
#[derive(Debug, Clone, PartialEq)]
pub struct ElectroThermalSolution {
    /// The temperature field of the last iteration (sources: loss density + extra sources).
    pub thermal: ThermalSolution,
    /// Area mean temperature per conductor material (order of
    /// [`ElectroThermalProblem::conductor_materials`]) of the last thermal solve, °C.
    pub conductor_t_c: Vec<f64>,
    /// Conductivity used in the last F3 solve per conductor material, S/m (within `tol` of
    /// σ(`conductor_t_c`)).
    pub sigma_s_per_m: Vec<f64>,
    /// Loop resistance per unit length R' at the last iterate, Ω/m.
    pub r_ohm_per_m: f64,
    /// Ohmic loss per unit length I_rms²·R', W/m.
    pub loss_w_per_m: f64,
    /// Fixed-point iterations (each one F3 and one F6 solve).
    pub iterations: usize,
}

/// Solves the electro-thermal fixed point: σ_k = σ_k(T_k) → F3 loss density at I_rms
/// ([`eddy_heat_source`]) → F6 temperature ([`solve_thermal`]) → T_k = area mean
/// temperature of conductor material k, with the damped update T ← T + λ·(F(T) − T) until
/// max_k |F(T)_k − T_k| < `tol`. The start is the lowest boundary temperature (a lower bound
/// of the field for non-negative sources by the maximum principle), so for α > 0 the
/// iterates rise.
///
/// Runaway detection as in `jouleon_core::coupling::solve_network_coupled`: (1) growth test,
/// the step d = T_n − T_{n−1} ≥ 0 and the target change e ≥ d componentwise (Collatz–Wielandt
/// bound: secant loop gain ≥ 1) in [`RUNAWAY_GROWTH_ITERATIONS`] consecutive iterations;
/// (2) limit test, a target above `t_max_c` of a material that has risen in every iteration.
/// For one conductor with uniform heating the loop gain is α·I²·R'_20·R_th (R_th the thermal
/// resistance of the mean temperature, K·m/W): the iteration converges for a gain < 1 and
/// there is no steady state for a gain ≥ 1.
///
/// Errors: [`Error::ThermalRunaway`] (`device` = index into `conductor_materials`, `t_j` =
/// its mean temperature in °C), [`Error::NoConvergence`] for oscillating divergence, a NaN or
/// after `max_iter` iterations, [`Error::InvalidParameter`] for bad options, a conductor
/// material that is not in the mesh, σ_20 not finite and > 0, a non-finite α or current, a
/// resistivity factor 1 + α·(T − 20 °C) ≤ 0; errors of [`solve_eddy_current_tracked`] and
/// [`solve_thermal`].
pub fn solve_electro_thermal(
    problem: &ElectroThermalProblem<'_>,
    options: &ElectroThermalOptions,
) -> Result<ElectroThermalSolution> {
    let steps = options.max_iter.max(1);
    unobserved(steps, |t| {
        solve_electro_thermal_tracked(problem, options, t)
    })
}

/// [`solve_electro_thermal`] with a progress observer ([`crate::observe`]); one step per
/// fixed-point iteration (`max_iter` steps, the fraction jumps to 1 at convergence);
/// [`crate::observe::Control::Stop`] ends the solve with [`Error::Cancelled`].
///
/// Errors: those of [`solve_electro_thermal`], plus [`Error::Cancelled`].
pub fn solve_electro_thermal_observed(
    problem: &ElectroThermalProblem<'_>,
    options: &ElectroThermalOptions,
    observer: Observer<'_>,
) -> Result<ElectroThermalSolution> {
    let mut t = Tracker::new(observer, options.max_iter.max(1));
    let s = solve_electro_thermal_tracked(problem, options, &mut t)?;
    t.finish()?;
    Ok(s)
}

fn solve_electro_thermal_tracked(
    problem: &ElectroThermalProblem<'_>,
    options: &ElectroThermalOptions,
    tracker: &mut Tracker<'_>,
) -> Result<ElectroThermalSolution> {
    let o = options;
    let mesh = problem.mesh;
    let mats = problem.conductor_materials;
    if mats.is_empty() {
        return Err(Error::InvalidParameter(
            "the electro-thermal problem needs at least one conductor material".into(),
        ));
    }
    for m in mats {
        if !(m.sigma_20 > 0.0 && m.sigma_20.is_finite()) || !m.alpha.is_finite() {
            return Err(Error::InvalidParameter(format!(
                "material {}: sigma_20 must be finite and > 0 S/m and alpha finite, got {} S/m, \
                 {} 1/K",
                m.material.0, m.sigma_20, m.alpha
            )));
        }
        if !mesh.triangle_materials.contains(&m.material) {
            return Err(Error::InvalidParameter(format!(
                "conductor material {} has no triangles",
                m.material.0
            )));
        }
    }
    if !problem.current_rms.is_finite() {
        return Err(Error::InvalidParameter(format!(
            "current must be finite, got {} A",
            problem.current_rms
        )));
    }
    // Start: lowest boundary temperature.
    let mut t_start = f64::INFINITY;
    for b in problem.boundaries {
        let t = match b.condition {
            ThermalCondition::FixedTemperature { t_c } => t_c,
            ThermalCondition::Convection { t_amb_c, .. } => t_amb_c,
        };
        t_start = t_start.min(t);
    }
    if !(o.tol.is_finite() && o.tol > 0.0)
        || o.max_iter == 0
        || !(o.damping > 0.0 && o.damping <= 1.0)
        || !(o.t_max_c.is_finite() && o.t_max_c > t_start)
    {
        return Err(Error::InvalidParameter(format!(
            "electro-thermal options {o:?}: need tol > 0 K, max_iter >= 1, 0 < damping <= 1, \
             a finite t_max_c above the lowest boundary temperature {t_start} °C"
        )));
    }
    let nm = mats.len();
    let mut x = vec![t_start; nm];
    let mut rising = vec![true; nm];
    let mut prev: Option<(Vec<f64>, Vec<f64>)> = None;
    let mut growth = 0usize;
    for iterations in 1..=o.max_iter {
        tracker.begin_step(iterations - 1)?;
        let sigma: Vec<f64> = mats
            .iter()
            .zip(&x)
            .map(|(m, &t)| m.sigma_at(t))
            .collect::<Result<_>>()?;
        let table: Vec<(MaterialId, f64)> = mats
            .iter()
            .zip(&sigma)
            .map(|(m, &s)| (m.material, s))
            .collect();
        let eddy = EddyCurrentProblem {
            mesh,
            mu_r: problem.mu_r,
            sigma: &table,
            conductors: problem.conductors,
            dirichlet: problem.dirichlet,
            frequency: problem.frequency,
        };
        let es = tracker.part(0, 2, |t| solve_eddy_current_tracked(&eddy, t))?;
        let q = eddy_heat_source(&eddy, &es, problem.current_rms)?;
        let thermal = tracker.part(1, 2, |t| {
            solve_thermal_tracked(
                &ThermalProblem {
                    mesh,
                    lambda: problem.lambda,
                    q: problem.q,
                    q_triangle: Some(&q),
                    boundaries: problem.boundaries,
                },
                t,
            )
        })?;
        let target = material_means(mesh, &thermal.t_c, mats);
        for (r, (tg, t)) in rising.iter_mut().zip(target.iter().zip(&x)) {
            *r &= tg >= t;
        }
        for (k, &tk) in target.iter().enumerate() {
            if tk.is_nan() || tk < ABSOLUTE_ZERO_C {
                return Err(Error::NoConvergence { iterations });
            }
            if tk > o.t_max_c {
                return Err(if rising[k] {
                    Error::ThermalRunaway { device: k, t_j: tk }
                } else {
                    Error::NoConvergence { iterations }
                });
            }
        }
        let residual = target
            .iter()
            .zip(&x)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        if residual < o.tol {
            let i2 = problem.current_rms * problem.current_rms;
            return Ok(ElectroThermalSolution {
                thermal,
                conductor_t_c: target,
                sigma_s_per_m: sigma,
                r_ohm_per_m: es.r_ohm_per_m,
                loss_w_per_m: i2 * es.r_ohm_per_m,
                iterations,
            });
        }
        if let Some((x_prev, f_prev)) = &prev {
            if gain_at_least_one(&x, x_prev, &target, f_prev) {
                growth += 1;
            } else {
                growth = 0;
            }
            if growth >= RUNAWAY_GROWTH_ITERATIONS {
                let (device, t_j) = target
                    .iter()
                    .copied()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .unwrap_or((0, t_start));
                return Err(Error::ThermalRunaway { device, t_j });
            }
        }
        let next: Vec<f64> = x
            .iter()
            .zip(&target)
            .map(|(t, tg)| t + o.damping * (tg - t))
            .collect();
        prev = Some((std::mem::replace(&mut x, next), target));
    }
    Err(Error::NoConvergence {
        iterations: o.max_iter,
    })
}

/// Area mean of the nodal temperature over the triangles of each material, °C.
fn material_means(mesh: &Mesh, t_c: &[f64], mats: &[ConductorMaterial]) -> Vec<f64> {
    let mut sum = vec![0.0; mats.len()];
    let mut area = vec![0.0; mats.len()];
    for (t, m) in mesh.triangle_materials.iter().enumerate() {
        if let Some(k) = mats.iter().position(|c| c.material == *m) {
            let a = mesh.triangle_area(t).abs();
            sum[k] += a * mesh.triangles[t].iter().map(|&v| t_c[v]).sum::<f64>() / 3.0;
            area[k] += a;
        }
    }
    sum.iter().zip(&area).map(|(s, a)| s / a).collect()
}

/// Collatz–Wielandt test of `jouleon_core::coupling`: the step d = x − x_prev is ≥ 0 and
/// non-zero and every component with d_k > 0 has f_k − f_prev_k ≥ d_k (secant loop gain ≥ 1;
/// R. A. Horn, C. R. Johnson, *Matrix Analysis*, 2nd ed., 2013, §8.1).
fn gain_at_least_one(x: &[f64], x_prev: &[f64], f: &[f64], f_prev: &[f64]) -> bool {
    let mut any = false;
    for k in 0..x.len() {
        let d = x[k] - x_prev[k];
        let e = f[k] - f_prev[k];
        if d < 0.0 || e < d {
            return false;
        }
        any |= d > 0.0;
    }
    any
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Geometry, ModelKind, Polygon, Region};
    use crate::mesh::{mesh_geometry, MeshOptions};
    use crate::observe::{Control, SolveProgress};

    fn square(max_area: f64) -> Mesh {
        let g = Geometry::new(
            ModelKind::Planar { length_z: 1.0 },
            vec![Region::new(
                RegionId(3),
                MaterialId(1),
                Polygon::rectangle(0.0, 0.0, 1.0, 1.0).unwrap(),
            )],
        )
        .unwrap();
        mesh_geometry(
            &g,
            &MeshOptions {
                max_area: Some(max_area),
                ..MeshOptions::default()
            },
        )
        .unwrap()
    }

    fn side(x0: f64, y0: f64, x1: f64, y1: f64) -> BoundarySelection {
        BoundarySelection::Segment {
            from: Point2::new(x0, y0),
            to: Point2::new(x1, y1),
        }
    }

    #[test]
    fn linear_profile_and_heat_flow_without_source() {
        // λ = 2 W/(m·K), T = 10 °C at x = 0 and 30 °C at x = 1 m, adiabatic top and bottom:
        // T = 10 + 20·x exactly (P1 contains linear functions), heat flux λ·20 = 40 W/m²
        // over a height of 1 m: 40 W/m enters at x = 1 and leaves at x = 0.
        let m = square(0.01);
        let bcs = [
            ThermalBoundary {
                selection: side(0.0, 0.0, 0.0, 1.0),
                condition: ThermalCondition::FixedTemperature { t_c: 10.0 },
            },
            ThermalBoundary {
                selection: side(1.0, 0.0, 1.0, 1.0),
                condition: ThermalCondition::FixedTemperature { t_c: 30.0 },
            },
        ];
        let s = solve_thermal(&ThermalProblem {
            mesh: &m,
            lambda: &[(MaterialId(1), 2.0)],
            q: &[],
            q_triangle: None,
            boundaries: &bcs,
        })
        .unwrap();
        for (v, p) in m.vertices.iter().enumerate() {
            assert!((s.t_c[v] - (10.0 + 20.0 * p.x)).abs() < 1e-9);
        }
        assert!((s.boundary_heat_w_per_m[0] - 40.0).abs() < 1e-8);
        assert!((s.boundary_heat_w_per_m[1] + 40.0).abs() < 1e-8);
        assert!(s.energy_balance_error_w_per_m.abs() < 1e-8);
        assert!((s.t_max_c - 30.0).abs() < 1e-9 && (s.t_min_c - 10.0).abs() < 1e-9);
        // Mean of a linear field over the square = value at the centroid, 20 °C.
        assert!((s.region_mean(RegionId(3)).unwrap() - 20.0).abs() < 1e-9);
        let p = s.temperature_at(&m, Point2::new(0.25, 0.4)).unwrap();
        assert!((p - 15.0).abs() < 1e-9);
        assert!(s.temperature_at(&m, Point2::new(2.0, 0.0)).is_err());
        let maps = thermal_field_maps(&m, &s, 0).unwrap();
        assert_eq!(maps.map.quantity, FieldQuantity::Temperature);
        assert_eq!(maps.nodal.values, s.t_c);
    }

    #[test]
    fn robin_only_problem_and_energy_balance() {
        // Uniform q = 1000 W/m³ in the unit square, convection h = 5 W/(m²·K) to 25 °C on all
        // four sides, no fixed temperature: all ∫q dA = 1000 W/m leaves by convection.
        let m = square(0.02);
        let bcs = [ThermalBoundary {
            selection: BoundarySelection::Regions(vec![RegionId(3)]),
            condition: ThermalCondition::Convection {
                h: 5.0,
                t_amb_c: 25.0,
            },
        }];
        let s = solve_thermal(&ThermalProblem {
            mesh: &m,
            lambda: &[(MaterialId(1), 1.0)],
            q: &[(MaterialId(1), 1000.0)],
            q_triangle: None,
            boundaries: &bcs,
        })
        .unwrap();
        assert!((s.source_w_per_m - 1000.0).abs() < 1e-9);
        assert!((s.boundary_heat_w_per_m[0] - 1000.0).abs() < 1e-6);
        assert!(s.t_min_c > 25.0);
    }

    #[test]
    fn first_boundary_owns_shared_edges_and_observer_stops() {
        // Fixed at x = 0, convection on every boundary edge of the region afterwards: the
        // x = 0 edges stay fixed (first owner), the rest convects.
        let m = square(0.05);
        let bcs = [
            ThermalBoundary {
                selection: side(0.0, 0.0, 0.0, 1.0),
                condition: ThermalCondition::FixedTemperature { t_c: 0.0 },
            },
            ThermalBoundary {
                selection: BoundarySelection::Regions(vec![RegionId(3)]),
                condition: ThermalCondition::Convection {
                    h: 10.0,
                    t_amb_c: 0.0,
                },
            },
        ];
        let p = ThermalProblem {
            mesh: &m,
            lambda: &[(MaterialId(1), 1.0)],
            q: &[(MaterialId(1), 100.0)],
            q_triangle: None,
            boundaries: &bcs,
        };
        let s = solve_thermal(&p).unwrap();
        let total: f64 = s.boundary_heat_w_per_m.iter().sum();
        assert!((total - 100.0).abs() < 1e-6);
        assert!(s.boundary_heat_w_per_m.iter().all(|&h| h > 0.0));
        let mut stop = |_: SolveProgress| Control::Stop;
        assert_eq!(solve_thermal_observed(&p, &mut stop), Err(Error::Cancelled));
        let mut n = 0;
        let mut go = |_: SolveProgress| {
            n += 1;
            Control::Continue
        };
        assert_eq!(solve_thermal_observed(&p, &mut go).unwrap(), s);
        assert!(n > 1);
    }

    #[test]
    fn invalid_input_is_an_error() {
        let m = square(0.1);
        let fixed = [ThermalBoundary {
            selection: side(0.0, 0.0, 0.0, 1.0),
            condition: ThermalCondition::FixedTemperature { t_c: 20.0 },
        }];
        let ok = ThermalProblem {
            mesh: &m,
            lambda: &[(MaterialId(1), 1.0)],
            q: &[],
            q_triangle: None,
            boundaries: &fixed,
        };
        assert!(solve_thermal(&ok).is_ok());
        assert!(solve_thermal(&ThermalProblem { lambda: &[], ..ok }).is_err());
        assert!(solve_thermal(&ThermalProblem {
            lambda: &[(MaterialId(1), 0.0)],
            ..ok
        })
        .is_err());
        assert!(solve_thermal(&ThermalProblem {
            boundaries: &[],
            ..ok
        })
        .is_err());
        assert!(solve_thermal(&ThermalProblem {
            q_triangle: Some(&[1.0]),
            ..ok
        })
        .is_err());
        assert!(solve_thermal(&ThermalProblem {
            q: &[(MaterialId(1), f64::NAN)],
            ..ok
        })
        .is_err());
        let none = [ThermalBoundary {
            selection: BoundarySelection::Regions(vec![RegionId(9)]),
            condition: ThermalCondition::FixedTemperature { t_c: 20.0 },
        }];
        assert!(solve_thermal(&ThermalProblem {
            boundaries: &none,
            ..ok
        })
        .is_err());
        for c in [
            ThermalCondition::FixedTemperature { t_c: -300.0 },
            ThermalCondition::Convection {
                h: 0.0,
                t_amb_c: 20.0,
            },
            ThermalCondition::Convection {
                h: 1.0,
                t_amb_c: f64::INFINITY,
            },
        ] {
            let b = [ThermalBoundary {
                selection: side(0.0, 0.0, 0.0, 1.0),
                condition: c,
            }];
            assert!(solve_thermal(&ThermalProblem {
                boundaries: &b,
                ..ok
            })
            .is_err());
        }
        // Two fixed boundaries meeting at a corner with different temperatures.
        let clash = [
            ThermalBoundary {
                selection: side(0.0, 0.0, 0.0, 1.0),
                condition: ThermalCondition::FixedTemperature { t_c: 20.0 },
            },
            ThermalBoundary {
                selection: side(0.0, 0.0, 1.0, 0.0),
                condition: ThermalCondition::FixedTemperature { t_c: 30.0 },
            },
        ];
        assert!(solve_thermal(&ThermalProblem {
            boundaries: &clash,
            ..ok
        })
        .is_err());
        let cu = ConductorMaterial {
            material: MaterialId(1),
            sigma_20: 5.8e7,
            alpha: 3.93e-3,
        };
        assert!((cu.sigma_at(20.0).unwrap() - 5.8e7).abs() < 1e-6);
        assert!(cu.sigma_at(-300.0).is_err());
    }
}
