//! Transient heat conduction (formulation F6 with heat capacity, planar or axisymmetric) and
//! the F5 → F6 coupling with time-varying losses (V20-FEM-02).
//!
//! **Field equation.** ρc·∂T/∂t − ∇·(λ∇T) = q(t), with the volumetric heat capacity ρc in
//! J/(m³·K) per material, λ in W/(m·K) and the source q in W/m³; boundary conditions as in the
//! steady case ([`crate::thermal`]: fixed temperature, convection, adiabatic). Planar models
//! are per unit length, axisymmetric ones (x = r, y = z) carry the 2π·r weighting of
//! [`ThermalGeometry::Axisymmetric`] and give totals of the whole body.
//!
//! **Discretisation.** P1 elements with the consistent mass matrix M = ∫ρc·λ_iλ_j·w dA and the
//! θ-scheme on a fixed step Δt:
//!
//! (M/Δt + θ·A)·Tⁿ⁺¹ = (M/Δt − (1 − θ)·A)·Tⁿ + b_conv + b_q,ₙ,
//!
//! with A = K + R (conduction and convective boundary matrix, as in the steady solve), θ = 1
//! (backward Euler, first order, L-stable) or θ = ½ (Crank–Nicolson, second order). The source
//! of step n is the time average of q over [tₙ, tₙ₊₁] (piecewise-constant in time, so the
//! source term of both time levels is the same). Fixed temperatures hold for t > 0; the
//! initial field may differ from them at t = 0.
//!
//! **Energy balance** (exact discrete identity, since A·1 = R·1 and 1ᵀK = 0): per step
//! ∫q·w dA − Σ heat out = 1ᵀM·(Tⁿ⁺¹ − Tⁿ)/Δt, with the heat out of a fixed boundary from the
//! reaction of its rows and of a convective boundary θ·h·∫(Tⁿ⁺¹ − T_amb)·w ds +
//! (1 − θ)·h·∫(Tⁿ − T_amb)·w ds. [`TransientThermalResult::energy_balance_error`] reports the
//! remainder (linear-solver residual).
//!
//! **F5 → F6.** [`f5_loss_windows`] runs a current-driven F5 transient
//! ([`crate::transient::FieldCircuitDevice`]) and returns the loss density per triangle
//! averaged over consecutive windows of the field run; with Δt = window length they are the
//! per-step sources [`TransientThermalProblem::q_steps`] of the thermal run on the same mesh.
//!
//! References: F. P. Incropera, D. P. DeWitt, *Fundamentals of Heat and Mass Transfer*, 6th
//! ed., Wiley 2007, §5.5 (plane wall, Fourier series of the transient solution); V. Thomée,
//! *Galerkin Finite Element Methods for Parabolic Problems*, 2nd ed., Springer 2006, ch. 1
//! and 7 (backward Euler and Crank–Nicolson for the heat equation).

use jouleon_core::circuit::CompanionDevice;
use jouleon_core::{Error, Result};

use crate::geometry::{MaterialId, RegionId};
use crate::mesh::Mesh;
use crate::observe::{unobserved, Observer, Tracker};
use crate::poisson::DirichletSystem;
use crate::sparse::{pcg_tracked, CgOptions, RealPrecond};
use crate::thermal::{
    add_matrices, add_scaled, extremes, triangle_data, BoundarySetup, ThermalBoundary,
    ThermalGeometry, Weights,
};
use crate::transient::{FieldCircuitDevice, TransientFieldResult, TransientProblem};

/// Time integration of [`solve_thermal_transient`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ThermalIntegration {
    /// Backward Euler (θ = 1): first order, L-stable, no oscillations after a jump.
    #[default]
    BackwardEuler,
    /// Crank–Nicolson (θ = ½): second order; high-frequency error components of a
    /// non-smooth start decay slowly (oscillate) unless Δt is small.
    CrankNicolson,
}

impl ThermalIntegration {
    fn theta(self) -> f64 {
        match self {
            Self::BackwardEuler => 1.0,
            Self::CrankNicolson => 0.5,
        }
    }
}

/// Initial temperature field at t = 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum InitialTemperature<'a> {
    /// The same temperature in °C (finite, above −273.15 °C) at every vertex.
    Uniform(f64),
    /// One temperature per mesh vertex in °C (finite).
    PerVertex(&'a [f64]),
}

/// Transient heat-conduction problem.
#[derive(Debug, Clone, Copy)]
pub struct TransientThermalProblem<'a> {
    /// The mesh (coordinates in m; for an axisymmetric model x = r ≥ 0, y = z).
    pub mesh: &'a Mesh,
    /// Planar (per unit length) or axisymmetric (whole body).
    pub geometry: ThermalGeometry,
    /// Thermal conductivity λ in W/(m·K) (finite, > 0) per material; every material needs an
    /// entry.
    pub lambda: &'a [(MaterialId, f64)],
    /// Volumetric heat capacity ρ·c in J/(m³·K) (finite, > 0) per material; every material
    /// needs an entry (e.g. copper 3.45e6).
    pub rho_c: &'a [(MaterialId, f64)],
    /// Constant heat source density q in W/m³ per material (a material without an entry has
    /// none).
    pub q: &'a [(MaterialId, f64)],
    /// Time-varying source: `q_steps[n][t]` is the mean heat source density in W/m³ (finite)
    /// of triangle t over step n (from tₙ to tₙ₊₁); one entry per step of the run, added to
    /// `q`. E.g. the windows of [`f5_loss_windows`].
    pub q_steps: Option<&'a [Vec<f64>]>,
    /// Boundary conditions (at least one), as [`crate::thermal::ThermalProblem::boundaries`].
    pub boundaries: &'a [ThermalBoundary],
    /// Temperature field at t = 0.
    pub initial: InitialTemperature<'a>,
}

/// Options of [`solve_thermal_transient`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransientThermalOptions {
    /// Time step Δt in s (finite, > 0).
    pub dt: f64,
    /// Number of steps (≥ 1); the run ends at t = steps·Δt.
    pub steps: usize,
    /// Time integration.
    pub method: ThermalIntegration,
    /// Store the nodal field every `snapshot_every` steps in
    /// [`TransientThermalResult::snapshots`] (0: only the final field in
    /// [`TransientThermalResult::t_c`]).
    pub snapshot_every: usize,
}

/// Result of [`solve_thermal_transient`]. Every series has one entry per time point
/// t_k = k·Δt, k = 0 … steps; per-step quantities (heat flow, source, balance) are 0 at k = 0
/// and belong to the step ending at t_k otherwise. Heat flows and powers are in W/m for a
/// planar model and in W for an axisymmetric one, energies in J/m or J.
#[derive(Debug, Clone, PartialEq)]
pub struct TransientThermalResult {
    /// Time points in s.
    pub times_s: Vec<f64>,
    /// Largest vertex temperature in °C per time point.
    pub t_max_c: Vec<f64>,
    /// Region ids of [`TransientThermalResult::region_mean_t_c`], sorted.
    pub regions: Vec<RegionId>,
    /// `region_mean_t_c[r][k]`: area (planar) or volume (axisymmetric) mean temperature of
    /// region `regions[r]` in °C at t_k.
    pub region_mean_t_c: Vec<Vec<f64>>,
    /// `boundary_heat[b][k]`: heat flow out of the domain through boundary b during the step
    /// ending at t_k (θ-weighted, see the module docs), W/m or W.
    pub boundary_heat: Vec<Vec<f64>>,
    /// Heat source ∫q·w dA of the step ending at t_k, W/m or W.
    pub source: Vec<f64>,
    /// Stored heat 1ᵀM·(T_k − T_0) = ∫ρc·(T_k − T_0)·w dA relative to t = 0, J/m or J.
    pub stored_energy: Vec<f64>,
    /// Energy balance source − Σ heat out − ΔE/Δt of the step ending at t_k, W/m or W
    /// (solver residual; ≈ 0).
    pub energy_balance_error: Vec<f64>,
    /// Nodal fields (time in s, temperature per vertex in °C) every
    /// [`TransientThermalOptions::snapshot_every`] steps, including t = 0.
    pub snapshots: Vec<(f64, Vec<f64>)>,
    /// Temperature per vertex at the end of the run, °C.
    pub t_c: Vec<f64>,
}

/// Solves the transient heat conduction of `problem` with the θ-scheme of the module docs.
///
/// Errors ([`Error::InvalidParameter`]): those of [`crate::thermal::solve_thermal`] (λ,
/// sources, boundaries), a material without ρc or ρc not finite and positive, Δt not finite
/// and positive, zero steps, `q_steps` not one finite value per triangle for every step, an initial
/// field with another length than the vertex count or a temperature not finite (or below
/// −273.15 °C), a vertex with r < 0 in an axisymmetric model. Errors of the solver.
pub fn solve_thermal_transient(
    problem: &TransientThermalProblem<'_>,
    options: &TransientThermalOptions,
) -> Result<TransientThermalResult> {
    unobserved(options.steps.max(1), |t| solve_tracked(problem, options, t))
}

/// [`solve_thermal_transient`] with a progress observer ([`crate::observe`], one observer step
/// per time step); [`crate::observe::Control::Stop`] ends the run with [`Error::Cancelled`].
///
/// Errors: those of [`solve_thermal_transient`], plus [`Error::Cancelled`].
pub fn solve_thermal_transient_observed(
    problem: &TransientThermalProblem<'_>,
    options: &TransientThermalOptions,
    observer: Observer<'_>,
) -> Result<TransientThermalResult> {
    let mut t = Tracker::new(observer, options.steps.max(1));
    let r = solve_tracked(problem, options, &mut t)?;
    t.finish()?;
    Ok(r)
}

/// The prepared step matrix, without or with fixed-temperature vertices.
enum StepSolver<'a> {
    Free(RealPrecond),
    Fixed(DirichletSystem<'a>),
}

fn solve_tracked(
    p: &TransientThermalProblem<'_>,
    o: &TransientThermalOptions,
    tracker: &mut Tracker<'_>,
) -> Result<TransientThermalResult> {
    let mesh = p.mesh;
    let nv = mesh.vertices.len();
    let nt = mesh.triangles.len();
    if !(o.dt > 0.0 && o.dt.is_finite()) || o.steps == 0 {
        return Err(Error::InvalidParameter(format!(
            "transient thermal run needs a finite dt > 0 s and at least one step, got dt = {} s, \
             {} steps",
            o.dt, o.steps
        )));
    }
    let (lam, q0) = triangle_data(mesh, p.lambda, p.q, None)?;
    let mut rho_c = Vec::with_capacity(nt);
    for &m in &mesh.triangle_materials {
        match p.rho_c.iter().find(|(id, _)| *id == m).map(|&(_, v)| v) {
            Some(c) if c > 0.0 && c.is_finite() => rho_c.push(c),
            Some(c) => {
                return Err(Error::InvalidParameter(format!(
                    "heat capacity rho_c of material {} must be finite and > 0 J/(m^3·K), got {c}",
                    m.0
                )))
            }
            None => {
                return Err(Error::InvalidParameter(format!(
                    "no heat capacity rho_c for material {}",
                    m.0
                )))
            }
        }
    }
    if let Some(qs) = p.q_steps {
        if qs.len() != o.steps {
            return Err(Error::InvalidParameter(format!(
                "{} source steps for {} time steps",
                qs.len(),
                o.steps
            )));
        }
        for (n, s) in qs.iter().enumerate() {
            if s.len() != nt || s.iter().any(|x| !x.is_finite()) {
                return Err(Error::InvalidParameter(format!(
                    "source step {n}: need {nt} finite triangle heat sources in W/m^3"
                )));
            }
        }
    }
    let mut temps = match p.initial {
        InitialTemperature::Uniform(t) => vec![t; nv],
        InitialTemperature::PerVertex(t) => {
            if t.len() != nv {
                return Err(Error::InvalidParameter(format!(
                    "{} initial temperatures for {nv} vertices",
                    t.len()
                )));
            }
            t.to_vec()
        }
    };
    if let Some(t) = temps.iter().find(|t| !(t.is_finite() && **t > -273.15)) {
        return Err(Error::InvalidParameter(format!(
            "initial temperature must be finite and above -273.15 °C, got {t}"
        )));
    }

    let geometry = p.geometry;
    let bnd = BoundarySetup::new(mesh, p.boundaries, geometry)?;
    let w = Weights::new(mesh, geometry)?;
    let k = w.stiffness(mesh, &lam)?;
    let (r, b_conv) = bnd.convection(mesh, &w)?;
    let a = add_matrices(nv, &k, &r)?;
    let m = w.mass(mesh, &rho_c)?;
    let theta = o.method.theta();
    let inv_dt = 1.0 / o.dt;
    let s = add_scaled(nv, &[(inv_dt, &m), (theta, &a)])?;
    let s_old = add_scaled(nv, &[(inv_dt, &m), (theta - 1.0, &a)])?;
    let cg = CgOptions::default();

    let t0 = temps.clone();
    let regions: Vec<RegionId> = w
        .region_means(mesh, &temps)
        .iter()
        .map(|&(r, _)| r)
        .collect();
    let nb = p.boundaries.len();
    let mut res = TransientThermalResult {
        times_s: vec![0.0],
        t_max_c: vec![extremes(&temps).0],
        region_mean_t_c: w
            .region_means(mesh, &temps)
            .iter()
            .map(|&(_, t)| vec![t])
            .collect(),
        regions,
        boundary_heat: vec![vec![0.0]; nb],
        source: vec![0.0],
        stored_energy: vec![0.0],
        energy_balance_error: vec![0.0],
        snapshots: if o.snapshot_every > 0 {
            vec![(0.0, temps.clone())]
        } else {
            Vec::new()
        },
        t_c: Vec::new(),
    };
    let mut q = q0.clone();
    let mut solver: Option<StepSolver<'_>> = None;
    for n in 0..o.steps {
        tracker.begin_step(n)?;
        if let Some(qs) = p.q_steps {
            for (qt, (base, extra)) in q.iter_mut().zip(q0.iter().zip(&qs[n])) {
                *qt = base + extra;
            }
        }
        let b_q = w.source_load(mesh, &q);
        let rhs: Vec<f64> = s_old
            .mul_vec(&temps)?
            .iter()
            .zip(b_conv.iter().zip(&b_q))
            .map(|(x, (c, d))| x + c + d)
            .collect();
        // The matrix is the same in every step: it is factorised in the first one.
        if solver.is_none() {
            solver = Some(if bnd.fixed.is_empty() {
                StepSolver::Free(RealPrecond::automatic(&s, &mut None, tracker)?)
            } else {
                StepSolver::Fixed(DirichletSystem::new(&s, &bnd.fixed, tracker)?)
            });
        }
        let new = match &solver {
            Some(StepSolver::Free(pre)) => pcg_tracked(&s, &rhs, &cg, pre, tracker)?.x,
            Some(StepSolver::Fixed(d)) => d.solve(&rhs, &bnd.fixed_values, &cg, tracker)?.0,
            None => return Err(Error::SingularMatrix),
        };
        if let Some(v) = new.iter().position(|x| !x.is_finite()) {
            return Err(Error::NonFinite(format!("temperature of vertex {v}")));
        }
        let reaction: Vec<f64> = s
            .mul_vec(&new)?
            .iter()
            .zip(&rhs)
            .map(|(x, y)| x - y)
            .collect();
        let heat = bnd.heat(mesh, &w, &new, &temps, theta, &reaction);
        let source = w.integral(&q);
        let diff: Vec<f64> = new.iter().zip(&t0).map(|(a, b)| a - b).collect();
        let stored: f64 = m.mul_vec(&diff)?.iter().sum();
        let d_stored = stored - res.stored_energy.last().copied().unwrap_or(0.0);
        let t = (n + 1) as f64 * o.dt;
        res.times_s.push(t);
        res.t_max_c.push(extremes(&new).0);
        for (series, (_, mean)) in res
            .region_mean_t_c
            .iter_mut()
            .zip(w.region_means(mesh, &new))
        {
            series.push(mean);
        }
        for (series, h) in res.boundary_heat.iter_mut().zip(&heat) {
            series.push(*h);
        }
        res.source.push(source);
        res.stored_energy.push(stored);
        res.energy_balance_error
            .push(source - heat.iter().sum::<f64>() - d_stored * inv_dt);
        temps = new;
        if o.snapshot_every > 0 && (n + 1) % o.snapshot_every == 0 {
            res.snapshots.push((t, temps.clone()));
        }
    }
    res.t_c = temps;
    Ok(res)
}

/// Loss densities of an F5 run averaged over consecutive windows, from [`f5_loss_windows`].
#[derive(Debug, Clone, PartialEq)]
pub struct F5LossWindows {
    /// The waveforms of the whole F5 run ([`TransientFieldResult`]; its
    /// `loss_density_w_per_m3` is the mean over the whole run).
    pub field: TransientFieldResult,
    /// Length of one window in s (= `steps_per_window`·h; use it as the thermal Δt).
    pub window_s: f64,
    /// `windows[n][t]`: mean loss density in W/m³ of triangle t over window n (from n·window_s
    /// to (n + 1)·window_s); solid conductors σ·|E|² averaged over the triangle, stranded parts
    /// with the winding resistance only (not the lead resistance, [`crate::transient::Winding`]).
    pub windows: Vec<Vec<f64>>,
}

/// Runs the current-driven F5 transient of `problem` (as
/// [`crate::transient::run_current_driven`]: `currents[k][w]` in A of winding w at
/// t = (k + 1)·h, start de-energised) and averages the loss density per triangle over windows
/// of `steps_per_window` steps, the time-varying source of a transient thermal run on the same
/// mesh ([`TransientThermalProblem::q_steps`] with Δt = [`F5LossWindows::window_s`]). The
/// window mean is the time integral of the step losses (backward Euler: each step's loss
/// holds for its whole step) divided by the window length, so Σ_n window_n·window_s =
/// ∫p dt over the run.
///
/// Errors ([`Error::InvalidParameter`]): `steps_per_window` = 0 or a step count that is not a
/// multiple of it, and the errors of [`crate::transient::run_current_driven`].
pub fn f5_loss_windows(
    problem: &TransientProblem<'_>,
    h: f64,
    currents: &[Vec<f64>],
    steps_per_window: usize,
) -> Result<F5LossWindows> {
    if steps_per_window == 0
        || currents.is_empty()
        || !currents.len().is_multiple_of(steps_per_window)
    {
        return Err(Error::InvalidParameter(format!(
            "{} F5 steps do not split into windows of {steps_per_window} steps",
            currents.len()
        )));
    }
    // Averaging window of the device from t = 0: its cumulative mean times the elapsed time
    // is the running integral of the loss density.
    let mut dev = FieldCircuitDevice::new(problem, 0.0)?;
    let nw = dev.windings();
    let r_eq = dev.resistance(h)?;
    let nt = problem.mesh.triangles.len();
    let mut integral_prev = vec![0.0; nt];
    let mut elapsed = 0.0;
    let mut windows = Vec::with_capacity(currents.len() / steps_per_window);
    for (k, i) in currents.iter().enumerate() {
        if i.len() != nw || i.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "step {k}: need {nw} finite winding currents in A, got {i:?}"
            )));
        }
        let t = (k + 1) as f64 * h;
        let v_hist = dev.history(t, h)?;
        let v: Vec<f64> = (0..nw)
            .map(|w| v_hist[w] + (0..nw).map(|q| r_eq[w * nw + q] * i[q]).sum::<f64>())
            .collect();
        dev.accept(t, h, i, &v)?;
        elapsed += h;
        if (k + 1) % steps_per_window == 0 {
            let mean = dev.result().loss_density_w_per_m3;
            let integral: Vec<f64> = mean.iter().map(|p| p * elapsed).collect();
            let window_s = steps_per_window as f64 * h;
            windows.push(
                integral
                    .iter()
                    .zip(&integral_prev)
                    .map(|(a, b)| (a - b) / window_s)
                    .collect(),
            );
            integral_prev = integral;
        }
    }
    Ok(F5LossWindows {
        field: dev.result(),
        window_s: steps_per_window as f64 * h,
        windows,
    })
}
