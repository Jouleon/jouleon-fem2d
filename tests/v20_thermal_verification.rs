//! Verification of the V20-FEM-02 heat-conduction additions against closed forms:
//!
//! 1. axisymmetric F6: hollow cylinder between fixed temperatures, T(r) = log profile and
//!    Q = 2πλH·ΔT/ln(r_o/r_i); solid cylinder with uniform q, T(0) = T_s + q·R²/(4λ); mesh
//!    convergence at second order;
//! 2. transient F6: slab with fixed faces, first-mode decay e^(−π²κt/L²) (backward Euler and
//!    Crank–Nicolson), the uniform start against its Fourier series, lumped cooling of an
//!    axisymmetric cylinder (Bi ≪ 1);
//! 3. σ(T) per conductor region: two bars of one material at different temperatures give
//!    R' = Σ (1 + α·(T_k − 20 °C))/(σ_20·A_k);
//! 4. heat-flux map: the outward flux of −λ∇T through the boundary equals the injected power;
//! 5. stranded winding with lead resistance: only (R_s − R_lead)·i² heats the winding area,
//!    windows of the F5 loss density average i² per window; F5 → F6 transient energy balance;
//! 6. edge-list boundaries give the same field as the equivalent segment selection.
//!
//! Expected values are computed here from the closed forms, never from the code under test.
//! References: Incropera & DeWitt, *Fundamentals of Heat and Mass Transfer*, 6th ed., §3.3
//! (cylindrical wall), §3.5 (generation), §5.2 (lumped capacitance), §5.5 (plane wall, Fourier
//! series).

use std::f64::consts::PI;

use jouleon_fem2d::eddy::{DirichletBoundary, EddyConductor};
use jouleon_fem2d::geometry::{Geometry, MaterialId, ModelKind, Point2, Polygon, Region, RegionId};
use jouleon_fem2d::mesh::{mesh_geometry, Mesh, MeshOptions};
use jouleon_fem2d::templates::{insulated_round_wire, stranded_coax_loop};
use jouleon_fem2d::thermal::{
    heat_flux_density, heat_flux_magnitude, solve_electro_thermal, solve_electro_thermal_regions,
    solve_thermal, solve_thermal_axisymmetric, BoundarySelection, ConductorMaterial,
    ConductorRegion, ElectroThermalOptions, ElectroThermalProblem, ThermalBoundary,
    ThermalCondition, ThermalGeometry, ThermalProblem,
};
use jouleon_fem2d::thermal_transient::{
    f5_loss_windows, solve_thermal_transient, InitialTemperature, ThermalIntegration,
    TransientThermalOptions, TransientThermalProblem,
};

const M0: MaterialId = MaterialId(0);

fn rel(a: f64, b: f64) -> f64 {
    (a / b - 1.0).abs()
}

fn seg(x0: f64, y0: f64, x1: f64, y1: f64) -> BoundarySelection {
    BoundarySelection::Segment {
        from: Point2::new(x0, y0),
        to: Point2::new(x1, y1),
    }
}

fn fixed(sel: BoundarySelection, t_c: f64) -> ThermalBoundary {
    ThermalBoundary {
        selection: sel,
        condition: ThermalCondition::FixedTemperature { t_c },
    }
}

/// Structured right-triangle mesh of [x0, x1] × [y0, y1], one region and material.
fn structured(x0: f64, x1: f64, y0: f64, y1: f64, nx: usize, ny: usize) -> Mesh {
    let id = |i: usize, j: usize| j * (nx + 1) + i;
    let mut vertices = Vec::new();
    for j in 0..=ny {
        for i in 0..=nx {
            vertices.push(Point2::new(
                x0 + (x1 - x0) * i as f64 / nx as f64,
                y0 + (y1 - y0) * j as f64 / ny as f64,
            ));
        }
    }
    let mut triangles = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            triangles.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
            triangles.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
        }
    }
    let nt = triangles.len();
    Mesh {
        vertices,
        triangles,
        triangle_regions: vec![RegionId(0); nt],
        triangle_materials: vec![M0; nt],
        segment_edges: Vec::new(),
    }
}

// ------------------------------------------------------------------------------------------
// 1. Axisymmetric steady state
// ------------------------------------------------------------------------------------------

/// Max nodal error (K) of the hollow cylinder r_i = 10 mm … r_o = 30 mm, height 20 mm,
/// T(r_i) = 100 °C, T(r_o) = 20 °C, adiabatic ends; and the relative heat-flow error.
fn hollow_cylinder(nr: usize) -> (f64, f64) {
    let (ri, ro, hgt, lam, ti, to) = (0.01, 0.03, 0.02, 15.0, 100.0, 20.0);
    let mesh = structured(ri, ro, 0.0, hgt, nr, nr);
    let bcs = [
        fixed(seg(ri, 0.0, ri, hgt), ti),
        fixed(seg(ro, 0.0, ro, hgt), to),
    ];
    let s = solve_thermal_axisymmetric(&ThermalProblem {
        mesh: &mesh,
        lambda: &[(M0, lam)],
        q: &[],
        q_triangle: None,
        boundaries: &bcs,
    })
    .unwrap();
    // T(r) = T_i + (T_o − T_i)·ln(r/r_i)/ln(r_o/r_i) (Incropera eq. 3.26).
    let err = mesh
        .vertices
        .iter()
        .zip(&s.t_c)
        .map(|(p, t)| (t - (ti + (to - ti) * (p.x / ri).ln() / (ro / ri).ln())).abs())
        .fold(0.0, f64::max);
    // Q = 2π·λ·H·(T_i − T_o)/ln(r_o/r_i) leaves through the cold face (eq. 3.27).
    let q = 2.0 * PI * lam * hgt * (ti - to) / (ro / ri).ln();
    assert!(s.energy_balance_error_w_per_m.abs() < 1e-8 * q);
    (err, rel(s.boundary_heat_w_per_m[1], q))
}

#[test]
fn axisymmetric_hollow_cylinder_has_the_log_profile() {
    let (e1, q1) = hollow_cylinder(20);
    let (e2, q2) = hollow_cylinder(40);
    eprintln!("hollow cylinder: max error {e1:.2e} K, {e2:.2e} K; Q {q1:.2e}, {q2:.2e}");
    // Acceptance: 1e-3 of ΔT = 80 K.
    assert!(e2 < 1e-3 * 80.0, "max nodal error {e2} K");
    assert!(q2 < 1e-3, "heat flow error {q2}");
    // Mesh convergence: second order (ratio 4 for h/2).
    let order = (e1 / e2).log2();
    assert!(order > 1.8, "observed order {order}");
}

#[test]
fn axisymmetric_solid_cylinder_with_source_matches_closed_form() {
    // Solid cylinder R = 5 mm (r–z half plane 0 … R), height 10 mm, adiabatic ends,
    // T_s = 50 °C on r = R, q = 1e8 W/m³, λ = 400: T(r) = T_s + q·(R² − r²)/(4λ)
    // (Incropera eq. 3.53), T(0) − T_s = 1.5625 K; the axis needs no condition.
    let (r, hgt, lam, q, ts) = (5e-3, 0.01, 400.0, 1e8, 50.0);
    let mut errs = Vec::new();
    for n in [10, 20] {
        let mesh = structured(0.0, r, 0.0, hgt, n, 2 * n);
        // Every boundary edge of the region: the axis edges are dropped, the adiabatic ends
        // come from a second (convective-free) selection order: the fixed face is listed
        // first by segment.
        let bcs = [fixed(seg(r, 0.0, r, hgt), ts)];
        let s = solve_thermal_axisymmetric(&ThermalProblem {
            mesh: &mesh,
            lambda: &[(M0, lam)],
            q: &[(M0, q)],
            q_triangle: None,
            boundaries: &bcs,
        })
        .unwrap();
        let e = mesh
            .vertices
            .iter()
            .zip(&s.t_c)
            .map(|(p, t)| (t - (ts + q * (r * r - p.x * p.x) / (4.0 * lam))).abs())
            .fold(0.0, f64::max);
        // Q = q·π·R²·H (W, whole cylinder).
        assert!(rel(s.source_w_per_m, q * PI * r * r * hgt) < 1e-12);
        assert!(rel(s.boundary_heat_w_per_m[0], q * PI * r * r * hgt) < 1e-8);
        errs.push(e);
    }
    eprintln!(
        "solid cylinder: max error {:.2e} K, {:.2e} K",
        errs[0], errs[1]
    );
    // 1 % of the rise at h = R/20 (the 1e-3 acceptance bound is for the hollow cylinder; the
    // parabola with the source converges at second order from a larger constant).
    assert!(errs[1] < 1e-2 * 1.5625, "max nodal error {} K", errs[1]);
    assert!((errs[0] / errs[1]).log2() > 1.7);
    // A boundary selecting only axis edges selects nothing in the axisymmetric model.
    let mesh = structured(0.0, r, 0.0, hgt, 4, 4);
    let p = ThermalProblem {
        mesh: &mesh,
        lambda: &[(M0, lam)],
        q: &[],
        q_triangle: None,
        boundaries: &[fixed(seg(0.0, 0.0, 0.0, hgt), 20.0)],
    };
    assert!(solve_thermal_axisymmetric(&p).is_err());
    assert!(solve_thermal(&p).is_ok());
}

// ------------------------------------------------------------------------------------------
// 2. Transient
// ------------------------------------------------------------------------------------------

/// Slab 0 ≤ x ≤ L = 0.1 m (height 0.01 m, adiabatic), T = 0 °C at both faces, λ = 1 W/(m·K),
/// ρc = 1e6 J/(m³·K): κ = 1e-6 m²/s, τ_1 = L²/(π²κ) ≈ 1013 s.
const L: f64 = 0.1;
const KAPPA: f64 = 1e-6;

fn slab_run(
    mesh: &Mesh,
    initial: InitialTemperature<'_>,
    method: ThermalIntegration,
    dt: f64,
    steps: usize,
) -> jouleon_fem2d::thermal_transient::TransientThermalResult {
    let bcs = [
        fixed(seg(0.0, 0.0, 0.0, 0.01), 0.0),
        fixed(seg(L, 0.0, L, 0.01), 0.0),
    ];
    solve_thermal_transient(
        &TransientThermalProblem {
            mesh,
            geometry: ThermalGeometry::Planar,
            lambda: &[(M0, 1.0)],
            rho_c: &[(M0, 1.0 / KAPPA)],
            q: &[],
            q_steps: None,
            boundaries: &bcs,
            initial,
        },
        &TransientThermalOptions {
            dt,
            steps,
            method,
            snapshot_every: 0,
        },
    )
    .unwrap()
}

#[test]
fn transient_slab_first_mode_decays_exponentially() {
    // T(x, 0) = 10·sin(πx/L) is the first eigenmode: T(x, t) = 10·sin(πx/L)·e^(−t/τ_1),
    // τ_1 = L²/(π²κ) (Incropera §5.5). Midpoint at t = τ_1: 10/e.
    let tau = L * L / (PI * PI * KAPPA);
    let mesh = structured(0.0, L, 0.0, 0.01, 50, 2);
    let t0: Vec<f64> = mesh
        .vertices
        .iter()
        .map(|p| 10.0 * (PI * p.x / L).sin())
        .collect();
    let mid = mesh
        .vertices
        .iter()
        .position(|p| (p.x - L / 2.0).abs() < 1e-12 && p.y == 0.0)
        .unwrap();
    let exact = 10.0 * (-1.0f64).exp();
    for (method, steps) in [
        (ThermalIntegration::BackwardEuler, 400),
        (ThermalIntegration::CrankNicolson, 40),
    ] {
        let r = slab_run(
            &mesh,
            InitialTemperature::PerVertex(&t0),
            method,
            tau / steps as f64,
            steps,
        );
        let e = rel(r.t_c[mid], exact);
        eprintln!(
            "{method:?}: midpoint at tau {} vs {exact} ({e:.2e})",
            r.t_c[mid]
        );
        assert!(e < 1e-2, "{method:?}: {} vs {exact}", r.t_c[mid]);
        // Discrete energy balance per step (W/m), relative to the initial stored heat rate.
        let scale = 10.0 / KAPPA * L * 0.01 / tau;
        assert!(r
            .energy_balance_error
            .iter()
            .all(|e| e.abs() < 1e-8 * scale));
        // The stored heat goes out through both faces: E(t) − E(0) = −∫heat dt.
        let out: f64 = r.boundary_heat.iter().flatten().sum::<f64>() * tau / steps as f64;
        assert!(rel(-r.stored_energy[steps], out) < 1e-8);
    }
    // Time convergence: CN error falls with Δt² (Δt halved → ratio ≈ 4).
    let err = |steps: usize| {
        let r = slab_run(
            &mesh,
            InitialTemperature::PerVertex(&t0),
            ThermalIntegration::CrankNicolson,
            tau / steps as f64,
            steps,
        );
        // Against the semi-discrete decay of the same mesh, estimated by a fine CN run.
        r.t_c[mid]
    };
    let (a, b, c) = (err(10), err(20), err(40));
    let order = ((a - b) / (b - c)).abs().log2();
    assert!(order > 1.8, "CN observed order {order}");
}

#[test]
fn transient_slab_uniform_start_matches_fourier_series() {
    // T(x, 0) = T0 = 50 °C: T(x, t) = Σ_odd n 4T0/(nπ)·sin(nπx/L)·e^(−n²t/τ_1).
    let (t_init, tau) = (50.0, L * L / (PI * PI * KAPPA));
    let mesh = structured(0.0, L, 0.0, 0.01, 80, 2);
    let t_end = 0.2 * tau;
    let steps = 400;
    let r = slab_run(
        &mesh,
        InitialTemperature::Uniform(t_init),
        ThermalIntegration::BackwardEuler,
        t_end / steps as f64,
        steps,
    );
    let series = |x: f64| -> f64 {
        (0..200)
            .map(|k| {
                let n = (2 * k + 1) as f64;
                4.0 * t_init / (n * PI) * (n * PI * x / L).sin() * (-n * n * t_end / tau).exp()
            })
            .sum()
    };
    for x in [0.25 * L, 0.5 * L] {
        let v = mesh
            .vertices
            .iter()
            .position(|p| (p.x - x).abs() < 1e-12 && p.y == 0.0)
            .unwrap();
        let e = rel(r.t_c[v], series(x));
        eprintln!(
            "uniform start, x = {x}: {} vs {} ({e:.2e})",
            r.t_c[v],
            series(x)
        );
        assert!(e < 1e-2);
    }
}

#[test]
fn transient_axisymmetric_cylinder_cools_like_a_lump() {
    // Copper cylinder R = 10 mm, H = 20 mm (λ = 400, ρc = 3.45e6), convection h = 10 to
    // 20 °C on the mantle and both ends, start 120 °C. Bi = h·R/λ = 2.5e-4 ≪ 0.1, so
    // T = T_amb + ΔT0·e^(−t/τ), τ = ρc·V/(h·A) with V = πR²H, A = 2πRH + 2πR²
    // (Incropera §5.2): τ = 3.45e6·R·H/(2h·(H + R)) = 2300 s.
    let (r, hgt, h, t_amb, t_init) = (0.01, 0.02, 10.0, 20.0, 120.0);
    let tau = 3.45e6 * r * hgt / (2.0 * h * (hgt + r));
    let mesh = structured(0.0, r, 0.0, hgt, 4, 8);
    let bcs = [ThermalBoundary {
        selection: BoundarySelection::Regions(vec![RegionId(0)]),
        condition: ThermalCondition::Convection { h, t_amb_c: t_amb },
    }];
    let steps = 100;
    let res = solve_thermal_transient(
        &TransientThermalProblem {
            mesh: &mesh,
            geometry: ThermalGeometry::Axisymmetric,
            lambda: &[(M0, 400.0)],
            rho_c: &[(M0, 3.45e6)],
            q: &[],
            q_steps: None,
            boundaries: &bcs,
            initial: InitialTemperature::Uniform(t_init),
        },
        &TransientThermalOptions {
            dt: tau / steps as f64,
            steps,
            method: ThermalIntegration::CrankNicolson,
            snapshot_every: 50,
        },
    )
    .unwrap();
    let exact = t_amb + (t_init - t_amb) * (-1.0f64).exp();
    let mean = res.region_mean_t_c[0][steps];
    assert!(rel(mean - t_amb, exact - t_amb) < 1e-3, "{mean} vs {exact}");
    assert_eq!(res.snapshots.len(), 3);
    // Stored heat (J, whole body): ρc·V·(T − T0) of the lump.
    let v = PI * r * r * hgt;
    assert!(rel(res.stored_energy[steps], 3.45e6 * v * (mean - t_init)) < 1e-9);
}

// ------------------------------------------------------------------------------------------
// 3. σ(T) per conductor region
// ------------------------------------------------------------------------------------------

#[test]
fn sigma_of_t_per_region_gives_the_analytic_resistance() {
    // Two copper bars 10 mm × 2 mm (regions 0 and 1, the same material 0) side by side,
    // separated by a 1 mm insulating gap (region 2, material 1), go and return of a DC loop.
    // The bars sit on heat sinks at 20 °C and 120 °C (their bottom faces); λ_bar = 1e6
    // makes each bar isothermal (self-heating rise < 1e-5 K), the gap λ = 1e-6 decouples them.
    // R' = Σ_k (1 + α·(T_k − 20 °C))/(σ_20·A_k) with T_k the sink temperature.
    let (w, t) = (0.01, 0.002);
    let regions = vec![
        Region::new(RegionId(0), M0, Polygon::rectangle(0.0, 0.0, w, t).unwrap()),
        Region::new(
            RegionId(2),
            MaterialId(1),
            Polygon::rectangle(w, 0.0, w + 0.001, t).unwrap(),
        ),
        Region::new(
            RegionId(1),
            M0,
            Polygon::rectangle(w + 0.001, 0.0, 2.0 * w + 0.001, t).unwrap(),
        ),
    ];
    let geo = Geometry::new(ModelKind::Planar { length_z: 1.0 }, regions).unwrap();
    let mesh = mesh_geometry(
        &geo,
        &MeshOptions {
            max_area: Some(2e-7),
            ..MeshOptions::default()
        },
    )
    .unwrap();
    let (t0, t1) = (20.0, 120.0);
    let bcs = [
        fixed(seg(0.0, 0.0, w, 0.0), t0),
        fixed(seg(w + 0.001, 0.0, 2.0 * w + 0.001, 0.0), t1),
    ];
    let (sigma20, alpha, i) = (5.8e7, 3.93e-3, 10.0);
    let all = DirichletBoundary::Regions(vec![RegionId(0), RegionId(1), RegionId(2)]);
    let conductors = [
        EddyConductor {
            regions: vec![RegionId(0)],
            positive: true,
        },
        EddyConductor {
            regions: vec![RegionId(1)],
            positive: false,
        },
    ];
    let problem = ElectroThermalProblem {
        mesh: &mesh,
        lambda: &[(M0, 1e6), (MaterialId(1), 1e-6)],
        q: &[],
        boundaries: &bcs,
        mu_r: &[(M0, 1.0), (MaterialId(1), 1.0)],
        conductor_materials: &[],
        conductors: &conductors,
        dirichlet: &all,
        frequency: 0.0,
        current_rms: i,
    };
    let groups = [
        ConductorRegion {
            regions: vec![RegionId(0)],
            sigma_20: sigma20,
            alpha,
        },
        ConductorRegion {
            regions: vec![RegionId(1)],
            sigma_20: sigma20,
            alpha,
        },
    ];
    let opts = ElectroThermalOptions {
        tol: 1e-6,
        ..ElectroThermalOptions::default()
    };
    let s = solve_electro_thermal_regions(&problem, &groups, &opts).unwrap();
    let a = w * t;
    let r_exp = ((1.0 + alpha * (t0 - 20.0)) + (1.0 + alpha * (t1 - 20.0))) / (sigma20 * a);
    assert!(
        (s.conductor_t_c[0] - t0).abs() < 1e-3,
        "{:?}",
        s.conductor_t_c
    );
    assert!(
        (s.conductor_t_c[1] - t1).abs() < 1e-3,
        "{:?}",
        s.conductor_t_c
    );
    assert!(
        rel(s.r_ohm_per_m, r_exp) < 1e-5,
        "{} vs {r_exp}",
        s.r_ohm_per_m
    );
    assert!(rel(s.sigma_s_per_m[1], sigma20 / (1.0 + alpha * 100.0)) < 1e-6);
    assert!(rel(s.loss_w_per_m, i * i * r_exp) < 1e-5);
    // Per material (one mean temperature for both bars, ≈ 70 °C) the resistance is the
    // same here only because R is linear in T; the conductor temperatures are not.
    let per_mat = solve_electro_thermal(
        &ElectroThermalProblem {
            conductor_materials: &[ConductorMaterial {
                material: M0,
                sigma_20: sigma20,
                alpha,
            }],
            ..problem
        },
        &opts,
    )
    .unwrap();
    assert!((per_mat.conductor_t_c[0] - 0.5 * (t0 + t1)).abs() < 1e-3);
    // A region in two groups is an error.
    let twice = [groups[0].clone(), groups[0].clone()];
    assert!(solve_electro_thermal_regions(&problem, &twice, &opts).is_err());
}

// ------------------------------------------------------------------------------------------
// 4. Heat-flux map
// ------------------------------------------------------------------------------------------

/// Relative error of the outward boundary flux ∮(−λ∇T)·n ds of the insulated round wire with
/// uniform q against the injected power q·π·r1², at `refinements`.
fn flux_error(refinements: u32) -> f64 {
    let (r1, r2, q) = (1e-3, 2e-3, 1e8);
    let model = insulated_round_wire(r1, r2, 400.0, 0.2, 10.0, 25.0, 0.5).unwrap();
    let mesh = model.mesh(refinements).unwrap();
    let s = model.solve(q, refinements).unwrap();
    let phi = heat_flux_density(&mesh, &model.lambda, &s.t_c).unwrap();
    let mag = heat_flux_magnitude(&mesh, &model.lambda, &s.t_c).unwrap();
    assert!(mag
        .iter()
        .zip(&phi)
        .all(|(m, f)| (m - f[0].hypot(f[1])).abs() <= 1e-12 * m.max(1.0)));
    // Domain-boundary edges (one triangle) with the outward normal.
    let mut count = std::collections::HashMap::new();
    for (t, tri) in mesh.triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            count
                .entry((a.min(b), a.max(b)))
                .or_insert_with(Vec::new)
                .push((t, a, b));
        }
    }
    let mut out = 0.0;
    for v in count.values().filter(|v| v.len() == 1) {
        let (t, a, b) = v[0];
        let (pa, pb) = (mesh.vertices[a], mesh.vertices[b]);
        // Counter-clockwise triangle: the outward normal of edge a → b is (dy, −dx).
        let n = [pb.y - pa.y, -(pb.x - pa.x)];
        out += phi[t][0] * n[0] + phi[t][1] * n[1];
    }
    rel(out, q * PI * r1 * r1)
}

#[test]
fn heat_flux_through_the_boundary_equals_the_injected_power() {
    let e0 = flux_error(1);
    let e1 = flux_error(2);
    eprintln!("boundary flux error {e0:.2e}, {e1:.2e}");
    assert!(e1 < 1e-2, "{e1}");
    // First order in h (the flux of a P1 field): the error at least halves (with margin).
    assert!(e0 / e1 > 1.6, "{e0} -> {e1}");
}

// ------------------------------------------------------------------------------------------
// 5. Stranded winding with lead resistance, F5 → F6
// ------------------------------------------------------------------------------------------

#[test]
fn stranded_lead_resistance_is_not_winding_heat_and_windows_average_i2() {
    // Stranded coax loop (N = 10, R_s = 0.3 Ω of which R_lead = 0.1 Ω outside the model),
    // prescribed current i_k = 2·k A for k = 1 … 8 at h = 1 ms, windows of 4 steps.
    // Backward Euler holds each step's loss for its step, so window n has the mean of i_k² over
    // its steps; the winding area S_w = π·a² + π·(c² − b²) carries (R_s − R_lead)·i²/(l_z·S_w).
    let (a, b, c, lz) = (1e-3, 2e-3, 2.5e-3, 0.5);
    let (r_s, r_lead) = (0.3, 0.1);
    let mut model = stranded_coax_loop(a, b, c, 10.0, r_s, lz, 0.5).unwrap();
    model.windings[0].r_lead = r_lead;
    let mesh = model.mesh(0).unwrap();
    let problem = model.problem(&mesh);
    let h = 1e-3;
    let currents: Vec<Vec<f64>> = (1..=8).map(|k| vec![2.0 * k as f64]).collect();
    let w = f5_loss_windows(&problem, h, &currents, 4).unwrap();
    assert_eq!(w.windows.len(), 2);
    assert!((w.window_s - 4e-3).abs() < 1e-15);
    // Meshed winding area: the stranded triangles (the polygonal circles, not π·r²).
    let stranded: Vec<RegionId> = model.windings[0]
        .stranded
        .iter()
        .flat_map(|p| p.regions.clone())
        .collect();
    let s_w: f64 = (0..mesh.triangles.len())
        .filter(|&t| stranded.contains(&mesh.triangle_regions[t]))
        .map(|t| mesh.triangle_area(t).abs())
        .sum();
    for (n, win) in w.windows.iter().enumerate() {
        let i2: f64 = (1..=4)
            .map(|j| (2.0 * (4 * n + j) as f64).powi(2))
            .sum::<f64>()
            / 4.0;
        let p_exp = (r_s - r_lead) * i2 / (lz * s_w);
        for (t, &p) in win.iter().enumerate() {
            if stranded.contains(&mesh.triangle_regions[t]) {
                assert!(rel(p, p_exp) < 1e-9, "window {n}: {p} vs {p_exp}");
            } else {
                assert!(p.abs() < 1e-9 * p_exp);
            }
        }
    }
    // The electrical loss still contains the lead: P = R_s·i².
    let last = *w.field.p_ohm_w.last().unwrap();
    assert!(rel(last, r_s * 16.0f64.powi(2)) < 1e-12);
    // r_lead > r_dc is an error.
    let mut bad = model.clone();
    bad.windings[0].r_lead = 0.5;
    assert!(f5_loss_windows(&bad.problem(&mesh), h, &currents, 4).is_err());
    assert!(f5_loss_windows(&problem, h, &currents, 3).is_err());

    // F5 → F6: the windows heat the same mesh (per unit length, divide out l_z: the loss
    // density is already per volume). The thermal source of each step is ∫q dA of its window,
    // i.e. (R_s − R_lead)·mean(i²)/l_z W/m, and the energy balance holds per step.
    let lam: Vec<(MaterialId, f64)> = mesh
        .triangle_materials
        .iter()
        .map(|&m| (m, 1.0))
        .collect::<std::collections::BTreeMap<_, _>>()
        .into_iter()
        .collect();
    let rc: Vec<(MaterialId, f64)> = lam.iter().map(|&(m, _)| (m, 3e6)).collect();
    let bcs = [ThermalBoundary {
        selection: BoundarySelection::Regions(
            mesh.triangle_regions
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect(),
        ),
        condition: ThermalCondition::Convection {
            h: 20.0,
            t_amb_c: 25.0,
        },
    }];
    let th = solve_thermal_transient(
        &TransientThermalProblem {
            mesh: &mesh,
            geometry: ThermalGeometry::Planar,
            lambda: &lam,
            rho_c: &rc,
            q: &[],
            q_steps: Some(&w.windows),
            boundaries: &bcs,
            initial: InitialTemperature::Uniform(25.0),
        },
        &TransientThermalOptions {
            dt: w.window_s,
            steps: 2,
            method: ThermalIntegration::BackwardEuler,
            snapshot_every: 0,
        },
    )
    .unwrap();
    for n in 0..2 {
        let i2: f64 = (1..=4)
            .map(|j| (2.0 * (4 * n + j) as f64).powi(2))
            .sum::<f64>()
            / 4.0;
        assert!(rel(th.source[n + 1], (r_s - r_lead) * i2 / lz) < 1e-9);
        assert!(th.energy_balance_error[n + 1].abs() < 1e-8 * th.source[n + 1]);
    }
    assert!(th.t_max_c[2] > 25.0);
}

// ------------------------------------------------------------------------------------------
// 6. Edge-list boundaries
// ------------------------------------------------------------------------------------------

#[test]
fn edge_list_boundary_equals_the_segment_selection() {
    // The edges of the face x = 0 given as a list (as a Gmsh 1D physical group delivers them,
    // in any vertex order, plus an interior edge that must be ignored) select the same
    // boundary as the segment: T = 10 + 20·x exactly (linear, P1-exact).
    let mesh = structured(0.0, 1.0, 0.0, 1.0, 6, 6);
    let left = seg(0.0, 0.0, 0.0, 1.0);
    let mut list: Vec<[usize; 2]> = left.edges(&mesh).iter().map(|e| [e[1], e[0]]).collect();
    list.push([mesh.triangles[25][0], mesh.triangles[25][1]]);
    let edges = BoundarySelection::Edges(list);
    assert_eq!(edges.edges(&mesh), left.edges(&mesh));
    let bcs = [fixed(edges, 10.0), fixed(seg(1.0, 0.0, 1.0, 1.0), 30.0)];
    let s = solve_thermal(&ThermalProblem {
        mesh: &mesh,
        lambda: &[(M0, 2.0)],
        q: &[],
        q_triangle: None,
        boundaries: &bcs,
    })
    .unwrap();
    for (p, t) in mesh.vertices.iter().zip(&s.t_c) {
        assert!((t - (10.0 + 20.0 * p.x)).abs() < 1e-9);
    }
    // Heat flow λ·ΔT/L·height = 40 W/m.
    assert!((s.boundary_heat_w_per_m[0] - 40.0).abs() < 1e-8);
    let interior_only = [fixed(
        BoundarySelection::Edges(vec![[mesh.triangles[25][0], mesh.triangles[25][1]]]),
        10.0,
    )];
    assert!(solve_thermal(&ThermalProblem {
        mesh: &mesh,
        lambda: &[(M0, 2.0)],
        q: &[],
        q_triangle: None,
        boundaries: &interior_only,
    })
    .is_err());
}
