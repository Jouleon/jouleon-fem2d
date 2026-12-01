//! Verification of the planar heat-conduction formulation F6 and the electro-thermal coupling
//! (V12-FEM-01) against closed forms:
//!
//! 1. cylinder with uniform q and fixed surface temperature, T(0) = T_s + q·R²/(4λ);
//! 2. wire + insulation + convection, T(0) = T_amb + Q'/(2π·R2·h) + Q'/(2πλ2)·ln(R2/R1)
//!    + q·R1²/(4λ1);
//! 3. slab with uniform q between fixed temperatures (and with a convective face): parabolic
//!    profile, P1-exact at the nodes of a structured mesh;
//! 4. manufactured solution with fixed and convective boundaries, L2 order ≈ 2;
//! 5. DC σ(T) fixed point of the insulated round wire vs. T = T_amb + P(T)·R_th, and runaway
//!    for a loop gain above 1;
//! 6. one-way F3 → F6 coupling of an AC loss (Bessel R_ac) through the insulation;
//! 7. busbar on a plate: energy balance and the 1D-column bound.
//!
//! Expected values are computed here from the closed forms (derivations in the comments),
//! never from the code under test. References: Incropera & DeWitt, *Fundamentals of Heat and
//! Mass Transfer*, 6th ed., §3.3 (cylindrical wall), §3.5 (uniform generation).

use std::f64::consts::PI;

use jouleon_core::Error;
use jouleon_fem2d::constants::MU_0;
use jouleon_fem2d::eddy::{solve_eddy_current, DirichletBoundary, EddyCurrentProblem};
use jouleon_fem2d::fe::{barycentric_point, P1Element, TRI_QUAD_DEG4};
use jouleon_fem2d::geometry::{Geometry, MaterialId, ModelKind, Point2, Polygon, Region, RegionId};
use jouleon_fem2d::mesh::{mesh_geometry, Mesh, MeshOptions};
use jouleon_fem2d::poisson::error_norms;
use jouleon_fem2d::templates::{
    busbar_on_plate, insulated_round_wire, refine_uniform_on_circles, round_wire, BusbarOnPlate,
};
use jouleon_fem2d::thermal::{
    eddy_heat_source, solve_thermal, BoundarySelection, ElectroThermalOptions, ThermalBoundary,
    ThermalCondition, ThermalProblem,
};
use num_complex::Complex64;

const O: Point2 = Point2 { x: 0.0, y: 0.0 };

fn rel(a: f64, b: f64) -> f64 {
    a / b - 1.0
}

fn segment(x0: f64, y0: f64, x1: f64, y1: f64) -> BoundarySelection {
    BoundarySelection::Segment {
        from: Point2::new(x0, y0),
        to: Point2::new(x1, y1),
    }
}

#[test]
fn cylinder_with_uniform_source_and_fixed_surface() {
    // Solid cylinder R = 5 mm, λ = 400 W/(m·K), q = 1e8 W/m³, T_s = 50 °C on r = R.
    // −(1/r)(r·λ·T')' = q with T'(0) = 0 gives T(r) = T_s + q·(R² − r²)/(4λ), so
    // T(0) − T_s = 1e8·25e-6/1600 = 1.5625 K (Incropera eq. 3.53 for the cylinder).
    let (r, lam, q, t_s) = (5e-3, 400.0, 1e8, 50.0);
    let g = Geometry::new(
        ModelKind::Planar { length_z: 1.0 },
        vec![Region::new(
            RegionId(0),
            MaterialId(0),
            Polygon::circle(O, r, 256).unwrap(),
        )],
    )
    .unwrap();
    let h = r / 10.0;
    let mesh = mesh_geometry(
        &g,
        &MeshOptions {
            max_area: Some(3f64.sqrt() / 4.0 * h * h),
            ..MeshOptions::default()
        },
    )
    .unwrap();
    let mesh = refine_uniform_on_circles(&mesh, &[(O, r)], 0).unwrap();
    let bcs = [ThermalBoundary {
        selection: BoundarySelection::Regions(vec![RegionId(0)]),
        condition: ThermalCondition::FixedTemperature { t_c: t_s },
    }];
    let s = solve_thermal(&ThermalProblem {
        mesh: &mesh,
        lambda: &[(MaterialId(0), lam)],
        q: &[(MaterialId(0), q)],
        q_triangle: None,
        boundaries: &bcs,
    })
    .unwrap();
    let rise = q * r * r / (4.0 * lam);
    let t0 = s.temperature_at(&mesh, O).unwrap();
    let e = rel(t0 - t_s, rise);
    assert!(
        e.abs() < 5e-3,
        "T(0) rise {} K vs {rise} K ({e:e})",
        t0 - t_s
    );
    // All heat leaves through the surface: q·(meshed area), up to the CG residual.
    assert!(rel(s.boundary_heat_w_per_m[0], q * mesh.area()).abs() < 1e-8);
    assert!(s.energy_balance_error_w_per_m.abs() < 1e-8 * s.source_w_per_m);
    // Maximum principle: no vertex below the surface temperature.
    assert!(s.t_min_c >= t_s - 1e-9 && s.t_max_c <= t0 + 1e-9);
}

#[test]
fn insulated_wire_with_convection_matches_series_resistances() {
    // Wire R1 = 1 mm (λ1 = 400), insulation to R2 = 2 mm (λ2 = 0.2), h = 10 W/(m²·K) to
    // 25 °C, q = 5e6 W/m³ in the wire. Q' = q·π·R1² = 15.708 W/m flows radially through
    // the series resistances (per unit length): convection 1/(2π·R2·h) = 7.958 K·m/W,
    // insulation ln(R2/R1)/(2πλ2) = 0.5516 K·m/W, and the wire centre lies q·R1²/(4λ1) =
    // 3.1e-3 K above its surface (Incropera §3.3, §3.5).
    let (r1, r2, l1, l2, h, t_amb, q) = (1e-3, 2e-3, 400.0, 0.2, 10.0, 25.0, 5e6);
    let model = insulated_round_wire(r1, r2, l1, l2, h, t_amb, 1.0).unwrap();
    let mesh = model.mesh(0).unwrap();
    let s = model.solve(q, 0).unwrap();
    let qp = q * PI * r1 * r1;
    let t_r2 = t_amb + qp / (2.0 * PI * r2 * h);
    let t_r1 = t_r2 + qp / (2.0 * PI * l2) * (r2 / r1).ln();
    let t_0 = t_r1 + q * r1 * r1 / (4.0 * l1);
    for (p, t_ex) in [
        (O, t_0),
        (Point2::new(r1, 0.0), t_r1),
        (Point2::new(0.0, r2), t_r2),
    ] {
        let t = s.temperature_at(&mesh, p).unwrap();
        let e = rel(t - t_amb, t_ex - t_amb);
        assert!(
            e.abs() < 5e-3,
            "{p:?}: rise {} vs {} ({e:e})",
            t - t_amb,
            t_ex - t_amb
        );
    }
    assert!(rel(s.boundary_heat_w_per_m[0], qp).abs() < 1e-3);
    assert!(s.energy_balance_error_w_per_m.abs() < 1e-8 * qp);
}

/// Structured mesh of [0, l] × [0, hgt] with nx × ny rectangles, each split by the diagonal
/// from its lower left to its upper right corner (counter-clockwise triangles).
fn structured(l: f64, hgt: f64, nx: usize, ny: usize) -> Mesh {
    let id = |i: usize, j: usize| j * (nx + 1) + i;
    let mut vertices = Vec::new();
    for j in 0..=ny {
        for i in 0..=nx {
            vertices.push(Point2::new(
                l * i as f64 / nx as f64,
                hgt * j as f64 / ny as f64,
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
        triangle_materials: vec![MaterialId(0); nt],
        segment_edges: Vec::new(),
    }
}

#[test]
fn slab_profile_is_nodally_exact() {
    // Slab 0 < x < L = 10 mm, λ = 50 W/(m·K), q = 2e6 W/m³, adiabatic top and bottom.
    // −λT'' = q gives the parabola T(x) = c0 + c1·x − q·x²/(2λ). On a structured mesh the
    // P1 equations of a function of x alone are the central difference
    // λ/Δx²·(2T_i − T_{i−1} − T_{i+1}) = q (the y-couplings cancel), exact for parabolas, and
    // the boundary row with the edge mass matrix is exact as well, so the nodes carry the
    // exact values.
    let (l, hgt, lam, q) = (0.01, 0.004, 50.0, 2e6);
    let mesh = structured(l, hgt, 10, 4);
    let (t_a, t_b) = (20.0, 60.0);

    // (a) T(0) = T_a, T(L) = T_b: c0 = T_a, c1 = (T_b − T_a)/L + q·L/(2λ).
    let bcs = [
        ThermalBoundary {
            selection: segment(0.0, 0.0, 0.0, hgt),
            condition: ThermalCondition::FixedTemperature { t_c: t_a },
        },
        ThermalBoundary {
            selection: segment(l, 0.0, l, hgt),
            condition: ThermalCondition::FixedTemperature { t_c: t_b },
        },
    ];
    let p = ThermalProblem {
        mesh: &mesh,
        lambda: &[(MaterialId(0), lam)],
        q: &[(MaterialId(0), q)],
        q_triangle: None,
        boundaries: &bcs,
    };
    let s = solve_thermal(&p).unwrap();
    let c1 = (t_b - t_a) / l + q * l / (2.0 * lam);
    let exact = |x: f64| t_a + c1 * x - q * x * x / (2.0 * lam);
    for (v, pt) in mesh.vertices.iter().enumerate() {
        assert!(
            (s.t_c[v] - exact(pt.x)).abs() < 1e-9,
            "x = {}: {} vs {}",
            pt.x,
            s.t_c[v],
            exact(pt.x)
        );
    }
    // Heat out per unit length: outward normal −x at x = 0, so −λ·∂T/∂n = λ·T'(0), times
    // the height; at x = L the outward flux is −λ·T'(L).
    let q0 = lam * c1 * hgt;
    let ql = -lam * (c1 - q * l / lam) * hgt;
    assert!((s.boundary_heat_w_per_m[0] - q0).abs() < 1e-9 * q0.abs().max(1.0));
    assert!((s.boundary_heat_w_per_m[1] - ql).abs() < 1e-9 * ql.abs().max(1.0));

    // (b) Convective face, no source: T(0) = T_a, −λ·T'(L) = h·(T(L) − T_amb) at x = L.
    // T = T_a + c1·x with −λ·c1 = h·(T_a + c1·L − T_amb), c1 = −h·(T_a − T_amb)/(λ + h·L).
    // A linear field is in P1, so it is exact on any mesh. (With q ≠ 0 the parabola is not
    // nodally exact here: the free corner vertices of the convective face receive the
    // consistent loads q·h²/3 and q·h²/6 of their two resp. one triangles instead of the
    // quarter cell q·h²/4, so the discrete field varies in y near the corners.)
    let (h, t_amb) = (2000.0, 30.0);
    let bcs = [
        ThermalBoundary {
            selection: segment(0.0, 0.0, 0.0, hgt),
            condition: ThermalCondition::FixedTemperature { t_c: t_a },
        },
        ThermalBoundary {
            selection: segment(l, 0.0, l, hgt),
            condition: ThermalCondition::Convection { h, t_amb_c: t_amb },
        },
    ];
    let s = solve_thermal(&ThermalProblem {
        q: &[],
        boundaries: &bcs,
        ..p
    })
    .unwrap();
    let c1 = -h * (t_a - t_amb) / (lam + h * l);
    let exact = |x: f64| t_a + c1 * x;
    for (v, pt) in mesh.vertices.iter().enumerate() {
        assert!(
            (s.t_c[v] - exact(pt.x)).abs() < 1e-9,
            "x = {}: {} vs {}",
            pt.x,
            s.t_c[v],
            exact(pt.x)
        );
    }
    let q_conv = h * (exact(l) - t_amb) * hgt;
    assert!((s.boundary_heat_w_per_m[1] - q_conv).abs() < 1e-9 * q_conv.abs());
    // No source: the heat entering at x = 0 leaves by convection.
    assert!((s.boundary_heat_w_per_m[0] + s.boundary_heat_w_per_m[1]).abs() < 1e-9);
    assert!((s.boundary_heat_w_per_m[0] - lam * c1 * hgt).abs() < 1e-9 * q_conv.abs());
}

#[test]
fn manufactured_solution_converges_at_second_order() {
    // Unit square, λ = 2 W/(m·K), T = T0 + A·sin(πx)·sin(k·y) with k = 2, T0 = 20 °C,
    // A = 50 K. T = T0 on x = 0, x = 1 and y = 0 (fixed). On y = 1 the outward normal is +y:
    // −λ·∂T/∂y = −λ·A·k·sin(πx)·cos k = h·(T − T0) = h·A·sin(πx)·sin k holds for
    // h = −λ·k·cot k = 0.91531·λ > 0 (cot 2 = −0.45766), so convection to T_amb = T0 is the
    // exact boundary condition. Source q = −λ·ΔT = λ·(π² + k²)·A·sin(πx)·sin(ky), given as
    // the triangle mean (degree-4 rule), which keeps the L2 error at O(h²).
    let (lam, t0, a, k) = (2.0, 20.0, 50.0, 2.0f64);
    let h = -lam * k / k.tan();
    assert!(h > 0.0);
    let exact = |p: Point2| t0 + a * (PI * p.x).sin() * (k * p.y).sin();
    let grad = |p: Point2| {
        [
            a * PI * (PI * p.x).cos() * (k * p.y).sin(),
            a * k * (PI * p.x).sin() * (k * p.y).cos(),
        ]
    };
    let source = |p: Point2| lam * (PI * PI + k * k) * a * (PI * p.x).sin() * (k * p.y).sin();
    let g = Geometry::new(
        ModelKind::Planar { length_z: 1.0 },
        vec![Region::new(
            RegionId(0),
            MaterialId(0),
            Polygon::rectangle(0.0, 0.0, 1.0, 1.0).unwrap(),
        )],
    )
    .unwrap();
    let base = mesh_geometry(
        &g,
        &MeshOptions {
            max_area: Some(0.01),
            ..MeshOptions::default()
        },
    )
    .unwrap();
    let bcs = [
        ThermalBoundary {
            selection: segment(0.0, 0.0, 0.0, 1.0),
            condition: ThermalCondition::FixedTemperature { t_c: t0 },
        },
        ThermalBoundary {
            selection: segment(1.0, 0.0, 1.0, 1.0),
            condition: ThermalCondition::FixedTemperature { t_c: t0 },
        },
        ThermalBoundary {
            selection: segment(0.0, 0.0, 1.0, 0.0),
            condition: ThermalCondition::FixedTemperature { t_c: t0 },
        },
        ThermalBoundary {
            selection: segment(0.0, 1.0, 1.0, 1.0),
            condition: ThermalCondition::Convection { h, t_amb_c: t0 },
        },
    ];
    let mut mesh = base;
    let mut errs = Vec::new();
    for _ in 0..4 {
        let q: Vec<f64> = (0..mesh.triangles.len())
            .map(|t| {
                let p = mesh.triangles[t].map(|i| mesh.vertices[i]);
                TRI_QUAD_DEG4
                    .iter()
                    .map(|(l, w)| w * source(barycentric_point(p, *l)))
                    .sum()
            })
            .collect();
        let s = solve_thermal(&ThermalProblem {
            mesh: &mesh,
            lambda: &[(MaterialId(0), lam)],
            q: &[],
            q_triangle: Some(&q),
            boundaries: &bcs,
        })
        .unwrap();
        assert!(s.energy_balance_error_w_per_m.abs() < 1e-8 * s.source_w_per_m.abs());
        let (l2, h1) = error_norms(&mesh, &s.t_c, exact, grad).unwrap();
        errs.push((l2, h1));
        mesh = mesh.refine_uniform().unwrap();
    }
    let n = errs.len();
    let order_l2 = (errs[n - 2].0 / errs[n - 1].0).log2();
    let order_h1 = (errs[n - 2].1 / errs[n - 1].1).log2();
    assert!(
        (order_l2 - 2.0).abs() < 0.2,
        "L2 order {order_l2}, {errs:?}"
    );
    assert!(
        (order_h1 - 1.0).abs() < 0.2,
        "H1 order {order_h1}, {errs:?}"
    );
    // P1 element check on the source integration: one triangle area > 0.
    assert!(P1Element::of(&mesh, 0).unwrap().area > 0.0);
}

/// Thermal resistance per unit length (K·m/W) from the heat generated uniformly in the wire
/// to the area-mean wire temperature: convection + insulation + the mean rise in the wire.
/// T(r) − T(R1) = q·(R1² − r²)/(4λ1) averaged over the disk is q·R1²/(8λ1) = Q'/(8πλ1).
fn r_th_mean(r1: f64, r2: f64, l1: f64, l2: f64, h: f64) -> f64 {
    1.0 / (2.0 * PI * r2 * h) + (r2 / r1).ln() / (2.0 * PI * l2) + 1.0 / (8.0 * PI * l1)
}

#[test]
fn dc_sigma_of_t_fixed_point_matches_closed_form() {
    // Copper wire R1 = 1 mm (σ20 = 5.8e7 S/m, α = 3.93e-3 1/K, λ1 = 400), insulation to
    // R2 = 2 mm (λ2 = 0.2), h = 10 W/(m²·K), T_amb = 40 °C, I = 30 A DC.
    // R'(T) = R'20·(1 + α·(T − 20)), R'20 = 1/(σ20·π·R1²). Uniform J at DC, so the wire mean
    // temperature satisfies T = T_amb + I²·R'(T)·R_th (R_th of the mean temperature), i.e.
    // T − 20 = (T_amb − 20 + I²·R'20·R_th)/(1 − α·I²·R'20·R_th).
    let (r1, r2, l1, l2, h, t_amb) = (1e-3, 2e-3, 400.0, 0.2, 10.0, 40.0);
    let (sigma20, alpha, i) = (5.8e7, 3.93e-3, 30.0);
    let model = insulated_round_wire(r1, r2, l1, l2, h, t_amb, 1.0).unwrap();
    let opts = ElectroThermalOptions {
        tol: 1e-6,
        ..ElectroThermalOptions::default()
    };
    let s = model
        .solve_electro_thermal_dc(i, sigma20, alpha, 0, &opts)
        .unwrap();
    let r20 = 1.0 / (sigma20 * PI * r1 * r1);
    let rth = r_th_mean(r1, r2, l1, l2, h);
    let gain = alpha * i * i * r20 * rth;
    assert!(gain < 0.5, "test case must be stable, gain {gain}");
    let t = 20.0 + (t_amb - 20.0 + i * i * r20 * rth) / (1.0 - gain);
    let e = rel(s.conductor_t_c[0] - t_amb, t - t_amb);
    assert!(
        e.abs() < 5e-3,
        "T = {} vs {t} °C ({e:e})",
        s.conductor_t_c[0]
    );
    let p = i * i * r20 * (1.0 + alpha * (t - 20.0));
    assert!(
        rel(s.loss_w_per_m, p).abs() < 5e-3,
        "{} vs {p}",
        s.loss_w_per_m
    );
    assert!(rel(s.sigma_s_per_m[0], sigma20 / (1.0 + alpha * (t - 20.0))).abs() < 5e-3);
    assert!(s.iterations > 2 && s.iterations < opts.max_iter);
    // The temperature field's own region mean is the reported conductor temperature.
    let m = s.thermal.region_mean(RegionId(0)).unwrap();
    assert!((m - s.conductor_t_c[0]).abs() < 1e-9);

    // I = 80 A: loop gain α·I²·R'20·R_th > 1, there is no steady state.
    let i_hot = 80.0;
    assert!(alpha * i_hot * i_hot * r20 * rth > 1.0);
    let r = model.solve_electro_thermal_dc(i_hot, sigma20, alpha, 0, &opts);
    // Field-specific runaway error that names the conductor (V20-FEM-02), not "device 0".
    let msg = match r {
        Err(Error::InvalidParameter(m)) => m,
        other => panic!("expected a runaway error, got {other:?}"),
    };
    assert!(
        msg.contains("thermal runaway") && msg.contains("conductor material 0"),
        "{msg}"
    );
    assert!(!msg.contains("device"), "{msg}");
}

/// J_n(z) for complex z by the power series Σ (−1)^k (z/2)^(2k+n)/(k!·(k+n)!)
/// (Abramowitz & Stegun 9.1.10), as in eddy_verification.rs.
fn bessel_j(n: u32, z: Complex64) -> Complex64 {
    let h = z / 2.0;
    let mut term = h.powu(n) / (1..=n).map(f64::from).product::<f64>();
    let mut sum = term;
    for k in 1..200u32 {
        term *= -h * h / (f64::from(k) * f64::from(k + n));
        sum += term;
        if term.norm() < 1e-18 * sum.norm() {
            break;
        }
    }
    sum
}

#[test]
fn ac_loss_coupled_through_insulation_matches_closed_form() {
    // Round wire a = 1 mm (σ = 5.8e7 S/m) at 100 kHz (δ = 0.209 mm, skin effect) inside an
    // annulus a < r < b = 2 mm, which is the F3 air gap (A = 0 at r = b) and, thermally, an
    // insulation with λ2 = 0.2 W/(m·K) convecting h = 10 W/(m²·K) to 25 °C at r = b.
    // R'_ac = Re{k·J0(ka)/(2π·a·σ·J1(ka))}, k = (1 − j)/δ (Lammeraner & Štafl ch. 4). The
    // heat Q' = I_rms²·R'_ac leaves radially whatever its distribution inside the wire, so
    // T(b) = T_amb + Q'/(2π·b·h) and T(a) = T(b) + Q'/(2πλ2)·ln(b/a).
    let (a, b, sigma, f, i_rms) = (1e-3, 2e-3, 5.8e7, 1e5, 10.0);
    let (lam_cu, l2, h, t_amb) = (400.0, 0.2, 10.0, 25.0);
    let model = round_wire(a, b, sigma, 1.0, 1.0).unwrap();
    let d = model.discretize(f).unwrap();
    let mesh = model.mesh(f, 0).unwrap();
    let problem = EddyCurrentProblem {
        mesh: &mesh,
        mu_r: &d.mu_r,
        sigma: &d.sigma,
        conductors: &d.conductors,
        dirichlet: &d.dirichlet,
        frequency: f,
    };
    let es = solve_eddy_current(&problem).unwrap();
    let q = eddy_heat_source(&problem, &es, i_rms).unwrap();
    let DirichletBoundary::Regions(outer) = d.dirichlet.clone() else {
        panic!("round wire has a region boundary");
    };
    let bcs = [ThermalBoundary {
        selection: BoundarySelection::Regions(outer),
        condition: ThermalCondition::Convection { h, t_amb_c: t_amb },
    }];
    let s = solve_thermal(&ThermalProblem {
        mesh: &mesh,
        lambda: &[(MaterialId(0), lam_cu), (MaterialId(1), l2)],
        q: &[],
        q_triangle: Some(&q),
        boundaries: &bcs,
    })
    .unwrap();
    let delta = (2.0 / (2.0 * PI * f * MU_0 * sigma)).sqrt();
    let kk = Complex64::new(1.0, -1.0) / delta;
    let r_ac = (kk * bessel_j(0, kk * a) / (2.0 * PI * a * sigma * bessel_j(1, kk * a))).re;
    let qp = i_rms * i_rms * r_ac;
    // The source carries the ½ of the peak phasor: ∫q dA = I_rms²·R' of the F3 solve.
    assert!(rel(s.source_w_per_m, i_rms * i_rms * es.r_ohm_per_m).abs() < 1e-9);
    let t_b = t_amb + qp / (2.0 * PI * b * h);
    let t_a = t_b + qp / (2.0 * PI * l2) * (b / a).ln();
    for (p, t_ex) in [(Point2::new(0.0, b), t_b), (Point2::new(a, 0.0), t_a)] {
        let t = s.temperature_at(&mesh, p).unwrap();
        let e = rel(t - t_amb, t_ex - t_amb);
        assert!(e.abs() < 5e-3, "{p:?}: {t} vs {t_ex} ({e:e})");
    }
}

#[test]
fn busbar_on_plate_balances_and_respects_the_column_bound() {
    // Copper bar 20 × 3 mm on a 0.2 mm interface layer (λ = 1) on an aluminium plate
    // 60 × 5 mm, sink 40 °C at the plate bottom, h = 10 to 40 °C elsewhere, q = 2e7 W/m³.
    // Bound (Thomson's principle, t_amb = t_sink): the mean bar rise is at most that of the
    // adiabatic column under the bar, Q'·(d/(λi·w) + t_p/(λp·w)) + q·t²/(3λb): the bar
    // bottom rises by the series resistance of layer and plate, and a uniformly heated layer
    // of thickness t with an adiabatic top has the mean rise q·t²/(3λ) above its base.
    let p = BusbarOnPlate {
        width: 0.02,
        thickness: 0.003,
        insulation_thickness: 2e-4,
        plate_width: 0.06,
        plate_thickness: 0.005,
        lambda_bar: 390.0,
        lambda_insulation: 1.0,
        lambda_plate: 200.0,
        h: 10.0,
        t_amb_c: 40.0,
        t_sink_c: 40.0,
    };
    let q = 2e7;
    let model = busbar_on_plate(&p, 1.0).unwrap();
    let qp = q * p.width * p.thickness;
    let bound = qp
        * (p.insulation_thickness / (p.lambda_insulation * p.width)
            + p.plate_thickness / (p.lambda_plate * p.width))
        + q * p.thickness * p.thickness / (3.0 * p.lambda_bar);
    let mut means = Vec::new();
    for k in 0..3 {
        let s = model.solve(q, k).unwrap();
        assert!(rel(s.source_w_per_m, qp).abs() < 1e-12);
        let out: f64 = s.boundary_heat_w_per_m.iter().sum();
        assert!(rel(out, qp).abs() < 1e-8);
        assert!(s.boundary_heat_w_per_m.iter().all(|&x| x > 0.0));
        assert!(s.t_min_c >= p.t_sink_c - 1e-9);
        let m = s.region_mean(RegionId(0)).unwrap();
        assert!(
            m - p.t_sink_c <= bound,
            "mean rise {} > bound {bound}",
            m - 40.0
        );
        // Most of the heat goes to the sink.
        assert!(s.boundary_heat_w_per_m[0] > 0.9 * qp);
        means.push(m);
    }
    // Uniform refinement: the change of the mean temperature shrinks (P1, energy-type
    // quantity: about 4× per level; at least 2.5× allowed for the corner singularities).
    let (d1, d2) = (means[1] - means[0], means[2] - means[1]);
    assert!(d1.abs() > 2.5 * d2.abs(), "{means:?}");
}
