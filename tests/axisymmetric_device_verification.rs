//! Verification of the axisymmetric field-circuit device (v2.9.0, issue #280) and the damped
//! Newton step of F5 against closed forms of an infinitely long solenoid (natural boundaries
//! on top and bottom, so B = B_z(r) exactly as for the infinite solenoid):
//!
//! - core r < a (μ_r or a B-H curve), winding a_w … b_w (N turns, uniform J), air outside;
//!   H inside the winding radius is N·I/H, B_z(r) of the winding falls linearly to 0 at b_w;
//! - L = μ0·N²/H·[μ_r·π·a² + π·(a_w² − a²) + I1] with
//!   I1 = 2π/(b_w − a_w)²·[b_w·((b_w³ − a_w³)/6 − a_w²(b_w − a_w)/2) −
//!   ((b_w⁴ − a_w⁴)/12 − a_w³(b_w − a_w)/3)] (∫ of the linearly falling field over the
//!   winding, weighted with the enclosed turns);
//! - with a B-H core: Ψ(I) = N·[B(N·I/H)·π·a² + μ0·(N·I/H)·(π·(a_w² − a²) + I1)];
//! - a voltage step V on R + L (backward Euler, the device's scheme):
//!   i_n = V/R·(1 − (1 + h·R/L)⁻ⁿ);
//! - a thin closed ring a_t … b_t (a < a_t < b_t < a_w) under a primary ramp i = k·t:
//!   R_t = 2π/(σ·H·ln(b_t/a_t)), L_t = μ0·(μ_r·π·a² + π·(r_m² − a²))/H (r_m the mean ring
//!   radius), M = N·L_t, i_ring,n = −(M·k/R_t)·(1 − (1 + h·R_t/L_t)⁻ⁿ).
//!
//! The B-H law is the analytic curve B(H) = μ0·H + (2·J_s/π)·atan(π·μ0·(μ_ri − 1)·H/(2·J_s))
//! given to the solver as a table of 200 points; the reference uses the formula. Expected
//! values come from these formulas, never from the code under test.

use std::f64::consts::PI;

use jouleon_core::circuit::{
    Circuit, CoupledDevice, InitialCondition, IntegrationMethod, NodeId, TransientOptions, Waveform,
};
use jouleon_fem2d::axisymmetric::AxisymmetricProblem;
use jouleon_fem2d::bh::BhCurve;
use jouleon_fem2d::constants::MU_0;
use jouleon_fem2d::magnetostatics::{Coil, CoilPart};
use jouleon_fem2d::nonlinear::{
    inductance_curve_axisymmetric, AxisymmetricNonlinearProblem, NewtonOptions,
};
use jouleon_fem2d::templates::stranded_coax_loop;
use jouleon_fem2d::transient::{drive, AxiFieldProblem, FieldCircuitDevice, Winding};
use jouleon_fem2d::{MaterialId, Mesh, Point2, RegionId};

const MU_RI: f64 = 3000.0;
const J_S: f64 = 1.6;

fn b_of_h(h: f64) -> f64 {
    MU_0 * h + 2.0 * J_S / PI * (PI * MU_0 * (MU_RI - 1.0) * h / (2.0 * J_S)).atan()
}

fn atan_curve() -> BhCurve {
    let mut pts = vec![[0.0, 0.0]];
    for k in 0..200 {
        let h = 0.1 * 10f64.powf(8.0 * k as f64 / 199.0);
        pts.push([h, b_of_h(h)]);
    }
    BhCurve::new(&pts).unwrap()
}

/// Radial layers (outer radius in m, region/material id) from the axis outwards.
struct Layers {
    bounds: Vec<(f64, u32)>,
    height: f64,
}

/// Structured r–z grid of the layers, cell size about `h` (at least `min_cells` per layer).
fn grid(layers: &Layers, h: f64, min_cells: usize) -> Mesh {
    let mut rs = vec![0.0];
    let mut reg = Vec::new();
    let mut lo = 0.0;
    for &(hi, id) in &layers.bounds {
        let n = (((hi - lo) / h).ceil() as usize).max(min_cells);
        for i in 1..=n {
            rs.push(lo + (hi - lo) * i as f64 / n as f64);
            reg.push(id);
        }
        lo = hi;
    }
    let nz = ((layers.height / h).ceil() as usize).max(2);
    let nr = rs.len();
    let mut vertices = Vec::new();
    for k in 0..=nz {
        for &r in &rs {
            vertices.push(Point2::new(r, layers.height * k as f64 / nz as f64));
        }
    }
    let (mut triangles, mut regions) = (Vec::new(), Vec::new());
    for k in 0..nz {
        for (i, &id) in reg.iter().enumerate() {
            let v00 = k * nr + i;
            let (v10, v01) = (v00 + 1, v00 + nr);
            triangles.push([v00, v10, v01 + 1]);
            triangles.push([v00, v01 + 1, v01]);
            regions.push(id);
            regions.push(id);
        }
    }
    Mesh {
        vertices,
        triangles,
        triangle_regions: regions.iter().map(|&r| RegionId(r)).collect(),
        triangle_materials: regions.iter().map(|&r| MaterialId(r)).collect(),
        segment_edges: Vec::new(),
    }
}

/// Air-part integral π·(a_w² − a²) + I1 (m²) of the solenoid with core radius a and winding
/// a_w … b_w.
fn air_area(a: f64, aw: f64, bw: f64) -> f64 {
    let i1 = 2.0 * PI / (bw - aw).powi(2)
        * (bw * ((bw.powi(3) - aw.powi(3)) / 6.0 - aw * aw * (bw - aw) / 2.0)
            - ((bw.powi(4) - aw.powi(4)) / 12.0 - aw.powi(3) * (bw - aw) / 3.0));
    PI * (aw * aw - a * a) + i1
}

// Solenoid: core 0 … 5 mm (region 0), air gap to 6 mm (1), winding 6 … 8 mm (2, N = 10),
// air to 12 mm (3), height 4 mm.
const A: f64 = 5e-3;
const AW: f64 = 6e-3;
const BW: f64 = 8e-3;
const HEIGHT: f64 = 4e-3;
const N: f64 = 10.0;

fn solenoid(h: f64) -> Mesh {
    grid(
        &Layers {
            bounds: vec![(A, 0), (AW, 1), (BW, 2), (12e-3, 3)],
            height: HEIGHT,
        },
        h,
        2,
    )
}

fn stranded_winding(r_dc: f64) -> Winding {
    Winding {
        solid: Vec::new(),
        stranded: vec![CoilPart {
            regions: vec![RegionId(2)],
            turns: N,
            positive: true,
        }],
        r_dc,
        r_lead: 0.0,
    }
}

fn mu_table(core: f64) -> Vec<(MaterialId, f64)> {
    vec![
        (MaterialId(0), core),
        (MaterialId(1), 1.0),
        (MaterialId(2), 1.0),
        (MaterialId(3), 1.0),
    ]
}

#[test]
fn axisymmetric_rl_step_through_the_circuit_matches_backward_euler() {
    let mu_r = 1000.0;
    let mesh = solenoid(0.5e-3);
    let mu = mu_table(mu_r);
    let l = MU_0 * N * N / HEIGHT * (mu_r * PI * A * A + air_area(A, AW, BW));
    let (r_s, r_ext, v) = (0.01, 0.04, 1.0);
    let r = r_s + r_ext;
    let tau = l / r;
    let h = tau / 50.0;
    let windings = [stranded_winding(r_s)];
    let mut dev = FieldCircuitDevice::new_axisymmetric(
        &AxiFieldProblem {
            mesh: &mesh,
            mu_r: &mu,
            sigma: &[],
            windings: &windings,
            dirichlet: None,
        },
        &[],
        0.0,
    )
    .unwrap();
    let mut circuit = Circuit::new();
    let n1 = circuit.add_node("in");
    let n2 = circuit.add_node("coil");
    circuit.voltage_source("V1", n1, NodeId::GROUND, Waveform::Dc { value: v });
    circuit.resistor("R1", n1, n2, r_ext);
    let res = {
        let mut devs = [CoupledDevice {
            name: "solenoid".into(),
            ports: vec![(n2, NodeId::GROUND)],
            device: &mut dev,
        }];
        circuit
            .transient_coupled(
                &TransientOptions {
                    t_stop: 3.0 * tau,
                    h,
                    method: IntegrationMethod::Trapezoidal,
                    initial: InitialCondition::Elements,
                },
                &mut devs,
            )
            .unwrap()
    };
    let i = &res.port_currents[0][0];
    for (n, ik) in i.iter().enumerate() {
        let exact = v / r * (1.0 - (1.0 + h * r / l).powi(-(n as i32)));
        assert!(
            (ik - exact).abs() < 1e-3 * v / r,
            "step {n}: i = {ik}, backward Euler closed form {exact}"
        );
    }
    // Stored energy ½·L·i² at the end.
    let rec = dev.result();
    let i_end = *i.last().unwrap();
    let w = *rec.w_mag_j.last().unwrap();
    assert!((w / (0.5 * l * i_end * i_end) - 1.0).abs() < 2e-3, "W {w}");
}

#[test]
fn closed_ring_carries_the_induced_current() {
    // Thin copper ring 5.4 … 5.5 mm inside the winding; primary ramp i = k·t.
    let (mu_r, sigma, at, bt) = (1000.0, 5.8e7, 5.4e-3, 5.5e-3);
    let mesh = grid(
        &Layers {
            bounds: vec![(A, 0), (at, 1), (bt, 4), (AW, 5), (BW, 2), (12e-3, 3)],
            height: HEIGHT,
        },
        0.25e-3,
        2,
    );
    let mut mu = mu_table(mu_r);
    mu.push((MaterialId(4), 1.0));
    mu.push((MaterialId(5), 1.0));
    let sig = [(MaterialId(4), sigma)];
    let windings = [stranded_winding(0.0)];
    let rm = 0.5 * (at + bt);
    let r_t = 2.0 * PI / (sigma * HEIGHT * (bt / at).ln());
    let l_t = MU_0 * (mu_r * PI * A * A + PI * (rm * rm - A * A)) / HEIGHT;
    let m = N * l_t;
    let tau = l_t / r_t;
    let (k, h, steps) = (100.0, tau / 20.0, 60);
    let currents: Vec<Vec<f64>> = (1..=steps).map(|n| vec![k * n as f64 * h]).collect();
    let mut dev = FieldCircuitDevice::new_axisymmetric(
        &AxiFieldProblem {
            mesh: &mesh,
            mu_r: &mu,
            sigma: &sig,
            windings: &windings,
            dirichlet: None,
        },
        &[],
        0.0,
    )
    .unwrap();
    let rec = drive(&mut dev, h, &currents).unwrap();
    assert_eq!(rec.ring_currents_a.len(), 1);
    // The ring is the copper layer at..bt (region 4 of the grid).
    assert_eq!(rec.ring_regions, vec![RegionId(4)]);
    let ring = &rec.ring_currents_a[0];
    let i_inf = m * k / r_t;
    // Tolerance 1 %: the closed form is the thin-ring lumped model (L_t from the flux
    // through the mean radius r_m, uniform E across the 0.1 mm ring, which the field model
    // resolves with the 0.25 mm mesh only coarsely); the model difference is of the order of
    // the relative ring width (b_t − a_t)/r_m ≈ 2 %, mostly cancelling between R_t and L_t.
    for n in [5, 20, 60] {
        let exact = -i_inf * (1.0 - (1.0 + h / tau).powi(-n));
        assert!(
            (ring[n as usize] / exact - 1.0).abs() < 1e-2,
            "step {n}: ring current {} vs {exact}",
            ring[n as usize]
        );
    }
    // Ring loss R_t·i² (the only conductor). Tolerance 2 %: the loss is quadratic in the
    // current, so the 1 % budget of the current doubles.
    let p = rec.p_ohm_w[60];
    assert!(
        (p / (r_t * ring[60] * ring[60]) - 1.0).abs() < 2e-2,
        "P {p}"
    );
}

fn nonlinear_problem<'a>(
    mesh: &'a Mesh,
    mu: &'a [(MaterialId, f64)],
    coils: &'a [Coil],
    bh: &'a [(MaterialId, BhCurve)],
) -> AxisymmetricNonlinearProblem<'a> {
    AxisymmetricNonlinearProblem {
        linear: AxisymmetricProblem {
            mesh,
            mu_r: mu,
            coils,
            dirichlet: &[],
        },
        bh,
    }
}

fn psi_ref(i: f64) -> f64 {
    let hc = N * i / HEIGHT;
    N * (b_of_h(hc) * PI * A * A + MU_0 * hc * air_area(A, AW, BW))
}

#[test]
fn saturating_solenoid_flux_linkage_matches_the_closed_form() {
    let mesh = solenoid(0.5e-3);
    let mu = mu_table(1.0);
    let coils = [Coil {
        parts: stranded_winding(0.0).stranded,
    }];
    let bh = [(MaterialId(0), atan_curve())];
    let p = nonlinear_problem(&mesh, &mu, &coils, &bh);
    // Knee: H = 2·J_s/(π·μ0·(μ_ri − 1)) ≈ 270 A/m, i.e. I ≈ 0.1 A; up to 100× the knee.
    let currents = [0.01, 0.1, 1.0, 10.0];
    let c = inductance_curve_axisymmetric(&p, 0, &currents, &NewtonOptions::default()).unwrap();
    for (pt, &i) in c.points.iter().zip(&currents) {
        let e = pt.flux_linkage_wb_per_m / psi_ref(i) - 1.0;
        assert!(
            e.abs() < 2e-3,
            "I = {i} A: Ψ {} vs {}",
            pt.flux_linkage_wb_per_m,
            psi_ref(i)
        );
    }
}

#[test]
fn saturating_axisymmetric_f5_follows_the_static_flux_linkage() {
    // Stranded winding only (no conductor): every step is magnetostatic, so the integrated
    // voltage Σ (v − R·i)·h is the flux linkage Ψ(i) of the closed form.
    let mesh = solenoid(0.5e-3);
    let mu = mu_table(1.0);
    let bh = [(MaterialId(0), atan_curve())];
    let windings = [stranded_winding(0.02)];
    let mut dev = FieldCircuitDevice::new_axisymmetric(
        &AxiFieldProblem {
            mesh: &mesh,
            mu_r: &mu,
            sigma: &[],
            windings: &windings,
            dirichlet: None,
        },
        &bh,
        0.0,
    )
    .unwrap();
    assert!(dev.is_nonlinear());
    let h = 1e-3;
    let currents: Vec<Vec<f64>> = [0.05, 0.2, 1.0, 5.0, 10.0]
        .iter()
        .map(|&i| vec![i])
        .collect();
    let rec = drive(&mut dev, h, &currents).unwrap();
    let mut psi = 0.0;
    for n in 1..=currents.len() {
        let i = rec.currents_a[0][n];
        psi += (rec.voltages_v[0][n] - 0.02 * i) * h;
        let e = psi / psi_ref(i) - 1.0;
        assert!(e.abs() < 2e-3, "i = {i} A: Ψ {psi} vs {}", psi_ref(i));
    }
}

#[test]
fn sharp_knee_jump_converges_with_the_damped_newton_step() {
    // A 3-point table with a sharp knee and a jump from deep saturation back to the knee (the
    // case that failed with NoConvergence(50) until v2.8.0). Without conductors every step is
    // static, so the end state is the static field at the last current.
    let (a, b, c, n, lz) = (4e-3, 11e-3, 12e-3, 10.0, 1.0);
    let model = stranded_coax_loop(a, b, c, n, 0.0, lz, 0.15).unwrap();
    let mesh = model.mesh(0).unwrap();
    let iron = mesh
        .triangles
        .iter()
        .zip(&mesh.triangle_materials)
        .find(|(t, _)| {
            let rc = t
                .iter()
                .map(|&v| mesh.vertices[v])
                .fold((0.0, 0.0), |s, p| (s.0 + p.x / 3.0, s.1 + p.y / 3.0));
            let r = rc.0.hypot(rc.1);
            r > a && r < b
        })
        .map(|(_, &m)| m)
        .unwrap();
    let curve = BhCurve::new(&[[0.0, 0.0], [20.0, 1.6], [1e6, 1.6 + MU_0 * 1e6]]).unwrap();
    let bh = [(iron, curve)];
    let problem = model.problem(&mesh);
    let mut dev = FieldCircuitDevice::new_nonlinear(&problem, &bh, 0.0).unwrap();
    let rec = drive(&mut dev, 1e-3, &[vec![1000.0], vec![-0.1]]).unwrap();
    let psi_f5: f64 = (1..=2).map(|k| rec.voltages_v[0][k] * 1e-3).sum::<f64>();
    // Coax with uniform stranded currents: H = N·|I|/(2π·r) in the iron (Ampère), so
    // Ψ = −N·l_z·[μ0·N·|I|/(8π) + ∫_a^b B(H(r)) dr + μ0·N·|I|/(2π)·(c⁴·ln(c/b)/(c² − b²)² −
    // (3c² − b²)/(4(c² − b²)))] at I = −0.1 A, with B(H) the material law of the table
    // (the inverse of the given H(B) interpolant, the solver's input) and a fine Simpson rule.
    let ni = n * 0.1;
    let steps = 4000;
    let dr = (b - a) / steps as f64;
    let curve = &bh[0].1;
    let mut iron = 0.0;
    for k in 0..=steps {
        let r = a + k as f64 * dr;
        let w = if k == 0 || k == steps {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        iron += w * curve.b(ni / (2.0 * PI * r));
    }
    iron *= dr / 3.0;
    let c2b2 = c * c - b * b;
    let outer = c.powi(4) * (c / b).ln() / (c2b2 * c2b2) - (3.0 * c * c - b * b) / (4.0 * c2b2);
    let psi_ref = -n * lz * (MU_0 * ni / (8.0 * PI) + iron + MU_0 * ni / (2.0 * PI) * outer);
    eprintln!(
        "sharp knee: Ψ {psi_f5} vs {psi_ref} ({:.2e}), {} linearisations",
        psi_f5 / psi_ref - 1.0,
        rec.newton_iterations
    );
    // Tolerance 1 %: P1 discretisation of the strongly non-linear core at template fineness
    // 0.15 (the reference integrates the same law exactly). Observed −0.73 %.
    assert!(
        (psi_f5 / psi_ref - 1.0).abs() < 1e-2,
        "F5 Ψ {psi_f5} vs closed form {psi_ref}"
    );
    assert!(rec.newton_iterations > 2);
}
