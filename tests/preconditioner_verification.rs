//! IC(0) preconditioner (V20-FEM-01, issue #194 acceptance 4): on the F3 and F5 templates the
//! default IC(0) preconditioner gives the results of the Jacobi preconditioner (the solver
//! before V20-FEM-01) to 1e-10 and needs far fewer iterations. Both runs stop on the same
//! residual criterion, so the reference here is the Jacobi solve, not a closed form (the
//! closed-form checks of these templates are in eddy_verification.rs and f5_verification.rs
//! and run with the default IC(0)).

use jouleon_fem2d::eddy::{solve_eddy_current_with, EddyCurrentProblem};
use jouleon_fem2d::sparse::Preconditioner;
use jouleon_fem2d::templates::{round_wire, slot_conductor, solid_round_wire};
use jouleon_fem2d::transient::{drive, FieldCircuitDevice, TransientFieldResult};

fn f3(model: &jouleon_fem2d::templates::EddyCurrentModel, f: f64) -> [(f64, f64, usize); 2] {
    let mesh = model.mesh(f, 0).unwrap();
    let d = model.discretize(f).unwrap();
    let p = EddyCurrentProblem {
        mesh: &mesh,
        mu_r: &d.mu_r,
        sigma: &d.sigma,
        conductors: &d.conductors,
        dirichlet: &d.dirichlet,
        frequency: f,
    };
    [Preconditioner::Jacobi, Preconditioner::Ic0].map(|pc| {
        let s = solve_eddy_current_with(&p, pc).unwrap();
        (s.z_ohm_per_m.re, s.z_ohm_per_m.im, s.iterations)
    })
}

#[test]
fn f3_templates_same_impedance_fewer_iterations() {
    // Round wire a = 1 mm, return at 3 mm, copper, a/δ ≈ 5 (f = 110 kHz), and the slot
    // conductor 2 mm × 1 mm at 60 kHz. Measured on the default meshes: round wire 186 → 70
    // COCG iterations (Jacobi → IC(0)), slot conductor 175 → 68.
    let wire = round_wire(1e-3, 3e-3, 5.8e7, 1.0, 1.0).unwrap();
    let slot = slot_conductor(2e-3, 1e-3, 5.8e7, 1.0, 1.0).unwrap();
    for (name, model, f, max_ratio) in [("wire", wire, 1.1e5, 0.5), ("slot", slot, 6.0e4, 0.5)] {
        let [(jr, ji, jn), (ir, ii, inn)] = f3(&model, f);
        assert!((ir / jr - 1.0).abs() < 1e-10, "{name}: R' {ir} vs {jr}");
        assert!((ii / ji - 1.0).abs() < 1e-10, "{name}: ωL' {ii} vs {ji}");
        assert!(
            (inn as f64) < max_ratio * jn as f64,
            "{name}: IC(0) {inn} vs Jacobi {jn} iterations"
        );
    }
}

fn f5_run(pc: Preconditioner) -> TransientFieldResult {
    let model = solid_round_wire(1e-3, 3e-3, 5.8e7, 1.0, 2e4, 0.5, 1.0).unwrap();
    let mesh = model.mesh(0).unwrap();
    let problem = model.problem(&mesh);
    let mut dev = FieldCircuitDevice::new(&problem, 0.0).unwrap();
    dev.set_preconditioner(pc);
    let h = 2e-6;
    let currents: Vec<Vec<f64>> = (1..=25)
        .map(|k| vec![10.0 * (2.0 * std::f64::consts::PI * 2e4 * k as f64 * h).sin()])
        .collect();
    drive(&mut dev, h, &currents).unwrap()
}

#[test]
fn f5_template_same_waveforms_fewer_iterations() {
    // Solid round wire (eddy currents) driven by a 20 kHz sine, 25 steps. Measured: Jacobi
    // 4112 PCG iterations, IC(0) 1339.
    let j = f5_run(Preconditioner::Jacobi);
    let ic = f5_run(Preconditioner::Ic0);
    let v_scale = j.voltages_v[0].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (a, b) in ic.voltages_v[0].iter().zip(&j.voltages_v[0]) {
        assert!((a - b).abs() < 1e-10 * v_scale, "{a} vs {b}");
    }
    let a_scale = j.a_wb_per_m.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    // Nodal A to 1e-9: every PCG solve stops at the relative residual 1e-11, which bounds
    // the nodal error only through the condition number (measured 1.9e-10); the integral
    // quantities below agree to about 1e-12.
    for (a, b) in ic.a_wb_per_m.iter().zip(&j.a_wb_per_m) {
        assert!((a - b).abs() < 1e-9 * a_scale, "{a} vs {b}");
    }
    for (x, y) in [(&ic.w_mag_j, &j.w_mag_j), (&ic.p_ohm_w, &j.p_ohm_w)] {
        let sc = y.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (a, b) in x.iter().zip(y) {
            assert!((a - b).abs() < 1e-10 * sc, "{a} vs {b}");
        }
    }
    assert!(
        2 * ic.cg_iterations < j.cg_iterations,
        "IC(0) {} vs Jacobi {}",
        ic.cg_iterations,
        j.cg_iterations
    );
}
