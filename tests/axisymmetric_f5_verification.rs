//! Verification of the axisymmetric transient magnetodynamics F5 (V20-FEM-02) against closed
//! forms for a single-turn circular loop of square cross-section b × b at radius a:
//!
//! 1. stranded loop driven by a current ramp: v = R_s·i + L·di/dt with the Maxwell/Grover
//!    self inductance L = μ0·a·(ln(8a/GMD) − 2), GMD = 0.44705·b of the square (Grover,
//!    *Inductance Calculations*, ch. 13 and table of geometric mean distances);
//! 2. solid copper ring under a slow ramp: after the diffusion transient v → R_dc·i + L·k with
//!    R_dc = 2π/(σ·b·ln(r_2/r_1)) (E_φ = u/(2πr), J ∝ 1/r) and L within 2 % of the same
//!    formula (the 1/r current distribution differs from the uniform one by O((b/a)²)).
//!
//! Expected values come from these formulas, never from the code under test.

use jouleon_fem2d::axisymmetric_transient::{
    run_axisymmetric_current_driven, AxiSolidConductor, AxiWinding, AxisymmetricTransientProblem,
};
use jouleon_fem2d::constants::MU_0;
use jouleon_fem2d::templates::{coaxial_coils, CoaxialCoil};

fn loop_model(
    a: f64,
    b: f64,
    fineness: f64,
) -> jouleon_fem2d::templates::AxisymmetricInductanceModel {
    coaxial_coils(
        &[CoaxialCoil {
            r_min: a - b / 2.0,
            r_max: a + b / 2.0,
            z_min: -b / 2.0,
            z_max: b / 2.0,
            turns: 1.0,
        }],
        fineness,
    )
    .unwrap()
}

fn grover(a: f64, b: f64) -> f64 {
    MU_0 * a * ((8.0 * a / (0.44705 * b)).ln() - 2.0)
}

#[test]
fn stranded_loop_ramp_gives_the_grover_inductance() {
    let (a, b, r_s, k) = (0.05, 1e-3, 0.02, 1e3);
    let m = loop_model(a, b, 1.0);
    let windings = [AxiWinding {
        solid: Vec::new(),
        stranded: m.coils[0].parts.clone(),
        r_dc: r_s,
        r_lead: 0.005,
    }];
    let h = 1e-4;
    let currents: Vec<Vec<f64>> = (1..=3).map(|n| vec![k * n as f64 * h]).collect();
    let r = run_axisymmetric_current_driven(
        &AxisymmetricTransientProblem {
            mesh: &m.mesh,
            mu_r: &m.mu_r,
            windings: &windings,
            dirichlet: &m.dirichlet,
        },
        h,
        &currents,
    )
    .unwrap();
    let l_ref = grover(a, b);
    for n in 1..=3 {
        let i = r.currents_a[0][n];
        let l = (r.voltages_v[0][n] - r_s * i) / k;
        let e = l / l_ref - 1.0;
        eprintln!("stranded loop step {n}: L = {l:e} H vs {l_ref:e} ({e:.2e})");
        assert!(e.abs() < 2e-2, "{l} vs {l_ref}");
        // Energy ½·L·i² and electrical loss R_s·i².
        assert!((r.w_mag_j[n] / (0.5 * l * i * i) - 1.0).abs() < 1e-6);
        assert!((r.p_ohm_w[n] / (r_s * i * i) - 1.0).abs() < 1e-12);
    }
    // Winding heat excludes the lead: Σ p·V = (R_s − R_lead)·mean(i²).
    let mean_i2: f64 = currents.iter().map(|c| c[0] * c[0]).sum::<f64>() / 3.0;
    let total: f64 = r
        .loss_density_w_per_m3
        .iter()
        .enumerate()
        .map(|(t, p)| {
            let tri = m.mesh.triangles[t];
            let rc: f64 = tri.iter().map(|&v| m.mesh.vertices[v].x).sum::<f64>() / 3.0;
            p * 2.0 * std::f64::consts::PI * rc * m.mesh.triangle_area(t).abs()
        })
        .sum();
    assert!((total / ((r_s - 0.005) * mean_i2) - 1.0).abs() < 1e-9);
}

#[test]
fn solid_ring_ramp_gives_dc_resistance_and_inductance() {
    // Fineness 0.5: L is −1.6 % low from the mesh (−0.4 % at fineness 1, see
    // `solid_ring_inductance_converges`), inside the 2 % acceptance bound.
    solid_ring(0.5, 2e-2);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "V20-FEM-02 (#195): about 3 min in a debug build (fineness 1, ~4x the triangles); \
              run with `cargo test --release -p jouleon-fem2d --test axisymmetric_f5_verification`"
)]
fn solid_ring_inductance_converges() {
    solid_ring(1.0, 1e-2);
}

fn solid_ring(fineness: f64, l_tol: f64) {
    let (a, b, sigma, k) = (0.05, 2e-3, 5.8e7, 1e4);
    let m = loop_model(a, b, fineness);
    let windings = [AxiWinding {
        solid: vec![AxiSolidConductor {
            regions: m.coils[0].parts[0].regions.clone(),
            sigma,
            positive: true,
        }],
        stranded: Vec::new(),
        r_dc: 0.0,
        r_lead: 0.0,
    }];
    // Slowest diffusion mode of the square section τ ≈ μ0·σ·b²/(2π²) ≈ 15 µs; run 10 τ.
    let (h, steps) = (5e-6, 30);
    let currents: Vec<Vec<f64>> = (1..=steps).map(|n| vec![k * n as f64 * h]).collect();
    let r = run_axisymmetric_current_driven(
        &AxisymmetricTransientProblem {
            mesh: &m.mesh,
            mu_r: &m.mu_r,
            windings: &windings,
            dirichlet: &m.dirichlet,
        },
        h,
        &currents,
    )
    .unwrap();
    let v = &r.voltages_v[0];
    let r_meas = (v[steps] - v[steps - 1]) / (k * h);
    let r_dc = 2.0 * std::f64::consts::PI / (sigma * b * ((a + b / 2.0) / (a - b / 2.0)).ln());
    let l = (v[steps] - r_meas * r.currents_a[0][steps]) / k;
    let l_ref = grover(a, b);
    eprintln!(
        "solid ring: R {r_meas:e} vs {r_dc:e}, L {l:e} vs {l_ref:e} ({:.2e})",
        l / l_ref - 1.0
    );
    assert!((r_meas / r_dc - 1.0).abs() < 1e-3, "R {r_meas} vs {r_dc}");
    assert!((l / l_ref - 1.0).abs() < l_tol, "L {l} vs {l_ref}");
    // The ring dissipates: loss of the last step ≈ R_dc·i² (eddy part decays with the ramp's
    // transient).
    let i = r.currents_a[0][steps];
    assert!((r.p_ohm_w[steps] / (r_dc * i * i) - 1.0).abs() < 2e-2);
}

#[test]
fn bad_input_is_an_error() {
    let m = loop_model(0.05, 1e-3, 0.25);
    let ok = AxiWinding {
        solid: Vec::new(),
        stranded: m.coils[0].parts.clone(),
        r_dc: 0.1,
        r_lead: 0.0,
    };
    let run = |w: &[AxiWinding], h: f64, i: &[Vec<f64>]| {
        run_axisymmetric_current_driven(
            &AxisymmetricTransientProblem {
                mesh: &m.mesh,
                mu_r: &m.mu_r,
                windings: w,
                dirichlet: &m.dirichlet,
            },
            h,
            i,
        )
    };
    let one = [vec![1.0]];
    assert!(run(std::slice::from_ref(&ok), 1e-3, &one).is_ok());
    assert!(run(&[], 1e-3, &one).is_err());
    assert!(run(std::slice::from_ref(&ok), 0.0, &one).is_err());
    assert!(run(std::slice::from_ref(&ok), 1e-3, &[]).is_err());
    assert!(run(std::slice::from_ref(&ok), 1e-3, &[vec![f64::NAN]]).is_err());
    let lead = AxiWinding {
        r_lead: 0.2,
        ..ok.clone()
    };
    assert!(run(&[lead], 1e-3, &one).is_err());
    let twice = AxiWinding {
        solid: vec![AxiSolidConductor {
            regions: ok.stranded[0].regions.clone(),
            sigma: 5.8e7,
            positive: true,
        }],
        ..ok.clone()
    };
    assert!(run(&[twice], 1e-3, &one).is_err());
    let bad_sigma = AxiWinding {
        solid: vec![AxiSolidConductor {
            regions: ok.stranded[0].regions.clone(),
            sigma: 0.0,
            positive: true,
        }],
        stranded: Vec::new(),
        ..ok
    };
    assert!(run(&[bad_sigma], 1e-3, &one).is_err());
}
