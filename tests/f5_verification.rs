//! Verification of F5 transient magnetodynamics (V12-FEM-02, issue #181) against closed forms:
//!
//! 1. Stranded coax loop in series with R, voltage step: i(t) = V/R_tot·(1 − e^(−t/τ)),
//!    τ = L/R_tot with L = N²·l_z·L' (closed-form coax L'), within 1 %, through
//!    `Circuit::transient_coupled` (V12-CORE-01).
//! 2. Solid round wire with a sinusoidal current: the fundamental of v(t)/l_z gives R' and ωL'
//!    of the Bessel solution Z'(ω) (round-wire-skin case) within 2 % at a/δ = 2 and 5
//!    (release only), and the backward-Euler steady state equals the closed form at the
//!    effective frequency s_h = (1 − e^(−jωh))/h (fast, every build).
//! 3. Energy balance per step: ∫v·i dt = ΔW_mag + ∫P_ohm dt + D_BE (discrete identity).
//! 4. Time-step convergence O(h).
//!
//! Every expected value comes from a closed form evaluated in this file (complex Bessel
//! series), never from the code under test.

use std::f64::consts::PI;

use jouleon_core::circuit::{
    Circuit, CoupledDevice, InitialCondition, IntegrationMethod, NodeId, TransientOptions, Waveform,
};
use jouleon_fem2d::templates::{solid_round_wire, stranded_coax_loop};
use jouleon_fem2d::transient::{run_current_driven, FieldCircuitDevice, TransientFieldResult};
use num_complex::Complex64;

const MU0: f64 = 1.256_637_062_12e-6;
const SIGMA_CU: f64 = 5.8e7;

/// Closed-form coax L' (H/m) with uniform current density in both conductors
/// (`templates::coax_inductance` docs; Grover / Lammeraner & Štafl).
fn coax_l_per_m(a: f64, b: f64, c: f64) -> f64 {
    let c2b2 = c * c - b * b;
    MU0 / (8.0 * PI)
        + MU0 / (2.0 * PI) * (b / a).ln()
        + MU0 / (2.0 * PI)
            * (c.powi(4) * (c / b).ln() / (c2b2 * c2b2) - (3.0 * c * c - b * b) / (4.0 * c2b2))
}

/// J_n(z) by its power series Σ (−1)^m (z/2)^(2m+n)/(m!·(m+n)!), n = 0 or 1 (|z| < 20).
fn bessel_j(n: u32, z: Complex64) -> Complex64 {
    let half = z / 2.0;
    let mut term = if n == 0 {
        Complex64::new(1.0, 0.0)
    } else {
        half
    };
    let mut sum = term;
    let q = -half * half;
    for m in 1..200u32 {
        term = term * q / (m as f64 * (m + n) as f64);
        sum += term;
        if term.norm() < 1e-18 * sum.norm() {
            break;
        }
    }
    sum
}

/// Round-wire impedance per unit length Z'(s) (Ω/m) for the Laplace variable s (1/s):
/// k² = −s·μ0·σ, Z' = k·J0(ka)/(2π·a·σ·J1(ka)) + s·μ0/(2π)·ln(b/a) (Lammeraner & Štafl
/// ch. 4; s = jω gives the round-wire-skin case with k = (1 − j)/δ).
fn round_wire_z(a: f64, b: f64, sigma: f64, s: Complex64) -> Complex64 {
    let k = (-s * MU0 * sigma).sqrt();
    let ka = k * a;
    k * bessel_j(0, ka) / (2.0 * PI * a * sigma * bessel_j(1, ka))
        + s * MU0 / (2.0 * PI) * (b / a).ln()
}

/// Frequency (Hz) of a copper wire of radius a (m) with a/δ = x.
fn freq_for(x: f64, a: f64) -> f64 {
    x * x / (PI * MU0 * SIGMA_CU * a * a)
}

#[test]
fn bessel_oracle_reproduces_the_round_wire_skin_case() {
    // tests/reference/field2d/round-wire-skin/case.json (independent ODE oracle):
    // 100 kHz: R' = 0.014607310477118622 Ω/m, L' = 4.812001597359746e-07 H/m;
    // 1 kHz: R' = 0.005494090799629543 Ω/m, L' = 5.104897376864217e-07 H/m.
    for (f, r, l) in [
        (1e5, 0.014_607_310_477_118_622, 4.812_001_597_359_746e-7),
        (1e3, 0.005_494_090_799_629_543, 5.104_897_376_864_217e-7),
    ] {
        let w = 2.0 * PI * f;
        let z = round_wire_z(1e-3, 1e-2, SIGMA_CU, Complex64::new(0.0, w));
        assert!((z.re / r - 1.0).abs() < 1e-7, "{f} Hz: R' {}", z.re);
        assert!((z.im / w / l - 1.0).abs() < 1e-7, "{f} Hz: L' {}", z.im / w);
    }
}

/// Voltage step V on the stranded coax loop in series with R; returns (times, currents, τ,
/// V/R_tot, device record).
fn coax_step(
    h_over_tau: f64,
    t_stop_over_tau: f64,
) -> (Vec<f64>, Vec<f64>, f64, f64, TransientFieldResult) {
    let (a, b, c) = (1e-3, 3e-3, 4e-3);
    let (n, l_z, r_s, r_ext, v) = (10.0, 0.5, 0.01, 0.09, 2.0);
    let model = stranded_coax_loop(a, b, c, n, r_s, l_z, 1.0).unwrap();
    let mesh = model.mesh(0).unwrap();
    let problem = model.problem(&mesh);
    let l = n * n * l_z * coax_l_per_m(a, b, c);
    let r_tot = r_s + r_ext;
    let tau = l / r_tot;
    let mut circuit = Circuit::new();
    let n1 = circuit.add_node("in");
    let n2 = circuit.add_node("coil");
    circuit.voltage_source("V1", n1, NodeId::GROUND, Waveform::Dc { value: v });
    circuit.resistor("R1", n1, n2, r_ext);
    let mut dev = FieldCircuitDevice::new(&problem, 0.0).unwrap();
    let opts = TransientOptions {
        t_stop: t_stop_over_tau * tau,
        h: h_over_tau * tau,
        method: IntegrationMethod::Trapezoidal,
        initial: InitialCondition::Elements,
    };
    let res = {
        let mut devs = [CoupledDevice {
            name: "coax".into(),
            ports: vec![(n2, NodeId::GROUND)],
            device: &mut dev,
        }];
        circuit.transient_coupled(&opts, &mut devs).unwrap()
    };
    let rec = dev.result();
    (
        res.transient.times.clone(),
        res.port_currents[0][0].clone(),
        tau,
        v / r_tot,
        rec,
    )
}

#[test]
fn stranded_coax_rl_step_matches_closed_form() {
    let (times, i, tau, i_inf, rec) = coax_step(1.0 / 200.0, 5.0);
    for (t, ik) in times.iter().zip(&i) {
        let exact = i_inf * (1.0 - (-t / tau).exp());
        assert!(
            (ik - exact).abs() < 0.01 * i_inf,
            "t = {t:e} s: i = {ik}, closed form {exact}"
        );
    }
    // The device record agrees with the circuit currents.
    assert_eq!(rec.currents_a[0], i);
    // Energy balance (discrete BE identity, issue #181 acceptance 3): per step
    // v·i·h = ΔW + P·h + D, and cumulatively within 1e-6.
    assert_energy_balance(&rec, tau / 200.0);
    // Stored energy at the end ≈ ½·L·i² with the closed-form L (within the 1 % of the case).
    let l = tau * 0.1;
    let i_end = *i.last().unwrap();
    let w_end = *rec.w_mag_j.last().unwrap();
    assert!(
        (w_end / (0.5 * l * i_end * i_end) - 1.0).abs() < 0.01,
        "{w_end}"
    );
}

fn assert_energy_balance(rec: &TransientFieldResult, h: f64) {
    let nw = rec.currents_a.len();
    let (mut vi_sum, mut rhs_sum, mut scale) = (0.0, 0.0, 0.0);
    for k in 1..rec.times_s.len() {
        let vi: f64 = (0..nw)
            .map(|w| rec.voltages_v[w][k] * rec.currents_a[w][k])
            .sum::<f64>()
            * h;
        let dw = rec.w_mag_j[k] - rec.w_mag_j[k - 1];
        let ph = rec.p_ohm_w[k] * h;
        let dn = rec.w_num_j[k] - rec.w_num_j[k - 1];
        let rhs = dw + ph + dn;
        // Scale of the step: the size of its terms (v·i·h alone vanishes where i = 0).
        let s = vi.abs() + dw.abs() + ph + dn;
        assert!(
            (vi - rhs).abs() <= 1e-6 * s + 1e-300,
            "step {k}: {vi} vs {rhs}"
        );
        vi_sum += vi;
        rhs_sum += rhs;
        scale += vi.abs();
    }
    assert!(scale > 0.0);
    assert!(
        (vi_sum - rhs_sum).abs() <= 1e-6 * scale,
        "{vi_sum} vs {rhs_sum}"
    );
}

#[test]
fn time_step_convergence_is_first_order() {
    // Self-convergence of the coax step current at t = τ for h = τ/20, τ/40, τ/80:
    // d1 = i(h) − i(h/2), d2 = i(h/2) − i(h/4); backward Euler gives d1/d2 → 2 (order 1).
    // The error against the closed form shrinks with h as well (mesh error ~0.1 % is below).
    let at_tau = |n: usize| {
        let (times, i, tau, i_inf, _) = coax_step(1.0 / n as f64, 1.0);
        let k = times.len() - 1;
        assert!((times[k] / tau - 1.0).abs() < 1e-9);
        let exact = i_inf * (1.0 - (-1.0f64).exp());
        (i[k], (i[k] - exact).abs() / i_inf)
    };
    let (i1, e1) = at_tau(20);
    let (i2, e2) = at_tau(40);
    let (i3, e3) = at_tau(80);
    let order = ((i1 - i2) / (i2 - i3)).log2();
    assert!((order - 1.0).abs() < 0.1, "observed order {order}");
    assert!(e1 > e2 && e2 > e3, "errors {e1} {e2} {e3}");
    // Leading BE error of the step response at t = τ: h/(2τ)·e^(−1)·V/R (expansion of
    // (1 + h/τ)^(−t/h)), here 9.2e-3 at h = τ/20.
    assert!(
        (e1 / (0.5 / 20.0 * (-1.0f64).exp()) - 1.0).abs() < 0.15,
        "{e1}"
    );
}

/// Current-driven run of the solid round wire (a = 1 mm, return at 10 mm, l_z = 0.5 m) with
/// i = sin(ωt) at a/δ = `x`, `n` steps per period for `periods` periods; returns the
/// fundamental Z' = V̂/(l_z·Î) of the last period and the record.
fn wire_impedance(
    x: f64,
    fineness: f64,
    n: usize,
    periods: usize,
) -> (Complex64, f64, TransientFieldResult) {
    let a = 1e-3;
    let l_z = 0.5;
    let f = freq_for(x, a);
    let model = solid_round_wire(a, 1e-2, SIGMA_CU, 1.0, f, l_z, fineness).unwrap();
    let mesh = model.mesh(0).unwrap();
    let problem = model.problem(&mesh);
    let h = 1.0 / (f * n as f64);
    let w = 2.0 * PI * f;
    let currents: Vec<Vec<f64>> = (1..=n * periods)
        .map(|k| vec![(w * k as f64 * h).sin()])
        .collect();
    let rec = run_current_driven(&problem, h, &currents, 0.0).unwrap();
    // DFT of the last period: phasors V̂ = 2/N·Σ v·e^(−jωt), Î = 2/N·Σ i·e^(−jωt) (= −j).
    let k0 = rec.times_s.len() - n;
    let (mut vp, mut ip) = (Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0));
    for k in k0..rec.times_s.len() {
        let e = Complex64::from_polar(2.0 / n as f64, -w * rec.times_s[k]);
        vp += e * rec.voltages_v[0][k];
        ip += e * rec.currents_a[0][k];
    }
    (vp / ip / l_z, h, rec)
}

#[test]
fn round_wire_backward_euler_steady_state_matches_bessel_at_effective_frequency() {
    // In sinusoidal steady state, backward Euler with step h replaces jω by
    // s_h = (1 − e^(−jωh))/h exactly (the discrete transfer function of BE), so the
    // fundamental of v/(l_z·i) is the closed-form Z'(s_h) of the diffusion equation, with the
    // mesh error only. Coarse mesh (fineness 0.6) and 24 steps per period keep this fast;
    // tolerance 3 % for the coarse mesh (the release-only test below meets 2 % at fineness 1).
    let x = 2.0;
    let n = 24;
    let (z, h, rec) = wire_impedance(x, 0.6, n, 3);
    let w = 2.0 * PI * freq_for(x, 1e-3);
    let s_h = (Complex64::new(1.0, 0.0) - Complex64::from_polar(1.0, -w * h)) / h;
    let expected = round_wire_z(1e-3, 1e-2, SIGMA_CU, s_h);
    assert!(
        (z - expected).norm() < 0.03 * expected.norm(),
        "Z' = {z}, closed form at s_h {expected}"
    );
    assert!(
        (z.re / expected.re - 1.0).abs() < 0.03,
        "R' {} vs {}",
        z.re,
        expected.re
    );
    // The BE shift is real and large here: Z'(jω) differs from Z'(s_h) by much more.
    let z_w = round_wire_z(1e-3, 1e-2, SIGMA_CU, Complex64::new(0.0, w));
    assert!((z.re / z_w.re - 1.0).abs() > 0.1);
    // Energy balance with eddy currents (issue #181 acceptance 3).
    assert_energy_balance(&rec, h);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "V12-FEM-02 (#181): about 2 min in a debug build (1000 time steps on ~9000 \
              triangles with Jacobi-PCG); run with `cargo test --release -p jouleon-fem2d \
              --test f5_verification`"
)]
fn round_wire_fundamental_matches_bessel_impedance() {
    // Issue #181 acceptance 2: R' and ωL' of the Bessel solution Z'(ω) within 2 % at
    // a/δ = 2 and 5. Backward Euler is O(h): Richardson extrapolation of the fundamental at
    // N = 48 and 96 steps per period, Z = 2·Z(h/2) − Z(h), removes the first-order term
    // (remaining O(h²) about (2π/48)²/12 = 0.14 %). Start-up transient: the slowest
    // zero-net-current diffusion mode of the wire decays with τ = μ0σa²/3.832² = 5.0 µs
    // (J1 zero), so 3 periods at a/δ = 2 (T = 57 µs) and 4 at a/δ = 5 (T = 9.2 µs) leave
    // < e^(−5) of it.
    for (x, periods) in [(2.0, 3), (5.0, 4)] {
        let (z1, _, _) = wire_impedance(x, 1.0, 48, periods);
        let (z2, _, _) = wire_impedance(x, 1.0, 96, periods);
        let z = 2.0 * z2 - z1;
        let w = 2.0 * PI * freq_for(x, 1e-3);
        let expected = round_wire_z(1e-3, 1e-2, SIGMA_CU, Complex64::new(0.0, w));
        assert!(
            (z.re / expected.re - 1.0).abs() < 0.02,
            "a/δ = {x}: R' {} vs {}",
            z.re,
            expected.re
        );
        assert!(
            (z.im / expected.im - 1.0).abs() < 0.02,
            "a/δ = {x}: ωL' {} vs {}",
            z.im,
            expected.im
        );
        // First-order convergence in h: the BE error halves with h (ratio of the errors of
        // the unextrapolated values against the closed form, about 2).
        let ratio = (z1 - expected).norm() / (z2 - expected).norm();
        assert!((ratio - 2.0).abs() < 0.3, "a/δ = {x}: error ratio {ratio}");
    }
}
