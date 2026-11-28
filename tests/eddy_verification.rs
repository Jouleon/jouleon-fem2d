//! Verification of the time-harmonic formulation F3 (P5-FEM-04) against closed forms:
//! round wire (Bessel functions), conductor in an ideal-iron slot (Field's factors), copper
//! tube at DC and its ω → 0 limit, two distant wires, and the P1 convergence order under
//! uniform refinement.
//!
//! The expected values are computed here from the closed forms (own complex Bessel series),
//! never from the code under test. Phasors are peak values; R = 2P/|I|², L = 4W/|I|².

use std::f64::consts::PI;

use jouleon_fem2d::constants::MU_0;
use jouleon_fem2d::magnetostatics::{
    coil_dc_resistance, inductance_matrix, Coil, CoilPart, MagnetostaticProblem,
};
use jouleon_fem2d::templates::{round_wire, slot_conductor, tube, two_wire};
use num_complex::Complex64;

const SIGMA: f64 = 5.8e7;

fn delta(f: f64) -> f64 {
    (2.0 / (2.0 * PI * f * MU_0 * SIGMA)).sqrt()
}

/// J_n(z) for complex z by the power series Σ (−1)^k (z/2)^(2k+n)/(k!·(k+n)!)
/// (Abramowitz & Stegun 9.1.10); converges for every z, used here for |z| ≤ 14.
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

/// Round wire radius a with a coaxial return at b: (R', L') from
/// Z' = k·J0(ka)/(2π·a·σ·J1(ka)) + jω·μ0/(2π)·ln(b/a), k = (1 − j)/δ.
fn round_wire_exact(a: f64, b: f64, f: f64) -> (f64, f64) {
    let k = Complex64::new(1.0, -1.0) / delta(f);
    let ka = k * a;
    let z = k * bessel_j(0, ka) / (2.0 * PI * a * SIGMA * bessel_j(1, ka));
    let w = 2.0 * PI * f;
    (z.re, z.im / w + MU_0 / (2.0 * PI) * (b / a).ln())
}

/// Conductor h × b in an ideal slot: R' = R'_dc·ξ(sinh 2ξ + sin 2ξ)/(cosh 2ξ − cos 2ξ),
/// L' = L'_dc·3/(2ξ)·(sinh 2ξ − sin 2ξ)/(cosh 2ξ − cos 2ξ), ξ = h/δ (Field 1905).
fn slot_exact(h: f64, b: f64, f: f64) -> (f64, f64) {
    let x = h / delta(f);
    let den = (2.0 * x).cosh() - (2.0 * x).cos();
    let r_dc = 1.0 / (SIGMA * b * h);
    let l_dc = MU_0 * h / (3.0 * b);
    (
        r_dc * x * ((2.0 * x).sinh() + (2.0 * x).sin()) / den,
        l_dc * 1.5 / x * ((2.0 * x).sinh() - (2.0 * x).sin()) / den,
    )
}

fn rel(a: f64, b: f64) -> f64 {
    a / b - 1.0
}

#[test]
fn bessel_series_hand_values() {
    // J0(1) = 0.7651976866, J1(1) = 0.4400505857 (A&S table 9.1); J0(j) = I0(1) = 1.2660658778.
    assert!((bessel_j(0, Complex64::new(1.0, 0.0)).re - 0.765_197_686_6).abs() < 1e-10);
    assert!((bessel_j(1, Complex64::new(1.0, 0.0)).re - 0.440_050_585_7).abs() < 1e-10);
    assert!((bessel_j(0, Complex64::new(0.0, 1.0)).re - 1.266_065_877_8).abs() < 1e-10);
    // Round-wire-skin README table: R'/R'_dc = 2.66163 at 100 kHz.
    let (r, _) = round_wire_exact(1e-3, 1e-2, 1e5);
    assert!((r * SIGMA * PI * 1e-6 - 2.66163).abs() < 1e-5);
}

#[test]
fn round_wire_matches_bessel_solution() {
    let (a, b) = (1e-3, 1e-2);
    let model = round_wire(a, b, SIGMA, 1.0, 1.0).unwrap();
    for f in [1e3, 1e4, 1e5, 4e5] {
        let r = model.solve(f, 0).unwrap();
        let (r_ex, l_ex) = round_wire_exact(a, b, f);
        let (er, el) = (rel(r.r_ohm_per_m, r_ex), rel(r.l_h_per_m, l_ex));
        // Default mesh: δ/8 surface layers; observed |error| ≤ 1e-3 (case tolerance 1 %).
        assert!(
            er.abs() < 3e-3 && el.abs() < 3e-3,
            "f {f}: R {er:e}, L {el:e}"
        );
        // Energy balance: Re Z' = R', Im Z' = ωL'.
        assert!(rel(r.z_ohm_per_m.re, r.r_ohm_per_m).abs() < 1e-7);
        assert!(rel(r.z_ohm_per_m.im, 2.0 * PI * f * r.l_h_per_m).abs() < 1e-7);
    }
}

#[test]
fn slot_conductor_matches_field_factors() {
    let (h, b) = (0.01, 0.005);
    let model = slot_conductor(h, b, SIGMA, 1.0, 1.0).unwrap();
    for f in [50.0, 200.0, 1e3, 4e3] {
        let r = model.solve(f, 0).unwrap();
        let (r_ex, l_ex) = slot_exact(h, b, f);
        let (er, el) = (rel(r.r_ohm_per_m, r_ex), rel(r.l_h_per_m, l_ex));
        // P1 error of the exponential layer ≈ (h/δ)²/6 at h = δ/8: ≤ 0.4 % (case: 1 %).
        assert!(
            er.abs() < 5e-3 && el.abs() < 5e-3,
            "f {f}: R {er:e}, L {el:e}"
        );
    }
}

#[test]
fn tube_dc_limit_equals_static_solution() {
    let (ri, ro, rr) = (2e-3, 3e-3, 1e-2);
    let model = tube(ri, ro, rr, SIGMA, 1.0, 1.0).unwrap();
    let (s2, i2) = (ro * ro - ri * ri, ri * ri);
    let r_ex = 1.0 / (SIGMA * PI * s2);
    let l_ex = MU_0 / (2.0 * PI)
        * (i2 * i2 * (ro / ri).ln() / (s2 * s2) - (3.0 * i2 - ro * ro) / (4.0 * s2))
        + MU_0 / (2.0 * PI) * (rr / ro).ln();
    let dc = model.solve(0.0, 0).unwrap();
    let ac = model.solve(1.0, 0).unwrap();
    assert!(rel(dc.r_ohm_per_m, r_ex).abs() < 1e-3, "{}", dc.r_ohm_per_m);
    assert!(rel(dc.l_h_per_m, l_ex).abs() < 2e-3, "{}", dc.l_h_per_m);
    // Same mesh at 0 and 1 Hz (δ = 66 mm ≫ wall): F3 equals the static solution to the
    // physical AC correction (~4e-9 for R', README of the dc-limit case).
    assert_eq!(dc.vertices, ac.vertices);
    assert!(rel(ac.r_ohm_per_m, dc.r_ohm_per_m).abs() < 1e-6);
    assert!(rel(ac.l_h_per_m, dc.l_h_per_m).abs() < 1e-6);

    // F3 at f = 0 equals F2 (magnetostatics with a uniform current) on the same mesh.
    let mesh = model.mesh(0.0, 0).unwrap();
    let d = model.discretize(0.0).unwrap();
    let coil = Coil {
        parts: vec![CoilPart {
            regions: d.conductors[0].regions.clone(),
            turns: 1.0,
            positive: true,
        }],
    };
    let dirichlet = match &d.dirichlet {
        jouleon_fem2d::eddy::DirichletBoundary::Regions(r) => r.clone(),
        other => panic!("tube boundary {other:?}"),
    };
    let f2 = inductance_matrix(&MagnetostaticProblem {
        mesh: &mesh,
        mu_r: &d.mu_r,
        coils: std::slice::from_ref(&coil),
        dirichlet: &dirichlet,
    })
    .unwrap();
    assert!(rel(dc.l_h_per_m, f2.l[0][0]).abs() < 1e-8);
    let r_f2 = coil_dc_resistance(&mesh, &coil, &d.sigma).unwrap();
    assert!(rel(dc.r_ohm_per_m, r_f2).abs() < 1e-10);
}

#[test]
fn distant_wires_are_two_isolated_wires() {
    // At d = 50·a the proximity correction is ≈ 2(a/d)² = 8e-4 (README of
    // proximity-two-wires); the loop R' is twice the isolated Bessel wire.
    let a = 1e-3;
    let f = 1e5;
    let r = two_wire(a, 50.0 * a, SIGMA, 1.0, 1.0)
        .unwrap()
        .solve(f, 0)
        .unwrap();
    let (r1, _) = round_wire_exact(a, 1e-2, f);
    let e = rel(r.r_ohm_per_m, 2.0 * r1);
    assert!(e > -1e-3 && e < 3e-3, "{e:e}");
}

/// Observed order and Richardson value of three levels h, h/2, h/4.
fn study(q: [f64; 3]) -> (f64, f64) {
    let p = ((q[0] - q[1]) / (q[1] - q[2])).log2();
    (p, q[2] + (q[2] - q[1]) / (2f64.powf(p) - 1.0))
}

#[test]
fn uniform_refinement_converges_at_second_order() {
    // Energy-type quantities (R' = 2P/I², L' = 4W/I²) converge as O(h²) for P1; the
    // Richardson value removes that term.
    let (h, b, f) = (0.01, 0.005, 4e3);
    let model = slot_conductor(h, b, SIGMA, 1.0, 1.0).unwrap();
    let runs: Vec<_> = (0..3).map(|k| model.solve(f, k).unwrap()).collect();
    let (r_ex, l_ex) = slot_exact(h, b, f);
    let r: Vec<f64> = runs.iter().map(|r| r.r_ohm_per_m).collect();
    let l: Vec<f64> = runs.iter().map(|r| r.l_h_per_m).collect();
    for (q, ex, name) in [(r, r_ex, "R"), (l, l_ex, "L")] {
        let (p, x) = study([q[0], q[1], q[2]]);
        assert!((p - 2.0).abs() < 0.2, "slot {name}: order {p}, {q:?}");
        assert!(
            rel(x, ex).abs() < 2e-4,
            "slot {name}: extrapolated {x} vs {ex}"
        );
    }

    // Round wire (curved boundaries re-sampled on the true circles), coarse start mesh.
    let (a, rb, f) = (1e-3, 1e-2, 1e5);
    let model = round_wire(a, rb, SIGMA, 1.0, 0.5).unwrap();
    let q: Vec<f64> = (0..3)
        .map(|k| model.solve(f, k).unwrap().r_ohm_per_m)
        .collect();
    let (p, x) = study([q[0], q[1], q[2]]);
    let (r_ex, _) = round_wire_exact(a, rb, f);
    assert!((p - 2.0).abs() < 0.2, "wire R: order {p}, {q:?}");
    assert!(
        rel(x, r_ex).abs() < 2e-4,
        "wire R: extrapolated {x} vs {r_ex}"
    );
}

#[test]
fn templates_reject_bad_input() {
    assert!(round_wire(1e-3, 1e-3, SIGMA, 1.0, 1.0).is_err());
    assert!(round_wire(1e-3, 1e-2, 0.0, 1.0, 1.0).is_err());
    assert!(round_wire(1e-3, 1e-2, SIGMA, 1.0, 0.0).is_err());
    assert!(tube(3e-3, 2e-3, 1e-2, SIGMA, 1.0, 1.0).is_err());
    assert!(slot_conductor(0.0, 5e-3, SIGMA, 1.0, 1.0).is_err());
    assert!(two_wire(1e-3, 2e-3, SIGMA, 1.0, 1.0).is_err());
    let m = round_wire(1e-3, 1e-2, SIGMA, 1.0, 1.0).unwrap();
    assert!(m.solve(-1.0, 0).is_err());
    assert!(m.solve(f64::NAN, 0).is_err());
    assert!(m.solve(1e3, 4).is_err());
}
