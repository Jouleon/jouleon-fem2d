//! Verification of the axisymmetric magnetostatic formulation (F2, r–z) against closed forms
//! that are computed here, independently of the solver:
//!
//! - Maxwell's mutual inductance of two coaxial filaments,
//!   M_f = μ0·√(r1·r2)·[(2/k − k)·K(k) − (2/k)·E(k)], k² = 4r1r2/((r1 + r2)² + Δz²)
//!   (Grover, *Inductance Calculations*, 1946, eq. 77; Smythe §7.10), with K and E from the
//!   arithmetic-geometric mean (Abramowitz & Stegun 17.6), averaged over finite sections with
//!   Gauss–Legendre quadrature (flux linkage of a stranded coil = area average);
//! - the self inductance of a thin loop of radius a with square b×b section,
//!   L = μ0·a·[ln(8a/g) − 2], g = 0.44705·b (Grover 1946, eq. 7, GMD of a square, table 5);
//!   the next term is O((b/a)²·ln(a/b)), ≈ 1e-3 relative at b/a = 0.02.

use jouleon_fem2d::templates::{coaxial_coils, CoaxialCoil};

const MU_0: f64 = 1.256_637_062_12e-6;

/// Complete elliptic integrals K(k), E(k) of modulus k (0 ≤ k < 1) by the AGM.
fn ellip_ke(k: f64) -> (f64, f64) {
    let (mut a, mut b) = (1.0, (1.0 - k * k).sqrt());
    let mut sum = 0.5 * k * k; // 2^(n−1)·c_n² for n = 0, c_0 = k
    let mut pow = 0.5;
    for _ in 0..40 {
        let c = 0.5 * (a - b);
        pow *= 2.0;
        sum += pow * c * c;
        let (an, bn) = (0.5 * (a + b), (a * b).sqrt());
        a = an;
        b = bn;
        if c.abs() < 1e-17 {
            break;
        }
    }
    let kk = std::f64::consts::PI / (2.0 * a);
    (kk, kk * (1.0 - sum))
}

/// Maxwell's mutual inductance of two coaxial filaments (radii r1, r2, distance dz in m), H.
fn filament_m(r1: f64, r2: f64, dz: f64) -> f64 {
    let k = (4.0 * r1 * r2 / ((r1 + r2).powi(2) + dz * dz)).sqrt();
    let (kk, ee) = ellip_ke(k);
    MU_0 * (r1 * r2).sqrt() * ((2.0 / k - k) * kk - 2.0 / k * ee)
}

/// n-point Gauss–Legendre nodes and weights on [−1, 1] (Newton on P_n).
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut dp = 0.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, x);
                for m in 2..=n {
                    let p2 = ((2 * m - 1) as f64 * x * p1 - (m - 1) as f64 * p0) / m as f64;
                    p0 = p1;
                    p1 = p2;
                }
                dp = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                let dx = p1 / dp;
                x -= dx;
                if dx.abs() < 1e-16 {
                    break;
                }
            }
            (x, 2.0 / ((1.0 - x * x) * dp * dp))
        })
        .collect()
}

/// N1·N2 × filament M averaged over both (disjoint) rectangular sections, H.
fn coil_m(c1: &CoaxialCoil, c2: &CoaxialCoil) -> f64 {
    let gl = gauss_legendre(8);
    let map = |lo: f64, hi: f64, x: f64| 0.5 * (lo + hi) + 0.5 * (hi - lo) * x;
    let mut s = 0.0;
    for &(xa, wa) in &gl {
        for &(xb, wb) in &gl {
            for &(xc, wc) in &gl {
                for &(xd, wd) in &gl {
                    let (r1, z1) = (map(c1.r_min, c1.r_max, xa), map(c1.z_min, c1.z_max, xb));
                    let (r2, z2) = (map(c2.r_min, c2.r_max, xc), map(c2.z_min, c2.z_max, xd));
                    s += wa * wb * wc * wd * filament_m(r1, r2, z2 - z1);
                }
            }
        }
    }
    c1.turns * c2.turns * s / 16.0
}

fn coil(r_min: f64, r_max: f64, z_min: f64, z_max: f64, turns: f64) -> CoaxialCoil {
    CoaxialCoil {
        r_min,
        r_max,
        z_min,
        z_max,
        turns,
    }
}

fn rel(a: f64, b: f64) -> f64 {
    (a / b - 1.0).abs()
}

#[test]
fn closed_forms_are_self_consistent() {
    // K(0) = E(0) = π/2; K(1/√2) = Γ(1/4)²/(4√π) = 1.854_074_677_301_372 (A&S 17.3).
    let (k0, e0) = ellip_ke(0.0);
    assert!((k0 - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
    assert!((e0 - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
    let (k, e) = ellip_ke(0.5f64.sqrt());
    assert!((k - 1.854_074_677_301_372).abs() < 1e-14);
    assert!((e - 1.350_643_881_047_675).abs() < 1e-14);
    // Far filaments: M → μ0·π·r1²·r2²/(2·dz³) (dipole–dipole), next term O((r/dz)²) ≈ 3e-5.
    let m = filament_m(0.01, 0.02, 4.0);
    assert!(rel(m, MU_0 * std::f64::consts::PI * 1e-4 * 4e-4 / (2.0 * 64.0)) < 1e-4);
}

#[test]
fn coaxial_coils_case_matches_maxwell() {
    // Input of tests/reference/field2d/coaxial-coils-m.
    let c1 = coil(0.010, 0.012, -0.001, 0.001, 10.0);
    let c2 = coil(0.014, 0.016, 0.004, 0.006, 5.0);
    let m_ref = coil_m(&c1, &c2);
    assert!(rel(m_ref, 7.183934254038098e-7) < 1e-9, "{m_ref}");
    let r = coaxial_coils(&[c1, c2], 1.0).unwrap().solve().unwrap();
    let l = &r.l_h;
    eprintln!(
        "M12 rel. error {:.2e}, {} triangles",
        l[0][1] / m_ref - 1.0,
        r.triangles
    );
    assert!(
        rel(l[0][1], m_ref) < 5e-3,
        "M12 = {} H, ref {m_ref} H",
        l[0][1]
    );
    assert_eq!(l[0][1], l[1][0]);
    for (i, w) in r.energy_j.iter().enumerate() {
        assert!(rel(2.0 * w, l[i][i]) < 1e-6);
    }
    // Positive definite.
    assert!(l[0][0] * l[1][1] > l[0][1] * l[0][1]);
}

#[test]
fn thin_filaments_match_maxwell() {
    // Small sections (0.8 mm squares at 20 mm and 25 mm, 5 mm apart) against the centre
    // filaments directly; the finite-section correction is O(b²/(12·d²)), checked here with
    // the Gauss–Legendre area average to be below 2e-3.
    let b = 0.8e-3;
    let c1 = coil(0.020 - b / 2.0, 0.020 + b / 2.0, -b / 2.0, b / 2.0, 1.0);
    let c2 = coil(
        0.025 - b / 2.0,
        0.025 + b / 2.0,
        0.005 - b / 2.0,
        0.005 + b / 2.0,
        1.0,
    );
    let m_f = filament_m(0.020, 0.025, 0.005);
    assert!(rel(coil_m(&c1, &c2), m_f) < 2e-3);
    let m = coaxial_coils(&[c1, c2], 1.0).unwrap().solve().unwrap().l_h[0][1];
    eprintln!("filaments: M rel. error {:.2e}", m / m_f - 1.0);
    assert!(rel(m, m_f) < 5e-3, "M = {m} H, filaments {m_f} H");
}

#[test]
fn thin_loop_self_inductance() {
    let (a, b) = (0.05, 1e-3);
    let c = coil(a - b / 2.0, a + b / 2.0, -b / 2.0, b / 2.0, 1.0);
    let l_ref = MU_0 * a * ((8.0 * a / (0.44705 * b)).ln() - 2.0);
    let l = coaxial_coils(&[c], 1.0).unwrap().solve().unwrap().l_h[0][0];
    eprintln!("thin loop: L rel. error {:.2e}", l / l_ref - 1.0);
    assert!(rel(l, l_ref) < 5e-3, "L = {l} H, ref {l_ref} H");
}

#[test]
fn mutual_inductance_converges_at_second_order() {
    let c1 = coil(0.010, 0.012, -0.001, 0.001, 10.0);
    let c2 = coil(0.014, 0.016, 0.004, 0.006, 5.0);
    let m_ref = coil_m(&c1, &c2);
    let model = coaxial_coils(&[c1, c2], 0.5).unwrap();
    let e: Vec<f64> = (0..2)
        .map(|n| rel(model.solve_refined(n).unwrap().l_h[0][1], m_ref))
        .collect();
    let order = (e[0] / e[1]).log2();
    eprintln!("errors {e:?}, order {order}");
    // P1 energy-norm error O(h) gives O(h²) for the inductance (a quadratic functional).
    assert!(order > 1.5, "observed order {order}, errors {e:?}");
}
