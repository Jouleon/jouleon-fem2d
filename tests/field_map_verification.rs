//! Verification of the field maps, the R_ac(f) sweep and the foil-winding and busbar
//! templates (P5-FEM-09) against closed forms:
//!
//! - round wire: triangle-mean |J| against the Bessel current density |J(r)|, and the loss
//!   density integral against the R_ac of the same solve;
//! - foil winding: F_R(f) against Dowell's formula for m = 1, 2, 4 layers, and the DC
//!   inductance of the 1-D field;
//! - `rac_sweep`: F_R → 1 for f → 0, and the round-wire R_ac/R_dc of the Bessel solution;
//! - busbar: DC resistance and the DC inductance from Grover's geometric mean distance of a
//!   rectangle, second-order convergence of R_ac under uniform refinement;
//! - static maps: |B| of a coax (Ampère), |E| of a coax capacitor, |J| of a straight bar.
//!
//! Expected values are computed here from the closed forms (own Bessel series), never from the
//! code under test. Phasors are peak values; P = ½·|I|²·R.

use std::f64::consts::PI;

use jouleon_fem2d::constants::{EPSILON_0, MU_0};
use jouleon_fem2d::eddy::{eddy_field_map, solve_eddy_current, EddyCurrentProblem};
use jouleon_fem2d::fe::TRI_QUAD_DEG4;
use jouleon_fem2d::templates::{
    bar, busbar, coax_capacitance, coax_inductance, foil_winding, rac_sweep, round_wire,
};
use jouleon_fem2d::{FieldMap, FieldQuantity, Point2};
use num_complex::Complex64;

const SIGMA: f64 = 5.8e7;

fn delta(f: f64) -> f64 {
    (2.0 / (2.0 * PI * f * MU_0 * SIGMA)).sqrt()
}

/// Frequency in Hz at which the copper skin depth is `d` (m): f = 1/(π·μ0·σ·δ²).
fn freq_for_delta(d: f64) -> f64 {
    1.0 / (PI * MU_0 * SIGMA * d * d)
}

/// J_n(z) for complex z by the power series (Abramowitz & Stegun 9.1.10), |z| ≤ 20 here.
fn bessel_j(n: u32, z: Complex64) -> Complex64 {
    let h = z / 2.0;
    let mut term = h.powu(n) / (1..=n).map(f64::from).product::<f64>();
    let mut sum = term;
    for k in 1..300u32 {
        term *= -h * h / (f64::from(k) * f64::from(k + n));
        sum += term;
        if term.norm() < 1e-18 * sum.norm() {
            break;
        }
    }
    sum
}

/// Current density of a round wire of radius a with total current I = 1 A (peak):
/// J(r) = k·J0(k·r)/(2π·a·J1(k·a)), k = (1 − j)/δ (Lammeraner & Štafl ch. 4).
fn wire_j(a: f64, f: f64, r: f64) -> Complex64 {
    let k = Complex64::new(1.0, -1.0) / delta(f);
    k * bessel_j(0, k * r) / (2.0 * PI * a * bessel_j(1, k * a))
}

/// R'_ac of the round wire: Re of k·J0(ka)/(2π·a·σ·J1(ka)).
fn wire_r(a: f64, f: f64) -> f64 {
    let k = Complex64::new(1.0, -1.0) / delta(f);
    (k * bessel_j(0, k * a) / (2.0 * PI * a * SIGMA * bessel_j(1, k * a))).re
}

/// Dowell's resistance factor of m layers, Δ = d/δ, porosity 1 (Dowell 1966).
fn dowell(m: usize, x: f64) -> f64 {
    let m = m as f64;
    let s1 = ((2.0 * x).sinh() + (2.0 * x).sin()) / ((2.0 * x).cosh() - (2.0 * x).cos());
    let s2 = (x.sinh() - x.sin()) / (x.cosh() + x.cos());
    x * (s1 + 2.0 * (m * m - 1.0) / 3.0 * s2)
}

/// ln of the geometric mean distance of a b × c rectangle from itself (Grover 1946, ch. 3).
fn ln_gmd_rectangle(b: f64, c: f64) -> f64 {
    let (p, q) = (b / c, c / b);
    0.5 * (b * b + c * c).ln()
        - p * p / 6.0 * 0.5 * (1.0 + q * q).ln()
        - q * q / 6.0 * 0.5 * (1.0 + p * p).ln()
        + 2.0 / 3.0 * p * q.atan()
        + 2.0 / 3.0 * q * p.atan()
        - 25.0 / 12.0
}

fn rel(a: f64, b: f64) -> f64 {
    a / b - 1.0
}

/// Triangle mean of `g` over triangle `t` of `map` by the degree-4 rule.
fn tri_mean(map: &FieldMap, t: usize, g: impl Fn(Point2) -> f64) -> f64 {
    let p = map.triangles[t].map(|i| map.nodes[i as usize]);
    TRI_QUAD_DEG4
        .iter()
        .map(|(l, w)| {
            let q = Point2::new(
                l[0] * p[0].x + l[1] * p[1].x + l[2] * p[2].x,
                l[0] * p[0].y + l[1] * p[1].y + l[2] * p[2].y,
            );
            w * g(q)
        })
        .sum()
}

#[test]
fn closed_forms_hand_values() {
    // GMD of a square = 0.44705·a, of a thin strip → 0.22313·w (e^{−3/2}), Grover table 1.
    assert!((ln_gmd_rectangle(1.0, 1.0).exp() - 0.447_05).abs() < 1e-5);
    assert!((ln_gmd_rectangle(1.0, 1e-4).exp() - (-1.5f64).exp()).abs() < 1e-4);
    // Dowell m = 1 is Field's factor; at Δ = 1: (sinh 2 + sin 2)/(cosh 2 − cos 2)
    // = (3.626860 + 0.909297)/(3.762196 + 0.416147) = 1.085636.
    assert!((dowell(1, 1.0) - 1.085_636).abs() < 1e-6);
    // Low-frequency limit F_R → 1 + (5m² − 1)/45·Δ⁴ (Dowell series): m = 4, Δ = 0.1.
    assert!((dowell(4, 0.1) - (1.0 + 79.0 / 45.0 * 1e-4)).abs() < 1e-6);
    // Round-wire DC limit: J → 1/(πa²).
    assert!((wire_j(1e-3, 1.0, 0.5e-3).norm() * PI * 1e-6 - 1.0).abs() < 1e-6);
}

#[test]
fn round_wire_current_density_matches_bessel() {
    let (a, b) = (1e-3, 1e-2);
    let model = round_wire(a, b, SIGMA, 1.0, 1.0).unwrap();
    for x in [2.0, 5.0, 10.0] {
        let f = freq_for_delta(a / x);
        let mesh = model.mesh(f, 0).unwrap();
        let d = model.discretize(f).unwrap();
        let problem = EddyCurrentProblem {
            mesh: &mesh,
            mu_r: &d.mu_r,
            sigma: &d.sigma,
            conductors: &d.conductors,
            dirichlet: &d.dirichlet,
            frequency: f,
        };
        let s = solve_eddy_current(&problem).unwrap();
        let j = eddy_field_map(&problem, &s, FieldQuantity::CurrentDensity, 1.0, 0).unwrap();
        let p = eddy_field_map(&problem, &s, FieldQuantity::LossDensity, 1.0, 0).unwrap();
        // ∫ p dA = ½·|I|²·R' of the same solve (exact discrete identity).
        let e_int = rel(p.integral(), 0.5 * s.r_ohm_per_m);
        let j_surf = wire_j(a, f, a).norm();
        let mut worst = 0.0f64;
        for t in 0..j.triangles.len() {
            let ex = tri_mean(&j, t, |q| {
                let r = q.x.hypot(q.y);
                if r <= a {
                    wire_j(a, f, r).norm()
                } else {
                    0.0
                }
            });
            worst = worst.max((j.values[t] - ex).abs() / j_surf);
        }
        eprintln!(
            "a/δ = {x}: max |ΔJ|/|J(a)| = {worst:.3e}, ∫p rel {e_int:.1e}, R rel {:.2e}, {} tri",
            rel(s.r_ohm_per_m, wire_r(a, f)),
            j.triangles.len()
        );
        assert!(e_int.abs() < 1e-9, "a/δ = {x}: ∫p rel {e_int:e}");
        assert!(worst < 0.02, "a/δ = {x}: max |ΔJ|/|J(a)| = {worst:e}");
        assert_eq!(j.unit, "A/m^2");
        // Triangle means lie below the surface value (|J| decays inwards).
        assert!(j.min >= 0.0 && j.max <= 1.02 * j_surf);
    }
}

#[test]
fn rac_sweep_dc_limit_and_round_wire() {
    let (a, b) = (1e-3, 1e-2);
    let model = round_wire(a, b, SIGMA, 1.0, 1.0).unwrap();
    let f_hi = freq_for_delta(a / 4.0);
    let pts = rac_sweep(&model, &[0.0, 1e-3, 1.0, f_hi], 0).unwrap();
    assert_eq!(pts[0].f_r, 1.0);
    for p in &pts[1..3] {
        // Same mesh as at DC; physical correction (a/δ)⁴/48 < 1e-8 at 1 Hz.
        assert!((p.f_r - 1.0).abs() < 1e-3, "f {}: F_R {}", p.f_hz, p.f_r);
    }
    let r_dc = 1.0 / (SIGMA * PI * a * a);
    let e = rel(pts[3].f_r, wire_r(a, f_hi) / r_dc);
    eprintln!("round wire a/δ = 4: F_R rel {e:.2e}");
    assert!(e.abs() < 3e-3, "F_R rel {e:e}");
    assert!(rac_sweep(&model, &[], 0).is_err());
    assert!(rac_sweep(&model, &[-1.0], 0).is_err());
}

#[test]
fn foil_winding_matches_dowell() {
    // Dowell's 1-D assumption holds by construction: each foil spans the full window height b
    // (porosity 1, window fully filled), the core is ideal (μ → ∞: tangential H = 0 on the
    // bottom and both sides), so H is parallel to the foils and depends only on y.
    let (d, g, b) = (0.2e-3, 0.05e-3, 1e-3);
    for m in [1usize, 2, 4] {
        let model = foil_winding(m, d, g, b, SIGMA, 1.0, 1.0).unwrap();
        let x: Vec<f64> = vec![0.5, 1.0, 2.0, 4.0];
        let freqs: Vec<f64> = x.iter().map(|&x| freq_for_delta(d / x)).collect();
        let pts = rac_sweep(&model, &freqs, 0).unwrap();
        for (p, &x) in pts.iter().zip(&x) {
            let e = rel(p.f_r, dowell(m, x));
            eprintln!(
                "m = {m}, Δ = {x}: F_R {} vs {} rel {e:.2e}",
                p.f_r,
                dowell(m, x)
            );
            assert!(e.abs() < 0.03, "m = {m}, Δ = {x}: F_R {} rel {e:e}", p.f_r);
        }
    }
}

#[test]
fn foil_winding_dc_values() {
    // R'_dc = m/(σ·d·b); L'_dc = μ0/b·[d·Σ((k−1)² + (k−1) + 1/3) + g·Σ_{k<m} k²] (1-D field).
    let (d, g, b) = (0.2e-3, 0.05e-3, 1e-3);
    for m in [1usize, 3] {
        let r = foil_winding(m, d, g, b, SIGMA, 1.0, 1.0)
            .unwrap()
            .solve(0.0, 0)
            .unwrap();
        let mf = m as f64;
        let r_ex = mf / (SIGMA * d * b);
        let sum_l: f64 = (1..=m)
            .map(|k| {
                let k1 = (k - 1) as f64;
                k1 * k1 + k1 + 1.0 / 3.0
            })
            .sum();
        let sum_g: f64 = (1..m).map(|k| (k * k) as f64).sum();
        let l_ex = MU_0 / b * (d * sum_l + g * sum_g);
        eprintln!(
            "foil m = {m} DC: R rel {:.1e}, L rel {:.1e}",
            rel(r.r_ohm_per_m, r_ex),
            rel(r.l_h_per_m, l_ex)
        );
        assert!(rel(r.r_ohm_per_m, r_ex).abs() < 1e-9);
        // P1 error of the quadratic A(y) at h = d/8 (observed −3.3e-3 for m = 1); the F2
        // tolerance of the default mesh is 0.5 % (fem2d.md), convergence is checked below.
        assert!(rel(r.l_h_per_m, l_ex).abs() < 5e-3);
    }
    // Second order: the error drops by about 4 per uniform refinement and the Richardson
    // value (order 2) is within 1e-4 of the closed form.
    let model = foil_winding(1, d, 0.0, b, SIGMA, 1.0, 1.0).unwrap();
    let l_ex = MU_0 * d / (3.0 * b);
    let e: Vec<f64> = (0..2)
        .map(|k| rel(model.solve(0.0, k).unwrap().l_h_per_m, l_ex))
        .collect();
    let ratio = e[0] / e[1];
    let extrapolated = e[1] + (e[1] - e[0]) / 3.0;
    eprintln!("foil DC L: errors {e:?}, ratio {ratio:.2}, extrapolated {extrapolated:.1e}");
    assert!((3.5..4.5).contains(&ratio), "{e:?}");
    assert!(extrapolated.abs() < 1e-4, "{extrapolated:e}");
}

#[test]
fn busbar_dc_closed_forms_and_convergence() {
    let (w, t, rr) = (10e-3, 2e-3, 50e-3);
    let model = busbar(w, t, rr, SIGMA, 1.0, 1.0).unwrap();
    let dc = model.solve(0.0, 0).unwrap();
    let r_ex = 1.0 / (SIGMA * w * t);
    // Quadrupole correction of the circular return ~ M2²/R⁴/ln(R/g) ≈ 1e-6 relative.
    let l_ex = MU_0 / (2.0 * PI) * (rr.ln() - ln_gmd_rectangle(w, t));
    eprintln!(
        "busbar DC: R rel {:.1e}, L rel {:.1e}, {} tri",
        rel(dc.r_ohm_per_m, r_ex),
        rel(dc.l_h_per_m, l_ex),
        dc.triangles
    );
    assert!(rel(dc.r_ohm_per_m, r_ex).abs() < 1e-9);
    // F2 tolerance of the default mesh, 0.5 % (fem2d.md; observed −2.0e-3).
    assert!(rel(dc.l_h_per_m, l_ex).abs() < 5e-3);
    // Second-order convergence to Grover's value (coarse start mesh, levels 0 and 1).
    let coarse = busbar(w, t, rr, SIGMA, 1.0, 0.5).unwrap();
    let e: Vec<f64> = (0..2)
        .map(|k| rel(coarse.solve(0.0, k).unwrap().l_h_per_m, l_ex))
        .collect();
    let ratio = e[0] / e[1];
    let extrapolated = e[1] + (e[1] - e[0]) / 3.0;
    eprintln!("busbar DC L: errors {e:?}, ratio {ratio:.2}, extrapolated {extrapolated:.1e}");
    assert!((3.5..4.5).contains(&ratio), "{e:?}");
    assert!(extrapolated.abs() < 2e-4, "{extrapolated:e}");

    // AC (t/δ = 4): no closed form for R_ac of a rectangle. Mesh independence instead:
    // nested uniform refinement of a coarse start mesh (fineness 0.25), compared with the
    // independently graded default mesh (fineness 1). The skin layer and the corner regions
    // contribute discretisation errors of opposite sign, so at these levels the observed
    // order is pre-asymptotic (1.68 observed; 1.80 from fineness 0.5); the band 1.5 … 2.5
    // checks the a-priori order 2 without requiring the asymptotic regime. The default mesh
    // must be within 0.3 % of the Richardson value (order 2) of the study (observed 1.2e-3;
    // the fineness-0.5 study extrapolates to within 1.6e-4 of the same value).
    let f = freq_for_delta(t / 4.0);
    let study = busbar(w, t, rr, SIGMA, 1.0, 0.25).unwrap();
    let q: Vec<f64> = (0..3)
        .map(|k| study.solve(f, k).unwrap().r_ohm_per_m)
        .collect();
    let p = ((q[0] - q[1]) / (q[1] - q[2])).log2();
    let extrapolated = q[2] + (q[2] - q[1]) / 3.0;
    let r_default = model.solve(f, 0).unwrap().r_ohm_per_m;
    let e_d = rel(r_default, extrapolated);
    eprintln!(
        "busbar AC t/δ = 4: F_R {:?}, order {p:.3}, default mesh rel {e_d:.1e}",
        q.iter().map(|x| x / r_ex).collect::<Vec<_>>()
    );
    assert!((1.5..2.5).contains(&p), "order {p}, {q:?}");
    assert!(e_d.abs() < 3e-3, "{r_default} vs {extrapolated}");
    // Plausibility bound: an infinitely wide strip of the same thickness (1-D field, equal
    // current on both faces) has F_R = ξ·(sinh 2ξ + sin 2ξ)/(cosh 2ξ − cos 2ξ), ξ = t/(2δ) = 2:
    // 1.898. The finite bar adds current crowding at its edges, so its F_R is larger.
    let x = t / (2.0 * delta(f));
    let f_r_strip = x * ((2.0 * x).sinh() + (2.0 * x).sin()) / ((2.0 * x).cosh() - (2.0 * x).cos());
    let f_r = extrapolated / r_ex;
    eprintln!("busbar F_R {f_r:.4}, wide strip {f_r_strip:.4}");
    assert!(f_r > f_r_strip, "{f_r} vs {f_r_strip}");
}

#[test]
fn static_field_maps_match_closed_forms() {
    // Coax at DC, I = 10 A: |B| = μ0·I·r/(2πa²) (r < a), μ0·I/(2πr) (a < r < b), and in the
    // return conductor μ0·I/(2πr)·(c² − r²)/(c² − b²).
    let (a, b, c, i) = (1e-3, 3e-3, 3.5e-3, 10.0);
    // Coarse start mesh (fineness 0.5) so that two refinements stay cheap in debug builds.
    let model = coax_inductance(a, b, c, SIGMA, 1.0, 0.5).unwrap();
    let b_ex = |p: Point2| {
        let r = p.x.hypot(p.y);
        let k = MU_0 * i / (2.0 * PI);
        if r < a {
            k * r / (a * a)
        } else if r < b {
            k / r
        } else {
            k / r * (c * c - r * r) / (c * c - b * b)
        }
    };
    let mut errs = Vec::new();
    for k in 0..2 {
        let map = model
            .field_map(k, &[i], FieldQuantity::FluxDensity, None)
            .unwrap();
        errs.push(l2_rel(&map, &b_ex));
    }
    eprintln!("coax |B| L2 rel errors {errs:?}");
    // P1 gradients: O(h) in L2.
    assert!(errs[0] < 0.02, "{errs:?}");
    assert!(errs[0] / errs[1] > 1.8, "{errs:?}");

    // Coax capacitor, V = 5 V: |E| = V/(r·ln(b/a)) in a < r < b, 0 in the conductors.
    let (ra, rb, v) = (1e-3, 3.3e-3, 5.0);
    let cap = coax_capacitance(ra, rb, 2.1, 1.0).unwrap();
    let e_ex = |p: Point2| {
        let r = p.x.hypot(p.y);
        if r > ra && r < rb {
            v / (r * (rb / ra).ln())
        } else {
            0.0
        }
    };
    let map = cap
        .field_map(0, &[v], FieldQuantity::ElectricField, None)
        .unwrap();
    let e = l2_rel(&map, &e_ex);
    let e1 = l2_rel(
        &cap.field_map(1, &[v], FieldQuantity::ElectricField, None)
            .unwrap(),
        &e_ex,
    );
    eprintln!("coax |E| L2 rel errors {e:.2e}, {e1:.2e}");
    // P1 gradient error O(h) at h = (b − a)/16: observed 1.5 %, halved by one refinement.
    assert!(e < 0.02, "{e}");
    assert!(e / e1 > 1.8, "{e} {e1}");
    // Charge on the inner conductor from the field: Q' = ε·|E|·2πr = C'·V at any r.
    let c_ex = 2.0 * PI * EPSILON_0 * 2.1 / (rb / ra).ln();
    assert!(
        rel(
            c_ex * v,
            2.0 * PI * EPSILON_0 * 2.1 * e_ex(Point2::new(2e-3, 0.0)) * 2e-3
        )
        .abs()
            < 1e-12
    );

    // Bar 0.1 m × 0.01 m × 2 mm at 1 V: |J| = σ·V/l exactly (linear potential), ∫p = V²/R.
    let m = bar(0.1, 0.01, 0.002, SIGMA, 1.0).unwrap();
    let j = m
        .field_map(1, 1.0, FieldQuantity::CurrentDensity, None)
        .unwrap();
    assert!(j.values.iter().all(|&x| rel(x, SIGMA / 0.1).abs() < 1e-9));
    let p = m
        .field_map(1, 1.0, FieldQuantity::LossDensity, None)
        .unwrap();
    // ∫p dA·thickness = V²/R = σ·w·t/l.
    assert!(rel(p.integral() * 0.002, SIGMA * 0.01 * 0.002 / 0.1).abs() < 1e-9);
    // Decimation back to the template mesh keeps the uniform value.
    let dec = m
        .field_map(
            2,
            1.0,
            FieldQuantity::CurrentDensity,
            Some(j.triangles.len() / 4),
        )
        .unwrap();
    assert_eq!(dec.refinement_levels, 0);
    assert!(dec.values.iter().all(|&x| rel(x, SIGMA / 0.1).abs() < 1e-9));
}

/// Relative L2 error ‖v − g‖/‖g‖ of the triangle values against the triangle means of `g`.
fn l2_rel(map: &FieldMap, g: &impl Fn(Point2) -> f64) -> f64 {
    let (mut num, mut den) = (0.0, 0.0);
    for t in 0..map.triangles.len() {
        let a = map.triangle_area(t);
        let ex = tri_mean(map, t, g);
        num += a * (map.values[t] - ex).powi(2);
        den += a * ex * ex;
    }
    (num / den).sqrt()
}

#[test]
fn eddy_field_map_decimation_keeps_the_loss() {
    // Field of the refinement-1 solve shown on the template mesh: the total loss is kept up
    // to the area difference of the curved boundary triangles (chord sag). The children of
    // the N = 128 wire-surface triangles cover the 2N-gon, the parents only the N-gon:
    // ΔA = A_2N − A_N ≈ π³a²/(2N²). Nearly all of it lies in the skin layer at the surface,
    // where p ≈ p(a), and P' ≈ p(a)·2πa·δ/2 (|J|² decays like e^{−2s/δ}), so
    // ΔP'/P' ≈ π²·a/(2N²·δ) = 1.44e-3 at a/δ = 4.79 (observed −1.24e-3). Tolerance 2.5e-3.
    let model = round_wire(1e-3, 1e-2, SIGMA, 1.0, 0.5).unwrap();
    let f = 1e5;
    let fine = model
        .field_map(f, 1, FieldQuantity::LossDensity, 2.0, None)
        .unwrap();
    let r = model.solve(f, 1).unwrap();
    // |I| = 2 A peak: ∫p = ½·4·R'.
    assert!(rel(fine.integral(), 2.0 * r.r_ohm_per_m).abs() < 1e-9);
    let coarse = model
        .field_map(
            f,
            1,
            FieldQuantity::LossDensity,
            2.0,
            Some(fine.triangles.len() / 2),
        )
        .unwrap();
    assert_eq!(coarse.triangles.len() * 4, fine.triangles.len());
    // The parent value is the area-weighted mean of its four children: exact against the
    // children's area. The straight parent triangle misses the chord sag of the circle where
    // the children's midpoint lies on it, so its integral differs slightly.
    for p in 0..coarse.triangles.len() {
        let area: f64 = (0..4).map(|k| fine.triangle_area(4 * p + k)).sum();
        let int: f64 = (0..4)
            .map(|k| fine.triangle_area(4 * p + k) * fine.values[4 * p + k])
            .sum();
        assert!((coarse.values[p] * area - int).abs() <= 1e-12 * int.abs().max(1e-300));
    }
    let e = rel(coarse.integral(), fine.integral());
    eprintln!("decimated loss integral rel {e:.2e}");
    assert!(e.abs() < 2.5e-3, "{e:e}");
    assert!(model
        .field_map(f, 0, FieldQuantity::MagneticFlux, 1.0, None)
        .is_err());
}

#[test]
fn new_templates_reject_bad_input() {
    assert!(foil_winding(0, 1e-4, 0.0, 1e-3, SIGMA, 1.0, 1.0).is_err());
    assert!(foil_winding(2, 0.0, 0.0, 1e-3, SIGMA, 1.0, 1.0).is_err());
    assert!(foil_winding(2, 1e-4, -1e-5, 1e-3, SIGMA, 1.0, 1.0).is_err());
    assert!(busbar(10e-3, 2e-3, 5e-3, SIGMA, 1.0, 1.0).is_err());
    assert!(busbar(0.0, 2e-3, 5e-2, SIGMA, 1.0, 1.0).is_err());
    // Field maps: wrong number of voltages or currents, a quantity of another formulation.
    let cap = coax_capacitance(1e-3, 3.3e-3, 2.1, 0.25).unwrap();
    assert!(cap
        .field_map(0, &[], FieldQuantity::ElectricField, None)
        .is_err());
    assert!(cap
        .field_map(0, &[1.0], FieldQuantity::FluxDensity, None)
        .is_err());
    let ind = coax_inductance(1e-3, 3e-3, 3.5e-3, SIGMA, 1.0, 0.25).unwrap();
    assert!(ind
        .field_map(0, &[1.0, 2.0], FieldQuantity::FluxDensity, None)
        .is_err());
    assert!(ind
        .field_map(0, &[f64::NAN], FieldQuantity::FluxDensity, None)
        .is_err());
    let b = bar(0.1, 0.01, 0.002, SIGMA, 1.0).unwrap();
    assert!(b
        .field_map(0, f64::INFINITY, FieldQuantity::Potential, None)
        .is_err());
    assert!(b
        .field_map(0, 1.0, FieldQuantity::FluxDensity, None)
        .is_err());
    // Touching foils (gap 0) are allowed: R'_dc = m/(σ·d·b) still.
    let r = foil_winding(2, 1e-4, 0.0, 1e-3, SIGMA, 1.0, 1.0)
        .unwrap()
        .solve(0.0, 0)
        .unwrap();
    assert!(rel(r.r_ohm_per_m, 2.0 / (SIGMA * 1e-4 * 1e-3)).abs() < 1e-9);
}
