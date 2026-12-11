//! Verification of the field probe ([`jouleon_fem2d::probe`]) against closed forms: B inside
//! and outside a round wire at DC and with skin effect (Bessel functions), E and φ in a
//! coaxial line, E in a two-layer plate capacitor, the convergence under uniform refinement
//! and the gain over the element gradient.
//!
//! The expected values are computed here from the closed forms (own complex Bessel series),
//! never from the code under test. Phasors are peak values (e^{jωt}, phase relative to the
//! conductor current).

use std::f64::consts::PI;

use jouleon_fem2d::constants::MU_0;
use jouleon_fem2d::templates::{coax_capacitance, parallel_plate, round_wire};
use jouleon_fem2d::Point2;
use num_complex::Complex64;

const SIGMA: f64 = 5.8e7;

/// J_n(z) for complex z by the power series Σ (−1)^k (z/2)^(2k+n)/(k!·(k+n)!)
/// (Abramowitz & Stegun 9.1.10); converges for every z, used here for |z| ≤ 30 (a/δ = 20), where
/// cancellation still leaves more than ten digits.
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

/// Azimuthal flux density B̂_φ(r) in T of a round wire of radius `a` (m) carrying the peak
/// current `i` (A) at the frequency `f` (Hz): inside μ0·I/(2π·a)·J1(k·r)/J1(k·a) with
/// k = (1 − j)/δ (Lammeraner & Štafl, *Eddy Currents*, 1964, ch. 4), at DC μ0·I·r/(2π·a²);
/// outside μ0·I/(2π·r) at every frequency (Ampère's law).
fn b_phi(a: f64, r: f64, f: f64, i: f64) -> Complex64 {
    if r >= a {
        return Complex64::new(MU_0 * i / (2.0 * PI * r), 0.0);
    }
    if f == 0.0 {
        return Complex64::new(MU_0 * i * r / (2.0 * PI * a * a), 0.0);
    }
    let delta = (2.0 / (2.0 * PI * f * MU_0 * SIGMA)).sqrt();
    let k = Complex64::new(1.0, -1.0) / delta;
    MU_0 * i / (2.0 * PI * a) * bessel_j(1, k * r) / bessel_j(1, k * a)
}

/// Error statistics of the probed field over a set of points (relative, dimensionless).
#[derive(Debug, Clone, Copy)]
struct Stats {
    /// Largest error.
    max: f64,
    /// Root mean square error.
    rms: f64,
}

/// Radius of the test wire in m, radius of its coaxial return in m, peak current in A.
const WIRE: (f64, f64, f64) = (3e-3, 30e-3, 2.5);

/// Errors of the probed B̂ against the closed form for the round wire [`WIRE`] at the polar
/// points `polar` (r in m, angle in rad), one per point. The error is the length of the
/// complex vector difference (or the difference of the magnitudes, whichever is larger),
/// outside the wire relative to the local |B̂_φ|, inside relative to the surface value
/// μ0·I/(2π·a) (with skin effect the field deep inside is exponentially small, an error
/// relative to it says nothing about the probe).
fn round_wire_point_errors(f: f64, refinement: u32, polar: &[(f64, f64)]) -> Vec<f64> {
    let (a, b, i) = WIRE;
    let model = round_wire(a, b, SIGMA, 1.0, 1.0).unwrap();
    let points: Vec<Point2> = polar
        .iter()
        .map(|&(r, phi)| Point2::new(r * phi.cos(), r * phi.sin()))
        .collect();
    let (_, probes) = model.solve_with_probe(f, refinement, i, &points).unwrap();
    let surface = b_phi(a, a, f, i).norm();
    probes
        .iter()
        .zip(polar)
        .map(|(p, &(r, phi))| {
            let exact = b_phi(a, r, f, i);
            // B = B_φ·e_φ, e_φ = (−sin, cos).
            let ex = (p.b_t[0] + exact * phi.sin()).norm();
            let ey = (p.b_t[1] - exact * phi.cos()).norm();
            let scale = if r < a { surface } else { exact.norm() };
            ex.hypot(ey).max((p.b_abs_t - exact.norm()).abs()) / scale
        })
        .collect()
}

fn stats(errors: impl Iterator<Item = f64>) -> Stats {
    let (mut max, mut sum, mut n) = (0.0f64, 0.0f64, 0u32);
    for e in errors {
        max = max.max(e);
        sum += e * e;
        n += 1;
    }
    assert!(n > 0);
    Stats {
        max,
        rms: (sum / f64::from(n)).sqrt(),
    }
}

/// Errors of [`round_wire_point_errors`] at 400 points on a spiral from r = 0.3 mm to
/// 28.5 mm (124 inside the wire, 276 outside): (inside, outside).
fn round_wire_errors(f: f64, refinement: u32) -> (Stats, Stats) {
    let a = WIRE.0;
    let spiral: Vec<(f64, f64)> = (0..400)
        .map(|k| {
            let s = (f64::from(k) + 0.5) / 400.0;
            (0.3e-3 + 28.2e-3 * s * s, 0.37 * f64::from(k))
        })
        .collect();
    let errors = round_wire_point_errors(f, refinement, &spiral);
    let of = |inside: bool| {
        stats(
            errors
                .iter()
                .zip(&spiral)
                .filter(|(_, &(r, _))| (r < a) == inside)
                .map(|(&e, _)| e),
        )
    };
    assert_eq!(spiral.iter().filter(|&&(r, _)| r < a).count(), 124);
    (of(true), of(false))
}

#[test]
fn bessel_series_hand_values() {
    // J1(1) = 0.4400505857, J1(2) = 0.5767248078 (Abramowitz & Stegun, table 9.1).
    assert!((bessel_j(1, Complex64::new(1.0, 0.0)).re - 0.440_050_585_7).abs() < 1e-10);
    assert!((bessel_j(1, Complex64::new(2.0, 0.0)).re - 0.576_724_807_8).abs() < 1e-10);
}

/// Outside the wire, where a field sensor sits, B = μ0·I/(2π·r) at every frequency
/// (Ampère's law). Default mesh: 0.3 % RMS over the points, 1.5 % at the worst point (next
/// to the wire surface and to the return boundary); 0.5 % everywhere after one uniform
/// refinement.
#[test]
fn round_wire_field_outside_is_amperes_law() {
    for f in [0.0, 1e3, 20e3] {
        let (_, outside) = round_wire_errors(f, 0);
        assert!(
            outside.rms < 3e-3 && outside.max < 1.5e-2,
            "f = {f} Hz: {outside:?}"
        );
        let (_, outside) = round_wire_errors(f, 1);
        assert!(outside.max < 5e-3, "f = {f} Hz, refined: {outside:?}");
    }
}

/// Inside the wire B rises linearly at DC and follows J1(k·r)/J1(k·a) in magnitude and phase
/// with skin effect (1 kHz: a/δ = 1.4, 20 kHz: a/δ = 6.4).
///
/// Tolerances at the worst point, relative to the surface field: 2 % at the default mesh up
/// to a/δ = 1.4 and 4 % at a/δ = 6.4, where the field changes by e over δ = 0.47 mm, i.e.
/// over a few elements of the default mesh; 1 % after one uniform refinement. A point value
/// of a gradient is less accurate than the integrals R' and L' of the same solve (1 %,
/// eddy_verification.rs).
#[test]
fn round_wire_field_inside_follows_the_bessel_solution() {
    for (f, tol) in [(0.0, 0.02), (1e3, 0.02), (20e3, 0.04)] {
        let (inside, _) = round_wire_errors(f, 0);
        assert!(inside.max < tol, "f = {f} Hz: {inside:?}");
        let (inside, _) = round_wire_errors(f, 1);
        assert!(inside.max < 0.01, "f = {f} Hz, refined: {inside:?}");
    }
}

/// The skin layer, sampled densely: 720 points within six skin depths below the surface, at
/// a/δ = 10 (50 kHz) and a/δ = 20 (200 kHz). The spiral of the tests above has too few
/// points there to find the worst one. The field falls by e over one δ, i.e. over a few
/// elements, so the point values are the least accurate here: below 6 % of the surface field
/// at the default mesh (measured 5.0 %), below 2 % after one uniform refinement (measured
/// 1.4 %).
#[test]
fn round_wire_field_in_the_skin_layer() {
    let a = WIRE.0;
    for f in [50e3, 200e3] {
        let delta = (2.0 / (2.0 * PI * f * MU_0 * SIGMA)).sqrt();
        let layer: Vec<(f64, f64)> = (0..720)
            .map(|k| {
                let depth = 6.0 * delta * (f64::from(k % 24) + 0.5) / 24.0;
                (a - depth, 0.013 + 2.0 * PI * f64::from(k) / 720.0)
            })
            .collect();
        let e0 = stats(round_wire_point_errors(f, 0, &layer).into_iter());
        assert!(e0.max < 0.06, "f = {f} Hz: {e0:?}");
        let e1 = stats(round_wire_point_errors(f, 1, &layer).into_iter());
        assert!(e1.max < 0.02, "f = {f} Hz, refined: {e1:?}");
    }
}

/// Convergence under uniform refinement (h halves per level). Outside the wire the RMS error
/// falls by more than 3 per level (second order would be 4, the element gradient gives 2).
/// Inside, where the template mesh is graded in rings and the nodal error is less smooth,
/// the order lies between 1 and 2: more than a factor 5 over two levels.
#[test]
fn round_wire_field_converges_under_refinement() {
    for f in [0.0, 20e3] {
        let (in0, out0) = round_wire_errors(f, 0);
        let (_, out1) = round_wire_errors(f, 1);
        let (in2, _) = round_wire_errors(f, 2);
        assert!(
            out1.rms < out0.rms / 3.0,
            "f = {f} Hz outside: {out0:?} -> {out1:?}"
        );
        assert!(
            in2.rms < in0.rms / 5.0,
            "f = {f} Hz inside: {in0:?} -> {in2:?}"
        );
    }
}

/// Coaxial line with the inner conductor at V: E_r = V/(r·ln(b/a)), φ = V·ln(b/r)/ln(b/a);
/// E = 0 and φ = V inside the inner conductor. Sampled densely, 60 radii across the gap
/// times 48 directions, because the worst point depends on where it lies in its triangle.
///
/// Tolerances at the worst point of the default mesh (16 elements across the gap, h about a
/// quarter of the inner radius):
/// - E within 2.5 % of the local field next to the inner conductor (r < 1.5·a), where the
///   curvature of φ limits the quadratic fit, and within 1.5 % further out (measured 2.0 %
///   and 1.2 %); 1 % everywhere after one uniform refinement (measured 0.75 %).
/// - φ within 0.5 % of V. This is the P1 interpolation error of the potential,
///   h²/8·|φ''| with φ'' = V/(r²·ln(b/a)): 0.4 % of V at r = 1.4·a for h = 0.28 mm
///   (measured 0.34 %). It falls by 4 per refinement (asserted: more than 3).
#[test]
fn coax_field_and_potential() {
    let (a, b, v) = (1e-3, 5e-3, 12.0);
    let model = coax_capacitance(a, b, 2.2, 1.0).unwrap();
    let polar: Vec<(f64, f64)> = (0..60 * 48)
        .map(|k| {
            let s = (f64::from(k / 48) + 0.5) / 60.0;
            // Radii from 1.02·a to b − 0.02·a, denser towards the inner conductor.
            let r = 1.02 * a + (b - 1.04 * a) * s * s;
            (r, 0.021 + 2.0 * PI * f64::from(k % 48) / 48.0 + 0.4 * s)
        })
        .collect();
    let points: Vec<Point2> = polar
        .iter()
        .map(|&(r, t)| Point2::new(r * t.cos(), r * t.sin()))
        .collect();
    // Worst errors: (E for r < 1.5·a, E further out, φ), relative to the local E and to V.
    let errors = |refinement: u32| {
        let probes = model.probe(refinement, &[v], &points).unwrap();
        let mut worst = [0.0f64; 3];
        for (p, &(r, t)) in probes.iter().zip(&polar) {
            let (c, s) = (t.cos(), t.sin());
            let e = v / (r * (b / a).ln());
            let phi = v * (b / r).ln() / (b / a).ln();
            let de = (p.e_v_per_m[0] - e * c).hypot(p.e_v_per_m[1] - e * s) / e;
            let dabs = (p.e_abs_v_per_m - e).abs() / e;
            let zone = usize::from(r >= 1.5 * a);
            worst[zone] = worst[zone].max(de).max(dabs);
            worst[2] = worst[2].max((p.phi_v - phi).abs() / v);
        }
        worst
    };
    let w0 = errors(0);
    assert!(w0[0] < 0.025 && w0[1] < 0.015, "E errors {w0:?}");
    assert!(w0[2] < 5e-3, "phi error {w0:?}");
    let w1 = errors(1);
    assert!(
        w1[0] < 0.01 && w1[1] < 0.01,
        "E errors after refinement {w1:?}"
    );
    assert!(w1[0] < w0[0] / 2.0, "E errors {w0:?} -> {w1:?}");
    assert!(w1[2] < w0[2] / 3.0, "phi errors {w0:?} -> {w1:?}");
    // Inside the inner conductor: no field, the conductor potential.
    let inside = model.probe(0, &[v], &[Point2::new(3e-4, -2e-4)]).unwrap();
    assert!(inside[0].e_abs_v_per_m < 1e-6 * v / a);
    assert!((inside[0].phi_v - v).abs() < 1e-9 * v);
    // A point outside the mesh is an error, not a number.
    assert!(model.probe(0, &[v], &[Point2::new(1.0, 0.0)]).is_err());
}

/// The recovered gradient is several times closer to the exact field than the constant
/// gradient of the element that contains the point (coax, 24 directions per radius).
#[test]
fn recovered_gradient_beats_the_element_gradient() {
    use jouleon_fem2d::electrostatics::{potential, ElectrostaticProblem};
    use jouleon_fem2d::fe::P1Element;
    use jouleon_fem2d::probe::{probe_electrostatic, MeshProbe};
    let (a, b, v) = (1e-3, 5e-3, 12.0);
    let model = coax_capacitance(a, b, 2.2, 1.0).unwrap();
    let mesh = jouleon_fem2d::mesh_geometry(&model.geometry, &model.mesh_options).unwrap();
    let mesh =
        jouleon_fem2d::templates::refine_uniform_on_circles(&mesh, &model.circles, 0).unwrap();
    let problem = ElectrostaticProblem {
        mesh: &mesh,
        eps_r: &model.eps_r,
        conductors: &model.conductors,
        ground: &model.ground,
    };
    let phi = potential(&problem, &[v]).unwrap();
    let locator = MeshProbe::by_material(&mesh).unwrap();
    for r in [1.15e-3, 1.6e-3, 2.5e-3, 3.7e-3, 4.8e-3] {
        let (mut recovered, mut element) = (0.0f64, 0.0f64);
        for k in 0..24 {
            let ang = 0.1 + 0.26 * f64::from(k);
            let (c, s) = (ang.cos(), ang.sin());
            let p = Point2::new(r * c, r * s);
            let e = v / (r * (b / a).ln());
            let probe = probe_electrostatic(&problem, &phi, &[p]).unwrap()[0];
            let rec = (probe.e_v_per_m[0] - e * c).hypot(probe.e_v_per_m[1] - e * s) / e;
            let loc = locator.locate(p).unwrap();
            let t = mesh.triangles[loc.triangle];
            let g = P1Element::of(&mesh, loc.triangle)
                .unwrap()
                .gradient([phi[t[0]], phi[t[1]], phi[t[2]]]);
            let raw = (-g[0] - e * c).hypot(-g[1] - e * s) / e;
            recovered = recovered.max(rec);
            element = element.max(raw);
        }
        assert!(
            recovered < element / 4.0,
            "r = {r} m: recovered {recovered}, element gradient {element}"
        );
    }
}

/// Two dielectric layers between plates: D is the same in both, so E_k = V/(ε_k·Σ t_j/ε_j),
/// also right next to the interface (the recovery does not smear the jump).
#[test]
fn layered_plate_field_jumps_at_the_interface() {
    let (t1, e1, t2, e2, v) = (1e-3, 4.0, 0.5e-3, 1.0, 100.0);
    let model = parallel_plate(20e-3, &[(t1, e1), (t2, e2)], 1.0).unwrap();
    let d_over_eps0 = v / (t1 / e1 + t2 / e2);
    let cases = [
        (0.5e-3, d_over_eps0 / e1),
        (t1 - 1e-6, d_over_eps0 / e1),
        (t1 + 1e-6, d_over_eps0 / e2),
        (1.3e-3, d_over_eps0 / e2),
    ];
    let points: Vec<Point2> = cases.iter().map(|c| Point2::new(7.3e-3, c.0)).collect();
    let probes = model.probe(0, &[v], &points).unwrap();
    for (p, &(y, e)) in probes.iter().zip(&cases) {
        // The top plate is at +V: E points down.
        assert!(
            (p.e_v_per_m[1] + e).abs() < 1e-6 * e,
            "y = {y}: {:?}",
            p.e_v_per_m
        );
        assert!(p.e_v_per_m[0].abs() < 1e-6 * e);
        let phi = if y <= t1 {
            y * d_over_eps0 / e1
        } else {
            t1 * d_over_eps0 / e1 + (y - t1) * d_over_eps0 / e2
        };
        assert!((p.phi_v - phi).abs() < 1e-9 * v, "y = {y}: phi {}", p.phi_v);
    }
}
