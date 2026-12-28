//! Verification of the stray field (jouleon/jouleon#450): a busbar pair and a pair of round wires
//! against closed forms, with a mesh convergence study.

use std::f64::consts::PI;

use jouleon_fem2d::stray::{BelowFrom, StrayField, VictimLoop};
use jouleon_fem2d::templates::{
    busbar_pair, coaxial_coils, round_wire, two_wire, AxisymmetricInductanceModel, CoaxialCoil,
};
use jouleon_fem2d::{FieldQuantity, Point2};

/// μ0 in H/m (CODATA 2018).
const MU0: f64 = 1.256_637_062_12e-6;
const COPPER: f64 = 5.8e7;

/// Bars of 40 mm × 5 mm with a gap of 5 mm.
const W: f64 = 40e-3;
const T: f64 = 5e-3;
const G: f64 = 5e-3;

/// ∫ ½·ln(u² + v²) dv.
fn f(u: f64, v: f64) -> f64 {
    0.5 * v * (u * u + v * v).ln() - v + u * (v / u).atan()
}

/// B in T of a bar of `W` × `T` around (0, `y_0`) with a uniform current of 1 A in +z: the field
/// μ0·J/(2π)·∬ (−(y − y'), x − x')/r² dx' dy' of its line currents, integrated in closed form.
fn bar(x: f64, y: f64, y_0: f64) -> [f64; 2] {
    let (a, b, y) = (0.5 * W, 0.5 * T, y - y_0);
    let k = MU0 / (2.0 * PI * W * T);
    let over = |p: f64, q: f64, half_p: f64, half_q: f64| {
        let g = |v: f64| f(p + half_p, v) - f(p - half_p, v);
        g(q + half_q) - g(q - half_q)
    };
    [-k * over(y, x, b, a), k * over(x, y, a, b)]
}

/// B in T of the pair at 1 A.
fn pair(x: f64, y: f64) -> [f64; 2] {
    let y_0 = 0.5 * (T + G);
    let (p, m) = (bar(x, y, y_0), bar(x, y, -y_0));
    [p[0] - m[0], p[1] - m[1]]
}

fn solved(fineness: f64, refinement: u32) -> StrayField {
    let model = busbar_pair(W, T, G, COPPER, 1.0, fineness).unwrap();
    model.stray_field(0.0, refinement, 100.0).unwrap()
}

/// The closed form itself: far away it is the dipole field μ0·I·d/(2π·r²).
#[test]
fn closed_form_of_the_pair_far_away() {
    let r = 3.0;
    let want = MU0 * (T + G) / (2.0 * PI * r * r);
    for [x, y] in [pair(r, 0.01), pair(0.01, r)] {
        assert!((x.hypot(y) / want - 1.0).abs() < 1e-3);
    }
}

/// Flux density along two lines that leave the pair, 100 A, against the closed form for a uniform
/// current (static field): within 3 % at the default mesh and 1 % after one refinement (P1 elements, the
/// gradient is of first order).
#[test]
fn field_of_a_busbar_pair() {
    let mut errors = Vec::new();
    for refinement in [0, 1] {
        let s = solved(1.0, refinement);
        let mut worst = 0.0f64;
        for (from, to) in [
            (Point2::new(25e-3, 1e-3), Point2::new(0.4, 1e-3)),
            (Point2::new(3e-3, 12e-3), Point2::new(3e-3, 0.4)),
        ] {
            for p in s.along(from, to, 60).unwrap() {
                let [bx, by] = pair(p.field.point.x, p.field.point.y);
                let e = (p.field.b_t[0].re - 100.0 * bx).hypot(p.field.b_t[1].re - 100.0 * by);
                worst = worst.max(e / (100.0 * bx.hypot(by)));
                assert_eq!(p.field.b_t[0].im, 0.0);
            }
        }
        errors.push(worst);
    }
    println!("worst error of B: {errors:?}");
    assert!(errors[0] < 0.03 && errors[1] < 0.01, "{errors:?}");
}

/// M per metre in H/m from the closed form: −∫ ∇A·ds from `go` to `back` with ∇A = (−B_y, B_x), by
/// Simpson's rule.
fn mutual(go: Point2, back: Point2) -> f64 {
    let n = 2000;
    let (dx, dy) = (back.x - go.x, back.y - go.y);
    let sum: f64 = (0..=n)
        .map(|k| {
            let s = k as f64 / n as f64;
            let [bx, by] = pair(go.x + s * dx, go.y + s * dy);
            let weight = match k {
                0 => 1.0,
                k if k == n => 1.0,
                k if k % 2 == 1 => 4.0,
                _ => 2.0,
            };
            weight * (by * dx - bx * dy)
        })
        .sum();
    sum / (3.0 * n as f64)
}

/// Mutual inductance to 24 loops around the pair against the closed form on three meshes. A single
/// loop does not converge evenly, because its ends sit at another place in the elements of every mesh;
/// the RMS error of all loops does, with the second order of the potential of P1 elements.
#[test]
fn loops_around_a_busbar_pair_converge() {
    let loops: Vec<VictimLoop> = (0..24)
        .map(|k| {
            let phi = 0.13 + 2.0 * PI * k as f64 / 24.0;
            let at = |r: f64, phi: f64| Point2::new(r * phi.cos(), r * phi.sin());
            VictimLoop {
                go: at(28e-3, phi),
                back: at(55e-3 + 1e-3 * k as f64, phi + 0.1),
                length: 0.5,
                turns: 3.0,
            }
        })
        .collect();
    let want: Vec<f64> = loops.iter().map(|l| 1.5 * mutual(l.go, l.back)).collect();
    let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
    let errors: Vec<f64> = (0..3)
        .map(|r| {
            let s = solved(0.5, r);
            let e = loops
                .iter()
                .zip(&want)
                .map(|(l, w)| s.induced(l).unwrap().mutual.re - w);
            rms(&e.collect::<Vec<_>>()) / rms(&want)
        })
        .collect();
    println!("RMS error of M: {errors:?}");
    assert!(errors[0] < 0.01, "{errors:?}");
    assert!(
        errors[1] < errors[0] / 3.0 && errors[2] < errors[1] / 3.0,
        "{errors:?}"
    );
}

/// Two round wires at 10 kHz and thin against the distance: M' = μ0/(2π)·ln(r_1−·r_2+/(r_1+·r_2−)) for
/// line currents, V = ω·M·I, and the distance at which |B| = μ0·I·d/(2π·(x² − d²/4)) falls below a
/// value.
#[test]
fn two_wires_in_closed_form() {
    let (d, i, freq) = (10e-3, 20.0, 10e3);
    let s = two_wire(0.3e-3, d, COPPER, 1.0, 1.0)
        .unwrap()
        .stray_field(freq, 1, i)
        .unwrap();
    let victim = VictimLoop {
        go: Point2::new(20e-3, 0.0),
        back: Point2::new(30e-3, 5e-3),
        length: 2.0,
        turns: 1.0,
    };
    let r = |p: Point2, x: f64| (p.x - x).hypot(p.y);
    // The left wire (x = −d/2) carries +I.
    let a = |p: Point2| MU0 / (2.0 * PI) * (r(p, 0.5 * d) / r(p, -0.5 * d)).ln();
    let want = 2.0 * (a(victim.go) - a(victim.back));
    let got = s.induced(&victim).unwrap();
    assert!((got.mutual.re / want - 1.0).abs() < 0.01, "{got:?} {want}");
    let v = 2.0 * PI * freq * want.abs() * i;
    assert!((got.voltage.norm() / v - 1.0).abs() < 0.01, "{got:?} {v}");
    assert!((got.flux_linkage / got.mutual - i).norm() < 1e-9);

    let (from, to) = (Point2::new(10e-3, 0.0), Point2::new(0.12, 0.0));
    // At 40 µT the outer boundary (0.4 m) still changes the field by less than 1 %.
    let limit = 40e-6;
    let x = (MU0 * i * d / (2.0 * PI * limit) + 0.25 * d * d).sqrt();
    let BelowFrom::Distance(at) = s.below_from(from, to, limit, 50).unwrap() else {
        panic!("the field crosses the limit on the line");
    };
    assert!((at / (x - 10e-3) - 1.0).abs() < 0.01, "{at} {x}");
    assert_eq!(s.below_from(from, to, 1.0, 50).unwrap(), BelowFrom::Start);
    assert_eq!(s.below_from(from, to, 1e-9, 50).unwrap(), BelowFrom::Beyond);
}

/// Coil of 10 turns with the mean radius `r` (m) and a thin square cross-section.
fn ring(r: f64) -> AxisymmetricInductanceModel {
    let h = 0.1 * r;
    let coil = CoaxialCoil {
        r_min: r - h,
        r_max: r + h,
        z_min: -h,
        z_max: h,
        turns: 10.0,
    };
    coaxial_coils(&[coil], 1.0).unwrap()
}

/// A thin circular coil in closed form: the mutual inductance to a coaxial circle by Neumann's integral
/// M = μ0·N·R·r/2·∫₀^{2π} cos φ dφ/√(R² + r² + z² − 2·R·r·cos φ), which the midpoint rule gives to
/// rounding (periodic integrand), and B from it: B_z = (∂M/∂r)/(2π·r), B_r = −(∂M/∂z)/(2π·r). On the
/// axis B_z = μ0·N·I·R²/(2·(R² + z²)^{3/2}).
///
/// The mesh becomes coarse with the distance from the coil, so B is good to a few percent only after a
/// refinement; its error falls with about the second order.
#[test]
fn circular_coil_in_closed_form() {
    let (r_c, n, i, f) = (0.05, 10.0, 5.0, 50e3);
    let m = |r: f64, z: f64| {
        let k = 4000;
        let sum: f64 = (0..k)
            .map(|j| {
                let c = (2.0 * PI * (j as f64 + 0.5) / k as f64).cos();
                c / (r_c * r_c + r * r + z * z - 2.0 * r_c * r * c).sqrt()
            })
            .sum();
        0.5 * MU0 * n * r_c * r * sum * 2.0 * PI / k as f64
    };
    let field = |p: Point2| {
        let (r, z, h) = (p.x, p.y, 1e-5);
        if r == 0.0 {
            return [
                0.0,
                i * MU0 * n * r_c * r_c / (2.0 * (r_c * r_c + z * z).powf(1.5)),
            ];
        }
        let k = i / (2.0 * h * 2.0 * PI * r);
        [
            -k * (m(r, z + h) - m(r, z - h)),
            k * (m(r + h, z) - m(r - h, z)),
        ]
    };
    let off_axis = [
        (0.02, 0.03),
        (0.05, 0.04),
        (0.1, 0.0),
        (0.12, 0.1),
        (0.03, 0.2),
    ];
    let on_axis = [0.02, 0.05, 0.1, 0.2].map(|z| (0.0, z));
    let points =
        |p: &[(f64, f64)]| -> Vec<Point2> { p.iter().map(|(r, z)| Point2::new(*r, *z)).collect() };
    let errors = [0, 1, 2].map(|refinements| {
        let s = ring(r_c).stray_field(f, refinements, i).unwrap();
        for p in points(&off_axis) {
            let (got, want) = (s.induced_coaxial(p, 2.0).unwrap(), 2.0 * m(p.x, p.y));
            assert!(
                (got.mutual.re / want - 1.0).abs() < 0.02,
                "{p:?} {got:?} {want}"
            );
            let v = 2.0 * PI * f * i * got.mutual.re;
            assert!((got.voltage.im / v - 1.0).abs() < 1e-12);
        }
        [&off_axis[..], &on_axis[..]].map(|places| {
            let probes = s.at(&points(places)).unwrap();
            let errors = probes.iter().map(|b| {
                let want = field(b.point);
                (b.b_t[0].re - want[0]).hypot(b.b_t[1].re - want[1]) / want[0].hypot(want[1])
            });
            errors.fold(0.0, f64::max)
        })
    });
    println!("worst error of B off and on the axis: {errors:?}");
    for k in 0..2 {
        assert!(errors[1][k] < 0.06 && errors[2][k] < 0.015, "{errors:?}");
    }
}

/// L' = μ0·(g + 2·t/3)/w for wide bars at DC, from the energy, and R' = 2/(σ·w·t). With the fringe field
/// at the edges, L' = μ0/π·ln(GMD/GMR) of two rectangles is 20.096 nH/m (integrated numerically).
#[test]
fn resistance_and_inductance_of_a_wide_pair() {
    let (w, t, g) = (100e-3, 1e-3, 1e-3);
    let r = busbar_pair(w, t, g, COPPER, 1.0, 1.0)
        .unwrap()
        .solve(0.0, 0)
        .unwrap();
    assert!((r.r_ohm_per_m * COPPER * w * t / 2.0 - 1.0).abs() < 1e-3);
    let wide = MU0 * (g + 2.0 * t / 3.0) / w;
    assert!(r.l_h_per_m < wide, "{}", r.l_h_per_m);
    assert!(
        (r.l_h_per_m / 20.096e-9 - 1.0).abs() < 0.01,
        "{}",
        r.l_h_per_m
    );
}

#[test]
fn bad_input_is_an_error() {
    assert!(busbar_pair(0.0, T, G, COPPER, 1.0, 1.0).is_err());
    assert!(busbar_pair(W, T, f64::NAN, COPPER, 1.0, 1.0).is_err());
    let s = solved(0.5, 0);
    let (a, b) = (Point2::new(0.03, 0.0), Point2::new(0.1, 0.0));
    assert!(s.along(a, a, 5).is_err());
    assert!(s.along(a, b, 1).is_err());
    assert!(s.along(a, Point2::new(100.0, 0.0), 5).is_err());
    assert!(s.below_from(a, b, 0.0, 5).is_err());
    let victim = VictimLoop {
        go: a,
        back: b,
        length: 1.0,
        turns: 1.0,
    };
    assert!(s
        .induced(&VictimLoop {
            length: 0.0,
            ..victim
        })
        .is_err());
    let far = Point2::new(100.0, 0.0);
    assert!(s
        .induced(&VictimLoop {
            back: far,
            ..victim
        })
        .is_err());
    assert!(s.induced_coaxial(a, 1.0).is_err());
    let mesh = two_wire(1e-3, 10e-3, COPPER, 1.0, 1.0)
        .unwrap()
        .mesh(0.0, 0)
        .unwrap();
    assert!(StrayField::new(mesh, vec![], 0.0, 1.0).is_err());
    let coil = ring(0.1).stray_field(0.0, 0, 1.0).unwrap();
    assert!(coil.induced(&victim).is_err());
    assert!(coil.induced_coaxial(Point2::new(0.0, 0.1), 1.0).is_err());
    assert!(coil.at(&[Point2::new(-0.01, 0.0)]).is_err());
}

/// The map of |B̂| outside a round wire follows Ampère's law, B = μ0·Î/(2π·r), at any frequency.
#[test]
fn the_flux_density_map_follows_amperes_law() {
    let (radius, r_return, current) = (1e-3, 2e-2, 5.0);
    let model = round_wire(radius, r_return, 5.8e7, 1.0, 1.0).unwrap();
    for f in [0.0, 1e5] {
        let map = model
            .field_map(f, 0, FieldQuantity::FluxDensity, current, None)
            .unwrap();
        assert_eq!(map.unit, "T");
        let mut seen = 0;
        for (t, b) in map.triangles.iter().zip(&map.values) {
            let [x, y] = [|p: Point2| p.x, |p: Point2| p.y]
                .map(|c| t.iter().map(|&v| c(map.nodes[v as usize])).sum::<f64>() / 3.0);
            let r = x.hypot(y);
            if r > 1.2 * radius && r < 0.9 * r_return {
                let want = MU0 * current / (2.0 * PI * r);
                assert!((b / want - 1.0).abs() < 0.05, "{f} Hz, {r} m: {b} {want}");
                seen += 1;
            }
        }
        assert!(seen > 100, "{seen}");
    }
}
