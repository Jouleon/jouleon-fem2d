//! Non-linear B-H verification (V20-FEM-01, issue #194): a saturating gapped ring core (planar
//! top view of a toroid with a radial air gap, a "C" core) against an independent 1D
//! magnetic-circuit reference, and the F5 step response of a saturating inductor against the
//! L(I) table of F2.
//!
//! The reference B-H law is the analytic curve
//! B(H) = μ0·H + (2·J_s/π)·atan(π·μ0·(μ_ri − 1)·H/(2·J_s)) (initial permeability μ0·μ_ri,
//! saturation polarisation J_s, then dB/dH → μ0). The solver gets it as a table of 200
//! points; the reference uses the formula itself and its own bisection, never the code under
//! test.

use std::f64::consts::PI;

use jouleon_fem2d::bh::BhCurve;
use jouleon_fem2d::constants::MU_0;
use jouleon_fem2d::magnetostatics::{Coil, CoilPart, MagnetostaticProblem};
use jouleon_fem2d::nonlinear::{
    inductance_curve, solve_nonlinear, NewtonOptions, NonlinearMagnetostaticProblem,
};
use jouleon_fem2d::{
    mesh_geometry, Geometry, MaterialId, Mesh, MeshOptions, ModelKind, Point2, Polygon, Region,
    RegionId,
};

const MU_RI: f64 = 3000.0;
const J_S: f64 = 1.6;

/// Analytic reference curve B(H), H in A/m, B in T.
fn b_of_h(h: f64) -> f64 {
    MU_0 * h + 2.0 * J_S / PI * (PI * MU_0 * (MU_RI - 1.0) * h / (2.0 * J_S)).atan()
}

/// The analytic curve sampled at H = 0 and 200 log-spaced points from 0.1 to 1e7 A/m.
fn curve() -> BhCurve {
    let mut pts = vec![[0.0, 0.0]];
    for k in 0..200 {
        let h = 0.1 * 10f64.powf(8.0 * k as f64 / 199.0);
        pts.push([h, b_of_h(h)]);
    }
    BhCurve::new(&pts).unwrap()
}

/// Gapped ring: inner winding r_i…r_1 (+N turns), core r_1…r_2 with a radial wedge gap of
/// angle θ_g centred on the +x axis (air), outer winding r_2…r_o (−N turns), A = 0 on r_o.
struct Ring {
    r1: f64,
    r2: f64,
    theta_g: f64,
    turns: f64,
    mesh: Mesh,
}

/// Points at radius r and the given angles; an angle of exactly 2π − a₀ (the last of a gap
/// arc) is mirrored from the first point bit for bit, so the gap corners coincide exactly.
fn arc(r: f64, angles: &[f64]) -> Vec<Point2> {
    let mut p: Vec<Point2> = angles
        .iter()
        .map(|a| Point2::new(r * a.cos(), r * a.sin()))
        .collect();
    let n = p.len();
    if n > 1 && (angles[0] + angles[n - 1] - 2.0 * PI).abs() < 1e-12 {
        p[n - 1] = Point2::new(p[0].x, -p[0].y);
    }
    p
}

fn ring(max_area: f64) -> Ring {
    // 10 µm: the gap is 30 % of the linear reluctance, and its fringing flux (not in the 1D
    // model) adds about 0.7 % (2D fringing permeance grows with g/w, w = 2 mm the core width).
    ring_g(max_area, 10e-6)
}

fn ring_g(max_area: f64, gap: f64) -> Ring {
    let (ri, r1, r2, ro) = (0.009, 0.010, 0.012, 0.013);
    // Gap length `gap` at the mean radius 11 mm.
    let theta_g = gap / 0.011;
    let th = 0.5 * theta_g;
    let m = 360; // even: the angle π is a polygon vertex
    let angles: Vec<f64> = (0..=m)
        .map(|j| th + j as f64 * (2.0 * PI - theta_g) / m as f64)
        .collect();
    let uniform: Vec<f64> = (0..m).map(|j| 2.0 * PI * j as f64 / m as f64).collect();
    let circle_gap = |r: f64| Polygon::new(arc(r, &angles)).unwrap();
    let circle = |r: f64| Polygon::new(arc(r, &uniform)).unwrap();
    let mut core = arc(r2, &angles);
    core.extend(arc(r1, &angles).into_iter().rev());
    let (a1, a2) = (arc(r1, &angles), arc(r2, &angles));
    let gap = vec![a1[m], a2[m], a2[0], a1[0]];
    let regions = vec![
        Region::new(RegionId(0), MaterialId(0), circle_gap(r1)).with_hole(circle(ri)),
        Region::new(RegionId(1), MaterialId(1), Polygon::new(core).unwrap()),
        Region::new(RegionId(2), MaterialId(0), Polygon::new(gap).unwrap()),
        Region::new(RegionId(3), MaterialId(0), circle(ro)).with_hole(circle_gap(r2)),
        // Air inside the inner winding (a field-free hole would be an ideal magnetic wall,
        // ∂A/∂n = 0, and shunt the gap).
        Region::new(RegionId(4), MaterialId(0), circle(ri)),
    ];
    let geo = Geometry::new(ModelKind::Planar { length_z: 1.0 }, regions).unwrap();
    let mesh = mesh_geometry(
        &geo,
        &MeshOptions {
            max_area: Some(max_area),
            ..MeshOptions::default()
        },
    )
    .unwrap();
    Ring {
        r1,
        r2,
        theta_g,
        turns: 10.0,
        mesh,
    }
}

fn coils(turns: f64) -> Vec<Coil> {
    vec![Coil {
        parts: vec![
            CoilPart {
                regions: vec![RegionId(0)],
                turns,
                positive: true,
            },
            CoilPart {
                regions: vec![RegionId(3)],
                turns,
                positive: false,
            },
        ],
    }]
}

/// Vertex nearest to `p`.
fn vertex(mesh: &Mesh, p: Point2) -> usize {
    (0..mesh.vertices.len())
        .min_by(|&a, &b| {
            let d = |v: usize| (mesh.vertices[v].x - p.x).hypot(mesh.vertices[v].y - p.y);
            d(a).total_cmp(&d(b))
        })
        .unwrap()
}

/// 1D magnetic circuit per radius: the flux tube at radius r has the core path
/// (2π − θ_g)·r and the gap θ_g·r with the same B (normal to the gap faces), so
/// (2π − θ_g)·r·H + θ_g·r·B(H)/μ0 = N·I. H by bisection, then the core flux per unit depth
/// Φ' = ∫_{r1}^{r2} B dr by Simpson's rule (Wb/m).
fn reference_flux(r1: f64, r2: f64, theta_g: f64, ni: f64) -> f64 {
    let b_at = |r: f64| {
        let f = |h: f64| (2.0 * PI - theta_g) * r * h + theta_g * r * b_of_h(h) / MU_0 - ni;
        let (mut lo, mut hi) = (0.0, 1.0);
        while f(hi) < 0.0 {
            hi *= 2.0;
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if f(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        b_of_h(0.5 * (lo + hi))
    };
    let n = 400;
    let dr = (r2 - r1) / n as f64;
    let mut s = b_at(r1) + b_at(r2);
    for k in 1..n {
        s += if k % 2 == 1 { 4.0 } else { 2.0 } * b_at(r1 + k as f64 * dr);
    }
    s * dr / 3.0
}

#[test]
fn reference_curve_and_oracle_are_consistent() {
    // The oracle: unsaturated, B = μ0·μ_ri·H for small H, and the gapped linear ring has the
    // closed form Φ' = μ0·N·I/θ_eff·ln(r2/r1) with θ_eff = θ_g + (2π − θ_g)/μ_ri.
    let (r1, r2, tg): (f64, f64, f64) = (0.01, 0.012, 10e-6 / 0.011);
    let ni = 1e-3;
    let theta_eff = tg + (2.0 * PI - tg) / MU_RI;
    let exact = MU_0 * ni / theta_eff * (r2 / r1).ln();
    assert!((reference_flux(r1, r2, tg, ni) / exact - 1.0).abs() < 1e-6);
    // The sampled curve follows the formula between the samples.
    let c = curve();
    for h in [3.0, 47.0, 610.0, 2.2e3, 8.1e4] {
        let b = b_of_h(h);
        assert!((c.h(b) / h - 1.0).abs() < 2e-3, "{h}: {}", c.h(b));
    }
}

/// Issue #194 acceptance 2: core flux vs. current of the saturating gapped ring within 2 % of
/// the 1D magnetic-circuit reference, from the linear range through the knee into deep
/// saturation.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "V20-FEM-01 (#194): about 2 min in a debug build (Newton on ~19 000 \
              triangles at 9 currents); run with `cargo test --release -p jouleon-fem2d \
              --test saturation_verification`"
)]
fn gapped_ring_flux_matches_magnetic_circuit() {
    let ring = ring(5e-8);
    let mu_r = [(MaterialId(0), 1.0)];
    let bh = [(MaterialId(1), curve())];
    let coils = coils(ring.turns);
    let p = NonlinearMagnetostaticProblem {
        linear: MagnetostaticProblem {
            mesh: &ring.mesh,
            mu_r: &mu_r,
            coils: &coils,
            dirichlet: &[RegionId(3)],
        },
        bh: &bh,
    };
    let v1 = vertex(&ring.mesh, Point2::new(-ring.r1, 0.0));
    let v2 = vertex(&ring.mesh, Point2::new(-ring.r2, 0.0));
    let currents = [0.5, 2.0, 3.5, 6.0, 15.0, 60.0, 200.0];
    let table = inductance_curve(&p, 0, &currents, &NewtonOptions::default()).unwrap();
    let mut b_mean_last = 0.0;
    for (k, &i) in currents.iter().enumerate() {
        let sol = solve_nonlinear(&p, &[i], &NewtonOptions::default()).unwrap();
        let phi = sol.a_wb_per_m[v1] - sol.a_wb_per_m[v2];
        let reference = reference_flux(ring.r1, ring.r2, ring.theta_g, ring.turns * i);
        assert!(
            (phi / reference - 1.0).abs() < 0.02,
            "I = {i} A: FEM {phi} Wb/m, reference {reference} Wb/m"
        );
        // The table reproduces the single solves.
        let psi = table.points[k].flux_linkage_wb_per_m;
        assert!((psi / sol.flux_linkage_wb_per_m[0] - 1.0).abs() < 1e-8);
        b_mean_last = reference / (ring.r2 - ring.r1);
    }
    // The last point is deep in saturation (mean B above J_s).
    assert!(b_mean_last > J_S, "{b_mean_last}");
    // Saturation: L_diff falls by more than 5× from the linear range to the last point,
    // and L_app ≥ L_diff above the knee (concave Ψ(I)).
    let first = table.points[0];
    let last = table.points[currents.len() - 1];
    assert!(last.l_differential_h_per_m < 0.2 * first.l_differential_h_per_m);
    assert!(last.l_apparent_h_per_m > last.l_differential_h_per_m);
    // L_diff is the derivative of the tabulated Ψ(I) (consistency, not an independent value):
    // central difference at the knee, 6 A.
    let fd = inductance_curve(&p, 0, &[5.99, 6.01], &NewtonOptions::default()).unwrap();
    let dpsi = (fd.points[1].flux_linkage_wb_per_m - fd.points[0].flux_linkage_wb_per_m) / 0.02;
    let l6 = table.points[3].l_differential_h_per_m;
    assert!((l6 / dpsi - 1.0).abs() < 1e-3, "{l6} vs {dpsi}");
}
