//! Verification of axisymmetric electrostatics (F4 on the r–z plane,
//! [`axisymmetric_capacitance_matrix`]) against closed forms computed here:
//!
//! - cylindrical capacitor of length L with insulating ends (the "long coax" without
//!   fringing): C = 2π·ε·L/ln(b/a) (Gauss's law, field E = Q/(2π·ε·L·r));
//! - concentric spheres: C = 4π·ε·a·b/(b − a), and with two dielectric shells in series
//!   1/C = (1/a − 1/c)/(4π·ε1) + (1/c − 1/b)/(4π·ε2) (Gauss's law, E = Q/(4π·ε·ρ²));
//! - the field between the spheres, E = V·a·b/((b − a)·ρ²) along the radius, for the point
//!   values (Jackson, *Classical Electrodynamics*, 3rd ed., §1.13 and problem 1.6).
//! - a parallel-plate capacitor with a guard ring, ε0·π·R_eff²/d with Maxwell's gap
//!   correction (*A Treatise on Electricity and Magnetism*, §201), through the custom model;
//! - a thin rod on the axis, where the probe must not mirror its patches.
//!
//! The spheres are polygons with n segments per half circle; that replaces the sphere radius
//! by a mean that is O((π/n)²) smaller, so the sphere cases leave a geometric error next to
//! the discretisation error (written per test).

use std::f64::consts::PI;

use jouleon_fem2d::constants::EPSILON_0;
use jouleon_fem2d::electrostatics::{
    axisymmetric_capacitance_matrix, axisymmetric_potential, capacitance_matrix,
    ElectrostaticProblem,
};
use jouleon_fem2d::probe::{probe_electrostatic, probe_electrostatic_axisymmetric};
use jouleon_fem2d::{
    mesh_geometry, Geometry, MaterialId, Mesh, MeshOptions, ModelKind, Point2, Polygon, Region,
    RegionId,
};

/// Cylindrical capacitor: rod 0 ≤ r ≤ a (conductor), dielectric a … b, ground shell b … b + t,
/// all for 0 ≤ z ≤ l; the ends z = 0 and z = l are natural (no flux leaves, no fringing).
fn cylinder_mesh(a: f64, b: f64, l: f64, max_area: f64) -> Mesh {
    let rect = |x0, x1| Polygon::rectangle(x0, 0.0, x1, l).unwrap();
    let regions = vec![
        Region::new(RegionId(0), MaterialId(0), rect(0.0, a)),
        Region::new(RegionId(1), MaterialId(1), rect(a, b)),
        Region::new(RegionId(2), MaterialId(0), rect(b, 1.2 * b)),
    ];
    let g = Geometry::new(ModelKind::Axisymmetric, regions).unwrap();
    mesh_geometry(
        &g,
        &MeshOptions {
            max_area: Some(max_area),
            ..MeshOptions::default()
        },
    )
    .unwrap()
}

/// Points of the half circle of radius `rho` about the origin from the angle θ0 to θ1
/// (measured from the +z axis towards +r), `n` segments, both ends included.
fn arc(rho: f64, theta0: f64, theta1: f64, n: usize) -> Vec<Point2> {
    (0..=n)
        .map(|k| {
            let th = theta0 + (theta1 - theta0) * k as f64 / n as f64;
            // r = ρ·sin θ (exactly 0 on the axis), z = ρ·cos θ.
            let r = if k == 0 && theta0 == 0.0 || k == n && theta1 == PI {
                0.0
            } else {
                rho * th.sin()
            };
            Point2::new(r, rho * th.cos())
        })
        .collect()
}

/// Half annulus ρ0 ≤ ρ ≤ ρ1 in the r–z plane (r ≥ 0), or the half disc for ρ0 = 0.
fn shell(rho0: f64, rho1: f64, n: usize) -> Polygon {
    // Outer arc from the north pole to the south pole, inner arc back.
    let mut v = arc(rho1, 0.0, PI, n);
    if rho0 > 0.0 {
        let mut inner = arc(rho0, 0.0, PI, n);
        inner.reverse();
        v.extend(inner);
    }
    // Counter-clockwise: the outer arc runs north → south through r > 0, which is clockwise
    // about the centre; reverse it.
    v.reverse();
    Polygon::new(v).unwrap()
}

/// Concentric spheres: conductor ρ ≤ a, dielectric layers between the radii `radii`
/// (a = radii[0] < … < b = radii.last()) with materials 1, 2, …, ground shell b … 1.2·b.
fn sphere_mesh(radii: &[f64], n: usize, max_area: f64) -> Mesh {
    let mut regions = vec![Region::new(
        RegionId(0),
        MaterialId(0),
        shell(0.0, radii[0], n),
    )];
    for (k, w) in radii.windows(2).enumerate() {
        regions.push(Region::new(
            RegionId(1 + k as u32),
            MaterialId(1 + k as u32),
            shell(w[0], w[1], n),
        ));
    }
    let b = *radii.last().unwrap();
    regions.push(Region::new(
        RegionId(radii.len() as u32),
        MaterialId(0),
        shell(b, 1.2 * b, n),
    ));
    let g = Geometry::new(ModelKind::Axisymmetric, regions).unwrap();
    mesh_geometry(
        &g,
        &MeshOptions {
            max_area: Some(max_area),
            ..MeshOptions::default()
        },
    )
    .unwrap()
}

fn problem<'a>(
    mesh: &'a Mesh,
    eps: &'a [(MaterialId, f64)],
    conductors: &'a [Vec<RegionId>],
    ground: &'a [RegionId],
) -> ElectrostaticProblem<'a> {
    ElectrostaticProblem {
        mesh,
        eps_r: eps,
        conductors,
        ground,
    }
}

/// Cylindrical capacitor a = 1 mm, b = 3 mm, L = 10 mm, ε_r = 4: C = 2π·ε·L/ln(b/a)
/// = 2.0256 pF. The field varies like 1/r across the gap, so P1 is not exact: the error falls
/// with h² (ratio about 4 per halving of the element size; measured 3.7 and 4.3), and at the
/// finest mesh it is 1.2e-4 (limit 2e-4). 2·W = C (energy and charge agree to solver
/// rounding).
#[test]
fn cylindrical_capacitor_converges_to_the_closed_form_at_order_two() {
    let (a, b, l, eps_r): (f64, f64, f64, f64) = (1e-3, 3e-3, 10e-3, 4.0);
    let exact = 2.0 * PI * EPSILON_0 * eps_r * l / (b / a).ln();
    let eps = [(MaterialId(1), eps_r)];
    let errors: Vec<f64> = [4e-8, 1e-8, 2.5e-9]
        .iter()
        .map(|&area| {
            let mesh = cylinder_mesh(a, b, l, area);
            let c = axisymmetric_capacitance_matrix(&problem(
                &mesh,
                &eps,
                &[vec![RegionId(0)]],
                &[RegionId(2)],
            ))
            .unwrap();
            assert!((2.0 * c.energy_j_per_m[0] / c.c[0][0] - 1.0).abs() < 1e-9);
            (c.c[0][0] - exact) / exact
        })
        .collect();
    assert!(errors[2].abs() < 2e-4, "{errors:?}");
    for w in errors.windows(2) {
        let ratio = w[0] / w[1];
        assert!((3.0..5.5).contains(&ratio), "{errors:?}");
    }
}

/// The same mesh as a planar model is a different body: two parallel slabs. The axisymmetric
/// result must not equal it (guards against a missing 2π·r weight).
#[test]
fn axisymmetric_weight_changes_the_result() {
    let mesh = cylinder_mesh(1e-3, 3e-3, 10e-3, 1e-8);
    let eps = [(MaterialId(1), 4.0)];
    let rod = [vec![RegionId(0)]];
    let p = problem(&mesh, &eps, &rod, &[RegionId(2)]);
    let axi = axisymmetric_capacitance_matrix(&p).unwrap().c[0][0];
    let planar = capacitance_matrix(&p).unwrap().c[0][0];
    // Planar: slab of width l per unit depth, gap b − a: ε·l/(b − a) in F/m.
    let slab = EPSILON_0 * 4.0 * 10e-3 / 2e-3;
    assert!((planar / slab - 1.0).abs() < 1e-9, "{planar} vs {slab}");
    assert!((axi / planar - 1.0).abs() > 0.5);
}

/// Concentric spheres a = 10 mm, b = 20 mm, ε_r = 2.2: C = 4π·ε·a·b/(b − a) = 4.8957 pF.
///
/// The spheres are polygons with n = 512 segments per half circle; the chord error of the
/// area-equivalent radius, (π/n)²/12 ≈ 3e-6, is far below the discretisation error. The error is positive (P1
/// over-estimates C, the energy is an upper bound for fixed potentials) and falls with h²
/// (measured 2.2e-3, 6.7e-4, 1.9e-4 for element areas 8e-7, 2e-7, 5e-8 m²; ratios 3.3, 3.5).
/// Limits: every error > 0, ratio per step 2.8 … 5.5, finest error < 3e-4.
#[test]
fn concentric_spheres_converge_to_the_closed_form() {
    let (a, b, eps_r): (f64, f64, f64) = (10e-3, 20e-3, 2.2);
    let exact = 4.0 * PI * EPSILON_0 * eps_r * a * b / (b - a);
    let eps = [(MaterialId(1), eps_r)];
    let rod = [vec![RegionId(0)]];
    let errors: Vec<f64> = [8e-7, 2e-7, 5e-8]
        .iter()
        .map(|&area| {
            let mesh = sphere_mesh(&[a, b], 512, area);
            let c = axisymmetric_capacitance_matrix(&problem(&mesh, &eps, &rod, &[RegionId(2)]))
                .unwrap();
            c.c[0][0] / exact - 1.0
        })
        .collect();
    assert!(errors.iter().all(|&e| e > 0.0), "{errors:?}");
    assert!(errors[2] < 3e-4, "{errors:?}");
    for w in errors.windows(2) {
        let ratio = w[0] / w[1];
        assert!((2.8..5.5).contains(&ratio), "{errors:?}");
    }
}

/// Two dielectric shells in series: a = 10 mm, c = 14 mm (ε_r = 2), b = 20 mm (ε_r = 6):
/// 1/C = (1/a − 1/c)/(4π·ε0·2) + (1/c − 1/b)/(4π·ε0·6). Same mesh as the finest single-shell
/// case (n = 512, element area 5e-8 m²), limit 3e-4; measured 2.1e-4.
#[test]
fn layered_spheres_are_capacitances_in_series() {
    let (a, c_mid, b) = (10e-3, 14e-3, 20e-3);
    let inv = (1.0 / a - 1.0 / c_mid) / (4.0 * PI * EPSILON_0 * 2.0)
        + (1.0 / c_mid - 1.0 / b) / (4.0 * PI * EPSILON_0 * 6.0);
    let mesh = sphere_mesh(&[a, c_mid, b], 512, 5e-8);
    let eps = [(MaterialId(1), 2.0), (MaterialId(2), 6.0)];
    let rod = [vec![RegionId(0)]];
    let c = axisymmetric_capacitance_matrix(&problem(&mesh, &eps, &rod, &[RegionId(3)])).unwrap();
    assert!((c.c[0][0] * inv - 1.0).abs() < 3e-4, "{}", c.c[0][0] * inv);
}

/// Point values between the spheres (a = 10 mm, b = 20 mm, 1 V on the inner sphere):
/// φ(ρ) = V·a·(b − ρ)/((b − a)·ρ) and E = V·a·b/((b − a)·ρ²) along the radius, at ρ = 15 mm
/// and five polar angles: both poles (on the axis, r = 0 exactly), 0.1 rad (next to the
/// axis), 45° and the equator, so both E_r and E_z are tested.
///
/// On the axis E_r must be 0 (the axisymmetric probe mirrors the fit at r = 0, which gives 0
/// to rounding, and sets it to 0 for a point on the axis).
/// Mesh n = 256, element area 5e-8 m². Limits: 2e-3 of |E| for both components and 0.5 mV
/// for φ; measured 1.0e-3 (E_z at the south pole) and 2.7e-4 V (φ at the poles). Near the
/// axis the 2π·r weight is small, so the error constant of φ and E is larger there than
/// elsewhere (the order stays h²): at element area 2e-7 m² the pole errors were 1.3 mV and
/// 4.1e-3, about four times larger. The plain planar probe on the axis point is off by
/// 6.6e-3 of |E| in E_r at this mesh, which the test also checks (limit > 2e-3), so it guards
/// the mirroring.
#[test]
fn field_between_spheres_is_radial_with_one_over_rho_squared() {
    let (a, b) = (10e-3, 20e-3);
    let mesh = sphere_mesh(&[a, b], 256, 5e-8);
    let eps = [(MaterialId(1), 1.0)];
    let rod = [vec![RegionId(0)]];
    let p = problem(&mesh, &eps, &rod, &[RegionId(2)]);
    let phi = axisymmetric_potential(&p, &[1.0]).unwrap();
    let rho = 15e-3;
    let e_ref = a * b / ((b - a) * rho * rho);
    let phi_ref = a * (b - rho) / ((b - a) * rho);
    let points: Vec<Point2> = [0.0, 0.1, PI / 4.0, PI / 2.0, PI]
        .iter()
        .map(|&th: &f64| {
            let r = if th == 0.0 || th == PI {
                0.0
            } else {
                rho * th.sin()
            };
            Point2::new(r, rho * th.cos())
        })
        .collect();
    let probes = probe_electrostatic_axisymmetric(&p, &phi, &points).unwrap();
    for (pt, pr) in points.iter().zip(&probes) {
        let (s, c) = (pt.x / rho, pt.y / rho);
        let [e_r, e_z] = pr.e_v_per_m;
        if pt.x == 0.0 {
            assert_eq!(e_r, 0.0, "{pt:?}: E_r on the axis");
        }
        assert!((e_r - e_ref * s).abs() < 2e-3 * e_ref, "{pt:?}: E_r {e_r}");
        assert!((e_z - e_ref * c).abs() < 2e-3 * e_ref, "{pt:?}: E_z {e_z}");
        assert!(
            (pr.phi_v - phi_ref).abs() < 5e-4,
            "{pt:?}: phi {}",
            pr.phi_v
        );
    }
    // Without the mirroring the one-sided fit on the axis tilts the field.
    let plain = probe_electrostatic(&p, &phi, &points[..1]).unwrap();
    assert!(
        plain[0].e_v_per_m[0].abs() > 2e-3 * e_ref,
        "{:?}",
        plain[0].e_v_per_m
    );
}

/// A mesh with r < 0 is not an axisymmetric model.
#[test]
fn negative_radius_is_rejected() {
    let regions = vec![
        Region::new(
            RegionId(0),
            MaterialId(0),
            Polygon::rectangle(-1e-3, 0.0, 0.0, 1e-3).unwrap(),
        ),
        Region::new(
            RegionId(1),
            MaterialId(1),
            Polygon::rectangle(0.0, 0.0, 1e-3, 1e-3).unwrap(),
        ),
        Region::new(
            RegionId(2),
            MaterialId(0),
            Polygon::rectangle(1e-3, 0.0, 2e-3, 1e-3).unwrap(),
        ),
    ];
    let g = Geometry::new(ModelKind::Planar { length_z: 1.0 }, regions).unwrap();
    let mesh = mesh_geometry(&g, &MeshOptions::default()).unwrap();
    let eps = [(MaterialId(1), 1.0)];
    let rod = [vec![RegionId(0)]];
    let p = problem(&mesh, &eps, &rod, &[RegionId(2)]);
    assert!(capacitance_matrix(&p).is_ok());
    let e = axisymmetric_capacitance_matrix(&p).unwrap_err();
    assert!(format!("{e:?}").contains("r >= 0"), "{e:?}");
    assert!(axisymmetric_potential(&p, &[1.0]).is_err());
}

/// Parallel-plate capacitor with a guard ring, drawn as a custom model in the r–z plane: disc
/// R = 5 mm, d = 1 mm above a grounded plate, guard ring (gap g = 0.1 mm, plates t = 0.5 mm
/// thick, so the gap is a groove five gaps deep) and a lid over the disc, guard and lid both
/// at the disc voltage, air. Guard and lid keep all field lines that reach the disc straight
/// and parallel (the lid shields its back face from the fringe at the outer edge of the guard).
/// With the guard at the disc voltage the disc charge is (C_11 + C_12)·V of the Maxwell matrix,
/// which also tests the mutual term (C_12 < 0).
///
/// Expected value: Maxwell, *A Treatise on Electricity and Magnetism*, §201 (deep gap):
/// C = ε0·π·R_eff²/d with R_eff² = (R² + R'²)/2 − (R'² − R²)/2·α/(d + α), R' = R + g,
/// α = g·ln 2/π; that is 3.3e-4 below the naive half-gap value ε0·π·(R + g/2)²/d.
///
/// Mesh: the re-entrant corners at the gap make the energy converge at about order 1 here;
/// measured against Maxwell +3.6e-4, +6.7e-5, −7.6e-5 at h = 0.1, 0.05, 0.025 mm, Richardson
/// limit about −2.2e-4 (the rest of Maxwell's estimate, which drops terms of higher order in
/// g/d). At h = 0.025 mm the limit is 2.5e-4 against Maxwell, and the result must lie at
/// least 2e-4 below the naive half-gap value (measured 4.1e-4), so the test resolves the gap
/// correction.
#[test]
fn guard_ring_capacitor_has_maxwells_value() {
    use jouleon_fem2d::custom::CustomModel;
    let (r, g, d, t) = (5e-3, 0.1e-3, 1e-3, 0.5e-3);
    let rb = r + g + 4e-3;
    let model: CustomModel = serde_json::from_value(serde_json::json!({
        "version": 1,
        "model_kind": { "kind": "axisymmetric" },
        "materials": [ { "name": "cu", "sigma": 5.8e7 }, { "name": "air" } ],
        "shapes": [
            { "name": "box", "material": "air", "type": "rectangle", "x0": 0.0, "y0": -t, "x1": rb, "y1": d + 4.0 * t },
            { "name": "ground", "material": "cu", "type": "rectangle", "x0": 0.0, "y0": -t, "x1": rb, "y1": 0.0 },
            { "name": "disc", "material": "cu", "type": "rectangle", "x0": 0.0, "y0": d, "x1": r, "y1": d + t },
            { "name": "guard", "material": "cu", "type": "rectangle", "x0": r + g, "y0": d, "x1": rb - 1e-3, "y1": d + t },
            { "name": "lid", "material": "cu", "type": "rectangle", "x0": 0.0, "y0": d + t + g, "x1": rb - 1e-3, "y1": d + 2.0 * t + g }
        ],
        "electrodes": [
            { "name": "disc", "shapes": ["disc"], "voltage": 1.0 },
            { "name": "guard", "shapes": ["guard", "lid"], "voltage": 1.0 },
            { "name": "gnd", "shapes": ["ground"], "ground": true }
        ],
        "mesh": { "max_element_size": 0.025e-3 }
    }))
    .unwrap();
    let built = model.build().unwrap();
    let c = axisymmetric_capacitance_matrix(&built.axisymmetric_electrostatic_problem().unwrap())
        .unwrap();
    let r1 = r + g;
    let alpha = g * 2f64.ln() / PI;
    let r_eff2 = (r * r + r1 * r1) / 2.0 - (r1 * r1 - r * r) / 2.0 * alpha / (d + alpha);
    let maxwell = EPSILON_0 * PI * r_eff2 / d;
    let c_eff = c.c[0][0] + c.c[0][1];
    assert!(c.c[0][1] < 0.0, "{:?}", c.c);
    assert!(
        (c_eff / maxwell - 1.0).abs() < 2.5e-4,
        "{}",
        c_eff / maxwell - 1.0
    );
    let half_gap = EPSILON_0 * PI * (r + g / 2.0).powi(2) / d;
    assert!(c_eff / half_gap - 1.0 < -2e-4, "{}", c_eff / half_gap - 1.0);
}

/// A thin rod on the axis (a = 0.2 mm, b = 3 mm, smaller than the recovery patch): the
/// dielectric does not reach the axis, so the axisymmetric probe must not mirror its patches
/// (the image would span the rod, where φ has a kink; with mirroring E_r was off by about
/// 55 % at r = 1.1·a … 1.5·a). It must give the same values as the plain probe, and E_r must
/// approach V/(r·ln(b/a)) within the probe class of 2 % next to a curved conductor (measured
/// at element area 2.5e-9 m²: −1.6 % at r = 1.1·a, below 1.5 % elsewhere).
#[test]
fn thin_rod_on_the_axis_is_not_mirrored() {
    let (a, b, l): (f64, f64, f64) = (0.2e-3, 3e-3, 10e-3);
    let mesh = cylinder_mesh(a, b, l, 2.5e-9);
    let eps = [(MaterialId(1), 1.0)];
    let rod = [vec![RegionId(0)]];
    let p = problem(&mesh, &eps, &rod, &[RegionId(2)]);
    let phi = axisymmetric_potential(&p, &[1.0]).unwrap();
    let points: Vec<Point2> = [1.1, 1.25, 1.5, 2.0, 3.0, 5.0]
        .iter()
        .map(|&k| Point2::new(k * a, 5e-3))
        .collect();
    let axi = probe_electrostatic_axisymmetric(&p, &phi, &points).unwrap();
    let plain = probe_electrostatic(&p, &phi, &points).unwrap();
    for ((pt, x), y) in points.iter().zip(&axi).zip(&plain) {
        assert_eq!(x.e_v_per_m, y.e_v_per_m, "{pt:?}");
        let e = 1.0 / (pt.x * (b / a).ln());
        assert!(
            (x.e_v_per_m[0] / e - 1.0).abs() < 2e-2,
            "{pt:?}: {:?}",
            x.e_v_per_m
        );
    }
}
