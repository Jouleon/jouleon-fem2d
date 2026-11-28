//! Verification of the CDT mesher (P5-FEM-00).
//!
//! Expected values are independent of the mesher: polygon areas come from closed forms
//! (rectangle w·h, inscribed regular n-gon n/2·r²·sin(2π/n)) or from the shoelace formula on
//! the input vertices; conformity is checked directly on the output connectivity.

use std::collections::HashMap;

use jouleon_fem2d::{
    mesh_geometry, Geometry, MaterialId, Mesh, MeshOptions, ModelKind, Point2, Polygon, Region,
    RegionId,
};
use proptest::prelude::*;

const EPS: f64 = f64::EPSILON;

fn planar(regions: Vec<Region>) -> Geometry {
    Geometry::new(ModelKind::Planar { length_z: 1.0 }, regions).unwrap()
}

fn region(id: u32, outer: Polygon) -> Region {
    Region::new(RegionId(id), MaterialId(id), outer)
}

/// Rounding bound for |Σ triangle areas − polygon area| in m² (worst case, not a fit).
///
/// Terms (eps = machine epsilon; Higham, "Accuracy and Stability of Numerical Algorithms",
/// 2nd ed., §2.2 and §4.2 for the summation bound):
/// 1. Each triangle area ½·cross(b−a, c−a): the differences carry ≤ eps relative error, the
///    two products and the subtraction ≤ 2 eps more, so ≤ 4 eps·|b−a|·|c−a|; doubled → 8 eps.
/// 2. Recursive summation of N triangle areas: ≤ (N − 1)·eps·Σ|A_t|.
/// 3. The reference area (shoelace over each ring with n vertices, terms T_i):
///    ≤ (n + 3)·eps·Σ|T_i|/2 (n − 2 products/sums plus the summation), then a sum over rings.
/// 4. Steiner points that split an input segment are rounded; each lies within
///    ≈ 2 eps·max|coord| of the exact segment, which moves the boundary by that distance
///    along the split part: ≤ 2 eps·max|coord|·(total segment length); factor 4 margin → 8.
fn area_tolerance(mesh: &Mesh, geometry: &Geometry) -> f64 {
    let mut products = 0.0;
    let mut abs_areas = 0.0;
    for (t, tri) in mesh.triangles.iter().enumerate() {
        let [a, b, c] = tri.map(|i| mesh.vertices[i]);
        let ab = ((b.x - a.x).powi(2) + (b.y - a.y).powi(2)).sqrt();
        let ac = ((c.x - a.x).powi(2) + (c.y - a.y).powi(2)).sqrt();
        products += ab * ac;
        abs_areas += mesh.triangle_area(t).abs();
    }
    let n_tri = mesh.triangles.len() as f64;
    let max_coord = mesh
        .vertices
        .iter()
        .map(|p| p.x.abs().max(p.y.abs()))
        .fold(0.0, f64::max);
    let mut perimeter = 0.0;
    let mut shoelace = 0.0;
    for ring in geometry.regions.iter().flat_map(|r| r.rings()) {
        let v = ring.vertices();
        let o = v[0];
        let mut terms = 0.0;
        for i in 1..v.len() - 1 {
            let (p, q) = (v[i], v[i + 1]);
            terms += ((p.x - o.x) * (q.y - o.y) - (q.x - o.x) * (p.y - o.y)).abs();
        }
        shoelace += (v.len() as f64 + 3.0) * EPS * 0.5 * terms;
        perimeter += ring
            .edges()
            .map(|(a, b)| ((b.x - a.x).powi(2) + (b.y - a.y).powi(2)).sqrt())
            .sum::<f64>();
    }
    8.0 * EPS * products + n_tri * EPS * abs_areas + shoelace + 8.0 * EPS * max_coord * perimeter
}

/// Full conformity and area check; returns nothing, panics with a message on failure.
fn check_mesh(mesh: &Mesh, geometry: &Geometry) {
    let n_v = mesh.vertices.len();
    assert_eq!(mesh.triangles.len(), mesh.triangle_regions.len());
    assert_eq!(mesh.triangles.len(), mesh.triangle_materials.len());

    // 1. Positive orientation, every vertex used.
    let mut used = vec![false; n_v];
    for (t, tri) in mesh.triangles.iter().enumerate() {
        assert!(
            mesh.triangle_area(t) > 0.0,
            "triangle {t} not counter-clockwise"
        );
        for &i in tri {
            used[i] = true;
        }
    }
    assert!(used.iter().all(|&u| u), "unused vertex in mesh");

    // 2. Edge use: 1 (boundary) or 2 (interior) triangles; boundary edges lie on segments.
    let mut count: HashMap<[usize; 2], usize> = HashMap::new();
    for tri in &mesh.triangles {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            *count.entry([a.min(b), a.max(b)]).or_default() += 1;
        }
    }
    let segment: std::collections::HashSet<[usize; 2]> =
        mesh.segment_edges.iter().copied().collect();
    for (e, &c) in &count {
        assert!(c == 1 || c == 2, "edge {e:?} used by {c} triangles");
        if c == 1 {
            assert!(
                segment.contains(e),
                "boundary edge {e:?} not on an input segment"
            );
        }
    }
    for e in &mesh.segment_edges {
        assert!(
            count.contains_key(e),
            "segment edge {e:?} is not a mesh edge"
        );
    }

    // 3. Euler characteristic of the triangulated domain: V − E + F = components − holes.
    //    Not asserted (needs topology); instead: no vertex in the interior of any edge
    //    (no hanging nodes). Brute force over a uniform grid of edge bounding boxes.
    let diam = geometry.diameter();
    let tol = 1e-12 * diam;
    let cell = (diam / (n_v as f64).sqrt()).max(1e-300);
    let key = |p: Point2| ((p.x / cell).floor() as i64, (p.y / cell).floor() as i64);
    let mut grid: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, p) in mesh.vertices.iter().enumerate() {
        grid.entry(key(*p)).or_default().push(i);
    }
    for e in count.keys() {
        let (a, b) = (mesh.vertices[e[0]], mesh.vertices[e[1]]);
        let lo = key(Point2::new(a.x.min(b.x) - tol, a.y.min(b.y) - tol));
        let hi = key(Point2::new(a.x.max(b.x) + tol, a.y.max(b.y) + tol));
        for gx in lo.0..=hi.0 {
            for gy in lo.1..=hi.1 {
                for &i in grid.get(&(gx, gy)).map(|v| v.as_slice()).unwrap_or(&[]) {
                    if i == e[0] || i == e[1] {
                        continue;
                    }
                    let d = dist_seg(mesh.vertices[i], a, b);
                    assert!(d > tol, "hanging vertex {i} on edge {e:?}");
                }
            }
        }
    }

    // 4. Every input segment is the union of segment edges.
    for r in &geometry.regions {
        for ring in r.rings() {
            for (a, b) in ring.edges() {
                let len = ((b.x - a.x).powi(2) + (b.y - a.y).powi(2)).sqrt();
                let mut on: Vec<(f64, usize)> = mesh
                    .vertices
                    .iter()
                    .enumerate()
                    .filter(|(_, &p)| dist_seg(p, a, b) <= tol)
                    .map(|(i, p)| {
                        (
                            ((p.x - a.x) * (b.x - a.x) + (p.y - a.y) * (b.y - a.y)) / len,
                            i,
                        )
                    })
                    .collect();
                on.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
                assert!(on.len() >= 2, "segment {a:?}-{b:?} has no mesh vertices");
                assert!(on[0].0.abs() <= tol && (on[on.len() - 1].0 - len).abs() <= tol);
                for w in on.windows(2) {
                    let e = [w[0].1.min(w[1].1), w[0].1.max(w[1].1)];
                    assert!(segment.contains(&e), "segment {a:?}-{b:?} gap at {e:?}");
                }
            }
        }
    }

    // 5. Areas: total and per region, against the shoelace areas of the input.
    let atol = area_tolerance(mesh, geometry);
    let err = (mesh.area() - geometry.area()).abs();
    assert!(err <= atol, "area error {err:e} > {atol:e}");
    for r in &geometry.regions {
        let err = (mesh.region_area(r.id) - r.area()).abs();
        assert!(
            err <= atol,
            "region {} area error {err:e} > {atol:e}",
            r.id.0
        );
    }
    // Material tags follow the region.
    for (t, id) in mesh.triangle_regions.iter().enumerate() {
        let r = geometry.regions.iter().find(|r| r.id == *id).unwrap();
        assert_eq!(mesh.triangle_materials[t], r.material);
    }
}

fn dist_seg(p: Point2, a: Point2, b: Point2) -> f64 {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
    ((p.x - a.x - t * dx).powi(2) + (p.y - a.y - t * dy).powi(2)).sqrt()
}

/// Smallest angle (degrees, in [0°, 180°]) between two consecutive input segments over all
/// rings. Ruppert's theorem (Ruppert 1995; Shewchuk 2002, Thm. 1) guarantees termination with
/// every triangle angle ≥ arcsin(1/(2√2)) ≈ 20.7° when no two input segments meet at an
/// angle below 60°; below that, small mesh angles near the sharp corner are unavoidable.
fn min_input_angle_deg(geometry: &Geometry) -> f64 {
    let mut out = f64::INFINITY;
    for r in &geometry.regions {
        for ring in r.rings() {
            let v = ring.vertices();
            let n = v.len();
            for i in 0..n {
                let (p, a, b) = (v[i], v[(i + n - 1) % n], v[(i + 1) % n]);
                let (ux, uy) = (a.x - p.x, a.y - p.y);
                let (wx, wy) = (b.x - p.x, b.y - p.y);
                let ang = (ux * wy - uy * wx)
                    .abs()
                    .atan2(ux * wx + uy * wy)
                    .to_degrees();
                // `ang` is the smaller of the two angles between the segments (either side may
                // belong to a region).
                out = out.min(ang);
            }
        }
    }
    out
}

#[test]
fn unit_square() {
    let g = planar(vec![region(
        1,
        Polygon::rectangle(0.0, 0.0, 1.0, 1.0).unwrap(),
    )]);
    let opts = MeshOptions {
        max_area: Some(1e-3),
        ..MeshOptions::default()
    };
    let m = mesh_geometry(&g, &opts).unwrap();
    check_mesh(&m, &g);
    assert!((m.area() - 1.0).abs() <= 1e-13, "area {}", m.area());
    assert!(m.min_angle_deg() >= 20.0, "min angle {}", m.min_angle_deg());
    assert!(
        m.triangles.len() >= 1000,
        "max_area 1e-3 m² needs ≥ 1000 triangles"
    );
    for t in 0..m.triangles.len() {
        assert!(m.triangle_area(t) <= 1e-3 * (1.0 + 1e-12));
    }
}

#[test]
fn circle_polygonal_approximation_in_metres() {
    // 1 mm radius wire, 96-gon: SI metres, small coordinates.
    let (r, n) = (1e-3, 96usize);
    let g = planar(vec![region(
        7,
        Polygon::circle(Point2::new(5e-3, -2e-3), r, n).unwrap(),
    )]);
    let m = mesh_geometry(&g, &MeshOptions::default()).unwrap();
    check_mesh(&m, &g);
    let expected = 0.5 * n as f64 * r * r * (2.0 * std::f64::consts::PI / n as f64).sin();
    assert!(
        (m.area() - expected).abs() <= 1e-12 * expected,
        "area {} vs {}",
        m.area(),
        expected
    );
    assert!(m.min_angle_deg() >= 20.0, "min angle {}", m.min_angle_deg());
    assert!(m.triangle_regions.iter().all(|&id| id == RegionId(7)));
}

#[test]
fn coax_conductor_in_air_with_inclusion() {
    // Inner conductor (region 1) fills the hole of the air annulus (region 2), outer shield
    // ring (region 3) around it. Shared boundaries are given twice (once per region).
    let c = Point2::new(0.0, 0.0);
    let inner = Polygon::circle(c, 1e-3, 48).unwrap();
    let mid = Polygon::circle(c, 3e-3, 96).unwrap();
    let outer = Polygon::circle(c, 3.5e-3, 96).unwrap();
    let g = planar(vec![
        region(1, inner.clone()),
        region(2, mid.clone()).with_hole(inner),
        region(3, outer).with_hole(mid),
    ]);
    let m = mesh_geometry(
        &g,
        &MeshOptions {
            max_area: Some(1e-7),
            ..MeshOptions::default()
        },
    )
    .unwrap();
    check_mesh(&m, &g);
    assert!(m.min_angle_deg() >= 20.0, "min angle {}", m.min_angle_deg());
    for id in 1..=3 {
        assert!(m.region_area(RegionId(id)) > 0.0);
    }
}

#[test]
fn empty_hole_and_concave_domain_are_excluded() {
    // L-shaped busbar with a rectangular hole that no region fills.
    let l = Polygon::new(vec![
        Point2::new(0.0, 0.0),
        Point2::new(4e-3, 0.0),
        Point2::new(4e-3, 1e-3),
        Point2::new(1e-3, 1e-3),
        Point2::new(1e-3, 4e-3),
        Point2::new(0.0, 4e-3),
    ])
    .unwrap();
    let hole = Polygon::rectangle(2e-3, 0.25e-3, 3e-3, 0.75e-3).unwrap();
    let g = planar(vec![region(1, l).with_hole(hole)]);
    let m = mesh_geometry(&g, &MeshOptions::default()).unwrap();
    check_mesh(&m, &g);
    // Closed form: 4·1 + 1·3 − 1·0.5 (mm²).
    assert!((m.area() - 6.5e-6).abs() <= 1e-18);
    assert!(m.min_angle_deg() >= 20.0, "min angle {}", m.min_angle_deg());
}

#[test]
fn t_junction_between_adjacent_regions() {
    // Region 2 touches only part of the right edge of region 1; its corners lie in the
    // interior of region 1's edge.
    let g = planar(vec![
        region(1, Polygon::rectangle(0.0, 0.0, 1.0, 1.0).unwrap()),
        region(2, Polygon::rectangle(1.0, 0.25, 1.5, 0.75).unwrap()),
    ]);
    let m = mesh_geometry(&g, &MeshOptions::default()).unwrap();
    check_mesh(&m, &g);
    assert!((m.region_area(RegionId(1)) - 1.0).abs() <= 1e-14);
    assert!((m.region_area(RegionId(2)) - 0.25).abs() <= 1e-14);
}

#[test]
fn axisymmetric_geometry_on_axis() {
    // Coil cross-section next to the axis r = 0 (region touching the axis).
    let g = Geometry::new(
        ModelKind::Axisymmetric,
        vec![
            region(1, Polygon::rectangle(0.0, -0.02, 0.02, 0.02).unwrap())
                .with_hole(Polygon::rectangle(0.005, -0.004, 0.008, 0.004).unwrap()),
            region(2, Polygon::rectangle(0.005, -0.004, 0.008, 0.004).unwrap()),
        ],
    )
    .unwrap();
    let m = mesh_geometry(&g, &MeshOptions::default()).unwrap();
    check_mesh(&m, &g);
    assert!(m.vertices.iter().all(|p| p.x >= 0.0));
}

#[test]
fn errors_for_bad_input() {
    // Self-intersecting bow tie.
    let bow = Polygon::new(vec![
        Point2::new(0.0, 0.0),
        Point2::new(3.0, 1.0),
        Point2::new(3.0, 0.0),
        Point2::new(0.0, 2.0),
    ])
    .unwrap();
    assert!(mesh_geometry(&planar(vec![region(1, bow)]), &MeshOptions::default()).is_err());
    // Crossing regions.
    let g = planar(vec![
        region(1, Polygon::rectangle(0.0, 0.0, 1.0, 1.0).unwrap()),
        region(2, Polygon::rectangle(0.5, 0.5, 1.5, 1.5).unwrap()),
    ]);
    assert!(mesh_geometry(&g, &MeshOptions::default()).is_err());
    // Nested without hole: overlap.
    let g = planar(vec![
        region(1, Polygon::rectangle(0.0, 0.0, 1.0, 1.0).unwrap()),
        region(2, Polygon::rectangle(0.25, 0.25, 0.75, 0.75).unwrap()),
    ]);
    assert!(mesh_geometry(&g, &MeshOptions::default()).is_err());
    // Bad options.
    let g = planar(vec![region(
        1,
        Polygon::rectangle(0.0, 0.0, 1.0, 1.0).unwrap(),
    )]);
    for o in [
        MeshOptions {
            min_angle_deg: 0.0,
            ..Default::default()
        },
        MeshOptions {
            min_angle_deg: 31.0,
            ..Default::default()
        },
        MeshOptions {
            max_area: Some(-1.0),
            ..Default::default()
        },
        MeshOptions {
            max_area: Some(f64::NAN),
            ..Default::default()
        },
    ] {
        assert!(mesh_geometry(&g, &o).is_err());
    }
    // Steiner budget exhausted → error, not a half-refined mesh.
    let o = MeshOptions {
        max_area: Some(1e-6),
        max_steiner_points: 100,
        ..Default::default()
    };
    assert!(matches!(
        mesh_geometry(&g, &o),
        Err(jouleon_core::Error::NoConvergence { .. })
    ));
}

#[test]
fn deterministic() {
    let g = planar(vec![
        region(1, Polygon::rectangle(-2.0, -2.0, 2.0, 2.0).unwrap())
            .with_hole(Polygon::circle(Point2::new(0.0, 0.0), 1.0, 40).unwrap()),
        region(2, Polygon::circle(Point2::new(0.0, 0.0), 1.0, 40).unwrap()),
    ]);
    let o = MeshOptions {
        max_area: Some(0.01),
        ..Default::default()
    };
    let a = mesh_geometry(&g, &o).unwrap();
    let b = mesh_geometry(&g, &o).unwrap();
    assert_eq!(a, b);
}

/// Star-shaped random polygon around `c`: sorted random angles, random radii.
fn star_polygon(c: Point2, scale: f64, angles: &[f64], radii: &[f64]) -> Option<Polygon> {
    let mut a: Vec<f64> = angles.to_vec();
    a.sort_by(|x, y| x.partial_cmp(y).unwrap());
    a.dedup_by(|x, y| (*x - *y).abs() < 1e-3);
    if a.len() < 3 {
        return None;
    }
    // Star-shaped with respect to `c` (hence simple) only if every angular gap is below π.
    let wrap = a[0] + std::f64::consts::TAU - a[a.len() - 1];
    if wrap >= std::f64::consts::PI || a.windows(2).any(|w| w[1] - w[0] >= std::f64::consts::PI) {
        return None;
    }
    let v = a
        .iter()
        .zip(radii)
        .map(|(phi, r)| Point2::new(c.x + scale * r * phi.cos(), c.y + scale * r * phi.sin()))
        .collect();
    Polygon::new(v).ok()
}

/// Checks every property; the angle bound only where Ruppert's 60° input condition holds.
/// Returns whether the angle bound was checked.
fn check_with_angle(g: &Geometry, opts: &MeshOptions) -> bool {
    let m = mesh_geometry(g, opts).unwrap();
    check_mesh(&m, g);
    let checked = min_input_angle_deg(g) >= 60.0;
    if checked {
        assert!(m.min_angle_deg() >= 20.0, "min angle {}", m.min_angle_deg());
    }
    checked
}

/// Regression for GitHub issue #80 (P5-FEM-08), found by `random_star_polygons`: vertex 19 of
/// this star lies almost on the convex-hull line from vertex 18 to vertex 0, so the concave
/// pocket outside the polygon is a sliver between a hull edge and two polygon edges. The
/// refinement used to loop there until the Steiner cap (`NoConvergence`). Expected: a
/// conforming mesh with the exact shoelace area (checked by `check_mesh`) and, since no input
/// angle is below the 25° target here (smallest ≈ 29° at vertex 18), every angle ≥ 25°.
#[test]
fn star_polygon_sliver_hull_pocket_issue_80() {
    let angles = [
        4.422030134019829,
        4.555915782978399,
        5.469469434377421,
        2.965916331170782,
        0.6951115443809518,
        1.3944824158412377,
        4.181751132165142,
        3.1214733811936046,
        1.6731207019194354,
        4.119351072927322,
        5.312093812951067,
        4.537588720586518,
        3.9602200401615213,
        1.2929245525440003,
        5.052256278982462,
        0.8088242355902394,
        2.7457102147630037,
        3.205728757987026,
        5.217514603997482,
        3.3771342062631775,
    ];
    let mut radii = [0.3; 20];
    radii[0] = 0.8163764592892152;
    radii[18] = 0.7834907169816926;
    radii[19] = 0.6790871897149723;
    let poly = star_polygon(Point2::new(0.0, 0.0), 1.0, &angles, &radii).unwrap();
    let g = planar(vec![region(1, poly)]);
    assert!(min_input_angle_deg(&g) > 25.0);
    let opts = MeshOptions::default();
    let m = mesh_geometry(&g, &opts).unwrap();
    check_mesh(&m, &g);
    assert!(
        m.min_angle_deg() >= opts.min_angle_deg,
        "{}",
        m.min_angle_deg()
    );
}

proptest! {
    #![proptest_config(ProptestConfig { cases: 96, ..ProptestConfig::default() })]

    /// Random star-shaped polygons with arbitrary (also very sharp) corners over five decades of
    /// size: conformity and exact area always; minimum angle where the input allows it.
    #[test]
    fn random_star_polygons(
        n in 3usize..24,
        angles in prop::collection::vec(0.0f64..std::f64::consts::TAU, 24),
        radii in prop::collection::vec(0.3f64..1.0, 24),
        log_scale in -4.0f64..1.0,
        cx in -1.0f64..1.0,
        cy in -1.0f64..1.0,
        refine in any::<bool>(),
    ) {
        let scale = 10f64.powf(log_scale);
        let c = Point2::new(cx * scale, cy * scale);
        let Some(poly) = star_polygon(c, scale, &angles[..n], &radii[..n]) else {
            return Ok(());
        };
        let area = poly.area();
        let g = planar(vec![region(1, poly)]);
        let opts = MeshOptions {
            max_area: refine.then_some(area / 200.0),
            ..MeshOptions::default()
        };
        check_with_angle(&g, &opts);
    }

    /// Random "blunt" polygons (jittered regular n-gons, concave possible) that satisfy the
    /// 60° input condition: the minimum angle ≥ 20° is checked on every accepted case.
    #[test]
    fn random_blunt_polygons_min_angle(
        n in 5usize..24,
        jitter in prop::collection::vec(-0.25f64..0.25, 24),
        radii in prop::collection::vec(0.8f64..1.0, 24),
        log_scale in -4.0f64..1.0,
        refine in any::<bool>(),
    ) {
        let s = 10f64.powf(log_scale);
        let angles: Vec<f64> = (0..n)
            .map(|i| std::f64::consts::TAU * (i as f64 + jitter[i]) / n as f64)
            .collect();
        let Some(poly) = star_polygon(Point2::new(0.3 * s, -0.7 * s), s, &angles, &radii[..n])
        else {
            return Ok(());
        };
        let area = poly.area();
        let g = planar(vec![region(1, poly)]);
        prop_assume!(min_input_angle_deg(&g) >= 60.0);
        let opts = MeshOptions {
            max_area: refine.then_some(area / 300.0),
            ..MeshOptions::default()
        };
        prop_assert!(check_with_angle(&g, &opts));
    }

    /// Random inclusion: rectangle with a random star hole filled by a second region, plus a
    /// second, empty hole. Checks region tagging, per-region areas and conformity of the
    /// shared interface.
    #[test]
    fn random_inclusions(
        n in 3usize..16,
        angles in prop::collection::vec(0.0f64..std::f64::consts::TAU, 16),
        radii in prop::collection::vec(0.3f64..1.0, 16),
        log_scale in -4.0f64..0.0,
    ) {
        let s = 10f64.powf(log_scale);
        let Some(inc) = star_polygon(Point2::new(-1.2 * s, 0.0), s, &angles[..n], &radii[..n])
        else {
            return Ok(());
        };
        let empty = Polygon::circle(Point2::new(1.2 * s, 0.0), 0.8 * s, 17).unwrap();
        let box_ = Polygon::rectangle(-2.5 * s, -1.5 * s, 2.5 * s, 1.5 * s).unwrap();
        let g = planar(vec![
            region(1, box_).with_hole(inc.clone()).with_hole(empty),
            region(2, inc),
        ]);
        check_with_angle(&g, &MeshOptions::default());
    }
}

/// Region-tag vertex selection (used for conductor potentials and A = 0 boundaries): for a
/// disk inside an annulus, the annulus' domain boundary is the outer circle only, and the
/// vertices of the disk are exactly the vertices inside or on the inner circle.
#[test]
fn region_tag_vertex_selection() {
    let c = Point2::new(0.0, 0.0);
    let (r1, r2, n) = (1.0, 2.0, 32);
    let g = planar(vec![
        region(0, Polygon::circle(c, r1, n).unwrap()),
        region(1, Polygon::circle(c, r2, n).unwrap()).with_hole(Polygon::circle(c, r1, n).unwrap()),
    ]);
    let m = mesh_geometry(
        &g,
        &MeshOptions {
            max_area: Some(0.05),
            ..MeshOptions::default()
        },
    )
    .unwrap();
    let radius = |v: usize| (m.vertices[v].x.powi(2) + m.vertices[v].y.powi(2)).sqrt();
    // Vertices on a chord of the n-gon lie between r·cos(π/n) and r.
    let on_ring = |v: usize, r: f64| {
        let d = radius(v);
        d <= r * (1.0 + 1e-12) && d >= r * (std::f64::consts::PI / n as f64).cos() * (1.0 - 1e-12)
    };
    let outer = m.region_boundary_vertices(&[RegionId(1)]);
    assert!(outer.len() >= n);
    assert!(outer.iter().all(|&v| on_ring(v, r2)));
    assert_eq!(outer, m.boundary_vertices());
    // The disk touches the domain boundary nowhere.
    assert!(m.region_boundary_vertices(&[RegionId(0)]).is_empty());
    let disk = m.region_vertices(&[RegionId(0)]);
    let expected: Vec<usize> = (0..m.vertices.len())
        .filter(|&v| radius(v) <= r1 * (1.0 + 1e-12))
        .collect();
    assert_eq!(disk, expected);
    assert!(m.region_vertices(&[RegionId(7)]).is_empty());
}
