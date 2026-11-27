//! P5-FEM-01 verification: P1 Laplace solve of a manufactured solution and the observed
//! convergence orders under uniform refinement (expected from a-priori theory, not from this
//! code: L2 order 2, H1-seminorm order 1, Brenner & Scott 3rd ed. Thm. 5.7.6, §5.8).
//! Same problem and sizes as `tests/reference/field2d/laplace-manufactured`.

use jouleon_fem2d::{
    geometry::{Geometry, MaterialId, ModelKind, Polygon, Region, RegionId},
    laplace_manufactured_study, mesh_geometry, MeshOptions,
};

#[test]
fn p1_laplace_converges_at_the_theoretical_orders() {
    let s = laplace_manufactured_study(&[0.125, 0.0625, 0.03125, 0.015625]).unwrap();
    // Tolerance 0.2 from docs/agents/verification/physics-validation.md ("FEM convergence
    // order (P1)").
    assert!((s.l2_order - 2.0).abs() <= 0.2, "L2 order {}", s.l2_order);
    assert!((s.h1_order - 1.0).abs() <= 0.2, "H1 order {}", s.h1_order);
    // Every refinement step reduces both errors (monotone convergence on nested meshes).
    for w in s.levels.windows(2) {
        assert!(w[1].l2_error < w[0].l2_error && w[1].h1_error < w[0].h1_error);
        assert_eq!(w[1].triangles, 4 * w[0].triangles);
    }
}

#[test]
fn uniform_refinement_keeps_area_angles_and_conformity() {
    let g = Geometry::new(
        ModelKind::Planar { length_z: 1.0 },
        vec![
            Region::new(
                RegionId(1),
                MaterialId(1),
                Polygon::rectangle(0.0, 0.0, 1.0, 1.0).unwrap(),
            ),
            Region::new(
                RegionId(2),
                MaterialId(2),
                Polygon::rectangle(1.0, 0.0, 2.0, 1.0).unwrap(),
            ),
        ],
    )
    .unwrap();
    let m = mesh_geometry(
        &g,
        &MeshOptions {
            max_area: Some(0.05),
            ..MeshOptions::default()
        },
    )
    .unwrap();
    let r = m.refine_uniform().unwrap();
    assert_eq!(r.triangles.len(), 4 * m.triangles.len());
    assert_eq!(r.segment_edges.len(), 2 * m.segment_edges.len());
    assert!((r.area() - 2.0).abs() < 1e-12);
    assert!((r.region_area(RegionId(2)) - 1.0).abs() < 1e-12);
    assert!((r.min_angle_deg() - m.min_angle_deg()).abs() < 1e-9);
    assert!((r.max_edge_length() - 0.5 * m.max_edge_length()).abs() < 1e-12);
    assert!((0..r.triangles.len()).all(|t| r.triangle_area(t) > 0.0));
    // Boundary vertices lie on the outer rectangle, none on the interface x = 1.
    for &i in &r.boundary_vertices() {
        let p = r.vertices[i];
        let on = p.x.abs() < 1e-12
            || (p.x - 2.0).abs() < 1e-12
            || p.y.abs() < 1e-12
            || (p.y - 1.0).abs() < 1e-12;
        assert!(on, "{p:?}");
    }
}
