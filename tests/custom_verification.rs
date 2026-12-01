//! Verification of the free geometry input (V12-FEM-03, `custom`): custom coax models against
//! the closed forms of L' and C', nesting and error cases, JSON round trip.
//!
//! Expected values come from closed forms (references in each test), never from the code under
//! test or from the templates.

use std::f64::consts::PI;

use jouleon_fem2d::constants::{EPSILON_0, MU_0};
use jouleon_fem2d::custom::{
    BoundaryCondition, BoundaryKind, BoundarySelection, Conductor, ConductorKind, CustomMaterial,
    CustomModel, CustomModelKind, Direction, Electrode, MaterialProperty, MeshSettings,
    OuterBoundary, Shape, ShapeGeometry, CUSTOM_MODEL_VERSION,
};
use jouleon_fem2d::eddy::{solve_eddy_current, DirichletBoundary};
use jouleon_fem2d::electrostatics::capacitance_matrix;
use jouleon_fem2d::magnetostatics::{coil_dc_resistance, inductance_matrix};
use jouleon_fem2d::RegionId;

const SIGMA_CU: f64 = 5.8e7;

/// A coax in JSON: inner conductor r < 1 mm, PTFE-like dielectric up to 3.3 mm, outer
/// conductor (return) up to 3.8 mm; electrodes for F4, conductors and A = 0 for F2/F3.
fn coax_json() -> &'static str {
    r#"{
      "version": 1,
      "model_kind": { "kind": "planar", "length_z": 1.0 },
      "materials": [
        { "name": "copper", "sigma": 5.8e7 },
        { "name": "ptfe", "eps_r": 2.1 }
      ],
      "shapes": [
        { "name": "inner", "material": "copper", "type": "circle", "center": [0.0, 0.0], "radius": 1e-3 },
        { "name": "dielectric", "material": "ptfe", "type": "circle", "center": [0.0, 0.0], "radius": 3.3e-3 },
        { "name": "shield", "material": "copper", "type": "circle", "center": [0.0, 0.0], "radius": 3.8e-3 }
      ],
      "boundary_conditions": [
        { "name": "outer", "on": { "shape": "shield" }, "condition": { "type": "dirichlet", "value": 0.0 } }
      ],
      "conductors": [
        { "name": "go", "coil": "coax", "shapes": ["inner"], "direction": "positive", "kind": "solid" },
        { "name": "return", "coil": "coax", "shapes": ["shield"], "direction": "negative", "kind": "solid" }
      ],
      "electrodes": [
        { "name": "core", "shapes": ["inner"], "voltage": 1.0 },
        { "name": "gnd", "shapes": ["shield"], "ground": true }
      ]
    }"#
}

fn coax() -> CustomModel {
    serde_json::from_str(coax_json()).unwrap()
}

fn mat(name: &str) -> CustomMaterial {
    CustomMaterial {
        name: name.into(),
        sigma: None,
        mu_r: None,
        eps_r: None,
        lambda: None,
        q: None,
        alpha: None,
        bh_curve: None,
        rho_c: None,
    }
}

fn circle(name: &str, material: Option<&str>, c: [f64; 2], r: f64) -> Shape {
    Shape {
        name: name.into(),
        material: material.map(Into::into),
        geometry: ShapeGeometry::Circle {
            center: c,
            radius: r,
            segments: None,
        },
    }
}

fn rect(name: &str, material: Option<&str>, x0: f64, y0: f64, x1: f64, y1: f64) -> Shape {
    Shape {
        name: name.into(),
        material: material.map(Into::into),
        geometry: ShapeGeometry::Rectangle { x0, y0, x1, y1 },
    }
}

fn model(shapes: Vec<Shape>) -> CustomModel {
    CustomModel {
        version: CUSTOM_MODEL_VERSION,
        model_kind: CustomModelKind::Planar { length_z: 1.0 },
        materials: vec![mat("air"), mat("cu")],
        shapes,
        outer_boundary: OuterBoundary::OutermostShape,
        boundary_conditions: vec![],
        conductors: vec![],
        electrodes: vec![],
        mesh: MeshSettings::default(),
    }
}

fn err_msg(m: &CustomModel) -> String {
    format!("{:?}", m.build().unwrap_err())
}

#[test]
fn coax_capacitance_matches_closed_form() {
    // C' = 2π·ε0·ε_r/ln(b/a) (field in the dielectric only; the shield is a perfect conductor).
    let (a, b, eps_r): (f64, f64, f64) = (1e-3, 3.3e-3, 2.1);
    let exact = 2.0 * PI * EPSILON_0 * eps_r / (b / a).ln();
    let built = coax().build().unwrap();
    let c = capacitance_matrix(&built.electrostatic_problem().unwrap()).unwrap();
    let rel = c.c[0][0] / exact - 1.0;
    assert!(rel.abs() < 0.005, "C' rel error {rel}");
    assert_eq!(built.electrode_voltages(), &[1.0]);
}

#[test]
fn coax_inductance_matches_closed_form() {
    // Coax with solid inner conductor a, return conductor b..c, μ_r = 1 (Grover; the same
    // formula as in the coax_inductance template docs, derived from the energy integral):
    // L' = μ0/(8π) + μ0/(2π)·ln(b/a) + μ0/(2π)·[c⁴·ln(c/b)/(c² − b²)² − (3c² − b²)/(4(c² − b²))].
    let (a, b, c): (f64, f64, f64) = (1e-3, 3.3e-3, 3.8e-3);
    let (b2, c2) = (b * b, c * c);
    let exact = MU_0 / (8.0 * PI)
        + MU_0 / (2.0 * PI) * (b / a).ln()
        + MU_0 / (2.0 * PI)
            * (c2 * c2 * (c / b).ln() / (c2 - b2).powi(2) - (3.0 * c2 - b2) / (4.0 * (c2 - b2)));
    let built = coax().build().unwrap();
    assert_eq!(built.coil_names(), &["coax".to_string()]);
    let l = inductance_matrix(&built.magnetostatic_problem().unwrap()).unwrap();
    let rel = l.l[0][0] / exact - 1.0;
    assert!(rel.abs() < 0.005, "L' rel error {rel}");
    // DC resistance R' = 1/(σπa²) + 1/(σπ(c² − b²)).
    let r_exact = 1.0 / (SIGMA_CU * PI * a * a) + 1.0 / (SIGMA_CU * PI * (c2 - b2));
    let sigma = built.material_table(MaterialProperty::Sigma).unwrap();
    let r = coil_dc_resistance(built.mesh(), &built.coils()[0], &sigma).unwrap();
    assert!((r / r_exact - 1.0).abs() < 0.005, "R' {r} vs {r_exact}");
}

#[test]
fn wire_with_flux_wall_matches_inner_plus_outer_term() {
    // Solid wire r < a, air up to b, A = 0 on r = b (thin return):
    // L' = μ0/(8π) + μ0/(2π)·ln(b/a).
    let (a, b): (f64, f64) = (1e-3, 4e-3);
    let mut m = model(vec![
        circle("wire", Some("cu"), [0.0, 0.0], a),
        circle("gap", Some("air"), [0.0, 0.0], b),
    ]);
    m.materials[1].sigma = Some(SIGMA_CU);
    m.boundary_conditions = vec![BoundaryCondition {
        name: "wall".into(),
        on: BoundarySelection::Shape("gap".into()),
        condition: BoundaryKind::Dirichlet { value: 0.0 },
    }];
    m.conductors = vec![Conductor {
        name: "wire".into(),
        coil: None,
        shapes: vec!["wire".into()],
        direction: Direction::Positive,
        kind: ConductorKind::Solid,
    }];
    let exact = MU_0 / (8.0 * PI) + MU_0 / (2.0 * PI) * (b / a).ln();
    let built = m.build().unwrap();
    let l = inductance_matrix(&built.magnetostatic_problem().unwrap()).unwrap();
    assert!((l.l[0][0] / exact - 1.0).abs() < 0.005, "L' {}", l.l[0][0]);

    // F3 at f = 0 is the static solution: R' = 1/(σπa²), L' as above.
    let s = solve_eddy_current(&built.eddy_problem("wire", 0.0).unwrap()).unwrap();
    let r_exact = 1.0 / (SIGMA_CU * PI * a * a);
    assert!((s.r_ohm_per_m / r_exact - 1.0).abs() < 0.005);
    assert!((s.l_h_per_m / exact - 1.0).abs() < 0.005);

    // The same wire as a stranded winding of 10 turns: L' scales with N².
    m.conductors[0].kind = ConductorKind::Stranded { turns: 10.0 };
    let built = m.build().unwrap();
    let l = inductance_matrix(&built.magnetostatic_problem().unwrap()).unwrap();
    assert!((l.l[0][0] / (100.0 * exact) - 1.0).abs() < 0.005);
    assert!(format!("{:?}", built.eddy_problem("wire", 50.0).unwrap_err()).contains("stranded"));
}

#[test]
fn nesting_gives_holes_with_exact_areas() {
    // Plate 4 × 2 with a rectangular inclusion, a void rectangle and a rectangle that touches
    // the inside of the plate's edge; areas are exact for straight edges.
    let m = model(vec![
        rect("plate", Some("air"), 0.0, 0.0, 4.0, 2.0),
        rect("insert", Some("cu"), 0.5, 0.5, 1.5, 1.5),
        rect("void", None, 2.0, 0.5, 2.5, 1.0),
        rect("edge", Some("cu"), 3.0, 0.0, 4.0, 1.0),
        rect("island", Some("cu"), 0.75, 0.75, 1.0, 1.0),
    ]);
    let built = m.build().unwrap();
    let mesh = built.mesh();
    let area = |n: &str| mesh.region_area(built.region_id(n).unwrap());
    assert!((area("plate") - (8.0 - 1.0 - 0.25 - 1.0)).abs() < 1e-12);
    assert!((area("insert") - (1.0 - 0.0625)).abs() < 1e-12);
    assert!((area("island") - 0.0625).abs() < 1e-12);
    assert!((area("edge") - 1.0).abs() < 1e-12);
    assert!((mesh.area() - (8.0 - 0.25)).abs() < 1e-12);
    assert!(built.region_id("void").is_err());
    assert_eq!(
        built.shape_regions()[0],
        ("plate".to_string(), Some(RegionId(0)))
    );
}

#[test]
fn air_box_encloses_all_shapes() {
    // Two separate wires: without an air box there is no outer boundary; with factor 3 the box
    // side is 3 × the larger bounding-box side (here 6 mm wide → 18 mm square).
    let mut m = model(vec![
        circle("w1", Some("cu"), [-2e-3, 0.0], 1e-3),
        circle("w2", Some("cu"), [2e-3, 0.0], 1e-3),
    ]);
    let e = err_msg(&m);
    assert!(e.contains("missing outer boundary") && e.contains("w1") && e.contains("w2"));
    m.outer_boundary = OuterBoundary::AirBox {
        name: "air".into(),
        material: "air".into(),
        factor: 3.0,
    };
    m.boundary_conditions = vec![BoundaryCondition {
        name: "far".into(),
        on: BoundarySelection::Shape("air".into()),
        condition: BoundaryKind::Dirichlet { value: 0.0 },
    }];
    let built = m.build().unwrap();
    let side = 18e-3;
    assert!((built.mesh().area() - side * side).abs() < 1e-6 * side * side);
    let v = built.boundary_vertices("far").unwrap();
    for &i in &v {
        let p = built.mesh().vertices[i];
        let on = (p.x.abs() - side / 2.0).abs() < 1e-12 || (p.y.abs() - side / 2.0).abs() < 1e-12;
        assert!(on, "vertex ({}, {}) not on the box", p.x, p.y);
    }
    assert_eq!(
        built.dirichlet_boundary().unwrap(),
        &DirichletBoundary::Regions(vec![built.region_id("air").unwrap()])
    );
}

#[test]
fn clear_errors() {
    let base = || {
        model(vec![
            rect("box", Some("air"), 0.0, 0.0, 1.0, 1.0),
            rect("a", Some("cu"), 0.2, 0.2, 0.5, 0.5),
        ])
    };
    assert!(base().build().is_ok());

    // Partial overlap names both shapes.
    let mut m = base();
    m.shapes.push(rect("b", Some("cu"), 0.4, 0.4, 0.7, 0.7));
    let e = err_msg(&m);
    assert!(
        e.contains("'a'") && e.contains("'b'") && e.contains("overlap"),
        "{e}"
    );
    // Overlap with collinear edges (no proper crossing).
    let mut m = base();
    m.shapes.push(rect("b", Some("cu"), 0.3, 0.2, 0.6, 0.5));
    assert!(err_msg(&m).contains("overlap"));
    // Shape sticking out of the box.
    let mut m = base();
    m.shapes.push(rect("out", Some("cu"), 0.8, 0.8, 1.2, 0.9));
    assert!(err_msg(&m).contains("'out'"));
    // Same outline.
    let mut m = base();
    m.shapes.push(rect("twin", Some("cu"), 0.2, 0.2, 0.5, 0.5));
    assert!(err_msg(&m).contains("same outline"));

    // Zero-size shapes.
    for s in [
        rect("flat", Some("cu"), 0.1, 0.1, 0.3, 0.1),
        circle("dot", Some("cu"), [0.5, 0.5], 0.0),
        Shape {
            name: "line".into(),
            material: Some("cu".into()),
            geometry: ShapeGeometry::Polygon {
                vertices: vec![[0.1, 0.7], [0.2, 0.7], [0.3, 0.7]],
            },
        },
    ] {
        let name = s.name.clone();
        let mut m = base();
        m.shapes.push(s);
        let e = err_msg(&m);
        assert!(
            e.contains(&format!("'{name}'")) && e.contains("zero size"),
            "{e}"
        );
    }
    // Self-intersecting polygon.
    let mut m = base();
    m.shapes.push(Shape {
        name: "bow".into(),
        material: Some("cu".into()),
        geometry: ShapeGeometry::Polygon {
            vertices: vec![[0.6, 0.6], [0.9, 0.9], [0.9, 0.6], [0.6, 0.9]],
        },
    });
    assert!(err_msg(&m).contains("'bow'"));

    // Unknown material.
    let mut m = base();
    m.shapes[1].material = Some("unobtainium".into());
    let e = err_msg(&m);
    assert!(
        e.contains("'a'") && e.contains("unknown material 'unobtainium'"),
        "{e}"
    );

    // Missing boundary: two top-level shapes.
    let mut m = base();
    m.shapes.push(rect("far", Some("cu"), 2.0, 0.0, 3.0, 1.0));
    assert!(err_msg(&m).contains("missing outer boundary"));

    // Missing boundary condition for F2.
    let mut m = base();
    m.conductors = vec![Conductor {
        name: "a".into(),
        coil: None,
        shapes: vec!["a".into()],
        direction: Direction::Positive,
        kind: ConductorKind::Solid,
    }];
    let built = m.build().unwrap();
    let e = format!("{:?}", built.magnetostatic_problem().unwrap_err());
    assert!(e.contains("missing boundary condition"), "{e}");

    // Unknown shape in a conductor, boundary or electrode.
    let mut m = base();
    m.conductors = vec![Conductor {
        name: "c".into(),
        coil: None,
        shapes: vec!["ghost".into()],
        direction: Direction::Positive,
        kind: ConductorKind::Solid,
    }];
    assert!(err_msg(&m).contains("unknown shape 'ghost'"));
    let mut m = base();
    m.boundary_conditions = vec![BoundaryCondition {
        name: "bc".into(),
        on: BoundarySelection::Shape("ghost".into()),
        condition: BoundaryKind::Neumann,
    }];
    assert!(err_msg(&m).contains("unknown shape 'ghost'"));
    let mut m = base();
    m.electrodes = vec![Electrode {
        name: "e".into(),
        shapes: vec!["ghost".into()],
        voltage: 0.0,
        ground: false,
    }];
    assert!(err_msg(&m).contains("unknown shape 'ghost'"));

    // F4 without ground; wrong version; invalid material value.
    let mut m = base();
    m.electrodes = vec![Electrode {
        name: "e".into(),
        shapes: vec!["a".into()],
        voltage: 1.0,
        ground: false,
    }];
    let built = m.build().unwrap();
    assert!(format!("{:?}", built.electrostatic_problem().unwrap_err()).contains("ground"));
    let mut m = base();
    m.version = 99;
    assert!(err_msg(&m).contains("version"));
    let mut m = base();
    m.materials[0].mu_r = Some(-1.0);
    assert!(err_msg(&m).contains("mu_r"));
    let m = base();
    let built = m.build().unwrap();
    assert!(format!(
        "{:?}",
        built.material_table(MaterialProperty::Lambda).unwrap_err()
    )
    .contains("lambda"));
}

#[test]
fn material_defaults() {
    let mut m = model(vec![rect("box", Some("air"), 0.0, 0.0, 1.0, 1.0)]);
    m.materials[0].lambda = Some(0.026);
    let built = m.build().unwrap();
    let id = built.material_id("air").unwrap();
    for (p, v) in [
        (MaterialProperty::Sigma, 0.0),
        (MaterialProperty::MuR, 1.0),
        (MaterialProperty::EpsR, 1.0),
        (MaterialProperty::HeatSource, 0.0),
        (MaterialProperty::Lambda, 0.026),
    ] {
        assert_eq!(built.material_table(p).unwrap(), vec![(id, v)]);
    }
}

#[test]
fn json_round_trip() {
    let m = coax();
    let json = serde_json::to_string_pretty(&m).unwrap();
    let back: CustomModel = serde_json::from_str(&json).unwrap();
    assert_eq!(m, back);
    let mut m = model(vec![
        rect("box", Some("air"), 0.0, 0.0, 1.0, 1.0),
        Shape {
            name: "tri".into(),
            material: None,
            geometry: ShapeGeometry::Polygon {
                vertices: vec![[0.1, 0.1], [0.4, 0.1], [0.2, 0.3]],
            },
        },
    ]);
    m.model_kind = CustomModelKind::Axisymmetric;
    m.outer_boundary = OuterBoundary::AirBox {
        name: "air".into(),
        material: "air".into(),
        factor: 2.0,
    };
    m.boundary_conditions = vec![BoundaryCondition {
        name: "axis".into(),
        on: BoundarySelection::Segment {
            from: [0.0, 0.0],
            to: [0.0, 1.0],
        },
        condition: BoundaryKind::Neumann,
    }];
    m.conductors = vec![Conductor {
        name: "w".into(),
        coil: Some("c".into()),
        shapes: vec!["box".into()],
        direction: Direction::Negative,
        kind: ConductorKind::Stranded { turns: 3.0 },
    }];
    m.mesh = MeshSettings {
        fineness: 0.5,
        max_element_size: Some(0.1),
        min_angle_deg: 20.0,
        refinements: 1,
    };
    let json = serde_json::to_string(&m).unwrap();
    assert_eq!(m, serde_json::from_str::<CustomModel>(&json).unwrap());
}

#[test]
fn coax_capacitance_converges_at_second_order_under_refinement() {
    // Uniform refinements of the custom mesh keep the circles on the true curve, so the error
    // of the energy-type quantity C' against the closed form falls by about 4 per level
    // (P1, O(h²)) and tends to the circle, not to the coarse polygon.
    let exact = 2.0 * PI * EPSILON_0 * 2.1 / (3.3f64).ln();
    let errors: Vec<f64> = (0..3)
        .map(|k| {
            let mut m = coax();
            m.mesh.fineness = 0.25;
            m.mesh.refinements = k;
            let built = m.build().unwrap();
            let c = capacitance_matrix(&built.electrostatic_problem().unwrap()).unwrap();
            (c.c[0][0] / exact - 1.0).abs()
        })
        .collect();
    let order1 = (errors[0] / errors[1]).log2();
    let order2 = (errors[1] / errors[2]).log2();
    eprintln!("errors {errors:?}, orders {order1:.3} {order2:.3}");
    assert!((order2 - 2.0).abs() < 0.2, "observed order {order2}");
}
