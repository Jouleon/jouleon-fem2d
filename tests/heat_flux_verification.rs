//! Heat flux density map |q| = |λ·∇T| (v2.9.0, issue #281) on custom models against closed
//! forms (Incropera, *Fundamentals of Heat and Mass Transfer*, 6th ed., §3.1 plane wall and
//! §3.3 cylindrical wall):
//!
//! - plane wall of thickness L between T1 and T2: |q| = λ·|T1 − T2|/L everywhere (P1 is exact
//!   for the linear temperature);
//! - axisymmetric hollow cylinder r1 … r2 with fixed inner and outer temperature and adiabatic
//!   ends: |q|(r) = λ·ΔT/(r·ln(r2/r1)), whose volume mean over the body is
//!   2·λ·ΔT/((r1 + r2)·ln(r2/r1)).
//!
//! Expected values come from these formulas, never from the code under test.

use jouleon_fem2d::custom::CustomModel;
use jouleon_fem2d::thermal::{heat_flux_field_map, solve_thermal, solve_thermal_axisymmetric};
use jouleon_fem2d::FieldQuantity;

fn model(kind: serde_json::Value, x0: f64, x1: f64, height: f64) -> CustomModel {
    serde_json::from_value(serde_json::json!({
        "version": 1,
        "model_kind": kind,
        "materials": [ { "name": "wall", "lambda": 2.5 } ],
        "shapes": [ { "name": "w", "material": "wall", "type": "rectangle",
                      "x0": x0, "y0": 0.0, "x1": x1, "y1": height } ],
        "boundary_conditions": [
            { "name": "hot", "on": { "segment": { "from": [x0, 0.0], "to": [x0, height] } },
              "condition": { "type": "fixed_temperature", "t": 80.0 } },
            { "name": "cold", "on": { "segment": { "from": [x1, 0.0], "to": [x1, height] } },
              "condition": { "type": "fixed_temperature", "t": 20.0 } }
        ],
        "mesh": { "max_element_size": 0.5e-3 }
    }))
    .unwrap()
}

#[test]
fn plane_wall_heat_flux_is_uniform() {
    let (l, lambda, dt) = (5e-3, 2.5, 60.0);
    let built = model(
        serde_json::json!({ "kind": "planar", "length_z": 1.0 }),
        0.0,
        l,
        3e-3,
    )
    .build()
    .unwrap();
    let th = built.thermal().unwrap();
    let sol = solve_thermal(&th.problem(built.mesh(), None)).unwrap();
    let map = heat_flux_field_map(built.mesh(), &th.lambda, &sol, 0).unwrap();
    assert_eq!(map.quantity, FieldQuantity::HeatFluxDensity);
    assert_eq!(map.unit, "W/m^2");
    let q = lambda * dt / l;
    for v in &map.values {
        assert!((v / q - 1.0).abs() < 1e-9, "|q| = {v}, expected {q}");
    }
}

#[test]
fn hollow_cylinder_heat_flux_volume_mean_matches_closed_form() {
    let (r1, r2, height, lambda, dt) = (4e-3, 10e-3, 3e-3, 2.5, 60.0);
    let built = model(
        serde_json::json!({ "kind": "axisymmetric" }),
        r1,
        r2,
        height,
    )
    .build()
    .unwrap();
    let mesh = built.mesh();
    let th = built.thermal_axisymmetric().unwrap();
    let sol = solve_thermal_axisymmetric(&th.problem(mesh, None)).unwrap();
    let map = heat_flux_field_map(mesh, &th.lambda, &sol, 0).unwrap();
    // Volume weights 2π·r_c·A of the triangles (Pappus).
    let (mut num, mut vol) = (0.0, 0.0);
    for (t, tri) in mesh.triangles.iter().enumerate() {
        let rc: f64 = tri.iter().map(|&v| mesh.vertices[v].x).sum::<f64>() / 3.0;
        let w = 2.0 * std::f64::consts::PI * rc * mesh.triangle_area(t).abs();
        num += w * map.values[t];
        vol += w;
    }
    let mean = num / vol;
    let expected = 2.0 * lambda * dt / ((r1 + r2) * (r2 / r1).ln());
    assert!(
        (mean / expected - 1.0).abs() < 1e-3,
        "mean |q| {mean}, expected {expected}"
    );
}
