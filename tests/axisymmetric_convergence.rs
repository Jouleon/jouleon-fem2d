//! Mesh convergence of the axisymmetric F2 loop inductance (review note 13 of V20-VER-01,
//! issue #280): the custom model of the case `field2d/custom-axisym-loop-l` (one-turn loop,
//! R = 20 mm, wire radius a = 2 mm, uniform J, A = 0 on a box) converges at second order
//! under uniform refinement. The "order ≈ 1.4" of the review came from meshes with
//! `max_element_size` = 2, 1.1 and 0.8 mm, which are not a self-similar family (the
//! 256-segment wire outline stays at 0.05 mm); halving every element uniformly shows
//! order 2.
//!
//! Expected values: the Rosa/Grover ring formula
//! L = μ0·R·[(1 + a²/8R²)·ln(8R/a) − 7/4 + a²/24R²] (Rosa & Grover, Bull. Bur. Stand. 8
//! (1912); Grover, *Inductance Calculations*, 1946) and the truncation estimate of the
//! flux wall: a dipole inside a sphere of radius D with A = 0 lowers L by μ0·π·R⁴/(2·D³)
//! (module docs of `templates::axisymmetric`), so the Richardson limit must lie between
//! the formula minus that estimate (D = the inscribed half-size of the box) and the formula
//! plus 1e-3.

use jouleon_fem2d::axisymmetric::axisymmetric_inductance_matrix;
use jouleon_fem2d::constants::MU_0;
use jouleon_fem2d::custom::CustomModel;

fn loop_model(box_half: f64, refinements: u32) -> CustomModel {
    serde_json::from_value(serde_json::json!({
        "version": 1,
        "model_kind": { "kind": "axisymmetric" },
        "materials": [ { "name": "air" }, { "name": "copper", "sigma": 5.8e7 } ],
        "shapes": [
            { "name": "box", "material": "air", "type": "rectangle",
              "x0": 0.0, "y0": -box_half, "x1": box_half, "y1": box_half },
            { "name": "wire", "material": "copper", "type": "circle",
              "center": [0.02, 0.0], "radius": 0.002, "segments": 64 }
        ],
        "boundary_conditions": [
            { "name": "wall", "on": { "shape": "box" },
              "condition": { "type": "dirichlet", "value": 0.0 } }
        ],
        "conductors": [
            { "name": "loop", "shapes": ["wire"], "direction": "positive",
              "kind": "stranded", "turns": 1 }
        ],
        "mesh": { "max_element_size": 0.004, "refinements": refinements }
    }))
    .unwrap()
}

#[test]
fn axisymmetric_loop_inductance_converges_at_second_order() {
    let (r, a, box_half) = (0.02_f64, 0.002_f64, 0.08_f64);
    let l: Vec<f64> = (0..3)
        .map(|k| {
            let built = loop_model(box_half, k).build().unwrap();
            axisymmetric_inductance_matrix(&built.axisymmetric_problem().unwrap())
                .unwrap()
                .l_h[0][0]
        })
        .collect();
    let order = ((l[1] - l[0]) / (l[2] - l[1])).log2();
    assert!((1.7..2.2).contains(&order), "order {order}, L {l:?}");
    let limit = l[2] + (l[2] - l[1]) / (2f64.powf(order) - 1.0);
    let grover = MU_0
        * r
        * ((1.0 + a * a / (8.0 * r * r)) * (8.0 * r / a).ln() - 1.75 + a * a / (24.0 * r * r));
    let truncation = MU_0 * std::f64::consts::PI * r.powi(4) / (2.0 * box_half.powi(3));
    let e = limit / grover - 1.0;
    // Measured (v2.9.0): order 1.83 at levels 0–2, limit −0.76 % (truncation estimate
    // −0.93 % at a box of 4R).
    assert!(
        e >= -truncation / grover - 1e-4 && e <= 1e-3,
        "Richardson limit {limit} vs Rosa/Grover {grover} (truncation {:.2e})",
        truncation / grover
    );
}
