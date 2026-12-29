//! Heat conduction without a unique solution: a body that generates heat and has no way to give it
//! off has no steady temperature. The solver has to say so at every mesh size; rounding errors make
//! the singular matrix regular to working precision and gave temperatures of 1e12 °C.

use jouleon_core::Error;
use jouleon_fem2d::geometry::{MaterialId, Point2, RegionId};
use jouleon_fem2d::mesh::Mesh;
use jouleon_fem2d::thermal::{
    solve_thermal, BoundarySelection, ThermalBoundary, ThermalCondition, ThermalProblem,
    ThermalSolution,
};

/// Two separate squares with sides of 1 m, `nx`×`nx` cells each: [0, 1]² of material 0 and
/// [2, 3]×[0, 1] of material 1.
fn two_squares(nx: usize) -> Mesh {
    let (mut vertices, mut triangles, mut materials) = (Vec::new(), Vec::new(), Vec::new());
    for part in 0..2 {
        let first = vertices.len();
        let id = |i: usize, j: usize| first + j * (nx + 1) + i;
        for j in 0..=nx {
            for i in 0..=nx {
                let x = 2.0 * part as f64 + i as f64 / nx as f64;
                vertices.push(Point2::new(x, j as f64 / nx as f64));
            }
        }
        for j in 0..nx {
            for i in 0..nx {
                triangles.push([id(i, j), id(i + 1, j), id(i + 1, j + 1)]);
                triangles.push([id(i, j), id(i + 1, j + 1), id(i, j + 1)]);
                materials.extend([MaterialId(part as u32); 2]);
            }
        }
    }
    Mesh {
        triangle_regions: vec![RegionId(0); triangles.len()],
        triangle_materials: materials,
        segment_edges: Vec::new(),
        vertices,
        triangles,
    }
}

/// Both squares heated, the left edge of the first (and of the second for `both`) cooled.
/// `lambda` in W/(m·K) of the second square.
fn solve(
    nx: usize,
    condition: &ThermalCondition,
    lambda: f64,
    both: bool,
) -> jouleon_core::Result<ThermalSolution> {
    let edge = |x: f64| ThermalBoundary {
        selection: BoundarySelection::Segment {
            from: Point2::new(x, 0.0),
            to: Point2::new(x, 1.0),
        },
        condition: condition.clone(),
    };
    let edges = [edge(0.0), edge(2.0)];
    solve_thermal(&ThermalProblem {
        mesh: &two_squares(nx),
        lambda: &[(MaterialId(0), 1.0), (MaterialId(1), lambda)],
        q: &[(MaterialId(0), 5.0), (MaterialId(1), 3.0)],
        q_triangle: None,
        boundaries: &edges[..if both { 2 } else { 1 }],
    })
}

#[test]
fn a_heated_body_without_cooling_is_an_error() {
    let fixed = ThermalCondition::FixedTemperature { t_c: 20.0 };
    let convection = ThermalCondition::Convection {
        h: 10.0,
        t_amb_c: 20.0,
    };
    // 60 cells: the updated residual of the iteration converges, only the true one shows the error.
    for (nx, lambda, condition) in [
        (10, 1e-3, &fixed),
        (10, 1.0, &convection),
        (10, 400.0, &convection),
        (40, 1.0, &fixed),
        (60, 0.3, &fixed),
    ] {
        let t = solve(nx, condition, lambda, false).map(|s| s.t_max_c);
        assert!(
            matches!(t, Err(Error::SingularMatrix | Error::NoConvergence { .. })),
            "{nx} {lambda} {condition:?}: {t:?}"
        );
    }
}

#[test]
fn the_same_bodies_with_cooling_have_the_closed_form_temperature() {
    // One-dimensional conduction to the cooled edge: T_max − T_edge = q·l²/(2·λ), at the edge of a
    // convective boundary T_edge − T_amb = q·l/h. The error of the elements falls with 1/nx².
    for nx in [10, 40] {
        for lambda in [1e-3, 1.0, 400.0] {
            let fixed = ThermalCondition::FixedTemperature { t_c: 20.0 };
            let want = |edge: f64| (edge * 5.0 + 5.0 / 2.0).max(edge * 3.0 + 3.0 / (2.0 * lambda));
            let t = solve(nx, &fixed, lambda, true).unwrap().t_max_c - 20.0;
            assert!(
                (t / want(0.0) - 1.0).abs() < 1.0 / (nx * nx) as f64,
                "{nx} {lambda}: {t}"
            );
            let convection = ThermalCondition::Convection {
                h: 10.0,
                t_amb_c: 20.0,
            };
            let t = solve(nx, &convection, lambda, true).unwrap().t_max_c - 20.0;
            assert!(
                (t / want(0.1) - 1.0).abs() < 1.0 / (nx * nx) as f64,
                "{nx} {lambda}: {t}"
            );
        }
    }
}
