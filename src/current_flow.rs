//! Stationary current flow (formulation F1, planar, in-plane current) and the resistance
//! between two electrodes.
//!
//! Field equation: ∇·(σ∇φ) = 0 in the conductor, σ in S/m per material, φ in V. The model is a
//! sheet of thickness `length_z` (m) in which the current flows in the x-y plane, so the
//! stiffness coefficient per triangle is σ·length_z (S). Electrode 0 is fixed to 1 V,
//! electrode 1 to 0 V (perfect contacts, Dirichlet). Every other boundary edge is insulating
//! (natural condition, J·n = 0).
//!
//! **Resistance.** With φ the solution for 1 V, the current into electrode 0 is the sum of the
//! residuals (K·φ)_v over its vertices (discrete flux, the same residual method as
//! [`crate::electrostatics`]); it equals the conductance G = φᵀKφ (W at 1 V, energy-type
//! quantity, converges as O(h²) for P1) and R = 1/G. Losses at a DC current I:
//! P = I²·R (W; DC, no phasor factor).
//!
//! Reference: J. Jin, *The Finite Element Method in Electromagnetics*, 3rd ed., Wiley 2014,
//! §4.4 (the stationary-current problem is the electrostatic one with ε → σ).

use jouleon_core::{Error, Result};

use crate::electrostatics::dot;
use crate::geometry::MaterialId;
use crate::mesh::Mesh;
use crate::observe::{unobserved, Tracker};
use crate::poisson::{assemble_stiffness, solve_dirichlet_tracked};
use crate::sparse::CgOptions;

/// Stationary current-flow problem on a planar mesh.
#[derive(Debug, Clone, Copy)]
pub struct CurrentFlowProblem<'a> {
    /// The mesh (planar model, coordinates in m).
    pub mesh: &'a Mesh,
    /// Conductivity σ in S/m (finite and > 0) per material of every triangle.
    pub sigma: &'a [(MaterialId, f64)],
    /// Sheet thickness perpendicular to the plane (the planar length_z), m, > 0.
    pub thickness: f64,
    /// Vertex indices of the two electrodes (electrode 0 at 1 V, electrode 1 at 0 V);
    /// both non-empty and disjoint.
    pub electrodes: [&'a [usize]; 2],
}

/// Result of [`resistance`].
#[derive(Debug, Clone, PartialEq)]
pub struct CurrentFlowResult {
    /// Resistance between the electrodes in Ω (DC).
    pub r_ohm: f64,
    /// Dissipated power at 1 V, φᵀKφ, in W; cross-check: equals 1/r_ohm up to solver rounding.
    pub power_at_1v_w: f64,
    /// Number of mesh vertices.
    pub vertices: usize,
    /// Number of mesh triangles.
    pub triangles: usize,
}

/// Solves `problem` and returns the resistance between its electrodes (Ω).
///
/// Errors ([`Error::InvalidParameter`]): a thickness not finite and > 0, an empty electrode,
/// an electrode vertex out of range, the electrodes share a vertex, a material without σ or a
/// σ not finite and > 0. [`Error::SingularMatrix`] when a part of the conductor touches no
/// electrode or the electrodes are not connected (zero current); solver errors.
pub fn resistance(problem: &CurrentFlowProblem<'_>) -> Result<CurrentFlowResult> {
    let (k, phi) = unobserved(1, |t| solve_unit(problem, t))?;
    let [e0, _] = problem.electrodes;
    let n = problem.mesh.vertices.len();
    let r = k.mul_vec(&phi)?;
    let g: f64 = e0.iter().map(|&v| r[v]).sum();
    if !(g > 0.0 && g.is_finite()) {
        return Err(Error::SingularMatrix);
    }
    Ok(CurrentFlowResult {
        r_ohm: 1.0 / g,
        power_at_1v_w: dot(&phi, &r),
        vertices: n,
        triangles: problem.mesh.triangles.len(),
    })
}

/// Potential φ per mesh vertex in V with electrode 0 at `voltage` (V, finite) and electrode 1
/// at 0 V (linear in the voltage: `voltage` times the 1 V solution of [`resistance`]).
/// J = −σ∇φ; field maps via [`crate::field_map::current_flow_field_map`].
///
/// Errors: a non-finite voltage ([`Error::InvalidParameter`]), the errors of [`resistance`].
pub fn potential(problem: &CurrentFlowProblem<'_>, voltage: f64) -> Result<Vec<f64>> {
    unobserved(1, |t| potential_tracked(problem, voltage, t))
}

/// As [`potential`], reporting the CG iterations to `tracker`.
pub(crate) fn potential_tracked(
    problem: &CurrentFlowProblem<'_>,
    voltage: f64,
    tracker: &mut Tracker<'_>,
) -> Result<Vec<f64>> {
    if !voltage.is_finite() {
        return Err(Error::InvalidParameter(format!(
            "voltage must be finite, got {voltage} V"
        )));
    }
    let (_, phi) = solve_unit(problem, tracker)?;
    Ok(phi.into_iter().map(|p| voltage * p).collect())
}

/// Checks `problem`, assembles K and solves for electrode 0 at 1 V.
fn solve_unit(
    problem: &CurrentFlowProblem<'_>,
    tracker: &mut Tracker<'_>,
) -> Result<(crate::sparse::CsrMatrix, Vec<f64>)> {
    let mesh = problem.mesh;
    let t = problem.thickness;
    if !(t > 0.0 && t.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "thickness must be finite and > 0 m, got {t} m"
        )));
    }
    let n = mesh.vertices.len();
    let [e0, e1] = problem.electrodes;
    for (k, e) in problem.electrodes.iter().enumerate() {
        if e.is_empty() {
            return Err(Error::InvalidParameter(format!(
                "electrode {k} has no mesh vertex"
            )));
        }
        if let Some(&v) = e.iter().find(|&&v| v >= n) {
            return Err(Error::InvalidParameter(format!(
                "electrode {k}: vertex {v} out of range ({n} vertices)"
            )));
        }
    }
    if let Some(&v) = e0.iter().find(|v| e1.contains(v)) {
        let p = mesh.vertices[v];
        return Err(Error::InvalidParameter(format!(
            "the electrodes touch at ({}, {}) m",
            p.x, p.y
        )));
    }
    let mut coeff = Vec::with_capacity(mesh.triangles.len());
    for (tri, &m) in mesh.triangle_materials.iter().enumerate() {
        let s = problem
            .sigma
            .iter()
            .find(|(id, _)| *id == m)
            .map(|&(_, s)| s)
            .ok_or_else(|| {
                Error::InvalidParameter(format!("no sigma for material {} (triangle {tri})", m.0))
            })?;
        if !(s > 0.0 && s.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "sigma of material {} must be finite and > 0 S/m, got {s}",
                m.0
            )));
        }
        coeff.push(s * t);
    }
    let k = assemble_stiffness(mesh, &coeff)?;
    let fixed: Vec<usize> = e0.iter().chain(e1).copied().collect();
    let values: Vec<f64> = e0
        .iter()
        .map(|_| 1.0)
        .chain(e1.iter().map(|_| 0.0))
        .collect();
    let phi = solve_dirichlet_tracked(
        &k,
        &vec![0.0; n],
        &fixed,
        &values,
        &CgOptions::default(),
        tracker,
    )?;
    Ok((k, phi))
}

/// Ohmic loss P = I²·R in W of a DC current `current` (A) through the resistance `r_ohm` (Ω).
pub fn dc_power(r_ohm: f64, current: f64) -> f64 {
    current * current * r_ohm
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Geometry, ModelKind, Point2};
    use crate::mesh::mesh_geometry;
    use crate::templates::{annulus, mesh_options, refine_uniform_on_circles};

    /// Boundary vertices of `mesh` on the circle r = `radius` (m) around the origin.
    fn on_circle(mesh: &Mesh, radius: f64) -> Vec<usize> {
        mesh.boundary_vertices()
            .into_iter()
            .filter(|&v| {
                let p = mesh.vertices[v];
                (p.x.hypot(p.y) / radius - 1.0).abs() < 1e-9
            })
            .collect()
    }

    fn ring_resistance(refinements: u32) -> f64 {
        // Copper washer a = 2 mm < r < b = 8 mm, t = 0.5 mm, radial current between the inner
        // and outer rim; 16-gon on purpose so that the result depends on the circle re-sampling.
        let (a, b, t, sigma) = (2e-3, 8e-3, 0.5e-3, 5.8e7);
        let g = Geometry::new(
            ModelKind::Planar { length_z: t },
            vec![annulus(0, 0, a, b, 16).unwrap()],
        )
        .unwrap();
        let coarse = mesh_geometry(&g, &mesh_options(1.5e-3)).unwrap();
        let o = Point2::new(0.0, 0.0);
        let mesh = refine_uniform_on_circles(&coarse, &[(o, a), (o, b)], refinements).unwrap();
        let (inner, outer) = (on_circle(&mesh, a), on_circle(&mesh, b));
        let r = resistance(&CurrentFlowProblem {
            mesh: &mesh,
            sigma: &[(MaterialId(0), sigma)],
            thickness: t,
            electrodes: [&inner, &outer],
        })
        .unwrap();
        assert!((r.power_at_1v_w * r.r_ohm - 1.0).abs() < 1e-9);
        r.r_ohm
    }

    #[test]
    fn radial_ring_resistance_converges_at_order_two() {
        // Closed form for radial flow: R = ln(b/a)/(2π·σ·t).
        let exact = (4.0f64).ln() / (2.0 * std::f64::consts::PI * 5.8e7 * 0.5e-3);
        let e: Vec<f64> = (0..4)
            .map(|k| (ring_resistance(k) / exact - 1.0).abs())
            .collect();
        let order = (e[2] / e[3]).log2();
        assert!((order - 2.0).abs() < 0.2, "errors {e:?}, order {order}");
        assert!(e[3] < 1e-3, "errors {e:?}");
    }

    #[test]
    fn rejects_bad_problems() {
        let g = Geometry::new(
            ModelKind::Planar { length_z: 1.0 },
            vec![annulus(0, 0, 1.0, 2.0, 16).unwrap()],
        )
        .unwrap();
        let mesh = mesh_geometry(&g, &mesh_options(0.5)).unwrap();
        let (inner, outer) = (on_circle(&mesh, 1.0), on_circle(&mesh, 2.0));
        let base = CurrentFlowProblem {
            mesh: &mesh,
            sigma: &[(MaterialId(0), 1.0)],
            thickness: 1.0,
            electrodes: [&inner, &outer],
        };
        assert!(resistance(&base).is_ok());
        let bad = [
            CurrentFlowProblem {
                thickness: 0.0,
                ..base
            },
            CurrentFlowProblem { sigma: &[], ..base },
            CurrentFlowProblem {
                sigma: &[(MaterialId(0), f64::NAN)],
                ..base
            },
            CurrentFlowProblem {
                electrodes: [&[], &outer],
                ..base
            },
            CurrentFlowProblem {
                electrodes: [&inner, &inner],
                ..base
            },
            CurrentFlowProblem {
                electrodes: [&inner, &[usize::MAX]],
                ..base
            },
        ];
        for p in &bad {
            assert!(resistance(p).is_err());
        }
    }
}
