//! Built-in verification problems with known exact solutions (method of manufactured
//! solutions). They exercise the same mesh, assembly and solver path as the field
//! formulations and report observed convergence orders, so a user (or the AI tool
//! `field2d_convergence`) can check the solver on the current machine.
//!
//! Reference: Roache, *Verification and Validation in Computational Science and Engineering*,
//! Hermosa 1998, ch. 3 (observed order of accuracy); Brenner & Scott, 3rd ed., Thm. 5.7.6 and
//! §5.8 (P1 a-priori estimates, Aubin–Nitsche).

use std::f64::consts::PI;

use jouleon_core::{Error, Result};

use crate::geometry::{Geometry, MaterialId, ModelKind, Point2, Polygon, Region, RegionId};
use crate::mesh::{mesh_geometry, Mesh, MeshOptions};
use crate::poisson::{assemble_stiffness, error_norms, solve_dirichlet};
use crate::sparse::CgOptions;

/// One refinement level of a convergence study.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvergenceLevel {
    /// Requested mesh size h in m.
    pub h: f64,
    /// Longest edge of the mesh actually used, m (reported, not prescribed; halves with every
    /// uniform refinement).
    pub h_max: f64,
    /// Number of vertices.
    pub vertices: usize,
    /// Number of triangles.
    pub triangles: usize,
    /// ‖u − u_h‖_L2 in unit(u)·m.
    pub l2_error: f64,
    /// |u − u_h|_H1 = ‖∇(u − u_h)‖_L2 in unit(u).
    pub h1_error: f64,
}

/// Result of a convergence study.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvergenceStudy {
    /// All levels, coarse to fine.
    pub levels: Vec<ConvergenceLevel>,
    /// Observed L2 order of the last two levels,
    /// log(e_L2(h₁)/e_L2(h₂)) / log(h₁/h₂), dimensionless (P1 theory: 2).
    pub l2_order: f64,
    /// Observed H1-seminorm order of the last two levels, dimensionless (P1 theory: 1).
    pub h1_order: f64,
}

/// Exact solution of the Laplace manufactured problem, u = sin(πx)·sinh(πy)/sinh(π)
/// (harmonic: u_xx = −π²u, u_yy = +π²u), dimensionless, x and y in m.
pub fn laplace_manufactured_exact(p: Point2) -> f64 {
    (PI * p.x).sin() * (PI * p.y).sinh() / PI.sinh()
}

/// Gradient of [`laplace_manufactured_exact`] in 1/m.
pub fn laplace_manufactured_grad(p: Point2) -> [f64; 2] {
    let s = PI.sinh();
    [
        PI * (PI * p.x).cos() * (PI * p.y).sinh() / s,
        PI * (PI * p.x).sin() * (PI * p.y).cosh() / s,
    ]
}

/// Convergence study of P1 elements for Δu = 0 on the unit square (0, 1)² m with
/// u = [`laplace_manufactured_exact`] on the boundary.
///
/// The first level is a quality CDT mesh (minimum angle 25°) with the area limit h₀²/2 (the
/// area of a right triangle with legs h₀); every further level is the uniform (red)
/// refinement of the previous one ([`Mesh::refine_uniform`]), so `h` must halve from level
/// to level. Orders use the requested h. Error norms: [`error_norms`] (degree-4 quadrature).
///
/// Errors ([`Error::InvalidParameter`]): fewer than two sizes, a size not in (0, 0.5] m, a
/// ratio h[i]/h[i+1] that is not 2 (relative 1e-9), more than 2 000 000 triangles on the
/// finest level; solver errors.
pub fn laplace_manufactured_study(h: &[f64]) -> Result<ConvergenceStudy> {
    if h.len() < 2 {
        return Err(Error::InvalidParameter(format!(
            "a convergence study needs at least 2 mesh sizes, got {}",
            h.len()
        )));
    }
    if let Some(&bad) = h.iter().find(|&&x| !(x > 0.0 && x <= 0.5)) {
        return Err(Error::InvalidParameter(format!(
            "mesh size h must be in (0, 0.5] m, got {bad}"
        )));
    }
    for w in h.windows(2) {
        if ((w[0] / w[1]) - 2.0).abs() > 2e-9 {
            return Err(Error::InvalidParameter(format!(
                "mesh sizes must halve from level to level (uniform refinement), got {} then {}",
                w[0], w[1]
            )));
        }
    }
    let g = Geometry::new(
        ModelKind::Planar { length_z: 1.0 },
        vec![Region::new(
            RegionId(1),
            MaterialId(1),
            Polygon::rectangle(0.0, 0.0, 1.0, 1.0)?,
        )],
    )?;
    let mut mesh = mesh_geometry(
        &g,
        &MeshOptions {
            max_area: Some(0.5 * h[0] * h[0]),
            ..MeshOptions::default()
        },
    )?;
    let finest = mesh.triangles.len() as f64 * 4f64.powi(h.len() as i32 - 1);
    if finest > 2.0e6 {
        return Err(Error::InvalidParameter(format!(
            "finest level would have about {finest:.0} triangles (limit 2 000 000)"
        )));
    }
    let mut levels = Vec::with_capacity(h.len());
    for (k, &hk) in h.iter().enumerate() {
        if k > 0 {
            mesh = mesh.refine_uniform()?;
        }
        let (l2_error, h1_error) = solve_level(&mesh)?;
        levels.push(ConvergenceLevel {
            h: hk,
            h_max: mesh.max_edge_length(),
            vertices: mesh.vertices.len(),
            triangles: mesh.triangles.len(),
            l2_error,
            h1_error,
        });
    }
    let (a, b) = (&levels[levels.len() - 2], &levels[levels.len() - 1]);
    let r = (a.h / b.h).ln();
    Ok(ConvergenceStudy {
        l2_order: (a.l2_error / b.l2_error).ln() / r,
        h1_order: (a.h1_error / b.h1_error).ln() / r,
        levels,
    })
}

/// Observed order and Richardson extrapolation of a refinement study, see
/// [`richardson_halving`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RichardsonEstimate {
    /// Observed order p = log2((q₁ − q₂)/(q₂ − q₃)) of the last three levels, dimensionless.
    pub observed_order: f64,
    /// Richardson-extrapolated value q₃ + (q₃ − q₂)/(2^p − 1) with the observed p, in the unit
    /// of the quantity.
    pub extrapolated: f64,
}

/// Observed order of accuracy and Richardson extrapolation from a sequence of values
/// `q` (coarse to fine, any unit) computed on meshes whose element size halves from level to
/// level. Uses the last three values q₁, q₂, q₃:
///
/// p = log2((q₁ − q₂)/(q₂ − q₃)),  q_ext = q₃ + (q₃ − q₂)/(2^p − 1).
///
/// This is numerical post-processing of solver outputs (no physics). Reference: Roache,
/// *Verification and Validation in Computational Science and Engineering*, Hermosa 1998,
/// §5.4 (observed order from three grids, generalised Richardson extrapolation).
///
/// Errors ([`Error::InvalidParameter`]): fewer than three values, a non-finite value, or
/// differences that do not converge monotonically ((q₁ − q₂)/(q₂ − q₃) not finite and > 1,
/// i.e. p not > 0): the meshes are then not in the asymptotic range and no order can be given.
pub fn richardson_halving(q: &[f64]) -> Result<RichardsonEstimate> {
    if q.len() < 3 {
        return Err(Error::InvalidParameter(format!(
            "an observed order needs at least 3 levels, got {}",
            q.len()
        )));
    }
    if let Some(bad) = q.iter().find(|v| !v.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "convergence study values must be finite, got {bad}"
        )));
    }
    let [q1, q2, q3] = [q[q.len() - 3], q[q.len() - 2], q[q.len() - 1]];
    let ratio = (q1 - q2) / (q2 - q3);
    if !(ratio.is_finite() && ratio > 1.0) {
        return Err(Error::InvalidParameter(format!(
            "no monotone convergence on the last three levels ({q1}, {q2}, {q3}): \
             (q1 - q2)/(q2 - q3) = {ratio}, must be > 1; the meshes are not in the \
             asymptotic range"
        )));
    }
    let p = ratio.log2();
    Ok(RichardsonEstimate {
        observed_order: p,
        extrapolated: q3 + (q3 - q2) / (2f64.powf(p) - 1.0),
    })
}

fn solve_level(mesh: &Mesh) -> Result<(f64, f64)> {
    let k = assemble_stiffness(mesh, &vec![1.0; mesh.triangles.len()])?;
    let bd = mesh.boundary_vertices();
    let vals: Vec<f64> = bd
        .iter()
        .map(|&i| laplace_manufactured_exact(mesh.vertices[i]))
        .collect();
    let u = solve_dirichlet(
        &k,
        &vec![0.0; mesh.vertices.len()],
        &bd,
        &vals,
        &CgOptions::default(),
    )?;
    error_norms(
        mesh,
        &u,
        laplace_manufactured_exact,
        laplace_manufactured_grad,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_solution_is_harmonic_and_matches_the_boundary_data() {
        // Independent check by central differences: Δu ≈ 0 inside; u = sin(πx) on y = 1.
        let d = 1e-4;
        let p = Point2::new(0.3, 0.7);
        let u = laplace_manufactured_exact;
        let lap = (u(Point2::new(p.x + d, p.y))
            + u(Point2::new(p.x - d, p.y))
            + u(Point2::new(p.x, p.y + d))
            + u(Point2::new(p.x, p.y - d))
            - 4.0 * u(p))
            / (d * d);
        assert!(lap.abs() < 1e-5);
        assert!((u(Point2::new(0.25, 1.0)) - (PI / 4.0).sin()).abs() < 1e-15);
        assert_eq!(u(Point2::new(0.25, 0.0)), 0.0);
        let g = laplace_manufactured_grad(p);
        let gx = (u(Point2::new(p.x + d, p.y)) - u(Point2::new(p.x - d, p.y))) / (2.0 * d);
        let gy = (u(Point2::new(p.x, p.y + d)) - u(Point2::new(p.x, p.y - d))) / (2.0 * d);
        assert!((g[0] - gx).abs() < 1e-7 && (g[1] - gy).abs() < 1e-7);
    }

    #[test]
    fn richardson_matches_hand_computed_values() {
        // q = 1 + h² at h = 1, 1/2, 1/4: 2, 1.25, 1.0625; differences 0.75 and 0.1875, ratio 4,
        // p = 2, q_ext = 1.0625 − 0.1875/3 = 1.
        let e = richardson_halving(&[2.0, 1.25, 1.0625]).unwrap();
        assert!((e.observed_order - 2.0).abs() < 1e-14);
        assert!((e.extrapolated - 1.0).abs() < 1e-14);
        // q = 5 − 2h at h = 1, 1/2, 1/4 (from below): 3, 4, 4.5; ratio 2, p = 1, q_ext = 5.
        let e = richardson_halving(&[3.0, 4.0, 4.5]).unwrap();
        assert!((e.observed_order - 1.0).abs() < 1e-14);
        assert!((e.extrapolated - 5.0).abs() < 1e-14);
        // Only the last three levels count: a leading outlier is ignored.
        let e = richardson_halving(&[100.0, 2.0, 1.25, 1.0625]).unwrap();
        assert!((e.observed_order - 2.0).abs() < 1e-14);
        // Ratio 8 (differences 0.8, 0.1): p = 3, q_ext = 0.1 − 0.1/7 = 0.6/7.
        let e = richardson_halving(&[1.0, 0.2, 0.1]).unwrap();
        assert!((e.observed_order - 3.0).abs() < 1e-14);
        assert!((e.extrapolated - 0.6 / 7.0).abs() < 1e-15);
    }

    #[test]
    fn richardson_rejects_non_convergent_sequences() {
        assert!(richardson_halving(&[1.0, 2.0]).is_err());
        assert!(richardson_halving(&[1.0, f64::NAN, 2.0]).is_err());
        assert!(richardson_halving(&[1.0, 1.0, 1.0]).is_err()); // 0/0
        assert!(richardson_halving(&[2.0, 1.5, 1.5]).is_err()); // q2 = q3
        assert!(richardson_halving(&[2.0, 1.0, 1.5]).is_err()); // oscillating
        assert!(richardson_halving(&[2.0, 1.5, 1.0]).is_err()); // not converging (ratio 1)
    }

    #[test]
    fn bad_size_lists_are_errors() {
        assert!(laplace_manufactured_study(&[0.1]).is_err());
        assert!(laplace_manufactured_study(&[0.1, 0.04]).is_err());
        assert!(laplace_manufactured_study(&[0.0, 0.0]).is_err());
        assert!(laplace_manufactured_study(&[1.0, 0.5]).is_err());
    }
}
