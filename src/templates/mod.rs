//! Parametric model templates: geometry, material table, conductors and boundaries of common
//! field problems, ready to mesh and solve.
//!
//! Every template takes its dimensions in m and a mesh `fineness` (dimensionless, > 0,
//! default 1). The fineness scales the number of segments of every circle and divides the
//! maximum element size, so a convergence study re-samples the true circles at each level
//! (uniform refinement of a polygonal circle would converge to the polygon, not the circle).
//! Meshes are capped at [`MAX_STEINER_POINTS`] Steiner points; a finer request is an error.
//! The default mesh (fineness 1) is chosen so that the static extraction is within 0.5 % of
//! the closed form for the template's verification cases.
//!
//! Re-meshing at a higher fineness does not halve the element size exactly (the quality
//! mesher grades the elements, so the vertex count grows by about 3.5 to 3.9, not 4, per
//! doubling). For an observed-order study the models therefore also solve on `refinements`
//! uniform (red) refinements of their mesh, see [`refine_uniform_on_circles`]: h halves
//! exactly and new vertices on circular edges are moved onto the true circle.

use jouleon_core::{Error, Result};

use crate::geometry::{MaterialId, Point2, Polygon, Region, RegionId};
use crate::mesh::{Mesh, MeshOptions};

pub mod axisymmetric;
pub mod capacitance;
pub mod current_flow;
pub mod eddy;
pub mod inductance;
pub mod microstrip;
pub mod thermal;
pub mod transient;

pub use axisymmetric::{coaxial_coils, AxisymmetricInductanceModel, CoaxialCoil};
pub use capacitance::{coax_capacitance, concentric_shells, parallel_plate, CapacitanceModel};
pub use current_flow::{bar, CurrentFlowModel};
pub use eddy::{
    busbar, busbar_pair, foil_winding, rac_sweep, rac_sweep_observed, rac_sweep_with, round_wire,
    slot_conductor, tube, two_wire, EddyCurrentModel, EddyCurrentResult, EddyDiscretization,
    RacPoint,
};
pub use inductance::{coax_inductance, toroid_top_view, InductanceModel, InductanceResult};
pub use microstrip::{microstrip, MicrostripGauss, MicrostripModel, MicrostripResult};
pub use thermal::{
    busbar_on_plate, insulated_round_wire, BusbarOnPlate, ThermalLossSolution, ThermalModel,
};
pub use transient::{solid_round_wire, stranded_coax_loop, TransientModel};

/// Segments of a full circle at fineness 1.
pub(crate) const CIRCLE_SEGMENTS: f64 = 256.0;

/// Checks that every value is finite and > 0; `what` names the parameter (with unit).
pub(crate) fn positive(v: f64, what: &str) -> Result<f64> {
    if v > 0.0 && v.is_finite() {
        Ok(v)
    } else {
        Err(Error::InvalidParameter(format!(
            "{what} must be finite and > 0, got {v}"
        )))
    }
}

/// Checks the fineness (dimensionless, in (0, 16]) and returns the number of circle segments.
pub(crate) fn circle_segments(fineness: f64) -> Result<usize> {
    if !(fineness > 0.0 && fineness <= 16.0) {
        return Err(Error::InvalidParameter(format!(
            "fineness must be in (0, 16], got {fineness}"
        )));
    }
    Ok(((CIRCLE_SEGMENTS * fineness).round() as usize).max(32))
}

/// Mesh options with the maximum edge length `h` (m): max triangle area = √3/4·h².
/// Templates refuse to insert more Steiner points than this (an error instead of a stalled
/// solve with the Jacobi-PCG solver); about 40 times the default coax mesh.
pub(crate) const MAX_STEINER_POINTS: usize = 400_000;

/// Number of points `x` (count, rounded up) of a boundary line or ring, checked against
/// [`MAX_STEINER_POINTS`]. A count that is not finite or above the limit is an
/// [`Error::InvalidParameter`] naming `what`, so an extreme ratio of sizes is a clear error
/// before anything is allocated (instead of an allocation that aborts the process).
pub(crate) fn point_count(x: f64, what: &str) -> Result<usize> {
    let n = x.ceil();
    if !(n.is_finite() && n <= MAX_STEINER_POINTS as f64) {
        return Err(Error::InvalidParameter(format!(
            "{what} needs {x:.3e} points, more than the mesh limit of {MAX_STEINER_POINTS}; \
             the sizes (or the skin depth) differ by too many orders of magnitude"
        )));
    }
    Ok((n as usize).max(1))
}

/// Largest ratio between the largest and the smallest mesh spacing a template accepts
/// (dimensionless). Graded meshes need only a few dozen layers per decade, so 1e6 keeps
/// every real model (it allows e.g. a 1 GHz skin depth on a 10 mm conductor) and stops
/// requests whose layer count would exhaust the memory.
pub(crate) const MAX_SCALE_RATIO: f64 = 1e6;

/// Checks `large / small <= MAX_SCALE_RATIO` (both in m); `what` names the two sizes.
pub(crate) fn scale_ratio(large: f64, small: f64, what: &str) -> Result<()> {
    let r = large / small;
    if !(r.is_finite() && r <= MAX_SCALE_RATIO) {
        return Err(Error::InvalidParameter(format!(
            "{what}: ratio {r:.3e} is above the limit {MAX_SCALE_RATIO:e}; the model cannot be \
             meshed (reduce the frequency or use less extreme dimensions)"
        )));
    }
    Ok(())
}

pub(crate) fn mesh_options(h: f64) -> MeshOptions {
    MeshOptions {
        max_area: Some(3f64.sqrt() / 4.0 * h * h),
        max_steiner_points: MAX_STEINER_POINTS,
        ..MeshOptions::default()
    }
}

/// Circle polygon around the origin with `n` segments (radius in m).
pub(crate) fn circle(r: f64, n: usize) -> Result<Polygon> {
    Polygon::circle(Point2::new(0.0, 0.0), r, n)
}

/// Disk region of radius `r` (m).
pub(crate) fn disk(id: u32, material: u32, r: f64, n: usize) -> Result<Region> {
    Ok(Region::new(
        RegionId(id),
        MaterialId(material),
        circle(r, n)?,
    ))
}

/// Annulus region r_in < r < r_out (m), both circles with `n` segments in the same phase, so
/// neighbouring annuli and disks share their vertices exactly.
pub(crate) fn annulus(id: u32, material: u32, r_in: f64, r_out: f64, n: usize) -> Result<Region> {
    Ok(
        Region::new(RegionId(id), MaterialId(material), circle(r_out, n)?)
            .with_hole(circle(r_in, n)?),
    )
}

/// Circles around the origin with the given radii (m), as (centre, radius) for
/// [`refine_uniform_on_circles`].
pub(crate) fn centred(radii: &[f64]) -> Vec<(Point2, f64)> {
    radii.iter().map(|&r| (Point2::new(0.0, 0.0), r)).collect()
}

/// Checks strictly increasing radii (m); `names` describe them for the error message.
pub(crate) fn increasing(r: &[f64], names: &str) -> Result<()> {
    for (i, &v) in r.iter().enumerate() {
        positive(v, names)?;
        if i > 0 && v <= r[i - 1] {
            return Err(Error::InvalidParameter(format!(
                "radii must increase strictly ({names}), got {r:?} m"
            )));
        }
    }
    Ok(())
}

/// Largest number of triangles a uniformly refined template mesh may have.
pub const MAX_REFINED_TRIANGLES: usize = 2_000_000;

/// The template mesh on its true circles: snaps the chord Steiner points of the fresh mesh
/// onto the `circles` ([`Mesh::snap_to_circles`]), then applies `refinements` uniform (red)
/// refinements ([`Mesh::refine_uniform_on_circles`], h halves each time) that move every new
/// boundary midpoint onto its circle. This is the one refinement path of all templates; each
/// template lists its physical circles (centre in m, radius in m) explicitly. An energy-type
/// P1 quantity so converges to the value of the circular geometry at O(h²) (the error of an
/// inscribed polygon with edge length h is O(h²) as well), not to the polygon of the coarse
/// mesh. `refinements = 0` returns the snapped template mesh.
///
/// Errors ([`Error::InvalidParameter`]): the refined mesh would exceed
/// [`MAX_REFINED_TRIANGLES`] triangles, an invalid circle, an inverted triangle after a move,
/// errors of [`Mesh::refine_uniform`].
pub fn refine_uniform_on_circles(
    mesh: &Mesh,
    circles: &[(Point2, f64)],
    refinements: u32,
) -> Result<Mesh> {
    let finest = (mesh.triangles.len() as f64) * 4f64.powi(refinements as i32);
    if finest > MAX_REFINED_TRIANGLES as f64 {
        return Err(Error::InvalidParameter(format!(
            "{refinements} uniform refinements of a mesh with {} triangles give {finest:.0} \
             triangles (limit {MAX_REFINED_TRIANGLES})",
            mesh.triangles.len()
        )));
    }
    let mut m = mesh.clone();
    m.snap_to_circles(circles)?;
    for _ in 0..refinements {
        m = m.refine_uniform_on_circles(circles)?;
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Geometry, ModelKind};
    use crate::mesh::mesh_geometry;

    const O: Point2 = Point2 { x: 0.0, y: 0.0 };

    fn annulus_and_square() -> Geometry {
        Geometry::new(
            ModelKind::Planar { length_z: 1.0 },
            vec![
                annulus(0, 0, 1.0, 2.0, 32).unwrap(),
                Region::new(
                    RegionId(1),
                    MaterialId(0),
                    Polygon::rectangle(3.0, -1.0, 4.0, 1.0).unwrap(),
                ),
            ],
        )
        .unwrap()
    }

    #[test]
    fn refined_boundary_vertices_lie_on_the_circles() {
        // Annulus 1 m < r < 2 m with 32 segments next to a square: at every level (0, 1, 2)
        // every vertex on a segment edge lies on r = 1 m, r = 2 m (rel 1e-12) or on the
        // square, the triangle count is 4^k times the coarse one, and no triangle is inverted.
        let g = annulus_and_square();
        let circles = [(O, 1.0), (O, 2.0)];
        let coarse = mesh_geometry(&g, &MeshOptions::default()).unwrap();
        for k in 0..3 {
            let fine = refine_uniform_on_circles(&coarse, &circles, k).unwrap();
            assert_eq!(fine.triangles.len(), 4usize.pow(k) * coarse.triangles.len());
            let mut on_square = 0;
            for &i in fine.segment_edges.iter().flatten() {
                let p = fine.vertices[i];
                let r = p.x.hypot(p.y);
                if p.x >= 3.0 - 1e-12 {
                    on_square += 1;
                    let on_edge = (p.x - 3.0).abs() < 1e-12
                        || (p.x - 4.0).abs() < 1e-12
                        || (p.y.abs() - 1.0).abs() < 1e-12;
                    assert!(on_edge, "{p:?} is not on the square");
                } else {
                    assert!(
                        (r - 1.0).abs() < 1e-12 || (r - 2.0).abs() < 1e-12,
                        "level {k}: segment vertex at r = {r}"
                    );
                }
            }
            assert!(on_square > 0);
            assert!((0..fine.triangles.len()).all(|t| fine.triangle_area(t) > 0.0));
        }
        // Radial projection of the edge midpoints bisects the angles, so after two levels each
        // circle is at least as finely sampled as a regular 128-gon (more where the mesher
        // split a chord), whose area is short of πr² by δ = 1 − 128/(2π)·sin(2π/128) = 4.0e-4
        // (inscribed regular n-gon). Annulus = outer disk − hole: |A − 3π| ≤ δ·(4π + π),
        // relative to 3π at most 5/3·δ = 6.7e-4. Without the move it would stay at the
        // 32-gon value, 6.4e-3 below 3π.
        let fine = refine_uniform_on_circles(&coarse, &circles, 2).unwrap();
        let pi = std::f64::consts::PI;
        let delta = 1.0 - 128.0 / (2.0 * pi) * (2.0 * pi / 128.0).sin();
        let area = fine.region_area(RegionId(0));
        let rel = area / (3.0 * pi) - 1.0;
        assert!(rel.abs() <= 5.0 / 3.0 * delta, "area {area}, rel {rel}");
    }

    #[test]
    fn snapping_moves_only_chord_points_of_the_listed_circles() {
        // Level 0: an unlisted circle (r = 1 m) keeps its polygon, the square is untouched,
        // and vertices that were already on a circle do not move.
        // The area limit makes the mesher split chords of the 2 m circle (32-gon edge
        // 0.39 m, so a 0.01 m² triangle needs shorter edges). Without it the test depended on
        // incidental exterior refinement between circle and square, which the mesh frame
        // (P5-FEM-08, issue #80) removed; the assertions are unchanged.
        let g = annulus_and_square();
        let opts = MeshOptions {
            max_area: Some(0.01),
            ..MeshOptions::default()
        };
        let coarse = mesh_geometry(&g, &opts).unwrap();
        let snapped = refine_uniform_on_circles(&coarse, &[(O, 2.0)], 0).unwrap();
        let cos = (std::f64::consts::PI / 32.0).cos();
        let mut chord_points = 0;
        for (i, (p, q)) in coarse.vertices.iter().zip(&snapped.vertices).enumerate() {
            let (rp, rq) = (p.x.hypot(p.y), q.x.hypot(q.y));
            if p.x >= 3.0 - 1e-12 || rp < 1.5 {
                assert_eq!(p, q, "vertex {i} moved");
            } else if p != q {
                // A chord point of the 2 m circle: from the band r·cos(π/32) ≤ |p| < r onto it.
                assert!(rp >= 2.0 * cos * (1.0 - 1e-12) && rp < 2.0, "r = {rp}");
                assert!((rq - 2.0).abs() < 1e-12);
                chord_points += 1;
            }
        }
        assert!(
            chord_points > 0,
            "the mesher split no chord of the 2 m circle"
        );
    }

    #[test]
    fn closely_spaced_circles_stay_apart() {
        // Two concentric circles 10 mm and 9.96 mm with 32 segments: the chord sag of the
        // outer polygon (r·(1 − cos(π/32)) = 48 µm) exceeds the spacing (40 µm), so a distance
        // band cannot tell the circles apart. Snapping follows the chords: after it and after
        // two refinements every segment vertex is on exactly the circle of its polygon.
        let (r_in, r_out) = (9.96e-3, 10e-3);
        let g = Geometry::new(
            ModelKind::Planar { length_z: 1.0 },
            vec![
                annulus(0, 0, r_in, r_out, 32).unwrap(),
                annulus(1, 1, r_out, 16e-3, 32).unwrap(),
            ],
        )
        .unwrap();
        let coarse = mesh_geometry(&g, &crate::templates::mesh_options(0.75e-3)).unwrap();
        let circles = [(O, r_in), (O, r_out), (O, 16e-3)];
        for k in 0..3 {
            let fine = refine_uniform_on_circles(&coarse, &circles, k).unwrap();
            for &i in fine.segment_edges.iter().flatten() {
                let r = fine.vertices[i].x.hypot(fine.vertices[i].y);
                assert!(
                    circles.iter().any(|&(_, rk)| (r / rk - 1.0).abs() < 1e-12),
                    "level {k}: segment vertex at r = {r}"
                );
            }
            // The thin annulus keeps its true area π(r_out² − r_in²) up to the polygon error.
            let exact = std::f64::consts::PI * (r_out * r_out - r_in * r_in);
            let rel = fine.region_area(RegionId(0)) / exact - 1.0;
            assert!(rel.abs() < 0.01, "level {k}: thin annulus area rel {rel}");
        }
    }

    #[test]
    fn too_many_refinements_are_an_error() {
        let g = Geometry::new(
            ModelKind::Planar { length_z: 1.0 },
            vec![disk(0, 0, 1.0, 32).unwrap()],
        )
        .unwrap();
        let coarse = mesh_geometry(&g, &MeshOptions::default()).unwrap();
        assert!(refine_uniform_on_circles(&coarse, &[(O, 1.0)], 20).is_err());
        assert_eq!(refine_uniform_on_circles(&coarse, &[], 0).unwrap(), coarse);
        assert!(refine_uniform_on_circles(&coarse, &[(O, -1.0)], 0).is_err());
    }
}
