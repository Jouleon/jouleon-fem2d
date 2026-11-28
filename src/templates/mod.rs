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

use crate::geometry::{Geometry, MaterialId, Point2, Polygon, Region, RegionId};
use crate::mesh::{Mesh, MeshOptions};

pub mod capacitance;
pub mod eddy;
pub mod inductance;

pub use capacitance::{coax_capacitance, concentric_shells, parallel_plate, CapacitanceModel};
pub use eddy::{
    round_wire, slot_conductor, tube, two_wire, EddyCurrentModel, EddyCurrentResult,
    EddyDiscretization,
};
pub use inductance::{coax_inductance, toroid_top_view, InductanceModel, InductanceResult};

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

/// Polygons with at least this many vertices, all at the same distance from their centroid,
/// are treated as sampled circles by [`refine_uniform_on_circles`].
const MIN_CIRCLE_VERTICES: usize = 16;

/// Relative tolerance (dimensionless) for "a vertex lies on a circle": |‖p − c‖/r − 1|.
const ON_CIRCLE_REL_TOL: f64 = 1e-9;

/// A circle of the geometry, sampled as a regular polygon.
#[derive(Debug, Clone, Copy)]
struct Circle {
    /// Centre, m.
    c: Point2,
    /// Radius, m.
    r: f64,
    /// Number of polygon vertices (count).
    n: usize,
}

impl Circle {
    /// True if `p` lies in the band between the polygon's chords and the circle,
    /// r·cos(π/n) ≤ ‖p − c‖ ≤ r (with the relative tolerance [`ON_CIRCLE_REL_TOL`]).
    fn in_band(&self, p: Point2) -> bool {
        let d = dist(p, self.c) / self.r;
        let inner = (std::f64::consts::PI / self.n as f64).cos();
        d >= inner * (1.0 - ON_CIRCLE_REL_TOL) && d <= 1.0 + ON_CIRCLE_REL_TOL
    }
}

/// Circles of the geometry: every ring polygon (outer boundary or hole) with at least
/// [`MIN_CIRCLE_VERTICES`] vertices that all have the same distance from the polygon's
/// centroid (as [`Polygon::circle`] creates them).
fn geometry_circles(g: &Geometry) -> Vec<Circle> {
    let mut out = Vec::new();
    for poly in g.regions.iter().flat_map(|r| r.rings()) {
        let v = poly.vertices();
        if v.len() < MIN_CIRCLE_VERTICES {
            continue;
        }
        let n = v.len() as f64;
        let c = Point2::new(
            v.iter().map(|p| p.x).sum::<f64>() / n,
            v.iter().map(|p| p.y).sum::<f64>() / n,
        );
        let r = dist(v[0], c);
        if r > 0.0
            && v.iter()
                .all(|&p| (dist(p, c) / r - 1.0).abs() <= ON_CIRCLE_REL_TOL)
        {
            out.push(Circle { c, r, n: v.len() });
        }
    }
    out
}

fn dist(p: Point2, q: Point2) -> f64 {
    (p.x - q.x).hypot(p.y - q.y)
}

/// `refinements` uniform (red) refinements of `mesh` ([`Mesh::refine_uniform`], h halves
/// each time) with the circles of `geometry` re-sampled on the true curve: after every
/// refinement each vertex on a segment edge that lies in the band between a circle's polygon
/// chords and the circle (r·cos(π/n) ≤ ‖p − c‖ ≤ r), together with at least two of its
/// segment neighbours, is moved radially onto that circle. This covers the new edge midpoints
/// and the points the mesher inserted on the chords. Circles are the ring polygons with at
/// least 16 vertices at one distance from their centroid (as [`Polygon::circle`] creates
/// them). An energy-type P1 quantity so converges to the value of the circular geometry at
/// O(h²) (the error of an inscribed polygon with edge length h is O(h²) as well), not to the
/// polygon of the coarse mesh. `refinements = 0` returns the mesh unchanged.
///
/// The move is at most the sagitta r·(1 − cos(π/n)) of the coarse polygon, far below the
/// element size; a triangle that would lose its positive orientation is an error.
///
/// Errors ([`Error::InvalidParameter`]): the refined mesh would exceed
/// [`MAX_REFINED_TRIANGLES`] triangles, an inverted triangle after the move, errors of
/// [`Mesh::refine_uniform`].
pub fn refine_uniform_on_circles(
    mesh: &Mesh,
    geometry: &Geometry,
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
    let circles = geometry_circles(geometry);
    let mut m = mesh.clone();
    for _ in 0..refinements {
        let mut fine = m.refine_uniform()?;
        let nv = fine.vertices.len();
        let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for &[a, b] in &fine.segment_edges {
            neighbours[a].push(b);
            neighbours[b].push(a);
        }
        let mut moved = Vec::new();
        for (i, nb) in neighbours.iter().enumerate() {
            if nb.len() < 2 {
                continue;
            }
            let p = fine.vertices[i];
            let circle = circles.iter().find(|cl| {
                cl.in_band(p) && nb.iter().filter(|&&j| cl.in_band(fine.vertices[j])).count() >= 2
            });
            if let Some(cl) = circle {
                let d = dist(p, cl.c);
                let s = cl.r / d;
                moved.push((
                    i,
                    Point2::new(cl.c.x + (p.x - cl.c.x) * s, cl.c.y + (p.y - cl.c.y) * s),
                ));
            }
        }
        for (i, q) in moved {
            fine.vertices[i] = q;
        }
        if let Some(t) = (0..fine.triangles.len()).find(|&t| fine.triangle_area(t) <= 0.0) {
            return Err(Error::InvalidParameter(format!(
                "triangle {t} is inverted after moving the boundary vertices onto the circles"
            )));
        }
        m = fine;
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::ModelKind;
    use crate::mesh::mesh_geometry;

    #[test]
    fn circles_are_found_and_rectangles_are_not() {
        let g = Geometry::new(
            ModelKind::Planar { length_z: 1.0 },
            vec![
                annulus(0, 0, 1.0, 2.0, 64).unwrap(),
                Region::new(
                    RegionId(1),
                    MaterialId(0),
                    Polygon::rectangle(3.0, -1.0, 4.0, 1.0).unwrap(),
                ),
            ],
        )
        .unwrap();
        let mut r: Vec<f64> = geometry_circles(&g).iter().map(|c| c.r).collect();
        r.sort_by(f64::total_cmp);
        assert_eq!(r.len(), 2);
        assert!((r[0] - 1.0).abs() < 1e-12 && (r[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn refined_boundary_vertices_lie_on_the_circles() {
        // Annulus 1 m < r < 2 m with 32 segments next to a square: after two refinements every
        // vertex on a segment edge lies on r = 1 m, r = 2 m (rel 1e-12) or on the square, the
        // triangle count is 16 times the coarse one, and no triangle is inverted.
        let g = Geometry::new(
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
        .unwrap();
        let coarse = mesh_geometry(&g, &MeshOptions::default()).unwrap();
        let fine = refine_uniform_on_circles(&coarse, &g, 2).unwrap();
        assert_eq!(fine.triangles.len(), 16 * coarse.triangles.len());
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
                    "segment vertex at r = {r}"
                );
            }
        }
        assert!(on_square > 0);
        assert!((0..fine.triangles.len()).all(|t| fine.triangle_area(t) > 0.0));
        // Radial projection of the edge midpoints bisects the angles, so each circle is at
        // least as finely sampled as a regular 128-gon (more where the mesher split a chord),
        // whose area is short of πr² by δ = 1 − 128/(2π)·sin(2π/128) = 4.0e-4 (inscribed
        // regular n-gon). Annulus = outer disk − hole: |A − 3π| ≤ δ·(4π + π), relative to 3π
        // at most 5/3·δ = 6.7e-4. Without the move it would stay at the 32-gon value,
        // 6.4e-3 below 3π.
        let pi = std::f64::consts::PI;
        let delta = 1.0 - 128.0 / (2.0 * pi) * (2.0 * pi / 128.0).sin();
        let area = fine.region_area(RegionId(0));
        let rel = area / (3.0 * pi) - 1.0;
        assert!(rel.abs() <= 5.0 / 3.0 * delta, "area {area}, rel {rel}");
    }

    #[test]
    fn too_many_refinements_are_an_error() {
        let g = Geometry::new(
            ModelKind::Planar { length_z: 1.0 },
            vec![disk(0, 0, 1.0, 32).unwrap()],
        )
        .unwrap();
        let coarse = mesh_geometry(&g, &MeshOptions::default()).unwrap();
        assert!(refine_uniform_on_circles(&coarse, &g, 20).is_err());
        assert_eq!(refine_uniform_on_circles(&coarse, &g, 0).unwrap(), coarse);
    }
}
