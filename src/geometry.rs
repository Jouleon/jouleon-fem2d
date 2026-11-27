//! Geometry of a 2D field model: points, polygons, regions and the model kind.
//!
//! All coordinates are in metres (m). A model is a set of [`Region`]s. Each region is one
//! polygon (`outer`) with optional `holes` and carries a [`RegionId`] and a [`MaterialId`].
//! Regions must not overlap; touching regions share boundary segments (fully or in part,
//! T-junctions are allowed). An inclusion (e.g. a conductor in air) is modelled as a hole in
//! the surrounding region plus a separate region that fills the hole.

use jouleon_core::{Error, Result};

/// A point in the model plane.
///
/// Planar models: `x`, `y` in m. Axisymmetric models: `x` is the radius r ≥ 0 in m and `y` is
/// the axial coordinate z in m.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point2 {
    /// x coordinate (planar) or radius r (axisymmetric), m.
    pub x: f64,
    /// y coordinate (planar) or axial coordinate z (axisymmetric), m.
    pub y: f64,
}

impl Point2 {
    /// Creates a point from coordinates in m.
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// A simple closed polygon (ring). The closing edge from the last to the first vertex is
/// implicit; do not repeat the first vertex at the end.
///
/// Orientation (clockwise or counter-clockwise) does not matter. The polygon must be simple
/// (no self-intersections); this is checked when the geometry is meshed.
#[derive(Debug, Clone, PartialEq)]
pub struct Polygon {
    vertices: Vec<Point2>,
}

impl Polygon {
    /// Creates a polygon from its vertices in m.
    ///
    /// Errors: fewer than 3 vertices, non-finite coordinates, repeated consecutive vertices
    /// (including last = first), or zero enclosed area.
    pub fn new(vertices: Vec<Point2>) -> Result<Self> {
        if vertices.len() < 3 {
            return Err(Error::InvalidParameter(format!(
                "polygon needs at least 3 vertices, got {}",
                vertices.len()
            )));
        }
        if vertices
            .iter()
            .any(|p| !p.x.is_finite() || !p.y.is_finite())
        {
            return Err(Error::InvalidParameter(
                "polygon vertex with non-finite coordinate".into(),
            ));
        }
        let n = vertices.len();
        for i in 0..n {
            if vertices[i] == vertices[(i + 1) % n] {
                return Err(Error::InvalidParameter(format!(
                    "polygon has repeated consecutive vertex at index {i} \
                     (do not repeat the first vertex at the end)"
                )));
            }
        }
        let poly = Self { vertices };
        if poly.signed_area() == 0.0 {
            return Err(Error::InvalidParameter("polygon has zero area".into()));
        }
        Ok(poly)
    }

    /// Axis-aligned rectangle with corners (`x0`, `y0`) and (`x1`, `y1`) in m.
    ///
    /// Errors: zero width or height, non-finite input.
    pub fn rectangle(x0: f64, y0: f64, x1: f64, y1: f64) -> Result<Self> {
        Self::new(vec![
            Point2::new(x0, y0),
            Point2::new(x1, y0),
            Point2::new(x1, y1),
            Point2::new(x0, y1),
        ])
    }

    /// Regular polygon with `n` vertices inscribed in the circle of `radius` (m) around
    /// `center` (m); the first vertex lies at angle 0. Polygonal approximation of a circle.
    ///
    /// The enclosed area is A_n = n/2 · r² · sin(2π/n) (closed form for an inscribed regular
    /// n-gon), which tends to π r² for n → ∞.
    ///
    /// Errors: `n < 3`, `radius ≤ 0` or non-finite input.
    pub fn circle(center: Point2, radius: f64, n: usize) -> Result<Self> {
        if n < 3 || radius.is_nan() || radius <= 0.0 || !radius.is_finite() {
            return Err(Error::InvalidParameter(format!(
                "circle needs n ≥ 3 and radius > 0 m, got n = {n}, radius = {radius} m"
            )));
        }
        let vertices = (0..n)
            .map(|i| {
                let phi = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                Point2::new(center.x + radius * phi.cos(), center.y + radius * phi.sin())
            })
            .collect();
        Self::new(vertices)
    }

    /// The vertices in m, without a repeated closing vertex.
    pub fn vertices(&self) -> &[Point2] {
        &self.vertices
    }

    /// Edges as (start, end) pairs, including the closing edge.
    pub fn edges(&self) -> impl Iterator<Item = (Point2, Point2)> + '_ {
        let n = self.vertices.len();
        (0..n).map(move |i| (self.vertices[i], self.vertices[(i + 1) % n]))
    }

    /// Signed area in m² (shoelace formula); positive for counter-clockwise orientation.
    pub fn signed_area(&self) -> f64 {
        let n = self.vertices.len();
        // Shift by the first vertex to reduce cancellation for models far from the origin.
        let o = self.vertices[0];
        let mut s = 0.0;
        for i in 1..n - 1 {
            let a = self.vertices[i];
            let b = self.vertices[i + 1];
            s += (a.x - o.x) * (b.y - o.y) - (b.x - o.x) * (a.y - o.y);
        }
        0.5 * s
    }

    /// Enclosed area in m² (absolute value of [`Polygon::signed_area`]).
    pub fn area(&self) -> f64 {
        self.signed_area().abs()
    }

    /// Point-in-polygon test (crossing number). Points exactly on the boundary may be
    /// reported either way; callers only use it for points strictly inside or outside.
    pub fn contains(&self, p: Point2) -> bool {
        let mut inside = false;
        let n = self.vertices.len();
        let mut j = n - 1;
        for i in 0..n {
            let a = self.vertices[i];
            let b = self.vertices[j];
            if (a.y > p.y) != (b.y > p.y) {
                let x_cross = a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x);
                if p.x < x_cross {
                    inside = !inside;
                }
            }
            j = i;
        }
        inside
    }

    /// Whether `p` lies within distance `tol` (m) of the polygon boundary.
    pub fn on_boundary(&self, p: Point2, tol: f64) -> bool {
        self.edges()
            .any(|(a, b)| distance_to_segment(p, a, b) <= tol)
    }

    /// Axis-aligned bounding box as (min, max) in m.
    pub fn bounding_box(&self) -> (Point2, Point2) {
        let mut lo = self.vertices[0];
        let mut hi = lo;
        for p in &self.vertices {
            lo.x = lo.x.min(p.x);
            lo.y = lo.y.min(p.y);
            hi.x = hi.x.max(p.x);
            hi.y = hi.y.max(p.y);
        }
        (lo, hi)
    }
}

/// Euclidean distance (m) from `p` to the segment `a`–`b`.
pub(crate) fn distance_to_segment(p: Point2, a: Point2, b: Point2) -> f64 {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let len2 = dx * dx + dy * dy;
    let t = if len2 > 0.0 {
        (((p.x - a.x) * dx + (p.y - a.y) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (qx, qy) = (a.x + t * dx, a.y + t * dy);
    ((p.x - qx).powi(2) + (p.y - qy).powi(2)).sqrt()
}

/// Identifier of a region; unique within a [`Geometry`]. Every mesh triangle carries the id
/// of the region it lies in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RegionId(pub u32);

/// Material tag of a region. The mapping from tag to material properties (σ in S/m, μ_r, ε_r)
/// belongs to the formulation layer; several regions may share one material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MaterialId(pub u32);

/// A region: polygon with optional holes, a region id and a material tag.
#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    /// Unique region id.
    pub id: RegionId,
    /// Material tag.
    pub material: MaterialId,
    /// Outer boundary (m).
    pub outer: Polygon,
    /// Holes (m). Each hole lies inside `outer`; holes do not overlap each other. A hole may be
    /// filled by another region (inclusion) or left empty (not part of the domain).
    pub holes: Vec<Polygon>,
}

impl Region {
    /// Region without holes.
    pub fn new(id: RegionId, material: MaterialId, outer: Polygon) -> Self {
        Self {
            id,
            material,
            outer,
            holes: Vec::new(),
        }
    }

    /// Adds a hole (builder style).
    pub fn with_hole(mut self, hole: Polygon) -> Self {
        self.holes.push(hole);
        self
    }

    /// Area in m²: area of `outer` minus the areas of the holes.
    pub fn area(&self) -> f64 {
        self.outer.area() - self.holes.iter().map(Polygon::area).sum::<f64>()
    }

    /// Whether `p` lies strictly inside the region (inside `outer`, outside every hole).
    /// Boundary points may be reported either way.
    pub fn contains(&self, p: Point2) -> bool {
        self.outer.contains(p) && !self.holes.iter().any(|h| h.contains(p))
    }

    /// All rings (outer first, then holes).
    pub fn rings(&self) -> impl Iterator<Item = &Polygon> {
        std::iter::once(&self.outer).chain(self.holes.iter())
    }
}

/// How the 2D model maps to 3D.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ModelKind {
    /// Planar (Cartesian) model: field in the x-y plane, currents along z, model depth
    /// `length_z` in m (> 0). Per-unit-length results are multiplied by `length_z`.
    Planar {
        /// Model depth along z, m (> 0).
        length_z: f64,
    },
    /// Axisymmetric model: x = r ≥ 0 (m), y = z (m), field in the r-z plane, currents along φ.
    /// The symmetry axis is the line r = 0.
    Axisymmetric,
}

/// A complete 2D model geometry: model kind plus non-overlapping regions.
#[derive(Debug, Clone, PartialEq)]
pub struct Geometry {
    /// Planar or axisymmetric.
    pub kind: ModelKind,
    /// Regions; ids must be unique.
    pub regions: Vec<Region>,
}

impl Geometry {
    /// Creates a geometry and checks it with [`Geometry::validate`].
    pub fn new(kind: ModelKind, regions: Vec<Region>) -> Result<Self> {
        let g = Self { kind, regions };
        g.validate()?;
        Ok(g)
    }

    /// Total area of all regions in m².
    pub fn area(&self) -> f64 {
        self.regions.iter().map(Region::area).sum()
    }

    /// Characteristic length scale in m: the diagonal of the bounding box of all regions.
    pub fn diameter(&self) -> f64 {
        let mut lo = Point2::new(f64::INFINITY, f64::INFINITY);
        let mut hi = Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
        for r in &self.regions {
            let (a, b) = r.outer.bounding_box();
            lo.x = lo.x.min(a.x);
            lo.y = lo.y.min(a.y);
            hi.x = hi.x.max(b.x);
            hi.y = hi.y.max(b.y);
        }
        ((hi.x - lo.x).powi(2) + (hi.y - lo.y).powi(2)).sqrt()
    }

    /// Checks the parts that do not need a triangulation:
    /// at least one region, unique region ids, `length_z > 0` (planar), `r ≥ 0` for every
    /// vertex (axisymmetric), every hole vertex inside or on the outer boundary of its region.
    ///
    /// Crossing segments and overlapping regions are detected while meshing.
    pub fn validate(&self) -> Result<()> {
        if self.regions.is_empty() {
            return Err(Error::InvalidParameter("geometry has no regions".into()));
        }
        match self.kind {
            ModelKind::Planar { length_z } => {
                if !(length_z > 0.0 && length_z.is_finite()) {
                    return Err(Error::InvalidParameter(format!(
                        "planar model depth length_z must be > 0 m, got {length_z} m"
                    )));
                }
            }
            ModelKind::Axisymmetric => {
                for r in &self.regions {
                    if r.rings().flat_map(|p| p.vertices()).any(|p| p.x < 0.0) {
                        return Err(Error::InvalidParameter(format!(
                            "axisymmetric region {} has a vertex with r < 0 m",
                            r.id.0
                        )));
                    }
                }
            }
        }
        let mut ids: Vec<u32> = self.regions.iter().map(|r| r.id.0).collect();
        ids.sort_unstable();
        if let Some(w) = ids.windows(2).find(|w| w[0] == w[1]) {
            return Err(Error::InvalidParameter(format!(
                "duplicate region id {}",
                w[0]
            )));
        }
        // Relative tolerance for "on the boundary": 1e-9 of the model size, far above the
        // rounding error of coordinates (~1e-16 relative) and far below any feature size.
        let tol = 1e-9 * self.diameter();
        for r in &self.regions {
            for h in &r.holes {
                if let Some(p) = h
                    .vertices()
                    .iter()
                    .find(|&&p| !r.outer.contains(p) && !r.outer.on_boundary(p, tol))
                {
                    return Err(Error::InvalidParameter(format!(
                        "hole vertex ({}, {}) m lies outside region {}",
                        p.x, p.y, r.id.0
                    )));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangle_area_and_orientation() {
        let r = Polygon::rectangle(0.0, 0.0, 2e-3, 1e-3).unwrap();
        assert!((r.signed_area() - 2e-6).abs() < 1e-20);
        let cw = Polygon::new(r.vertices().iter().rev().copied().collect()).unwrap();
        assert!((cw.signed_area() + 2e-6).abs() < 1e-20);
    }

    #[test]
    fn circle_area_matches_inscribed_ngon_formula() {
        let n = 64;
        let r = 0.5;
        let c = Polygon::circle(Point2::new(1.0, -2.0), r, n).unwrap();
        let expected = 0.5 * n as f64 * r * r * (2.0 * std::f64::consts::PI / n as f64).sin();
        assert!((c.area() - expected).abs() < 1e-14);
    }

    #[test]
    fn invalid_polygons_are_rejected() {
        assert!(Polygon::new(vec![Point2::new(0.0, 0.0), Point2::new(1.0, 0.0)]).is_err());
        assert!(Polygon::new(vec![
            Point2::new(0.0, 0.0),
            Point2::new(1.0, 0.0),
            Point2::new(2.0, 0.0)
        ])
        .is_err());
        assert!(Polygon::new(vec![
            Point2::new(0.0, 0.0),
            Point2::new(1.0, 0.0),
            Point2::new(1.0, 1.0),
            Point2::new(0.0, 0.0)
        ])
        .is_err());
        assert!(Polygon::new(vec![
            Point2::new(0.0, 0.0),
            Point2::new(f64::NAN, 0.0),
            Point2::new(1.0, 1.0)
        ])
        .is_err());
        assert!(Polygon::circle(Point2::new(0.0, 0.0), 0.0, 8).is_err());
    }

    #[test]
    fn geometry_validation() {
        let sq = Polygon::rectangle(0.0, 0.0, 1.0, 1.0).unwrap();
        let reg = |id| Region::new(RegionId(id), MaterialId(0), sq.clone());
        assert!(Geometry::new(ModelKind::Planar { length_z: 1.0 }, vec![]).is_err());
        assert!(Geometry::new(ModelKind::Planar { length_z: 0.0 }, vec![reg(1)]).is_err());
        assert!(Geometry::new(ModelKind::Planar { length_z: 1.0 }, vec![reg(1), reg(1)]).is_err());
        let left = Polygon::rectangle(-1.0, 0.0, 0.5, 1.0).unwrap();
        assert!(Geometry::new(
            ModelKind::Axisymmetric,
            vec![Region::new(RegionId(0), MaterialId(0), left)]
        )
        .is_err());
        let outside_hole = Polygon::rectangle(2.0, 2.0, 3.0, 3.0).unwrap();
        assert!(Geometry::new(
            ModelKind::Planar { length_z: 1.0 },
            vec![reg(1).with_hole(outside_hole)]
        )
        .is_err());
        let hole = Polygon::rectangle(0.25, 0.25, 0.75, 0.75).unwrap();
        let g = Geometry::new(ModelKind::Axisymmetric, vec![reg(1).with_hole(hole)]).unwrap();
        assert!((g.area() - 0.75).abs() < 1e-15);
    }

    #[test]
    fn region_contains() {
        let r = Region::new(
            RegionId(0),
            MaterialId(0),
            Polygon::rectangle(0.0, 0.0, 1.0, 1.0).unwrap(),
        )
        .with_hole(Polygon::rectangle(0.25, 0.25, 0.75, 0.75).unwrap());
        assert!(r.contains(Point2::new(0.1, 0.1)));
        assert!(!r.contains(Point2::new(0.5, 0.5)));
        assert!(!r.contains(Point2::new(1.5, 0.5)));
    }
}
