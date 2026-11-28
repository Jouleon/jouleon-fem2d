//! Triangle mesh of a [`Geometry`]: constrained Delaunay triangulation (CDT) with Delaunay
//! quality refinement (Ruppert/Chew type), done by the pure-Rust crate `spade`.
//!
//! Every polygon edge of every region is a constraint, so each input segment is the union of
//! mesh edges and every triangle lies in exactly one region. Triangles outside all regions
//! (empty holes, concave pockets of the convex hull) are dropped.
//!
//! References: J. Ruppert, "A Delaunay refinement algorithm for quality 2-dimensional mesh
//! generation", J. Algorithms 18 (1995) 548–585; J. R. Shewchuk, "Delaunay refinement
//! algorithms for triangular mesh generation", Comput. Geom. 22 (2002) 21–74.

use jouleon_core::{Error, Result};
use spade::{AngleLimit, ConstrainedDelaunayTriangulation, RefinementParameters, Triangulation};

use spade::handles::{FixedFaceHandle, InnerTag};

use crate::geometry::{Geometry, MaterialId, Point2, RegionId};

type Cdt = ConstrainedDelaunayTriangulation<spade::Point2<f64>>;

/// Options for [`mesh_geometry`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshOptions {
    /// Target minimum interior angle of every triangle, degrees. Valid range (0, 30];
    /// default 25. Delaunay refinement terminates for limits up to about 20.7° in theory
    /// (Ruppert) and in practice up to 30° (spade documents 30° as the safe maximum).
    /// Triangles at input corners sharper than this limit cannot be improved and keep the
    /// input angle.
    pub min_angle_deg: f64,
    /// Upper bound for the area of every triangle, m². `None`: no area limit (the mesh is
    /// only as fine as the geometry and the angle limit require).
    pub max_area: Option<f64>,
    /// Upper bound for the number of Steiner points the refinement may insert. Reaching it is
    /// an error ([`Error::NoConvergence`]), so a mesh is never returned half refined.
    pub max_steiner_points: usize,
}

impl Default for MeshOptions {
    fn default() -> Self {
        Self {
            min_angle_deg: 25.0,
            max_area: None,
            max_steiner_points: 1_000_000,
        }
    }
}

/// A conforming triangle mesh with P1 connectivity.
///
/// Conformity: no hanging nodes; every interior edge is shared by exactly two triangles, every
/// boundary edge by one. Every polygon edge of the geometry is the union of edges in
/// [`Mesh::segment_edges`].
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    /// Vertex coordinates in m (x, y) or (r, z) for axisymmetric models.
    pub vertices: Vec<Point2>,
    /// Triangles as vertex indices, counter-clockwise (positive signed area).
    pub triangles: Vec<[usize; 3]>,
    /// Region id of every triangle (same length as `triangles`).
    pub triangle_regions: Vec<RegionId>,
    /// Material tag of every triangle (same length as `triangles`), copied from its region.
    pub triangle_materials: Vec<MaterialId>,
    /// Mesh edges (vertex index pairs, smaller index first, sorted) that lie on a polygon edge
    /// of the geometry: region interfaces, hole boundaries and the outer boundary. Boundary
    /// conditions and interface tags attach to these.
    pub segment_edges: Vec<[usize; 2]>,
}

impl Mesh {
    /// Signed area of triangle `t` in m² (positive: counter-clockwise).
    pub fn triangle_area(&self, t: usize) -> f64 {
        let [a, b, c] = self.triangles[t].map(|i| self.vertices[i]);
        0.5 * ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y))
    }

    /// Sum of all triangle areas in m².
    pub fn area(&self) -> f64 {
        (0..self.triangles.len())
            .map(|t| self.triangle_area(t))
            .sum()
    }

    /// Sum of the areas of the triangles of region `id` in m².
    pub fn region_area(&self, id: RegionId) -> f64 {
        (0..self.triangles.len())
            .filter(|&t| self.triangle_regions[t] == id)
            .map(|t| self.triangle_area(t))
            .sum()
    }

    /// The three interior angles of triangle `t` in degrees (law of cosines via `atan2`).
    pub fn triangle_angles_deg(&self, t: usize) -> [f64; 3] {
        let p = self.triangles[t].map(|i| self.vertices[i]);
        let mut out = [0.0; 3];
        for (k, o) in out.iter_mut().enumerate() {
            let a = p[k];
            let b = p[(k + 1) % 3];
            let c = p[(k + 2) % 3];
            let (ux, uy) = (b.x - a.x, b.y - a.y);
            let (vx, vy) = (c.x - a.x, c.y - a.y);
            let cross = ux * vy - uy * vx;
            let dot = ux * vx + uy * vy;
            *o = cross.abs().atan2(dot).to_degrees();
        }
        out
    }

    /// Smallest interior angle over all triangles in degrees.
    pub fn min_angle_deg(&self) -> f64 {
        (0..self.triangles.len())
            .flat_map(|t| self.triangle_angles_deg(t))
            .fold(f64::INFINITY, f64::min)
    }

    /// Longest triangle edge in m (the mesh size h used in a-priori error estimates).
    pub fn max_edge_length(&self) -> f64 {
        let mut h: f64 = 0.0;
        for tri in &self.triangles {
            for k in 0..3 {
                let a = self.vertices[tri[k]];
                let b = self.vertices[tri[(k + 1) % 3]];
                h = h.max(((b.x - a.x).powi(2) + (b.y - a.y).powi(2)).sqrt());
            }
        }
        h
    }

    /// Indices (sorted, unique) of the vertices on the outer boundary of the meshed domain:
    /// the end points of every edge that belongs to exactly one triangle. Edges on interior
    /// region interfaces are shared by two triangles and are not included.
    pub fn boundary_vertices(&self) -> Vec<usize> {
        let mut edges: Vec<[usize; 2]> = Vec::with_capacity(3 * self.triangles.len());
        for tri in &self.triangles {
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                edges.push([a.min(b), a.max(b)]);
            }
        }
        edges.sort_unstable();
        let mut out = Vec::new();
        let mut i = 0;
        while i < edges.len() {
            let mut j = i + 1;
            while j < edges.len() && edges[j] == edges[i] {
                j += 1;
            }
            if j - i == 1 {
                out.extend_from_slice(&edges[i]);
            }
            i = j;
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Indices (sorted, unique) of all vertices of the triangles that belong to one of the
    /// regions `ids`. Used to fix the potential of a conductor region (its interior and its
    /// boundary). Empty when no triangle carries one of the ids.
    pub fn region_vertices(&self, ids: &[RegionId]) -> Vec<usize> {
        let mut out: Vec<usize> = self
            .triangles
            .iter()
            .zip(&self.triangle_regions)
            .filter(|(_, r)| ids.contains(r))
            .flat_map(|(tri, _)| tri.iter().copied())
            .collect();
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Indices (sorted, unique) of the vertices on domain-boundary edges (edges of exactly one
    /// triangle) whose triangle belongs to one of the regions `ids`.
    ///
    /// This selects a boundary by region tag: for an annulus region that closes the domain it
    /// returns the outer circle only, because the inner circle is shared with the neighbouring
    /// region. The edges of an empty hole in one of these regions are domain-boundary edges
    /// too and are included.
    pub fn region_boundary_vertices(&self, ids: &[RegionId]) -> Vec<usize> {
        let mut edges: Vec<([usize; 2], bool)> = Vec::with_capacity(3 * self.triangles.len());
        for (tri, r) in self.triangles.iter().zip(&self.triangle_regions) {
            let tagged = ids.contains(r);
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                edges.push(([a.min(b), a.max(b)], tagged));
            }
        }
        edges.sort_unstable_by_key(|e| e.0);
        let mut out = Vec::new();
        let mut i = 0;
        while i < edges.len() {
            let mut j = i + 1;
            while j < edges.len() && edges[j].0 == edges[i].0 {
                j += 1;
            }
            if j - i == 1 && edges[i].1 {
                out.extend_from_slice(&edges[i].0);
            }
            i = j;
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Uniform ("red") refinement: every triangle is split into four similar triangles by
    /// its edge midpoints. The mesh size h halves, all angles are kept (so the minimum angle
    /// and the mesh quality stay the same), region and material tags are inherited and every
    /// segment edge is split into two segment edges. This is the refinement under which the
    /// a-priori convergence orders of P1 elements are observed.
    ///
    /// Vertex numbering: the old vertices keep their indices; midpoints follow in the order of
    /// the sorted edge list, so the result is deterministic.
    ///
    /// Errors ([`Error::InvalidParameter`]): a triangle index out of range, tag vectors of the
    /// wrong length, or a segment edge that is not an edge of a triangle (only possible for a
    /// mesh assembled by hand; [`mesh_geometry`] never produces one).
    pub fn refine_uniform(&self) -> Result<Mesh> {
        let nt = self.triangles.len();
        if self.triangle_regions.len() != nt || self.triangle_materials.len() != nt {
            return Err(Error::InvalidParameter(
                "mesh tag vectors and triangle list differ in length".into(),
            ));
        }
        if self
            .triangles
            .iter()
            .flatten()
            .any(|&i| i >= self.vertices.len())
        {
            return Err(Error::InvalidParameter(
                "mesh triangle refers to a vertex index out of range".into(),
            ));
        }
        let mut edges: Vec<[usize; 2]> = Vec::with_capacity(3 * self.triangles.len());
        for tri in &self.triangles {
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                edges.push([a.min(b), a.max(b)]);
            }
        }
        edges.sort_unstable();
        edges.dedup();
        let n0 = self.vertices.len();
        let mut vertices = self.vertices.clone();
        vertices.extend(edges.iter().map(|&[a, b]| {
            let (p, q) = (self.vertices[a], self.vertices[b]);
            Point2::new(0.5 * (p.x + q.x), 0.5 * (p.y + q.y))
        }));
        // `edges` is sorted and unique, so the midpoint of an edge is found by binary search.
        let mid = |a: usize, b: usize| -> Result<usize> {
            let e = [a.min(b), a.max(b)];
            edges.binary_search(&e).map(|k| n0 + k).map_err(|_| {
                Error::InvalidParameter(format!("segment edge {a}-{b} is not a triangle edge"))
            })
        };
        let mut triangles = Vec::with_capacity(4 * self.triangles.len());
        let mut triangle_regions = Vec::with_capacity(4 * self.triangles.len());
        let mut triangle_materials = Vec::with_capacity(4 * self.triangles.len());
        for (t, &[a, b, c]) in self.triangles.iter().enumerate() {
            let (ab, bc, ca) = (mid(a, b)?, mid(b, c)?, mid(c, a)?);
            // Same orientation as the parent (counter-clockwise).
            for child in [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]] {
                triangles.push(child);
                triangle_regions.push(self.triangle_regions[t]);
                triangle_materials.push(self.triangle_materials[t]);
            }
        }
        let mut segment_edges = Vec::with_capacity(2 * self.segment_edges.len());
        for &[a, b] in &self.segment_edges {
            let m = mid(a, b)?;
            segment_edges.push([a.min(m), a.max(m)]);
            segment_edges.push([b.min(m), b.max(m)]);
        }
        segment_edges.sort_unstable();
        Ok(Mesh {
            vertices,
            triangles,
            triangle_regions,
            triangle_materials,
            segment_edges,
        })
    }

    /// Moves every vertex of a segment edge that lies within `tol` (m) of one of the circles
    /// (centre in m, radius in m, tolerance in m) radially onto that circle. Used once on a
    /// fresh mesh so that the Steiner points the refinement inserted on the chords of a circle
    /// polygon lie on the circle too; then [`Mesh::refine_uniform_on_circles`] keeps them there.
    /// Choose `tol` slightly above the chord sag r·(1 − cos(π/n)) of the circle polygon and
    /// below the distance to the nearest other constraint ring.
    ///
    /// Errors ([`Error::InvalidParameter`]): a radius not finite and > 0 m, a negative or
    /// non-finite tolerance, a triangle inverted by the move.
    pub fn snap_to_circles(&mut self, circles: &[(Point2, f64, f64)]) -> Result<()> {
        if let Some(&(_, r, tol)) = circles
            .iter()
            .find(|(_, r, t)| !(*r > 0.0 && r.is_finite() && *t >= 0.0 && t.is_finite()))
        {
            return Err(Error::InvalidParameter(format!(
                "circle radius must be finite and > 0 m and the tolerance >= 0 m, got {r} m, \
                 {tol} m"
            )));
        }
        let mut seg = vec![false; self.vertices.len()];
        for &[a, b] in &self.segment_edges {
            seg[a] = true;
            seg[b] = true;
        }
        for (v, _) in seg.iter().enumerate().filter(|(_, s)| **s) {
            let p = self.vertices[v];
            for &(c, r, tol) in circles {
                let d = (p.x - c.x).hypot(p.y - c.y);
                if (d - r).abs() <= tol && d > 0.0 {
                    self.vertices[v] =
                        Point2::new(c.x + (p.x - c.x) * r / d, c.y + (p.y - c.y) * r / d);
                    break;
                }
            }
        }
        for t in 0..self.triangles.len() {
            if self.triangle_area(t) <= 0.0 {
                return Err(Error::InvalidParameter(format!(
                    "triangle {t} is inverted after snapping the boundary onto the circles"
                )));
            }
        }
        Ok(())
    }

    /// Uniform refinement ([`Mesh::refine_uniform`]) that keeps curved boundaries on their
    /// true circles: the midpoint of a segment edge whose two end points lie on one of the
    /// `circles` (centre in m, radius in m; relative distance tolerance 1e-9) is moved radially
    /// onto that circle. Without this a refinement study converges to the polygon, not the
    /// circle. The moved midpoint shifts by the chord sag ≈ h²/(8r), far less than the element
    /// size, so no triangle is inverted for meshes with segments shorter than the radius.
    ///
    /// Errors: as [`Mesh::refine_uniform`]; [`Error::InvalidParameter`] when a triangle
    /// becomes inverted or degenerate by the projection, or a circle has a radius that is not
    /// finite and > 0 m.
    pub fn refine_uniform_on_circles(&self, circles: &[(Point2, f64)]) -> Result<Mesh> {
        if let Some((_, r)) = circles.iter().find(|(_, r)| !(*r > 0.0 && r.is_finite())) {
            return Err(Error::InvalidParameter(format!(
                "circle radius must be finite and > 0 m, got {r}"
            )));
        }
        let n0 = self.vertices.len();
        let mut fine = self.refine_uniform()?;
        let on = |p: Point2, (c, r): (Point2, f64)| -> bool {
            ((p.x - c.x).hypot(p.y - c.y) - r).abs() <= 1e-9 * r
        };
        // Each new segment vertex m has two segment edges whose other ends are the parent edge.
        let mut parents: Vec<[usize; 2]> = vec![[usize::MAX; 2]; fine.vertices.len()];
        for &[a, b] in &fine.segment_edges {
            let (old, new) = if a < n0 { (a, b) } else { (b, a) };
            if new >= n0 && old < n0 {
                let p = &mut parents[new];
                if p[0] == usize::MAX {
                    p[0] = old;
                } else {
                    p[1] = old;
                }
            }
        }
        for (m, [a, b]) in parents.into_iter().enumerate() {
            if b == usize::MAX {
                continue;
            }
            let (pa, pb) = (fine.vertices[a], fine.vertices[b]);
            if let Some(&(c, r)) = circles.iter().find(|&&k| on(pa, k) && on(pb, k)) {
                let p = fine.vertices[m];
                let d = (p.x - c.x).hypot(p.y - c.y);
                if d > 0.0 {
                    fine.vertices[m] =
                        Point2::new(c.x + (p.x - c.x) * r / d, c.y + (p.y - c.y) * r / d);
                }
            }
        }
        for t in 0..fine.triangles.len() {
            if fine.triangle_area(t) <= 0.0 {
                return Err(Error::InvalidParameter(format!(
                    "triangle {t} is inverted after projecting the refined boundary onto the \
                     circles"
                )));
            }
        }
        Ok(fine)
    }
}

/// Meshes a geometry: CDT of all region polygons, quality refinement, region tagging.
///
/// Errors ([`Error::InvalidParameter`]): invalid geometry (see [`Geometry::validate`]),
/// crossing polygon edges (self-intersection or overlapping regions), a part of the plane
/// claimed by two regions, invalid options. [`Error::NoConvergence`] when the refinement
/// needs more than `max_steiner_points` Steiner points.
pub fn mesh_geometry(geometry: &Geometry, options: &MeshOptions) -> Result<Mesh> {
    geometry.validate()?;
    if !(options.min_angle_deg > 0.0 && options.min_angle_deg <= 30.0) {
        return Err(Error::InvalidParameter(format!(
            "min_angle_deg must be in (0, 30] degrees, got {}",
            options.min_angle_deg
        )));
    }
    if let Some(a) = options.max_area {
        if !(a > 0.0 && a.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "max_area must be > 0 m², got {a} m²"
            )));
        }
    }

    let mut cdt = Cdt::new();
    for region in &geometry.regions {
        for ring in region.rings() {
            let mut handles = Vec::with_capacity(ring.vertices().len());
            for p in ring.vertices() {
                let h = cdt.insert(spade::Point2::new(p.x, p.y)).map_err(|e| {
                    Error::InvalidParameter(format!("vertex ({}, {}) m: {e}", p.x, p.y))
                })?;
                handles.push(h);
            }
            let n = handles.len();
            for i in 0..n {
                let (from, to) = (handles[i], handles[(i + 1) % n]);
                if from == to {
                    return Err(Error::InvalidParameter(format!(
                        "region {}: two polygon vertices coincide",
                        region.id.0
                    )));
                }
                if cdt.exists_constraint(from, to) {
                    continue;
                }
                // `try_add_constraint` returns an empty list and changes nothing when the new
                // edge would cross an existing constraint edge.
                if cdt.try_add_constraint(from, to).is_empty() {
                    let (a, b) = (ring.vertices()[i], ring.vertices()[(i + 1) % n]);
                    return Err(Error::InvalidParameter(format!(
                        "region {}: edge ({}, {}) – ({}, {}) m crosses another polygon edge \
                         (self-intersection or overlapping regions)",
                        region.id.0, a.x, a.y, b.x, b.y
                    )));
                }
            }
        }
    }

    let mut params = RefinementParameters::<f64>::new()
        .with_angle_limit(AngleLimit::from_deg(options.min_angle_deg))
        .with_max_additional_vertices(options.max_steiner_points);
    if let Some(a) = options.max_area {
        params = params.with_max_allowed_area(a);
    }
    let n_before = cdt.num_vertices();
    let result = cdt.refine(params);
    if !result.refinement_complete {
        return Err(Error::NoConvergence {
            iterations: cdt.num_vertices() - n_before,
        });
    }

    extract(geometry, &cdt)
}

/// Groups the inner faces into components separated by constraint edges, assigns each
/// component to the region that contains it and builds the output mesh.
fn extract(geometry: &Geometry, cdt: &Cdt) -> Result<Mesh> {
    let n_faces = cdt.num_all_faces();
    let mut component = vec![usize::MAX; n_faces];
    let mut components: Vec<Vec<FixedFaceHandle<InnerTag>>> = Vec::new();
    for face in cdt.inner_faces() {
        let start = face.fix().index();
        if component[start] != usize::MAX {
            continue;
        }
        let c = components.len();
        let mut members = vec![face.fix()];
        component[start] = c;
        let mut stack = vec![face];
        while let Some(f) = stack.pop() {
            for e in f.adjacent_edges() {
                if cdt.is_constraint_edge(e.fix().as_undirected()) {
                    continue;
                }
                if let Some(nb) = e.rev().face().as_inner() {
                    let i = nb.fix().index();
                    if component[i] == usize::MAX {
                        component[i] = c;
                        members.push(nb.fix());
                        stack.push(nb);
                    }
                }
            }
        }
        components.push(members);
    }

    // Classify each component by the centroid of its largest triangle: that point lies
    // strictly inside the component and far from its boundary compared to rounding errors.
    let mut component_region: Vec<Option<usize>> = Vec::with_capacity(components.len());
    for members in &components {
        let mut best = (f64::NEG_INFINITY, Point2::new(0.0, 0.0));
        for &fi in members {
            let f = cdt.face(fi);
            let a = f.area();
            if a > best.0 {
                let [p, q, r] = f.positions();
                best = (
                    a,
                    Point2::new((p.x + q.x + r.x) / 3.0, (p.y + q.y + r.y) / 3.0),
                );
            }
        }
        let c = best.1;
        let mut owner = None;
        for (ri, region) in geometry.regions.iter().enumerate() {
            if region.contains(c) {
                if let Some(other) = owner {
                    let other: usize = other;
                    return Err(Error::InvalidParameter(format!(
                        "regions {} and {} overlap near ({}, {}) m; model an inclusion as a \
                         hole in the surrounding region",
                        geometry.regions[other].id.0, region.id.0, c.x, c.y
                    )));
                }
                owner = Some(ri);
            }
        }
        component_region.push(owner);
    }

    let mut vertex_map = vec![usize::MAX; cdt.num_vertices()];
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut triangle_regions = Vec::new();
    let mut triangle_materials = Vec::new();
    let mut segment_edges = Vec::new();
    // Iterate faces in spade's index order so the output is deterministic.
    for face in cdt.inner_faces() {
        let Some(ri) = component_region[component[face.fix().index()]] else {
            continue;
        };
        let tri = face.vertices().map(|v| {
            let vi = v.fix().index();
            if vertex_map[vi] == usize::MAX {
                let p = v.position();
                vertices.push(Point2::new(p.x, p.y));
                vertex_map[vi] = vertices.len() - 1;
            }
            vertex_map[vi]
        });
        for e in face.adjacent_edges() {
            if cdt.is_constraint_edge(e.fix().as_undirected()) {
                let [a, b] = e.vertices().map(|v| vertex_map[v.fix().index()]);
                segment_edges.push([a.min(b), a.max(b)]);
            }
        }
        triangles.push(tri);
        triangle_regions.push(geometry.regions[ri].id);
        triangle_materials.push(geometry.regions[ri].material);
    }
    segment_edges.sort_unstable();
    segment_edges.dedup();

    if triangles.is_empty() {
        return Err(Error::InvalidParameter(
            "mesh has no triangles inside any region".into(),
        ));
    }
    Ok(Mesh {
        vertices,
        triangles,
        triangle_regions,
        triangle_materials,
        segment_edges,
    })
}
