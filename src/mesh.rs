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
    /// an error ([`Error::NoConvergence`]), so a mesh is never returned half refined. The
    /// input polygons may have at most twice as many vertices, summed over all rings
    /// ([`mesh_geometry`] checks this before meshing).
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

    /// Moves the Steiner points that the mesher inserted on the chords of circle polygons
    /// radially onto their circle (centre in m, radius in m). Used once on a fresh mesh;
    /// [`Mesh::refine_uniform_on_circles`] then keeps every refined boundary vertex on its
    /// circle, so a sampled circle converges to the true one.
    ///
    /// A chord is found from the mesh topology, not from a distance band: a chain of segment
    /// vertices, each with exactly two segment edges and none on a circle, joined by segment
    /// edges to two end vertices `a`, `b` that both lie on circle k (relative tolerance 1e-9)
    /// with ‖a − b‖ < r_k, and all chain vertices on the straight line a–b (within 1e-9·r_k).
    /// Each chain vertex moves to circle k; if the end points lie on several circles the one
    /// nearest to the chain is used. So closely spaced circles (spacing below the chord sag)
    /// are kept apart, and a straight segment between two points of a circle that is not a
    /// short chord (a diameter, a chain with a corner) is never bent. Vertices already on a
    /// circle and all other vertices stay where they are.
    ///
    /// Errors ([`Error::InvalidParameter`]): a radius not finite and > 0 m, a centre not
    /// finite, a segment edge out of range, a triangle inverted by the move.
    pub fn snap_to_circles(&mut self, circles: &[(Point2, f64)]) -> Result<()> {
        check_circles(circles)?;
        if circles.is_empty() {
            return Ok(());
        }
        let nv = self.vertices.len();
        let mut nb: Vec<Vec<usize>> = vec![Vec::new(); nv];
        for &[a, b] in &self.segment_edges {
            if a >= nv || b >= nv {
                return Err(Error::InvalidParameter(format!(
                    "segment edge {a}-{b} refers to a vertex index out of range"
                )));
            }
            nb[a].push(b);
            nb[b].push(a);
        }
        let on_any = |p: Point2| circles.iter().any(|&k| on_circle(p, k));
        let mut visited = vec![false; nv];
        let mut moves: Vec<(usize, Point2)> = Vec::new();
        for v in 0..nv {
            if visited[v] || nb[v].len() != 2 || on_any(self.vertices[v]) {
                continue;
            }
            visited[v] = true;
            let mut chain = vec![v];
            let mut ends = [None; 2];
            for (side, end) in ends.iter_mut().enumerate() {
                let (mut prev, mut cur) = (v, nb[v][side]);
                loop {
                    if cur == v {
                        // Closed ring of non-circle vertices: no circle chord.
                        break;
                    }
                    if nb[cur].len() != 2 || on_any(self.vertices[cur]) {
                        *end = Some(cur);
                        break;
                    }
                    if !visited[cur] {
                        visited[cur] = true;
                        chain.push(cur);
                    }
                    let next = if nb[cur][0] == prev {
                        nb[cur][1]
                    } else {
                        nb[cur][0]
                    };
                    (prev, cur) = (cur, next);
                }
                if end.is_none() {
                    break;
                }
            }
            let (Some(a), Some(b)) = (ends[0], ends[1]) else {
                continue;
            };
            let (pa, pb) = (self.vertices[a], self.vertices[b]);
            let chord = dist(pa, pb);
            let on_line = |p: Point2, r: f64| -> bool {
                let cross = (pb.x - pa.x) * (p.y - pa.y) - (pb.y - pa.y) * (p.x - pa.x);
                cross.abs() <= ON_CIRCLE_REL_TOL * r * chord
            };
            let gap = |k: (Point2, f64)| -> f64 {
                chain
                    .iter()
                    .map(|&i| (dist(self.vertices[i], k.0) - k.1).abs())
                    .fold(0.0, f64::max)
            };
            let best = circles
                .iter()
                .copied()
                .filter(|&k| {
                    a != b
                        && on_circle(pa, k)
                        && on_circle(pb, k)
                        && chord < k.1
                        && chain.iter().all(|&i| on_line(self.vertices[i], k.1))
                })
                .min_by(|&k, &l| gap(k).total_cmp(&gap(l)));
            if let Some(k) = best {
                for &i in &chain {
                    if let Some(q) = project(self.vertices[i], k) {
                        moves.push((i, q));
                    }
                }
            }
        }
        for (i, q) in moves {
            self.vertices[i] = q;
        }
        if let Some(t) = (0..self.triangles.len()).find(|&t| self.triangle_area(t) <= 0.0) {
            return Err(Error::InvalidParameter(format!(
                "triangle {t} is inverted after snapping the boundary onto the circles"
            )));
        }
        Ok(())
    }

    /// Uniform refinement ([`Mesh::refine_uniform`]) that keeps curved boundaries on their
    /// true circles: the midpoint of a segment edge a–b whose two end points lie on circle k
    /// (centre in m, radius in m; relative distance tolerance 1e-9) with ‖a − b‖ < r_k is
    /// moved radially onto that circle (the nearest such circle if there are several).
    /// Without this a refinement study converges to the polygon, not the circle. The moved
    /// midpoint shifts by the chord sag ≈ h²/(8r), far less than the element size, so no
    /// triangle is inverted for meshes with segments shorter than the radius. Call
    /// [`Mesh::snap_to_circles`] once on the unrefined mesh so that its chord Steiner points
    /// lie on the circles too.
    ///
    /// Errors: as [`Mesh::refine_uniform`]; [`Error::InvalidParameter`] when a triangle
    /// becomes inverted or degenerate by the projection, or a circle has a radius that is not
    /// finite and > 0 m.
    pub fn refine_uniform_on_circles(&self, circles: &[(Point2, f64)]) -> Result<Mesh> {
        check_circles(circles)?;
        let n0 = self.vertices.len();
        let mut fine = self.refine_uniform()?;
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
            let (pa, pb, p) = (fine.vertices[a], fine.vertices[b], fine.vertices[m]);
            let best = circles
                .iter()
                .copied()
                .filter(|&k| on_circle(pa, k) && on_circle(pb, k) && dist(pa, pb) < k.1)
                .min_by(|&k, &l| {
                    (dist(p, k.0) - k.1)
                        .abs()
                        .total_cmp(&(dist(p, l.0) - l.1).abs())
                });
            if let Some(q) = best.and_then(|k| project(p, k)) {
                fine.vertices[m] = q;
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

/// Relative tolerance (dimensionless) for "a vertex lies on a circle": |‖p − c‖ − r| ≤ tol·r.
const ON_CIRCLE_REL_TOL: f64 = 1e-9;

fn dist(p: Point2, q: Point2) -> f64 {
    (p.x - q.x).hypot(p.y - q.y)
}

fn on_circle(p: Point2, (c, r): (Point2, f64)) -> bool {
    (dist(p, c) - r).abs() <= ON_CIRCLE_REL_TOL * r
}

/// Radial projection of `p` onto the circle (centre, radius in m); `None` at the centre.
fn project(p: Point2, (c, r): (Point2, f64)) -> Option<Point2> {
    let d = dist(p, c);
    (d > 0.0).then(|| Point2::new(c.x + (p.x - c.x) * r / d, c.y + (p.y - c.y) * r / d))
}

/// Checks that every circle has a finite centre and a finite radius > 0 m.
fn check_circles(circles: &[(Point2, f64)]) -> Result<()> {
    match circles
        .iter()
        .find(|(c, r)| !(*r > 0.0 && r.is_finite() && c.x.is_finite() && c.y.is_finite()))
    {
        Some((c, r)) => Err(Error::InvalidParameter(format!(
            "circle radius must be finite and > 0 m and the centre finite, got r = {r} m, \
             centre ({}, {}) m",
            c.x, c.y
        ))),
        None => Ok(()),
    }
}

/// Meshes a geometry: CDT of all region polygons, quality refinement, region tagging.
///
/// Errors ([`Error::InvalidParameter`]): invalid geometry (see [`Geometry::validate`]),
/// crossing polygon edges (self-intersection or overlapping regions), a part of the plane
/// claimed by two regions, invalid options, more than `2 · max_steiner_points` polygon
/// vertices summed over all rings (a ring shared by two regions counts twice), checked before
/// anything is inserted. [`Error::NoConvergence`] when the refinement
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

    // Input vertices are checked against the same budget as the Steiner points before any is
    // inserted: a template asked for an extreme ratio of sizes (e.g. a skin depth of 1e-300 m)
    // would otherwise allocate without bound and abort the process.
    let n_input: usize = geometry
        .regions
        .iter()
        .flat_map(|r| r.rings())
        .map(|ring| ring.vertices().len())
        .sum();
    // A ring between two regions is the outer boundary of one and a hole of the other, so it
    // is counted twice here: compare with twice the budget.
    if n_input > 2 * options.max_steiner_points {
        return Err(Error::InvalidParameter(format!(
            "geometry has {n_input} polygon vertices (shared rings counted twice), more than \
             twice the mesh limit of {} points; use a coarser fineness or less extreme sizes",
            options.max_steiner_points
        )));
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

    add_frame_if_hull_unconstrained(&mut cdt)?;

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

/// Relative margin of the frame around the geometry's bounding box (fraction of the larger
/// bounding-box side) used by [`add_frame_if_hull_unconstrained`].
const FRAME_MARGIN: f64 = 0.5;

/// Encloses the geometry in a constrained rectangular frame when the convex hull of the
/// input is not made of polygon edges only (a concave outer boundary).
///
/// Why: spade treats convex-hull edges as fixed segments during refinement, although they are
/// not part of the input. In a concave pocket the hull edge and the polygon edges meet at
/// angles that are not input angles of the geometry and can be arbitrarily small (a polygon
/// vertex almost on the hull line gives a sliver pocket, GitHub issue #80). Delaunay
/// refinement has no termination guarantee there (Ruppert's analysis needs every angle between
/// fixed segments to be an input angle; the small-angle exemptions of spade only know input
/// segments), and the refinement loops until the Steiner cap. With the frame the hull is the
/// frame (90° corners, far from the geometry), the pocket is bounded by polygon edges only and
/// its former hull edge is an ordinary, flippable edge. The faces between the geometry and
/// the frame belong to no region and are dropped by [`extract`], so the frame never appears in
/// the output mesh.
fn add_frame_if_hull_unconstrained(cdt: &mut Cdt) -> Result<()> {
    if cdt.convex_hull().all(|e| e.is_constraint_edge()) {
        return Ok(());
    }
    let (mut x0, mut y0) = (f64::INFINITY, f64::INFINITY);
    let (mut x1, mut y1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for v in cdt.vertices() {
        let p = v.position();
        (x0, y0, x1, y1) = (x0.min(p.x), y0.min(p.y), x1.max(p.x), y1.max(p.y));
    }
    let m = FRAME_MARGIN * (x1 - x0).max(y1 - y0);
    let corners = [
        (x0 - m, y0 - m),
        (x1 + m, y0 - m),
        (x1 + m, y1 + m),
        (x0 - m, y1 + m),
    ];
    let mut handles = Vec::with_capacity(4);
    for (x, y) in corners {
        handles.push(
            cdt.insert(spade::Point2::new(x, y))
                .map_err(|e| Error::InvalidParameter(format!("mesh frame ({x}, {y}) m: {e}")))?,
        );
    }
    for i in 0..4 {
        if cdt
            .try_add_constraint(handles[i], handles[(i + 1) % 4])
            .is_empty()
        {
            return Err(Error::InvalidParameter(
                "mesh frame edge crosses a polygon edge".into(),
            ));
        }
    }
    Ok(())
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
