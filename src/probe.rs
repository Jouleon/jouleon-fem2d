//! Field values at points (field probe): the potential and its gradient at arbitrary points
//! of a P1 solution, e.g. B at a sensor position or E across an insulation gap.
//!
//! **Potential.** The P1 interpolant in the triangle that contains the point
//! ([`MeshProbe::value`]); second order in the element size h.
//!
//! **Gradient.** The gradient of a P1 solution is constant per triangle and only first order
//! in h. The probe recovers a continuous gradient instead (polynomial preserving recovery,
//! Zhang & Naga 2005): at each vertex of the containing triangle a quadratic polynomial is
//! fitted by least squares to the nodal potentials of the surrounding vertices, its gradient
//! at the vertex is the recovered nodal gradient, and the three nodal gradients are
//! interpolated linearly to the point ([`MeshProbe::gradient`]).
//!
//! - The fit uses the vertices of one to three rings of triangles around the vertex (the
//!   smallest number that gives at least seven vertices and a fit of full rank).
//! - Only triangles of the same *group* as the containing triangle are used
//!   ([`MeshProbe::new`]). A field gradient jumps where the material changes (∇A where μ
//!   changes, ∇φ where ε changes and at conductor surfaces); a fit across such a boundary
//!   would smear the jump. The physics functions below group by material, and electrostatics
//!   also keeps conductors apart from the dielectric.
//! - If no fit of full rank exists (fewer than seven vertices in the group around the vertex),
//!   the area-weighted mean of the P1 gradients of the group's triangles at the vertex is
//!   used (first order).
//!
//! **Accuracy.** For nodal values of a quadratic polynomial the recovered gradient is exact
//! at every point, on any mesh, wherever the three vertices of the triangle have a fit (the
//! fit reproduces the polynomial). For a smooth field the
//! error of the fit itself is second order in h, also next to a group boundary (the fit is
//! one-sided there). The error of the nodal potentials adds to it, divided by h; on the
//! graded template meshes the result lies between first and second order. Measured against
//! closed forms (`tests/probe_verification.rs`, 400 points):
//!
//! - round wire, air around the conductor (Ampère's law): 0.18 % RMS, 1.2 % worst point
//!   (at the conductor surface; below 0.5 % from 0.3 radii away) at the default mesh; the RMS
//!   error falls by a factor 3.6 with each refinement;
//! - round wire, inside the conductor (Bessel solution): 1 to 1.4 % of the surface field up
//!   to a/δ = 1.4, up to 5 % in the skin layer for a/δ of 6 to 20 at the default mesh; 1.4 %
//!   after one refinement;
//! - coaxial capacitor (E = V/(r ln(b/a)), 2880 points): E up to 2.0 % next to the inner
//!   conductor and 1.2 % further out at the default mesh, 0.75 % after one refinement; the
//!   potential within 0.35 % of the applied voltage (P1 interpolation, h²/8·|φ''|), 0.1 %
//!   after one refinement.
//!
//! In smooth field regions that is about ten times closer than the element gradient. Refine
//! once where a point value matters. A layer needs two to three elements across it: with a
//! single element the fit has too few rows of nodes and the error leaves the ranges above. At a field singularity (re-entrant corner, edge of a thin conductor) the
//! field itself is unbounded and no point value converges; probe at a distance of a few
//! elements. A point on an edge between two groups is assigned to one of the two triangles;
//! the returned region id says which side was evaluated.
//!
//! **Planar models** for [`probe_magnetostatic`], [`probe_eddy`] and [`probe_electrostatic`]:
//! B = (∂A_z/∂y, −∂A_z/∂x) and E = −∇φ in Cartesian coordinates.
//! [`probe_electrostatic_axisymmetric`] gives E = −(∂φ/∂r, ∂φ/∂z) of an axisymmetric model
//! (x = r, y = z). The potential is even in r, so a patch that reaches the axis is fitted
//! together with its mirror image at r = 0 ([`MeshProbe::with_axis_symmetry`]); without it the
//! fit is one-sided at the axis, and E_r on the axis was off by 0.66 % of |E| at a mesh where
//! the mirrored fit is within 0.1 % everywhere, axis included
//! (`tests/axisymmetric_electrostatics.rs`). Near the axis φ and E still converge at order h²,
//! but with a larger error constant than elsewhere (the 2π·r weight is small there).
//!
//! Reference: Z. Zhang, A. Naga, "A new finite element gradient recovery method:
//! superconvergence property", SIAM J. Sci. Comput. 26 (2005), 1192–1213.

use jouleon_core::{Error, Result};
use num_complex::Complex64;

use crate::electrostatics::ElectrostaticProblem;
use crate::fe::P1Element;
use crate::geometry::{Point2, RegionId};
use crate::mesh::Mesh;

/// Tolerance of the point location in barycentric coordinates (dimensionless): a point this
/// far outside a triangle still counts as inside (points on the mesh boundary).
const BARY_TOL: f64 = 1e-9;
/// Largest number of triangle rings of a recovery patch (count).
const MAX_RINGS: usize = 3;
/// Smallest number of vertices of a recovery patch before a fit is tried (count): one more
/// than the six coefficients of a quadratic.
const MIN_PATCH_VERTICES: usize = 7;
/// A column of the fit matrix whose part orthogonal to the previous columns is below this
/// fraction of its norm makes the fit rank deficient (dimensionless).
const RANK_TOL: f64 = 1e-6;
/// Group of the conductor and ground regions in [`probe_electrostatic`].
const CONDUCTOR_GROUP: u32 = u32::MAX;

/// Where a point lies in a mesh ([`MeshProbe::locate`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Location {
    /// Index of the triangle that contains the point.
    pub triangle: usize,
    /// Region of that triangle.
    pub region: RegionId,
    /// Barycentric coordinates of the point in the triangle (dimensionless, sum 1).
    pub barycentric: [f64; 3],
}

/// Point evaluation on a mesh: point location, P1 interpolation and recovered gradients (see
/// the module documentation).
#[derive(Debug, Clone)]
pub struct MeshProbe<'a> {
    mesh: &'a Mesh,
    /// Group of every triangle; a recovery patch never leaves the group of its triangle.
    groups: Vec<u32>,
    /// Lower left corner of the search grid in m.
    origin: Point2,
    /// Cell size of the search grid in m (x, y).
    cell: [f64; 2],
    /// Number of grid cells in x and y (count).
    cells: [usize; 2],
    /// Start of every cell's triangle list in `cell_triangles` (CSR).
    cell_start: Vec<usize>,
    /// Triangles whose bounding box overlaps a cell.
    cell_triangles: Vec<usize>,
    /// Start of every vertex's triangle list in `vertex_triangles` (CSR).
    vertex_start: Vec<usize>,
    /// Triangles incident to a vertex.
    vertex_triangles: Vec<usize>,
    /// Axisymmetric field (x = r): the nodal values are even in r, and a fit near the axis
    /// also uses the patch mirrored at r = 0 ([`MeshProbe::with_axis_symmetry`]).
    axis_symmetry: bool,
}

fn invalid<T>(msg: String) -> Result<T> {
    Err(Error::InvalidParameter(msg))
}

impl<'a> MeshProbe<'a> {
    /// Probe on `mesh` with one group per triangle in `groups`: gradients are recovered from
    /// triangles of the same group only (see the module documentation).
    ///
    /// Errors ([`Error::InvalidParameter`]): an empty mesh, `groups` not one per triangle, a
    /// vertex index out of range, non-finite coordinates, a mesh without extent.
    pub fn new(mesh: &'a Mesh, groups: Vec<u32>) -> Result<Self> {
        let (nv, nt) = (mesh.vertices.len(), mesh.triangles.len());
        if nv == 0 || nt == 0 {
            return invalid("the mesh has no triangles".into());
        }
        if groups.len() != nt || mesh.triangle_regions.len() != nt {
            return invalid(format!(
                "need one group and one region per triangle ({nt}), got {} and {}",
                groups.len(),
                mesh.triangle_regions.len()
            ));
        }
        if let Some(t) = mesh.triangles.iter().flatten().find(|&&i| i >= nv) {
            return invalid(format!("a triangle refers to vertex {t} out of range"));
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in &mesh.vertices {
            if !(p.x.is_finite() && p.y.is_finite()) {
                return invalid("the mesh has a non-finite vertex coordinate".into());
            }
            lo = [lo[0].min(p.x), lo[1].min(p.y)];
            hi = [hi[0].max(p.x), hi[1].max(p.y)];
        }
        let size = [hi[0] - lo[0], hi[1] - lo[1]];
        if !(size[0] > 0.0 && size[1] > 0.0) {
            return invalid("the mesh has no extent in x or y".into());
        }
        // About two triangles per cell, cells roughly square.
        let target = (nt as f64 / 2.0).max(1.0);
        let nx = ((target * size[0] / size[1]).sqrt().ceil() as usize).clamp(1, 4096);
        let ny = ((target / nx as f64).ceil() as usize).clamp(1, 4096);
        let cells = [nx, ny];
        let cell = [size[0] / nx as f64, size[1] / ny as f64];
        let origin = Point2::new(lo[0], lo[1]);
        let range = |t: &[usize; 3]| {
            let (mut a, mut b) = ([usize::MAX; 2], [0usize; 2]);
            for &i in t {
                let p = mesh.vertices[i];
                let c = [
                    (((p.x - origin.x) / cell[0]) as usize).min(nx - 1),
                    (((p.y - origin.y) / cell[1]) as usize).min(ny - 1),
                ];
                a = [a[0].min(c[0]), a[1].min(c[1])];
                b = [b[0].max(c[0]), b[1].max(c[1])];
            }
            (a, b)
        };
        let mut cell_start = vec![0usize; nx * ny + 1];
        for t in &mesh.triangles {
            let (a, b) = range(t);
            for cy in a[1]..=b[1] {
                for cx in a[0]..=b[0] {
                    cell_start[cy * nx + cx + 1] += 1;
                }
            }
        }
        for k in 0..nx * ny {
            cell_start[k + 1] += cell_start[k];
        }
        let mut fill = cell_start.clone();
        let mut cell_triangles = vec![0usize; cell_start[nx * ny]];
        for (ti, t) in mesh.triangles.iter().enumerate() {
            let (a, b) = range(t);
            for cy in a[1]..=b[1] {
                for cx in a[0]..=b[0] {
                    let k = cy * nx + cx;
                    cell_triangles[fill[k]] = ti;
                    fill[k] += 1;
                }
            }
        }
        let mut vertex_start = vec![0usize; nv + 1];
        for &i in mesh.triangles.iter().flatten() {
            vertex_start[i + 1] += 1;
        }
        for k in 0..nv {
            vertex_start[k + 1] += vertex_start[k];
        }
        let mut fill = vertex_start.clone();
        let mut vertex_triangles = vec![0usize; vertex_start[nv]];
        for (ti, t) in mesh.triangles.iter().enumerate() {
            for &i in t {
                vertex_triangles[fill[i]] = ti;
                fill[i] += 1;
            }
        }
        Ok(Self {
            mesh,
            groups,
            origin,
            cell,
            cells,
            cell_start,
            cell_triangles,
            vertex_start,
            vertex_triangles,
            axis_symmetry: false,
        })
    }

    /// The same probe for a field that is symmetric about the axis x = r = 0 of an
    /// axisymmetric model (a scalar potential that is even in r, e.g. φ of axisymmetric
    /// electrostatics). A recovery patch that reaches the axis (has a vertex at r = 0, so its
    /// group touches the axis) is fitted together with its mirror image at r = 0 (the same
    /// nodal values at −r), so the recovered ∂/∂r vanishes on the axis to rounding and the
    /// fit is not one-sided there.
    pub fn with_axis_symmetry(mut self) -> Self {
        self.axis_symmetry = true;
        self
    }

    /// Probe whose groups are the materials of the triangles: gradients are recovered inside
    /// one material.
    ///
    /// Errors: as [`MeshProbe::new`].
    pub fn by_material(mesh: &'a Mesh) -> Result<Self> {
        if mesh.triangle_materials.len() != mesh.triangles.len() {
            return invalid("the mesh needs one material per triangle".into());
        }
        Self::new(mesh, mesh.triangle_materials.iter().map(|m| m.0).collect())
    }

    /// The mesh of the probe.
    pub fn mesh(&self) -> &Mesh {
        self.mesh
    }

    /// The triangle that contains the point `p` (m). On an edge or vertex shared by several
    /// triangles the one in which the point lies deepest (largest smallest barycentric
    /// coordinate) is returned, the first of them on a tie.
    ///
    /// Errors ([`Error::InvalidParameter`]): a non-finite point, a point outside the mesh
    /// (also inside a hole that is not meshed).
    pub fn locate(&self, p: Point2) -> Result<Location> {
        let outside = || invalid(format!("point ({}, {}) m lies outside the mesh", p.x, p.y));
        if !(p.x.is_finite() && p.y.is_finite()) {
            return invalid(format!("point ({}, {}) m is not finite", p.x, p.y));
        }
        let rel = [
            (p.x - self.origin.x) / self.cell[0],
            (p.y - self.origin.y) / self.cell[1],
        ];
        let [nx, ny] = self.cells;
        // One cell of slack: the barycentric test below decides.
        if rel[0] < -1.0 || rel[1] < -1.0 || rel[0] > nx as f64 + 1.0 || rel[1] > ny as f64 + 1.0 {
            return outside();
        }
        let cx = (rel[0].max(0.0) as usize).min(nx - 1);
        let cy = (rel[1].max(0.0) as usize).min(ny - 1);
        let k = cy * nx + cx;
        let mut best: Option<(usize, [f64; 3], f64)> = None;
        for &ti in &self.cell_triangles[self.cell_start[k]..self.cell_start[k + 1]] {
            let [a, b, c] = self.mesh.triangles[ti].map(|i| self.mesh.vertices[i]);
            let det = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
            if det == 0.0 || !det.is_finite() {
                continue;
            }
            let l1 = ((p.x - a.x) * (c.y - a.y) - (c.x - a.x) * (p.y - a.y)) / det;
            let l2 = ((b.x - a.x) * (p.y - a.y) - (p.x - a.x) * (b.y - a.y)) / det;
            let l = [1.0 - l1 - l2, l1, l2];
            let depth = l[0].min(l[1]).min(l[2]);
            if depth >= -BARY_TOL && best.is_none_or(|(_, _, d)| depth > d) {
                best = Some((ti, l, depth));
            }
        }
        match best {
            Some((triangle, barycentric, _)) => Ok(Location {
                triangle,
                region: self.mesh.triangle_regions[triangle],
                barycentric,
            }),
            None => outside(),
        }
    }

    fn check_nodal(&self, n: usize) -> Result<()> {
        if n == self.mesh.vertices.len() {
            Ok(())
        } else {
            invalid(format!(
                "need one nodal value per mesh vertex ({}), got {n}",
                self.mesh.vertices.len()
            ))
        }
    }

    /// P1 interpolant of the nodal values `nodal` (any unit) at the point `p` (m), in that
    /// unit.
    ///
    /// Errors ([`Error::InvalidParameter`]): `nodal` not one value per vertex, the errors of
    /// [`MeshProbe::locate`].
    pub fn value(&self, nodal: &[f64], p: Point2) -> Result<f64> {
        self.check_nodal(nodal.len())?;
        let loc = self.locate(p)?;
        Ok(self.interpolate(&loc, |i| nodal[i]))
    }

    fn interpolate(&self, loc: &Location, nodal: impl Fn(usize) -> f64) -> f64 {
        let t = self.mesh.triangles[loc.triangle];
        (0..3).map(|k| loc.barycentric[k] * nodal(t[k])).sum()
    }

    /// Recovered gradient (see the module documentation) of the nodal values `nodal` (any
    /// unit) at the point `p` (m), in that unit per m: (∂/∂x, ∂/∂y).
    ///
    /// Errors ([`Error::InvalidParameter`]): `nodal` not one value per vertex, the errors of
    /// [`MeshProbe::locate`], a degenerate triangle next to the point.
    pub fn gradient(&self, nodal: &[f64], p: Point2) -> Result<[f64; 2]> {
        self.check_nodal(nodal.len())?;
        let loc = self.locate(p)?;
        let w = self.gradient_weights(&loc)?;
        Ok(apply(&w, |i| nodal[i]))
    }

    /// Weights w_j in 1/m of the recovered gradient at a located point: ∇u ≈ Σ_j w_j·u_j over
    /// the listed vertices j. The gradient is linear in the nodal values, so the same weights
    /// serve the real and the imaginary part of a phasor.
    fn gradient_weights(&self, loc: &Location) -> Result<Vec<(usize, [f64; 2])>> {
        let group = self.groups[loc.triangle];
        let mut out: Vec<(usize, [f64; 2])> = Vec::new();
        for (k, &v) in self.mesh.triangles[loc.triangle].iter().enumerate() {
            let l = loc.barycentric[k];
            for (j, w) in self.vertex_gradient_weights(v, group)? {
                match out.iter_mut().find(|(i, _)| *i == j) {
                    Some((_, acc)) => {
                        acc[0] += l * w[0];
                        acc[1] += l * w[1];
                    }
                    None => out.push((j, [l * w[0], l * w[1]])),
                }
            }
        }
        Ok(out)
    }

    fn triangles_of(&self, v: usize) -> &[usize] {
        &self.vertex_triangles[self.vertex_start[v]..self.vertex_start[v + 1]]
    }

    /// Weights of the recovered gradient at the vertex `v`, from the triangles of `group`.
    fn vertex_gradient_weights(&self, v: usize, group: u32) -> Result<Vec<(usize, [f64; 2])>> {
        let mut patch = vec![v];
        let mut frontier = vec![v];
        for _ in 0..MAX_RINGS {
            let mut next = Vec::new();
            for &u in &frontier {
                for &t in self.triangles_of(u) {
                    if self.groups[t] != group {
                        continue;
                    }
                    for &w in &self.mesh.triangles[t] {
                        if !patch.contains(&w) {
                            patch.push(w);
                            next.push(w);
                        }
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            frontier = next;
            if patch.len() >= MIN_PATCH_VERTICES {
                if let Some(w) = self.quadratic_fit_weights(&patch) {
                    return Ok(w);
                }
            }
        }
        self.mean_gradient_weights(v, group)
    }

    /// Gradient at `patch[0]` of the least-squares quadratic through the nodal values of
    /// `patch`, as weights per patch vertex; `None` if the fit is rank deficient.
    fn quadratic_fit_weights(&self, patch: &[usize]) -> Option<Vec<(usize, [f64; 2])>> {
        const N: usize = 6;
        let c = self.mesh.vertices[patch[0]];
        let h = patch
            .iter()
            .map(|&j| {
                let p = self.mesh.vertices[j];
                (p.x - c.x).hypot(p.y - c.y)
            })
            .fold(0.0, f64::max);
        if !(h > 0.0 && h.is_finite()) {
            return None;
        }
        // Rows: the patch vertices, and, when the patch reaches the axis of an axisymmetric
        // field, also their mirror images at x = 0 (same nodal value; a vertex on the axis is
        // its own image). The patch holds only vertices of its own group, so it reaches the
        // axis only if its group does: a patch next to a thin conductor on the axis is not
        // mirrored (its image would span the conductor, where φ has a kink).
        let mirror = self.axis_symmetry && patch.iter().any(|&j| self.mesh.vertices[j].x == 0.0);
        let rows: Vec<(usize, f64, f64)> = patch
            .iter()
            .flat_map(|&j| {
                let p = self.mesh.vertices[j];
                let image = (mirror && p.x > 0.0).then_some((j, -p.x, p.y));
                std::iter::once((j, p.x, p.y)).chain(image)
            })
            .collect();
        // Columns 1, ξ, η, ξ², ξη, η² in the scaled coordinates ξ = (x − x_v)/h.
        let mut q: Vec<[f64; N]> = rows
            .iter()
            .map(|&(_, px, py)| {
                let (x, y) = ((px - c.x) / h, (py - c.y) / h);
                [1.0, x, y, x * x, x * y, y * y]
            })
            .collect();
        // Modified Gram-Schmidt with one re-orthogonalisation: A = Q·R.
        let mut r = [[0.0; N]; N];
        for k in 0..N {
            let norm0 = q.iter().map(|row| row[k] * row[k]).sum::<f64>().sqrt();
            for _ in 0..2 {
                for i in 0..k {
                    let dot: f64 = q.iter().map(|row| row[i] * row[k]).sum();
                    r[i][k] += dot;
                    for row in q.iter_mut() {
                        row[k] -= dot * row[i];
                    }
                }
            }
            let norm = q.iter().map(|row| row[k] * row[k]).sum::<f64>().sqrt();
            if !(norm > RANK_TOL * norm0 && norm.is_finite()) {
                return None;
            }
            r[k][k] = norm;
            for row in q.iter_mut() {
                row[k] /= norm;
            }
        }
        // Coefficients = R⁻¹·Qᵀ·u; the gradient at the vertex is (c_1, c_2)/h. A mirrored row
        // adds its weight to its vertex.
        let mut weights: Vec<(usize, [f64; 2])> = Vec::with_capacity(patch.len());
        for (&(j, _, _), row) in rows.iter().zip(&q) {
            let mut x = *row;
            for i in (0..N).rev() {
                for k in i + 1..N {
                    x[i] -= r[i][k] * x[k];
                }
                x[i] /= r[i][i];
            }
            let w = [x[1] / h, x[2] / h];
            match weights.iter_mut().find(|(i, _)| *i == j) {
                Some((_, acc)) => {
                    acc[0] += w[0];
                    acc[1] += w[1];
                }
                None => weights.push((j, w)),
            }
        }
        Some(weights)
    }

    /// Area-weighted mean of the P1 gradients of the triangles of `group` at the vertex `v`,
    /// as weights per vertex.
    fn mean_gradient_weights(&self, v: usize, group: u32) -> Result<Vec<(usize, [f64; 2])>> {
        let mut out: Vec<(usize, [f64; 2])> = Vec::new();
        let mut area = 0.0;
        for &t in self.triangles_of(v) {
            if self.groups[t] != group {
                continue;
            }
            let e = P1Element::of(self.mesh, t)?;
            area += e.area;
            for (k, &j) in self.mesh.triangles[t].iter().enumerate() {
                let g = [e.area * e.grads[k][0], e.area * e.grads[k][1]];
                match out.iter_mut().find(|(i, _)| *i == j) {
                    Some((_, acc)) => {
                        acc[0] += g[0];
                        acc[1] += g[1];
                    }
                    None => out.push((j, g)),
                }
            }
        }
        if area.is_nan() || area <= 0.0 {
            return invalid(format!("vertex {v} has no triangle of its group"));
        }
        for (_, w) in &mut out {
            w[0] /= area;
            w[1] /= area;
        }
        Ok(out)
    }
}

fn apply(weights: &[(usize, [f64; 2])], nodal: impl Fn(usize) -> f64) -> [f64; 2] {
    let mut g = [0.0; 2];
    for &(j, w) in weights {
        let u = nodal(j);
        g[0] += w[0] * u;
        g[1] += w[1] * u;
    }
    g
}

/// Static magnetic field at a point of a planar model ([`probe_magnetostatic`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MagneticProbe {
    /// The point in m.
    pub point: Point2,
    /// Region of the triangle that contains the point.
    pub region: RegionId,
    /// Vector potential A_z in Wb/m.
    pub a_wb_per_m: f64,
    /// Flux density (B_x, B_y) = (∂A_z/∂y, −∂A_z/∂x) in T.
    pub b_t: [f64; 2],
    /// Magnitude |B| in T.
    pub b_abs_t: f64,
}

/// Time-harmonic magnetic field at a point of a planar model ([`probe_eddy`]), peak phasors
/// with the time dependence e^{jωt}: the phase is relative to the loop current (real), a
/// negative imaginary part lags it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarmonicMagneticProbe {
    /// The point in m.
    pub point: Point2,
    /// Region of the triangle that contains the point.
    pub region: RegionId,
    /// Vector potential Â_z, peak phasor in Wb/m.
    pub a_wb_per_m: Complex64,
    /// Flux density (B̂_x, B̂_y) = (∂Â_z/∂y, −∂Â_z/∂x), peak phasors in T.
    pub b_t: [Complex64; 2],
    /// √(|B̂_x|² + |B̂_y|²) in T: √2 times the RMS value of |B(t)| over a period, and the
    /// peak of |B(t)| if both components are in phase (linear polarisation).
    pub b_abs_t: f64,
}

/// Electrostatic field at a point of a planar model ([`probe_electrostatic`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElectricProbe {
    /// The point in m.
    pub point: Point2,
    /// Region of the triangle that contains the point.
    pub region: RegionId,
    /// Potential φ in V.
    pub phi_v: f64,
    /// Electric field (E_x, E_y) = −∇φ in V/m.
    pub e_v_per_m: [f64; 2],
    /// Magnitude |E| in V/m.
    pub e_abs_v_per_m: f64,
}

/// A_z and B at `points` (m) of the planar magnetostatic solution `a` (A_z per mesh vertex in
/// Wb/m, e.g. from [`crate::magnetostatics::vector_potential`]). With a coil current of 1 A
/// |B| is the coupling in T/A. Gradients are recovered inside one material (module
/// documentation).
///
/// Errors ([`Error::InvalidParameter`]): `a` not one finite value per vertex, a point outside
/// the mesh, the errors of [`MeshProbe::by_material`].
pub fn probe_magnetostatic(
    mesh: &Mesh,
    a: &[f64],
    points: &[Point2],
) -> Result<Vec<MagneticProbe>> {
    if points.is_empty() {
        return Ok(Vec::new());
    }
    let probe = MeshProbe::by_material(mesh)?;
    probe.check_nodal(a.len())?;
    if a.iter().any(|v| !v.is_finite()) {
        return invalid("the vector potential has a non-finite value".into());
    }
    points
        .iter()
        .map(|&point| {
            let loc = probe.locate(point)?;
            let g = apply(&probe.gradient_weights(&loc)?, |i| a[i]);
            let b_t = [g[1], -g[0]];
            Ok(MagneticProbe {
                point,
                region: loc.region,
                a_wb_per_m: probe.interpolate(&loc, |i| a[i]),
                b_t,
                b_abs_t: b_t[0].hypot(b_t[1]),
            })
        })
        .collect()
}

/// Â_z and B̂ at `points` (m) of the planar time-harmonic solution `a` (Â_z per mesh vertex,
/// peak phasor in Wb/m for a loop current of 1 A, [`crate::eddy::EddyCurrentSolution::a`]),
/// scaled to the loop current `current_peak` (A, peak amplitude, finite; real, so every
/// phase is relative to the loop current, e^{jωt}). Gradients are recovered inside one
/// material (module documentation).
///
/// Errors ([`Error::InvalidParameter`]): `a` not one finite value per vertex, a non-finite
/// current, a point outside the mesh, the errors of [`MeshProbe::by_material`].
pub fn probe_eddy(
    mesh: &Mesh,
    a: &[Complex64],
    current_peak: f64,
    points: &[Point2],
) -> Result<Vec<HarmonicMagneticProbe>> {
    if !current_peak.is_finite() {
        return invalid(format!("current must be finite, got {current_peak} A"));
    }
    if points.is_empty() {
        return Ok(Vec::new());
    }
    let probe = MeshProbe::by_material(mesh)?;
    probe.check_nodal(a.len())?;
    if a.iter().any(|v| !(v.re.is_finite() && v.im.is_finite())) {
        return invalid("the vector potential has a non-finite value".into());
    }
    points
        .iter()
        .map(|&point| {
            let loc = probe.locate(point)?;
            let w = probe.gradient_weights(&loc)?;
            let re = apply(&w, |i| a[i].re * current_peak);
            let im = apply(&w, |i| a[i].im * current_peak);
            let b_t = [Complex64::new(re[1], im[1]), Complex64::new(-re[0], -im[0])];
            Ok(HarmonicMagneticProbe {
                point,
                region: loc.region,
                a_wb_per_m: Complex64::new(
                    probe.interpolate(&loc, |i| a[i].re * current_peak),
                    probe.interpolate(&loc, |i| a[i].im * current_peak),
                ),
                b_t,
                b_abs_t: (b_t[0].norm_sqr() + b_t[1].norm_sqr()).sqrt(),
            })
        })
        .collect()
}

/// φ and E at `points` (m) of the planar electrostatic solution `phi` (φ per mesh vertex in
/// V, [`crate::electrostatics::potential`] of the same `problem`). Gradients are recovered
/// inside one dielectric material; the conductor and ground regions of the problem form a
/// group of their own, so a fit never crosses a conductor surface (E = 0 inside a conductor).
///
/// Errors ([`Error::InvalidParameter`]): `phi` not one finite value per vertex, a point
/// outside the mesh, the errors of [`MeshProbe::new`].
pub fn probe_electrostatic(
    problem: &ElectrostaticProblem<'_>,
    phi: &[f64],
    points: &[Point2],
) -> Result<Vec<ElectricProbe>> {
    if points.is_empty() {
        return Ok(Vec::new());
    }
    electric_points(&electrostatic_probe(problem)?, phi, points)
}

/// [`probe_electrostatic`] of an axisymmetric solution (points and mesh x = r ≥ 0, y = z in
/// m; `phi` from [`crate::electrostatics::axisymmetric_potential`]): E = (E_r, E_z) =
/// −(∂φ/∂r, ∂φ/∂z) in V/m. A patch that reaches the axis is fitted together with its mirror
/// image ([`MeshProbe::with_axis_symmetry`]); at a point on the axis (r = 0) E_r is set to 0,
/// its value by symmetry.
///
/// Errors: those of [`probe_electrostatic`].
pub fn probe_electrostatic_axisymmetric(
    problem: &ElectrostaticProblem<'_>,
    phi: &[f64],
    points: &[Point2],
) -> Result<Vec<ElectricProbe>> {
    if points.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = electric_points(
        &electrostatic_probe(problem)?.with_axis_symmetry(),
        phi,
        points,
    )?;
    // On the axis E_r vanishes by symmetry; the mirrored fit gives it to rounding only.
    for p in out.iter_mut().filter(|p| p.point.x == 0.0) {
        p.e_v_per_m[0] = 0.0;
        p.e_abs_v_per_m = p.e_v_per_m[1].abs();
    }
    Ok(out)
}

/// The probe of an electrostatic problem: groups by dielectric material, conductors and
/// ground in a group of their own.
fn electrostatic_probe<'a>(problem: &ElectrostaticProblem<'a>) -> Result<MeshProbe<'a>> {
    let mesh = problem.mesh;
    if mesh.triangle_materials.len() != mesh.triangles.len()
        || mesh.triangle_regions.len() != mesh.triangles.len()
    {
        return invalid("the mesh needs one material and one region per triangle".into());
    }
    let is_conductor = |r: RegionId| {
        problem.ground.contains(&r) || problem.conductors.iter().any(|c| c.contains(&r))
    };
    let groups = mesh
        .triangle_regions
        .iter()
        .zip(&mesh.triangle_materials)
        .map(|(&r, m)| {
            if is_conductor(r) {
                CONDUCTOR_GROUP
            } else {
                m.0
            }
        })
        .collect();
    MeshProbe::new(mesh, groups)
}

/// φ and E at `points` (m) of the nodal potential `phi` (V) with the groups of `probe`.
pub(crate) fn electric_points(
    probe: &MeshProbe<'_>,
    phi: &[f64],
    points: &[Point2],
) -> Result<Vec<ElectricProbe>> {
    probe.check_nodal(phi.len())?;
    if phi.iter().any(|v| !v.is_finite()) {
        return invalid("the potential has a non-finite value".into());
    }
    points
        .iter()
        .map(|&point| {
            let loc = probe.locate(point)?;
            let g = apply(&probe.gradient_weights(&loc)?, |i| phi[i]);
            let e_v_per_m = [-g[0], -g[1]];
            Ok(ElectricProbe {
                point,
                region: loc.region,
                phi_v: probe.interpolate(&loc, |i| phi[i]),
                e_v_per_m,
                e_abs_v_per_m: e_v_per_m[0].hypot(e_v_per_m[1]),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Geometry, MaterialId, ModelKind, Polygon, Region};
    use crate::mesh::{mesh_geometry, MeshOptions};

    /// Unit square split at x = 0.4 into two regions of different material, unstructured mesh.
    fn two_material_square(max_area: f64) -> Mesh {
        let left = Polygon::rectangle(0.0, 0.0, 0.4, 1.0).unwrap();
        let right = Polygon::rectangle(0.4, 0.0, 1.0, 1.0).unwrap();
        let g = Geometry::new(
            ModelKind::Planar { length_z: 1.0 },
            vec![
                Region::new(RegionId(1), MaterialId(1), left),
                Region::new(RegionId(2), MaterialId(2), right),
            ],
        )
        .unwrap();
        let options = MeshOptions {
            max_area: Some(max_area),
            ..MeshOptions::default()
        };
        mesh_geometry(&g, &options).unwrap()
    }

    #[test]
    fn every_centroid_is_located_in_its_triangle() {
        let mesh = two_material_square(2e-3);
        let probe = MeshProbe::by_material(&mesh).unwrap();
        for (t, tri) in mesh.triangles.iter().enumerate() {
            let [a, b, c] = tri.map(|i| mesh.vertices[i]);
            let p = Point2::new((a.x + b.x + c.x) / 3.0, (a.y + b.y + c.y) / 3.0);
            let loc = probe.locate(p).unwrap();
            assert_eq!(loc.triangle, t);
            assert_eq!(loc.region, mesh.triangle_regions[t]);
            for l in loc.barycentric {
                assert!((l - 1.0 / 3.0).abs() < 1e-9);
            }
        }
        // Corners and boundary points belong to the mesh, points beyond it do not.
        assert!(probe.locate(Point2::new(0.0, 0.0)).is_ok());
        assert!(probe.locate(Point2::new(1.0, 0.37)).is_ok());
        assert!(probe.locate(Point2::new(1.0 + 1e-6, 0.5)).is_err());
        assert!(probe.locate(Point2::new(0.5, -1e-6)).is_err());
        assert!(probe.locate(Point2::new(f64::NAN, 0.5)).is_err());
    }

    /// A linear nodal field is interpolated exactly, and so is its gradient.
    #[test]
    fn linear_field_is_exact() {
        let mesh = two_material_square(5e-3);
        let probe = MeshProbe::by_material(&mesh).unwrap();
        let u: Vec<f64> = mesh
            .vertices
            .iter()
            .map(|p| 2.0 - 3.0 * p.x + 5.0 * p.y)
            .collect();
        for &(x, y) in &[(0.1, 0.2), (0.39, 0.9), (0.41, 0.05), (0.999, 0.999)] {
            let p = Point2::new(x, y);
            assert!((probe.value(&u, p).unwrap() - (2.0 - 3.0 * x + 5.0 * y)).abs() < 1e-12);
            let g = probe.gradient(&u, p).unwrap();
            assert!(
                (g[0] + 3.0).abs() < 1e-9 && (g[1] - 5.0).abs() < 1e-9,
                "{g:?}"
            );
        }
    }

    /// The recovered gradient of a quadratic nodal field is exact at every point, also when
    /// the gradient jumps at the material interface: left q(x, y), right q + 4·(x − 0.4)
    /// (continuous at x = 0.4, ∂/∂x differs by 4).
    #[test]
    fn quadratic_field_per_material_is_exact() {
        let mesh = two_material_square(2e-3);
        let probe = MeshProbe::by_material(&mesh).unwrap();
        let q = |x: f64, y: f64| 3.0 * x * x - 2.0 * x * y + y * y + 4.0 * x - y + 7.0;
        let jump = |x: f64| if x > 0.4 { 4.0 * (x - 0.4) } else { 0.0 };
        let u: Vec<f64> = mesh
            .vertices
            .iter()
            .map(|p| q(p.x, p.y) + jump(p.x))
            .collect();
        let points = [
            (0.05, 0.05),
            (0.2, 0.5),
            (0.399, 0.31),
            (0.401, 0.31),
            (0.7, 0.93),
            (0.0, 1.0),
            (1.0, 0.0),
            (0.4 - 1e-4, 0.5),
            (0.4 + 1e-4, 0.5),
        ];
        for &(x, y) in &points {
            let g = probe.gradient(&u, Point2::new(x, y)).unwrap();
            let gx = 6.0 * x - 2.0 * y + 4.0 + if x > 0.4 { 4.0 } else { 0.0 };
            let gy = -2.0 * x + 2.0 * y - 1.0;
            assert!(
                (g[0] - gx).abs() < 1e-8 && (g[1] - gy).abs() < 1e-8,
                "({x}, {y}): {g:?} against ({gx}, {gy})"
            );
        }
    }

    /// A = −μ0·I/(2π)·ln r sampled at the vertices of a mesh of the rectangle [1, 2] × [−0.5, 0.5] m
    /// (the line current sits outside, at the origin): |B| = μ0·I/(2π·r)
    /// is recovered with second order (error falls by about 4 when h halves).
    #[test]
    fn recovered_gradient_is_second_order() {
        let exact = |r: f64| 2e-7 / r;
        let err = |max_area: f64| {
            let poly = Polygon::rectangle(1.0, -0.5, 2.0, 0.5).unwrap();
            let g = Geometry::new(
                ModelKind::Planar { length_z: 1.0 },
                vec![Region::new(RegionId(0), MaterialId(0), poly)],
            )
            .unwrap();
            let options = MeshOptions {
                max_area: Some(max_area),
                ..MeshOptions::default()
            };
            let mesh = mesh_geometry(&g, &options).unwrap();
            let a: Vec<f64> = mesh
                .vertices
                .iter()
                .map(|p| -2e-7 * p.x.hypot(p.y).ln())
                .collect();
            let points: Vec<Point2> = (0..40)
                .map(|k| Point2::new(1.03 + 0.024 * k as f64, -0.45 + 0.022 * k as f64))
                .collect();
            let r = probe_magnetostatic(&mesh, &a, &points).unwrap();
            r.iter()
                .map(|m| {
                    let rr = m.point.x.hypot(m.point.y);
                    // B is azimuthal: (−y, x)/r · μ0·I/(2π·r).
                    let bx = -m.point.y / rr * exact(rr);
                    let by = m.point.x / rr * exact(rr);
                    (m.b_t[0] - bx).hypot(m.b_t[1] - by) / exact(rr)
                })
                .fold(0.0, f64::max)
        };
        let (coarse, fine) = (err(4e-3), err(1e-3));
        assert!(coarse < 5e-3, "coarse error {coarse}");
        assert!(fine < coarse / 3.0, "errors {coarse} -> {fine}");
    }

    #[test]
    fn harmonic_probe_scales_and_keeps_the_phase() {
        let mesh = two_material_square(5e-3);
        // Â = (1 + 2j)·(x² + y): B̂ = (1 + 2j)·(1, −2x).
        let a: Vec<Complex64> = mesh
            .vertices
            .iter()
            .map(|p| Complex64::new(1.0, 2.0) * (p.x * p.x + p.y))
            .collect();
        let r = probe_eddy(&mesh, &a, 3.0, &[Point2::new(0.25, 0.6)]).unwrap();
        let k = Complex64::new(3.0, 6.0);
        assert!((r[0].b_t[0] - k).norm() < 1e-8);
        assert!((r[0].b_t[1] + k * 0.5).norm() < 1e-8);
        // √(|B̂x|² + |B̂y|²) = |k|·√(1 + 0.25).
        assert!((r[0].b_abs_t - k.norm() * 1.25f64.sqrt()).abs() < 1e-8);
        assert!(probe_eddy(&mesh, &a, f64::NAN, &[Point2::new(0.25, 0.6)]).is_err());
        assert!(probe_eddy(&mesh, &a[1..], 1.0, &[Point2::new(0.25, 0.6)]).is_err());
        assert!(probe_eddy(&mesh, &a, 1.0, &[Point2::new(2.0, 0.6)]).is_err());
    }
}
