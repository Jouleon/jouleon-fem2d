//! Time-harmonic (F3, planar) templates for R_ac(f) and L(f) of solid conductors.
//!
//! **Skin-depth grading.** The mesh is built per frequency. Below every conductor surface
//! that carries the skin current, constraint rings (circles) or lines (slot) are inserted at
//! depths growing from h_s = δ/(8·fineness) (`ELEMENTS_PER_DELTA` = 8) by 30 % per layer
//! (`GROWTH`) until the conductor's interior size h_c is reached (δ = √(2/(ωμσ)), skin
//! depth). The constrained Delaunay refinement then keeps triangles of about the ring spacing
//! between the rings, so the first skin depth below the surface holds about 4 layers at
//! fineness 1 (δ/8 + 1.3·δ/8 + 1.3²·δ/8 + 1.3³·δ/8 ≈ 0.77·δ). At low frequency
//! (δ/8 > h_c) the conductor gets uniform rings of spacing h_c, so the mesh does not depend on
//! f any more (the f = 0 and f = 1 Hz meshes of a template are identical).
//!
//! **Fineness.** As for the static templates ([`crate::templates`]): every length scale of
//! the mesh (h_s, h_c, the air size) is divided by the fineness and every circle gets
//! proportionally more segments, all re-sampled on the true circles. Doubling the fineness
//! halves the element size everywhere (the uniform refinement of a convergence study).

use jouleon_core::{Error, Result};
use num_complex::Complex64;

use super::{circle_segments, mesh_options, positive};
use crate::eddy::{
    skin_depth, solve_eddy_current, DirichletBoundary, EddyConductor, EddyCurrentProblem,
    EddyCurrentSolution,
};
use crate::geometry::{Geometry, MaterialId, ModelKind, Point2, Polygon, Region, RegionId};
use crate::mesh::{mesh_geometry, Mesh, MeshOptions};

/// Maximum number of uniform refinements in [`EddyCurrentModel::solve`] (each one multiplies
/// the number of triangles by 4).
pub const MAX_REFINEMENT: u32 = 3;

/// Elements per skin depth in the surface layer at fineness 1.
const ELEMENTS_PER_DELTA: f64 = 8.0;
/// Growth factor of the layer thickness from the surface inwards.
const GROWTH: f64 = 1.3;

/// Which template and its dimensions (m).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    RoundWire { a: f64, b: f64 },
    Tube { ri: f64, ro: f64, rr: f64 },
    Slot { h: f64, w: f64 },
    TwoWire { a: f64, d: f64 },
}

/// A parametric time-harmonic model; [`EddyCurrentModel::solve`] meshes it for each frequency
/// with the skin-depth grading of the module docs.
#[derive(Debug, Clone, PartialEq)]
pub struct EddyCurrentModel {
    kind: Kind,
    /// Conductivity of the conductor(s) in S/m.
    sigma: f64,
    /// Relative permeability of the conductor(s) (dimensionless).
    mu_r: f64,
    /// Mesh fineness (dimensionless).
    fineness: f64,
}

/// The discretisation of an [`EddyCurrentModel`] at one frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct EddyDiscretization {
    /// Geometry (planar, per unit length).
    pub geometry: Geometry,
    /// μ_r per material (dimensionless).
    pub mu_r: Vec<(MaterialId, f64)>,
    /// σ per material in S/m (non-conducting materials are not listed).
    pub sigma: Vec<(MaterialId, f64)>,
    /// Conductors of the loop.
    pub conductors: Vec<EddyConductor>,
    /// Boundary with A = 0.
    pub dirichlet: DirichletBoundary,
    /// Mesh options.
    pub mesh_options: MeshOptions,
    /// Physical circles of the model (material interfaces and the outer boundary) as
    /// (centre in m, radius in m, segments of their polygon). Mesh vertices on these circles
    /// are snapped onto the true circle and stay there under uniform refinement.
    pub circles: Vec<(Point2, f64, usize)>,
}

/// Result of [`EddyCurrentModel::solve`] at one frequency (per unit length, loop current
/// I = 1 A peak; R and L do not depend on I).
#[derive(Debug, Clone, PartialEq)]
pub struct EddyCurrentResult {
    /// Frequency in Hz.
    pub f_hz: f64,
    /// R' = 2P'/|I|² in Ω/m.
    pub r_ohm_per_m: f64,
    /// L' = 4W'/|I|² in H/m.
    pub l_h_per_m: f64,
    /// Loop impedance Z' = R' + jωL' from the conductor voltages, Ω/m (cross-check).
    pub z_ohm_per_m: Complex64,
    /// Skin depth δ of the conductor material in m (+∞ at f = 0).
    pub delta_skin_m: f64,
    /// Number of mesh vertices.
    pub vertices: usize,
    /// Number of mesh triangles.
    pub triangles: usize,
}

const PLANAR: ModelKind = ModelKind::Planar { length_z: 1.0 };
const COPPER: MaterialId = MaterialId(0);
const AIR: MaterialId = MaterialId(1);

impl EddyCurrentModel {
    fn new(kind: Kind, sigma: f64, mu_r: f64, fineness: f64) -> Result<Self> {
        positive(sigma, "sigma in S/m")?;
        positive(mu_r, "mu_r")?;
        circle_segments(fineness)?;
        Ok(Self {
            kind,
            sigma,
            mu_r,
            fineness,
        })
    }

    /// Geometry, materials, conductors and boundary at frequency `f` (Hz, finite, ≥ 0).
    ///
    /// Errors ([`Error::InvalidParameter`]): a negative or non-finite frequency, errors of the
    /// geometry.
    pub fn discretize(&self, f: f64) -> Result<EddyDiscretization> {
        if !(f >= 0.0 && f.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "frequency must be finite and >= 0 Hz, got {f}"
            )));
        }
        let fin = self.fineness;
        let delta = skin_depth(f, self.sigma, self.mu_r);
        let n_circle = circle_segments(fin)?;
        let mu_r = vec![(COPPER, self.mu_r), (AIR, 1.0)];
        let sigma = vec![(COPPER, self.sigma)];
        let h_s = |h_c: f64| (delta / (ELEMENTS_PER_DELTA * fin)).min(h_c);
        match self.kind {
            Kind::RoundWire { a, b } => {
                let h_c = a / (8.0 * fin);
                let mut ids = 0..;
                let (mut regions, cond, outer) =
                    graded_disk(&mut ids, Point2::new(0.0, 0.0), a, h_s(h_c), h_c, n_circle)?;
                let o = Point2::new(0.0, 0.0);
                let circles = vec![(o, a, outer.vertices().len()), (o, b, n_circle)];
                let (air, air_id) = air_shells(&mut ids, o, a, outer, b, n_circle, fin)?;
                regions.extend(air);
                Ok(EddyDiscretization {
                    geometry: Geometry::new(PLANAR, regions)?,
                    mu_r,
                    sigma,
                    conductors: vec![EddyConductor {
                        regions: cond,
                        positive: true,
                    }],
                    dirichlet: DirichletBoundary::Regions(vec![RegionId(air_id)]),
                    mesh_options: mesh_options((b - a) / (8.0 * fin)),
                    circles,
                })
            }
            Kind::Tube { ri, ro, rr } => {
                let h_c = (ro - ri).min(ri) / (8.0 * fin);
                let c = Point2::new(0.0, 0.0);
                let hs = h_s(h_c);
                let radii = rings(ri, ro, hs, h_c, true);
                let mut regions = Vec::new();
                let mut cond = Vec::new();
                let n_outer = surface_segments(ro, hs, n_circle);
                let n_inner = surface_segments(ri, hs, n_circle).min(n_outer);
                let mut prev = Polygon::circle(c, ro, n_outer)?;
                let outer = prev.clone();
                let mut id = 0u32;
                for &(r, s) in &radii {
                    let ring = Polygon::circle(c, r, ring_segments(r, s, n_outer))?;
                    regions.push(Region::new(RegionId(id), COPPER, prev).with_hole(ring.clone()));
                    cond.push(RegionId(id));
                    id += 1;
                    prev = ring;
                }
                let inner = Polygon::circle(c, ri, n_inner)?;
                regions.push(Region::new(RegionId(id), COPPER, prev).with_hole(inner.clone()));
                cond.push(RegionId(id));
                id += 1;
                regions.push(Region::new(RegionId(id), AIR, inner));
                id += 1;
                let mut ids = id..;
                let (air, id) = air_shells(&mut ids, c, ro, outer, rr, n_circle, fin)?;
                regions.extend(air);
                Ok(EddyDiscretization {
                    geometry: Geometry::new(PLANAR, regions)?,
                    mu_r,
                    sigma,
                    conductors: vec![EddyConductor {
                        regions: cond,
                        positive: true,
                    }],
                    dirichlet: DirichletBoundary::Regions(vec![RegionId(id)]),
                    mesh_options: mesh_options((rr - ro) / (8.0 * fin)),
                    circles: vec![(c, ro, n_outer), (c, ri, n_inner), (c, rr, n_circle)],
                })
            }
            Kind::Slot { h, w } => {
                let h_c = h.min(w) / (16.0 * fin);
                let hs = h_s(h_c);
                // Lines y_k from the top (y = h, slot opening) down to the bottom.
                let mut lines = vec![(h, hs)];
                lines.extend(rings(0.0, h, hs, h_c, false));
                lines.push((0.0, lines.last().map_or(h_c, |l| l.1)));
                let pts = |y: f64, s: f64| -> Vec<Point2> {
                    let n = ((w / s).ceil() as usize).max(1);
                    (0..=n)
                        .map(|i| Point2::new(w * i as f64 / n as f64, y))
                        .collect()
                };
                let mut regions = Vec::new();
                let mut cond = Vec::new();
                for (k, win) in lines.windows(2).enumerate() {
                    let ((y_hi, s_hi), (y_lo, s_lo)) = (win[0], win[1]);
                    // Line spacing: the finer of the two strips it bounds.
                    let s_top = if k == 0 {
                        s_hi
                    } else {
                        s_hi.min(lines[k - 1].1)
                    };
                    let mut v = pts(y_lo, s_lo.min(s_hi));
                    v.extend(pts(y_hi, s_top).into_iter().rev());
                    regions.push(Region::new(RegionId(k as u32), COPPER, Polygon::new(v)?));
                    cond.push(RegionId(k as u32));
                }
                Ok(EddyDiscretization {
                    geometry: Geometry::new(PLANAR, regions)?,
                    mu_r,
                    sigma,
                    conductors: vec![EddyConductor {
                        regions: cond,
                        positive: true,
                    }],
                    dirichlet: DirichletBoundary::Segment {
                        from: Point2::new(0.0, h),
                        to: Point2::new(w, h),
                    },
                    mesh_options: mesh_options(h_c),
                    circles: Vec::new(),
                })
            }
            Kind::TwoWire { a, d } => {
                let h_c = a / (8.0 * fin);
                let r_out = TWO_WIRE_DOMAIN * d;
                let mut ids = 0..;
                let (mut regions, c1, o1) = graded_disk(
                    &mut ids,
                    Point2::new(-0.5 * d, 0.0),
                    a,
                    h_s(h_c),
                    h_c,
                    n_circle,
                )?;
                let (r2, c2, o2) = graded_disk(
                    &mut ids,
                    Point2::new(0.5 * d, 0.0),
                    a,
                    h_s(h_c),
                    h_c,
                    n_circle,
                )?;
                regions.extend(r2);
                let circles = vec![
                    (Point2::new(-0.5 * d, 0.0), a, o1.vertices().len()),
                    (Point2::new(0.5 * d, 0.0), a, o2.vertices().len()),
                    (Point2::new(0.0, 0.0), r_out, n_circle),
                ];
                // Local air rings around each wire (up to 0.45·d, so they do not touch), an air
                // disk of radius 1.1·d around both, then geometric shells to the boundary.
                let (l1, p1) =
                    air_rings(&mut ids, Point2::new(-0.5 * d, 0.0), a, o1, 0.45 * d, fin)?;
                let (l2, p2) =
                    air_rings(&mut ids, Point2::new(0.5 * d, 0.0), a, o2, 0.45 * d, fin)?;
                regions.extend(l1);
                regions.extend(l2);
                let r0 = 1.1 * d;
                let disk = Polygon::circle(Point2::new(0.0, 0.0), r0, n_circle)?;
                regions.push(
                    Region::new(RegionId(ids.next().unwrap_or(0)), AIR, disk.clone())
                        .with_hole(p1)
                        .with_hole(p2),
                );
                let (outer, air_id) = air_shells(
                    &mut ids,
                    Point2::new(0.0, 0.0),
                    r0,
                    disk,
                    r_out,
                    n_circle,
                    fin,
                )?;
                regions.extend(outer);
                Ok(EddyDiscretization {
                    geometry: Geometry::new(PLANAR, regions)?,
                    mu_r,
                    sigma,
                    conductors: vec![
                        EddyConductor {
                            regions: c1,
                            positive: true,
                        },
                        EddyConductor {
                            regions: c2,
                            positive: false,
                        },
                    ],
                    dirichlet: DirichletBoundary::Regions(vec![RegionId(air_id)]),
                    mesh_options: mesh_options(r_out / (16.0 * fin)),
                    circles,
                })
            }
        }
    }

    /// Meshes the model at frequency `f` (Hz, ≥ 0; 0 = static), refines the mesh
    /// `refinement` times uniformly ([`Mesh::refine_uniform_on_circles`]: every triangle split
    /// into four, new boundary vertices on the true circles; 0 = the default mesh, at most
    /// [`MAX_REFINEMENT`]) and extracts R', L' and Z'. Uniform refinement halves h exactly and
    /// keeps the mesh nested, so a refinement study shows the a-priori P1 order (2 for the
    /// energy-type R' and L'), unlike re-meshing with a larger fineness.
    ///
    /// Errors: errors of [`EddyCurrentModel::discretize`], meshing, refinement and
    /// [`solve_eddy_current`]; [`Error::InvalidParameter`] for `refinement` above
    /// [`MAX_REFINEMENT`].
    pub fn solve(&self, f: f64, refinement: u32) -> Result<EddyCurrentResult> {
        let s = self.solve_full(f, refinement)?;
        Ok(EddyCurrentResult {
            f_hz: f,
            r_ohm_per_m: s.r_ohm_per_m,
            l_h_per_m: s.l_h_per_m,
            z_ohm_per_m: s.z_ohm_per_m,
            delta_skin_m: skin_depth(f, self.sigma, self.mu_r),
            vertices: s.vertices,
            triangles: s.triangles,
        })
    }

    /// The mesh of [`EddyCurrentModel::solve`] at frequency `f` (Hz) and `refinement` level.
    ///
    /// Errors: as [`EddyCurrentModel::solve`].
    pub fn mesh(&self, f: f64, refinement: u32) -> Result<Mesh> {
        Ok(self.mesh_and_discretization(f, refinement)?.0)
    }

    fn mesh_and_discretization(
        &self,
        f: f64,
        refinement: u32,
    ) -> Result<(Mesh, EddyDiscretization)> {
        if refinement > MAX_REFINEMENT {
            return Err(Error::InvalidParameter(format!(
                "refinement must be 0 ... {MAX_REFINEMENT}, got {refinement}"
            )));
        }
        let d = self.discretize(f)?;
        let mut mesh = mesh_geometry(&d.geometry, &d.mesh_options)?;
        let snap: Vec<(Point2, f64, f64)> = d
            .circles
            .iter()
            .map(|&(c, r, n)| {
                let sag = r * (1.0 - (std::f64::consts::PI / n as f64).cos());
                (c, r, 1.5 * sag + 1e-12 * r)
            })
            .collect();
        mesh.snap_to_circles(&snap)?;
        let circles: Vec<(Point2, f64)> = d.circles.iter().map(|&(c, r, _)| (c, r)).collect();
        for _ in 0..refinement {
            mesh = mesh.refine_uniform_on_circles(&circles)?;
        }
        Ok((mesh, d))
    }

    /// As [`EddyCurrentModel::solve`], returning the full field solution.
    ///
    /// Errors: as [`EddyCurrentModel::solve`].
    pub fn solve_full(&self, f: f64, refinement: u32) -> Result<EddyCurrentSolution> {
        let (mesh, d) = self.mesh_and_discretization(f, refinement)?;
        solve_eddy_current(&EddyCurrentProblem {
            mesh: &mesh,
            mu_r: &d.mu_r,
            sigma: &d.sigma,
            conductors: &d.conductors,
            dirichlet: &d.dirichlet,
            frequency: f,
        })
    }
}

/// Outer domain radius of the two-wire template in units of the centre distance.
pub const TWO_WIRE_DOMAIN: f64 = 40.0;

/// Segments of a conductor surface circle of radius `r` (m): the template default `n_circle`
/// or more, so that the circumferential spacing is at most 1.5·h_s.
fn surface_segments(r: f64, h_s: f64, n_circle: usize) -> usize {
    let n = (2.0 * std::f64::consts::PI * r / (1.5 * h_s)).ceil() as usize;
    n.max(n_circle)
}

/// Segments of an inner ring of radius `r` (m) with local spacing `s` (m), at least 8 and at
/// most `n_max`.
fn ring_segments(r: f64, s: f64, n_max: usize) -> usize {
    let n = (2.0 * std::f64::consts::PI * r / s).ceil() as usize;
    n.clamp(8, n_max.max(8))
}

/// Ring positions strictly between `lo` and `hi` (m), from `hi` downwards, as
/// (position, spacing to the previous ring) pairs. The spacing starts at `h_s` at `hi` and
/// grows by [`GROWTH`] per layer up to `h_c`; with `grade_lo` it also shrinks towards `lo`
/// (graded from both surfaces). The last gap to `lo` is between 0.5 and 1.5 spacings.
fn rings(lo: f64, hi: f64, h_s: f64, h_c: f64, grade_lo: bool) -> Vec<(f64, f64)> {
    let spacing = |x: f64| -> f64 {
        let mut s = h_s + (GROWTH - 1.0) * (hi - x);
        if grade_lo {
            s = s.min(h_s + (GROWTH - 1.0) * (x - lo));
        }
        s.min(h_c)
    };
    let mut out = Vec::new();
    let mut x = hi;
    loop {
        let s = spacing(x);
        let next = x - s;
        if next - lo < 0.5 * spacing(next.max(lo)) {
            break;
        }
        out.push((next, s));
        x = next;
    }
    out
}

/// Segments of the air rings at fineness 1: radial and circumferential spacing ≈ 2π·r/n,
/// so the P1 error of the 1/r field is uniform over the air gap.
const AIR_RING_SEGMENTS: f64 = 96.0;

/// Air annuli around `c` from `r_in` (inner boundary polygon `inner`, m) outwards, with ring
/// radii growing geometrically by q = 1 + 2π/n_air, as long as a ring stays below `r_max` (m)
/// by at least half a step. Returns the regions and the outermost ring (`inner` if none).
fn air_rings(
    ids: &mut std::ops::RangeFrom<u32>,
    c: Point2,
    r_in: f64,
    inner: Polygon,
    r_max: f64,
    fineness: f64,
) -> Result<(Vec<Region>, Polygon)> {
    let n_air = (AIR_RING_SEGMENTS * fineness).round().max(16.0) as usize;
    let q = 1.0 + 2.0 * std::f64::consts::PI / n_air as f64;
    let mut regions = Vec::new();
    let mut prev = inner;
    let mut r = r_in * q;
    while r * q.sqrt() < r_max {
        let ring = Polygon::circle(c, r, n_air)?;
        let id = ids.next().unwrap_or(0);
        regions.push(Region::new(RegionId(id), AIR, ring.clone()).with_hole(prev));
        prev = ring;
        r *= q;
    }
    Ok((regions, prev))
}

/// [`air_rings`] up to `r_out` (m) plus the closing annulus to the circle r = `r_out` with
/// `n_out` segments. Returns the regions and the id of the outermost one (it carries the
/// domain boundary).
fn air_shells(
    ids: &mut std::ops::RangeFrom<u32>,
    c: Point2,
    r_in: f64,
    inner: Polygon,
    r_out: f64,
    n_out: usize,
    fineness: f64,
) -> Result<(Vec<Region>, u32)> {
    let (mut regions, prev) = air_rings(ids, c, r_in, inner, r_out, fineness)?;
    let id = ids.next().unwrap_or(0);
    regions.push(Region::new(RegionId(id), AIR, Polygon::circle(c, r_out, n_out)?).with_hole(prev));
    Ok((regions, id))
}

/// Solid round conductor of radius `a` (m) around `c`, graded below its surface. Returns the
/// regions (ids from `ids`), the conductor's region ids and its outer surface polygon (the
/// hole of the surrounding region).
fn graded_disk(
    ids: &mut std::ops::RangeFrom<u32>,
    c: Point2,
    a: f64,
    h_s: f64,
    h_c: f64,
    n_circle: usize,
) -> Result<(Vec<Region>, Vec<RegionId>, Polygon)> {
    let n0 = surface_segments(a, h_s, n_circle);
    let outer = Polygon::circle(c, a, n0)?;
    let mut prev = outer.clone();
    let mut regions = Vec::new();
    let mut cond = Vec::new();
    for (r, s) in rings(0.0, a, h_s, h_c, false) {
        let ring = Polygon::circle(c, r, ring_segments(r, s, n0))?;
        let id = RegionId(ids.next().unwrap_or(0));
        regions.push(Region::new(id, COPPER, prev).with_hole(ring.clone()));
        cond.push(id);
        prev = ring;
    }
    let id = RegionId(ids.next().unwrap_or(0));
    regions.push(Region::new(id, COPPER, prev));
    cond.push(id);
    Ok((regions, cond, outer))
}

/// Solid round wire of radius `radius` (m) with a coaxial return at `r_return` (m): a perfect
/// thin return conductor, A = 0 on r = r_return; air in between. Conductivity `sigma` (S/m),
/// relative permeability `mu_r` of the wire, mesh `fineness` (dimensionless, (0, 16]).
///
/// Closed form (Lammeraner & Štafl ch. 4; round-wire-skin case): with k = (1 − j)/δ,
/// Z' = k·J0(k·a)/(2π·a·σ·J1(k·a)) + jω·μ0/(2π)·ln(b/a).
///
/// Errors ([`Error::InvalidParameter`]): not 0 < radius < r_return, σ, μ_r or fineness out of
/// range.
pub fn round_wire(
    radius: f64,
    r_return: f64,
    sigma: f64,
    mu_r: f64,
    fineness: f64,
) -> Result<EddyCurrentModel> {
    super::increasing(&[radius, r_return], "radius < r_return in m")?;
    EddyCurrentModel::new(
        Kind::RoundWire {
            a: radius,
            b: r_return,
        },
        sigma,
        mu_r,
        fineness,
    )
}

/// Round tube `r_inner` … `r_outer` (m) with a coaxial return at `r_return` (m, A = 0 there);
/// the hole r < r_inner is meshed as air (no eddy currents). Material and fineness as for
/// [`round_wire`].
///
/// Closed form at DC (dc-limit case): R' = 1/(σπ(r_o² − r_i²)),
/// L' = μ0/(2π)·[r_i⁴·ln(r_o/r_i)/(r_o² − r_i²)² − (3r_i² − r_o²)/(4(r_o² − r_i²))]
/// + μ0/(2π)·ln(r_ret/r_o).
///
/// Errors ([`Error::InvalidParameter`]): radii not strictly increasing, σ, μ_r or fineness out
/// of range.
pub fn tube(
    r_inner: f64,
    r_outer: f64,
    r_return: f64,
    sigma: f64,
    mu_r: f64,
    fineness: f64,
) -> Result<EddyCurrentModel> {
    super::increasing(
        &[r_inner, r_outer, r_return],
        "r_inner < r_outer < r_return in m",
    )?;
    EddyCurrentModel::new(
        Kind::Tube {
            ri: r_inner,
            ro: r_outer,
            rr: r_return,
        },
        sigma,
        mu_r,
        fineness,
    )
}

/// Conductor of `height` h × `width` b (m) filling a slot in ideal iron (μ → ∞): the conductor
/// is the rectangle 0 ≤ x ≤ b, 0 ≤ y ≤ h; slot bottom (y = 0) and sides carry the natural
/// condition ∂A/∂n = 0 (tangential H = 0 on the iron); the slot opening y = h carries A = 0, so
/// that Ampère gives H_x = I/b there. Only the conductor is meshed; L' is the internal
/// inductance from the energy in the conductor. Material and fineness as for [`round_wire`].
///
/// Closed form (Field 1905; slot-conductor case): Z' = κ·coth(κ·h)/(σ·b), κ = (1 + j)/δ, so
/// R_ac/R_dc = ξ·(sinh 2ξ + sin 2ξ)/(cosh 2ξ − cos 2ξ), ξ = h/δ, R'_dc = 1/(σ·b·h).
///
/// Errors ([`Error::InvalidParameter`]): a non-positive dimension, σ, μ_r or fineness out of
/// range.
pub fn slot_conductor(
    height: f64,
    width: f64,
    sigma: f64,
    mu_r: f64,
    fineness: f64,
) -> Result<EddyCurrentModel> {
    positive(height, "height in m")?;
    positive(width, "width in m")?;
    EddyCurrentModel::new(
        Kind::Slot {
            h: height,
            w: width,
        },
        sigma,
        mu_r,
        fineness,
    )
}

/// Two parallel round wires of radius `radius` (m) at the centre distance `distance` (m),
/// currents +I (left, x = −d/2) and −I (right), in open space truncated by A = 0 on a circle of
/// radius R = [`TWO_WIRE_DOMAIN`]·d. The far field of the pair is a line dipole; A = 0 on the
/// circle is equivalent to image currents ∓I at ±2R²/d, whose almost uniform field at the
/// wires lowers the neighbour field μ0·I/(2π·d) by the factor (d/R)² ≈ 6e-4. The proximity
/// loss changes by about twice that, R' by less than 3e-4 relative (proximity share ≤ 0.25
/// for the proximity-two-wires case). Result: loop R' and L' of both wires.
/// Material and fineness as for [`round_wire`].
///
/// Errors ([`Error::InvalidParameter`]): not 0 < 2·radius < distance, σ, μ_r or fineness out
/// of range.
pub fn two_wire(
    radius: f64,
    distance: f64,
    sigma: f64,
    mu_r: f64,
    fineness: f64,
) -> Result<EddyCurrentModel> {
    positive(radius, "radius in m")?;
    positive(distance, "distance in m")?;
    if distance <= 2.0 * radius {
        return Err(Error::InvalidParameter(format!(
            "distance {distance} m must exceed 2·radius = {} m (wires must not touch)",
            2.0 * radius
        )));
    }
    EddyCurrentModel::new(
        Kind::TwoWire {
            a: radius,
            d: distance,
        },
        sigma,
        mu_r,
        fineness,
    )
}
