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
//! The foil winding grades every foil from both surfaces (lines parallel to the foils, as the
//! slot), the busbar grades concentric rectangles below its whole surface.
//!
//! **Fineness.** As for the static templates ([`crate::templates`]): every length scale of
//! the mesh (h_s, h_c, the air size) is divided by the fineness and every circle gets
//! proportionally more segments, all re-sampled on the true circles. Doubling the fineness
//! halves the element size everywhere (the uniform refinement of a convergence study).

use jouleon_core::{Error, Result};
use num_complex::Complex64;

use super::{circle_segments, mesh_options, point_count, positive, scale_ratio};
use crate::eddy::{
    eddy_field_map, eddy_vector_potential, skin_depth, solve_eddy_current,
    solve_eddy_current_tracked, DirichletBoundary, EddyConductor, EddyCurrentProblem,
    EddyCurrentSolution,
};
use crate::field_map::{FieldMap, FieldMaps, FieldQuantity};
use crate::geometry::{Geometry, MaterialId, ModelKind, Point2, Polygon, Region, RegionId};
use crate::mesh::{mesh_geometry, Mesh, MeshOptions};
use crate::observe::{unobserved, Control, Observer, Tracker};
use crate::probe::{probe_eddy, HarmonicMagneticProbe};
use crate::stray::StrayField;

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
    Foil { m: usize, d: f64, g: f64, w: f64 },
    Busbar { w: f64, t: f64, rr: f64 },
    BusbarPair { w: f64, t: f64, g: f64 },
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
                let radii = rings(ri, ro, hs, h_c, true)?;
                let mut regions = Vec::new();
                let mut cond = Vec::new();
                let n_outer = surface_segments(ro, hs, n_circle)?;
                let n_inner = surface_segments(ri, hs, n_circle)?.min(n_outer);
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
                lines.extend(rings(0.0, h, hs, h_c, false)?);
                lines.push((0.0, lines.last().map_or(h_c, |l| l.1)));
                let pts = |y: f64, s: f64| -> Result<Vec<Point2>> {
                    let n = point_count(w / s, "a slot grid line")?;
                    Ok((0..=n)
                        .map(|i| Point2::new(w * i as f64 / n as f64, y))
                        .collect())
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
                    let mut v = pts(y_lo, s_lo.min(s_hi))?;
                    v.extend(pts(y_hi, s_top)?.into_iter().rev());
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
            Kind::Foil { m, d, g, w } => {
                let h_c = d.min(w) / (8.0 * fin);
                let hs = h_s(h_c);
                let mut regions = Vec::new();
                let mut conductors = Vec::with_capacity(m);
                let mut id = 0u32;
                // Previous foil's top line (y, point spacing) for the gap above it.
                let mut below: Option<(f64, f64)> = None;
                for k in 0..m {
                    let lo = k as f64 * (d + g);
                    let hi = lo + d;
                    // Lines from the top surface down to the bottom surface, graded from both.
                    let mut ys = vec![hi];
                    ys.extend(rings(lo, hi, hs, h_c, true)?.into_iter().map(|r| r.0));
                    ys.push(lo);
                    let sp = line_spacings(&ys);
                    if let Some((y_b, s_b)) = below {
                        let n = ys.len() - 1;
                        regions.push(Region::new(
                            RegionId(id),
                            AIR,
                            strip(y_b, s_b, ys[n], sp[n], w)?,
                        ));
                        id += 1;
                    }
                    let mut cond = Vec::new();
                    for i in 0..ys.len() - 1 {
                        regions.push(Region::new(
                            RegionId(id),
                            COPPER,
                            strip(ys[i + 1], sp[i + 1], ys[i], sp[i], w)?,
                        ));
                        cond.push(RegionId(id));
                        id += 1;
                    }
                    conductors.push(EddyConductor {
                        regions: cond,
                        positive: true,
                    });
                    below = (g > 0.0).then_some((hi, sp[0]));
                }
                let y_top = m as f64 * d + (m - 1) as f64 * g;
                Ok(EddyDiscretization {
                    geometry: Geometry::new(PLANAR, regions)?,
                    mu_r,
                    sigma,
                    conductors,
                    dirichlet: DirichletBoundary::Segment {
                        from: Point2::new(0.0, y_top),
                        to: Point2::new(w, y_top),
                    },
                    mesh_options: mesh_options(h_c),
                    circles: Vec::new(),
                })
            }
            Kind::Busbar { w, t, rr } => {
                let h_c = w.min(t) / (8.0 * fin);
                let o = Point2::new(0.0, 0.0);
                let mut ids = 0..;
                let (mut regions, cond, surface) = graded_bar(&mut ids, o, w, t, h_s(h_c), h_c)?;
                let hd = 0.5 * w.hypot(t);
                let r1 = BUSBAR_NEAR_AIR * hd;
                let near = Polygon::circle(o, r1, n_circle)?;
                let id = RegionId(ids.next().unwrap_or(0));
                regions.push(Region::new(id, AIR, near.clone()).with_hole(surface));
                let (air, air_id) = air_shells(&mut ids, o, r1, near, rr, n_circle, fin)?;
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
                    mesh_options: mesh_options((rr - hd) / (8.0 * fin)),
                    circles: vec![(o, rr, n_circle)],
                })
            }
            Kind::BusbarPair { w, t, g } => {
                let h_c = w.min(t) / (8.0 * fin);
                // At least two elements across the gap.
                let hs = h_s(h_c).min(0.5 * g / fin.max(1.0));
                let y = 0.5 * (t + g);
                let mut ids = 0..;
                let (mut regions, c1, o1) =
                    graded_bar(&mut ids, Point2::new(0.0, y), w, t, hs, h_c)?;
                let (r2, c2, o2) = graded_bar(&mut ids, Point2::new(0.0, -y), w, t, hs, h_c)?;
                regions.extend(r2);
                let o = Point2::new(0.0, 0.0);
                let hd = 0.5 * w.hypot(2.0 * t + g);
                let r1 = BUSBAR_NEAR_AIR * hd;
                let rr = BUSBAR_PAIR_DOMAIN * hd;
                let near = Polygon::circle(o, r1, n_circle)?;
                let id = RegionId(ids.next().unwrap_or(0));
                let air = Region::new(id, AIR, near.clone());
                regions.push(air.with_hole(o1).with_hole(o2));
                let (air, air_id) = air_shells(&mut ids, o, r1, near, rr, n_circle, fin)?;
                regions.extend(air);
                let conductor = |regions, positive| EddyConductor { regions, positive };
                Ok(EddyDiscretization {
                    geometry: Geometry::new(PLANAR, regions)?,
                    mu_r,
                    sigma,
                    conductors: vec![conductor(c1, true), conductor(c2, false)],
                    dirichlet: DirichletBoundary::Regions(vec![RegionId(air_id)]),
                    mesh_options: mesh_options(rr / (16.0 * fin)),
                    circles: vec![(o, rr, n_circle)],
                })
            }
        }
    }

    /// Meshes the model at frequency `f` (Hz, ≥ 0; 0 = static), refines the mesh
    /// `refinement` times uniformly ([`super::refine_uniform_on_circles`]: every triangle
    /// split into four, boundary vertices on the true circles; 0 = the default mesh, at most
    /// [`MAX_REFINEMENT`]) and extracts R', L' and Z'. Uniform refinement halves h exactly and
    /// keeps the mesh nested, so a refinement study shows the a-priori P1 order (2 for the
    /// energy-type R' and L'), unlike re-meshing with a larger fineness.
    ///
    /// Errors: errors of [`EddyCurrentModel::discretize`], meshing, refinement and
    /// [`solve_eddy_current`]; [`Error::InvalidParameter`] for `refinement` above
    /// [`MAX_REFINEMENT`].
    pub fn solve(&self, f: f64, refinement: u32) -> Result<EddyCurrentResult> {
        unobserved(1, |t| self.solve_tracked(f, refinement, t))
    }

    /// [`EddyCurrentModel::solve`] with a progress observer ([`crate::observe`]), called
    /// inside the COCG solves; [`crate::observe::Control::Stop`] ends the solve with
    /// [`Error::Cancelled`].
    ///
    /// Errors: those of [`EddyCurrentModel::solve`], plus [`Error::Cancelled`].
    pub fn solve_observed(
        &self,
        f: f64,
        refinement: u32,
        observer: Observer<'_>,
    ) -> Result<EddyCurrentResult> {
        let mut t = Tracker::new(observer, 1);
        let r = self.solve_tracked(f, refinement, &mut t)?;
        t.finish()?;
        Ok(r)
    }

    fn solve_tracked(
        &self,
        f: f64,
        refinement: u32,
        tracker: &mut Tracker<'_>,
    ) -> Result<EddyCurrentResult> {
        let s = self.solve_full_tracked(f, refinement, tracker)?;
        Ok(self.result_of(f, &s))
    }

    /// The terminal quantities of the full solution `s` at frequency `f` (Hz).
    fn result_of(&self, f: f64, s: &EddyCurrentSolution) -> EddyCurrentResult {
        EddyCurrentResult {
            f_hz: f,
            r_ohm_per_m: s.r_ohm_per_m,
            l_h_per_m: s.l_h_per_m,
            z_ohm_per_m: s.z_ohm_per_m,
            delta_skin_m: skin_depth(f, self.sigma, self.mu_r),
            vertices: s.vertices,
            triangles: s.triangles,
        }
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
        let mesh = mesh_geometry(&d.geometry, &d.mesh_options)?;
        let circles: Vec<(Point2, f64)> = d.circles.iter().map(|&(c, r, _)| (c, r)).collect();
        let mesh = super::refine_uniform_on_circles(&mesh, &circles, refinement)?;
        Ok((mesh, d))
    }

    /// As [`EddyCurrentModel::solve`], returning the full field solution.
    ///
    /// Errors: as [`EddyCurrentModel::solve`].
    pub fn solve_full(&self, f: f64, refinement: u32) -> Result<EddyCurrentSolution> {
        unobserved(1, |t| self.solve_full_tracked(f, refinement, t))
    }

    fn solve_full_tracked(
        &self,
        f: f64,
        refinement: u32,
        tracker: &mut Tracker<'_>,
    ) -> Result<EddyCurrentSolution> {
        let (mesh, d) = self.mesh_and_discretization(f, refinement)?;
        tracker.report(0.0, 0)?;
        solve_eddy_current_tracked(
            &EddyCurrentProblem {
                mesh: &mesh,
                mu_r: &d.mu_r,
                sigma: &d.sigma,
                conductors: &d.conductors,
                dirichlet: &d.dirichlet,
                frequency: f,
            },
            tracker,
        )
    }

    /// As [`EddyCurrentModel::solve`], plus Â_z and B̂ at `points` (m) of the same solve for
    /// the loop current `current_peak` (A, peak amplitude, finite): [`probe_eddy`]. With 1 A
    /// |B̂| is the coupling in T/A at the point.
    ///
    /// Errors: as [`EddyCurrentModel::solve`] and [`probe_eddy`] (a point outside the mesh).
    pub fn solve_with_probe(
        &self,
        f: f64,
        refinement: u32,
        current_peak: f64,
        points: &[Point2],
    ) -> Result<(EddyCurrentResult, Vec<HarmonicMagneticProbe>)> {
        let (mesh, d) = self.mesh_and_discretization(f, refinement)?;
        let s = solve_eddy_current(&EddyCurrentProblem {
            mesh: &mesh,
            mu_r: &d.mu_r,
            sigma: &d.sigma,
            conductors: &d.conductors,
            dirichlet: &d.dirichlet,
            frequency: f,
        })?;
        let probes = probe_eddy(&mesh, &s.a, current_peak, points)?;
        Ok((self.result_of(f, &s), probes))
    }

    /// The field around the conductors for the loop current `current_peak` (A, peak amplitude), at
    /// `f` (Hz) and `refinement` as in [`EddyCurrentModel::solve`].
    ///
    /// Errors: as [`EddyCurrentModel::solve`] and [`StrayField::new`].
    pub fn stray_field(&self, f: f64, refinement: u32, current_peak: f64) -> Result<StrayField> {
        let (mesh, d) = self.mesh_and_discretization(f, refinement)?;
        let s = solve_eddy_current(&EddyCurrentProblem {
            mesh: &mesh,
            mu_r: &d.mu_r,
            sigma: &d.sigma,
            conductors: &d.conductors,
            dirichlet: &d.dirichlet,
            frequency: f,
        })?;
        StrayField::new(mesh, s.a, f, current_peak)
    }

    /// Field map ([`crate::eddy::eddy_field_map`]) of the solution at frequency `f` (Hz) and
    /// `refinement` level (as [`EddyCurrentModel::solve`]) for the loop current `current_peak`
    /// (A, peak amplitude): [`FieldQuantity::CurrentDensity`] |Ĵ| in A/m²,
    /// [`FieldQuantity::LossDensity`] ½|Ĵ|²/σ in W/m³ or [`FieldQuantity::FluxDensity`] |B̂| in T. With `max_triangles` the map is
    /// decimated for display onto a coarser refinement level ([`FieldMap::decimate`]; the
    /// field is still the one of the fine solve).
    ///
    /// Errors: as [`EddyCurrentModel::solve`], [`crate::eddy::eddy_field_map`] and
    /// [`FieldMap::decimate`].
    pub fn field_map(
        &self,
        f: f64,
        refinement: u32,
        quantity: FieldQuantity,
        current_peak: f64,
        max_triangles: Option<usize>,
    ) -> Result<FieldMap> {
        let (mesh, d) = self.mesh_and_discretization(f, refinement)?;
        let problem = EddyCurrentProblem {
            mesh: &mesh,
            mu_r: &d.mu_r,
            sigma: &d.sigma,
            conductors: &d.conductors,
            dirichlet: &d.dirichlet,
            frequency: f,
        };
        let s = solve_eddy_current(&problem)?;
        let map = eddy_field_map(&problem, &s, quantity, current_peak, refinement)?;
        match max_triangles {
            Some(n) => map.decimate(n),
            None => Ok(map),
        }
    }

    /// As [`EddyCurrentModel::field_map`] with a progress observer ([`crate::observe`];
    /// [`crate::observe::Control::Stop`] → [`Error::Cancelled`]), returning the map together
    /// with the nodal vector potential Re(Â)·I at ωt = 0 in Wb/m
    /// ([`crate::eddy::eddy_vector_potential`], contours = flux lines), both decimated with
    /// the same cap.
    ///
    /// Errors: those of [`EddyCurrentModel::field_map`], plus [`Error::Cancelled`].
    pub fn field_map_observed(
        &self,
        f: f64,
        refinement: u32,
        quantity: FieldQuantity,
        current_peak: f64,
        max_triangles: Option<usize>,
        observer: Observer<'_>,
    ) -> Result<FieldMaps> {
        let mut t = Tracker::new(observer, 1);
        let (mesh, d) = self.mesh_and_discretization(f, refinement)?;
        t.report(0.0, 0)?;
        let problem = EddyCurrentProblem {
            mesh: &mesh,
            mu_r: &d.mu_r,
            sigma: &d.sigma,
            conductors: &d.conductors,
            dirichlet: &d.dirichlet,
            frequency: f,
        };
        let s = solve_eddy_current_tracked(&problem, &mut t)?;
        let maps = FieldMaps {
            map: eddy_field_map(&problem, &s, quantity, current_peak, refinement)?,
            nodal: eddy_vector_potential(&problem, &s, current_peak, refinement)?,
        }
        .decimated(max_triangles)?;
        t.finish()?;
        Ok(maps)
    }
}

/// One point of an R_ac(f) sweep ([`rac_sweep`]), per unit length of the planar model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RacPoint {
    /// Frequency in Hz.
    pub f_hz: f64,
    /// AC resistance R'_ac = 2P'/|I|² in Ω/m (all conductors of the loop in series).
    pub r_ac_ohm_per_m: f64,
    /// AC inductance L'_ac = 4W'/|I|² in H/m.
    pub l_ac_h_per_m: f64,
    /// Resistance factor F_R = R'_ac/R'_dc (dimensionless, ≥ 1 up to discretisation), with
    /// R'_dc from the f = 0 solve of the same model and refinement.
    pub f_r: f64,
    /// Skin depth δ of the conductor material in m (+∞ at f = 0).
    pub delta_skin_m: f64,
}

/// R_ac(f) table of `model`: solves at f = 0 (R'_dc) and at every frequency of `freqs` (Hz,
/// finite, ≥ 0, at most [`MAX_SWEEP_POINTS`]) on the `refinement` level of
/// [`EddyCurrentModel::solve`] (each frequency has its own skin-depth graded mesh). At
/// f → 0 the mesh equals the DC mesh and F_R → 1 (the AC correction is O((size/δ)⁴)).
///
/// Errors ([`Error::InvalidParameter`]): no frequency or more than [`MAX_SWEEP_POINTS`], a
/// negative or non-finite frequency; errors of [`EddyCurrentModel::solve`].
pub fn rac_sweep(
    model: &EddyCurrentModel,
    freqs: &[f64],
    refinement: u32,
) -> Result<Vec<RacPoint>> {
    rac_sweep_observed(model, freqs, refinement, &mut |_| Control::Continue)
}

/// [`rac_sweep`] with a progress observer ([`crate::observe`]): one step per solve (step 0 is
/// the DC solve, step k the k-th frequency of `freqs`), the observer is called at the start
/// of every step and inside every COCG solve. [`Control::Stop`] ends the sweep at once with
/// [`Error::Cancelled`]; the fraction is monotone from 0 to 1.
///
/// Errors: those of [`rac_sweep`], plus [`Error::Cancelled`].
pub fn rac_sweep_observed(
    model: &EddyCurrentModel,
    freqs: &[f64],
    refinement: u32,
    observer: Observer<'_>,
) -> Result<Vec<RacPoint>> {
    check_sweep(freqs)?;
    let mut t = Tracker::new(observer, freqs.len() + 1);
    t.begin_step(0)?;
    let dc = model.solve_tracked(0.0, refinement, &mut t)?;
    let points = freqs
        .iter()
        .enumerate()
        .map(|(k, &f)| {
            t.begin_step(k + 1)?;
            let r = if f == 0.0 {
                dc.clone()
            } else {
                model.solve_tracked(f, refinement, &mut t)?
            };
            Ok(rac_point(f, &r, &dc))
        })
        .collect::<Result<Vec<_>>>()?;
    t.finish()?;
    Ok(points)
}

/// [`rac_sweep`] with the solves left to the caller, who may run them side by side: `solve_all`
/// gets the frequencies to solve in Hz (0 first, then the positive ones of `freqs` in their order) and
/// returns the result of [`EddyCurrentModel::solve`] for each of them in the same order. Every solve
/// has its own factorisation, up to 256 MB (48 MB on Android and wasm32); the caller limits the number
/// at the same time.
///
/// Errors: those of [`rac_sweep`] for `freqs`; [`Error::InvalidParameter`] when `solve_all` returns
/// another number of results; the errors of `solve_all`.
pub fn rac_sweep_with(
    freqs: &[f64],
    solve_all: impl FnOnce(&[f64]) -> Result<Vec<EddyCurrentResult>>,
) -> Result<Vec<RacPoint>> {
    check_sweep(freqs)?;
    let mut needed = vec![0.0];
    needed.extend(freqs.iter().filter(|&&f| f > 0.0));
    let solved = solve_all(&needed)?;
    let (Some((dc, mut rest)), true) = (solved.split_first(), solved.len() == needed.len()) else {
        return Err(Error::InvalidParameter(format!(
            "rac_sweep_with needs {} results, got {}",
            needed.len(),
            solved.len()
        )));
    };
    Ok(freqs
        .iter()
        .map(|&f| match rest.split_first() {
            Some((r, later)) if f > 0.0 => {
                rest = later;
                rac_point(f, r, dc)
            }
            _ => rac_point(f, dc, dc),
        })
        .collect())
}

fn check_sweep(freqs: &[f64]) -> Result<()> {
    if freqs.is_empty() || freqs.len() > MAX_SWEEP_POINTS {
        return Err(Error::InvalidParameter(format!(
            "rac_sweep needs 1 to {MAX_SWEEP_POINTS} frequencies, got {}",
            freqs.len()
        )));
    }
    if let Some(f) = freqs.iter().find(|&&f| !(f >= 0.0 && f.is_finite())) {
        return Err(Error::InvalidParameter(format!(
            "frequency must be finite and >= 0 Hz, got {f}"
        )));
    }
    Ok(())
}

/// Sweep point of the solve `r` at `f` (Hz) with the DC solve `dc` of the same model.
fn rac_point(f: f64, r: &EddyCurrentResult, dc: &EddyCurrentResult) -> RacPoint {
    RacPoint {
        f_hz: f,
        r_ac_ohm_per_m: r.r_ohm_per_m,
        l_ac_h_per_m: r.l_h_per_m,
        f_r: r.r_ohm_per_m / dc.r_ohm_per_m,
        delta_skin_m: r.delta_skin_m,
    }
}

/// Largest number of frequencies of one [`rac_sweep`].
pub const MAX_SWEEP_POINTS: usize = 256;

/// Near air region of the busbar: circle of this many half-diagonals around the bar.
const BUSBAR_NEAR_AIR: f64 = 1.25;

/// Point spacing of every line of a graded stack `ys` (positions in m, monotonic): the
/// thinner of the two strips the line bounds.
fn line_spacings(ys: &[f64]) -> Vec<f64> {
    let th: Vec<f64> = ys.windows(2).map(|p| (p[1] - p[0]).abs()).collect();
    (0..ys.len())
        .map(|i| {
            let a = if i > 0 { th[i - 1] } else { f64::INFINITY };
            let b = th.get(i).copied().unwrap_or(f64::INFINITY);
            a.min(b)
        })
        .collect()
}

/// Points on the line y from x = 0 to x = w (m) with spacing at most `s` (m).
fn line_points(y: f64, s: f64, w: f64) -> Result<Vec<Point2>> {
    let n = point_count(w / s, "a grid line")?;
    Ok((0..=n)
        .map(|i| Point2::new(w * i as f64 / n as f64, y))
        .collect())
}

/// Strip 0 ≤ x ≤ w between the lines y_lo and y_hi (m) with the point spacings s_lo, s_hi
/// (m) on them.
fn strip(y_lo: f64, s_lo: f64, y_hi: f64, s_hi: f64, w: f64) -> Result<Polygon> {
    let mut v = line_points(y_lo, s_lo, w)?;
    v.extend(line_points(y_hi, s_hi, w)?.into_iter().rev());
    Polygon::new(v)
}

/// Solid bar `w` × `t` (m) around `c`, graded below its whole surface with concentric rectangles: the
/// layers grow from `h_s` (m) to `h_c` (m). Returns the regions (ids from `ids`), the region ids of the
/// conductor and its surface (the hole of the surrounding region).
fn graded_bar(
    ids: &mut std::ops::RangeFrom<u32>,
    c: Point2,
    w: f64,
    t: f64,
    h_s: f64,
    h_c: f64,
) -> Result<(Vec<Region>, Vec<RegionId>, Polygon)> {
    let half = 0.5 * w.min(t);
    // Depths of the inner rectangles below the surface, graded from it.
    let mut depths = vec![0.0];
    let inner = rings(0.0, half, h_s, h_c, false)?;
    depths.extend(inner.into_iter().map(|r| half - r.0));
    let sp = line_spacings(&depths);
    let rect = |k: usize| rectangle_points(c, 0.5 * w - depths[k], 0.5 * t - depths[k], sp[k]);
    let mut regions = Vec::new();
    let mut cond = Vec::new();
    for k in 0..depths.len() {
        let id = RegionId(ids.next().unwrap_or(0));
        let mut r = Region::new(id, COPPER, rect(k)?);
        if k + 1 < depths.len() {
            r = r.with_hole(rect(k + 1)?);
        }
        regions.push(r);
        cond.push(id);
    }
    Ok((regions, cond, rect(0)?))
}

/// Rectangle |x − c_x| ≤ hx, |y − c_y| ≤ hy (m) with points at spacing at most `s` (m) on its edges.
fn rectangle_points(c: Point2, hx: f64, hy: f64, s: f64) -> Result<Polygon> {
    let corners = [
        Point2::new(c.x - hx, c.y - hy),
        Point2::new(c.x + hx, c.y - hy),
        Point2::new(c.x + hx, c.y + hy),
        Point2::new(c.x - hx, c.y + hy),
    ];
    let mut v = Vec::new();
    for k in 0..4 {
        let (a, b) = (corners[k], corners[(k + 1) % 4]);
        let len = (b.x - a.x).hypot(b.y - a.y);
        let n = point_count(len / s, "a rectangle edge")?;
        for i in 0..n {
            let t = i as f64 / n as f64;
            v.push(Point2::new(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)));
        }
    }
    Polygon::new(v)
}

/// Outer domain radius of the busbar pair in units of its half-diagonal: at the distance r the boundary
/// changes the stray field by about (r/R)², 1 % at 20 half-diagonals.
pub const BUSBAR_PAIR_DOMAIN: f64 = 200.0;

/// Outer domain radius of the two-wire template in units of the centre distance.
pub const TWO_WIRE_DOMAIN: f64 = 40.0;

/// Segments of a conductor surface circle of radius `r` (m): the template default `n_circle`
/// or more, so that the circumferential spacing is at most 1.5·h_s.
fn surface_segments(r: f64, h_s: f64, n_circle: usize) -> Result<usize> {
    let n = point_count(
        2.0 * std::f64::consts::PI * r / (1.5 * h_s),
        "a conductor surface",
    )?;
    Ok(n.max(n_circle))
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
fn rings(lo: f64, hi: f64, h_s: f64, h_c: f64, grade_lo: bool) -> Result<Vec<(f64, f64)>> {
    scale_ratio(h_c, h_s, "conductor spacing h_c / skin-layer spacing h_s")?;
    // Uniform part: about (hi - lo)/h_c rings; graded part: a few dozen per decade.
    point_count((hi - lo) / h_c, "the rings through a conductor")?;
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
    Ok(out)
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
    scale_ratio(r_max, r_in, "outer domain radius / conductor radius")?;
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
    let n0 = surface_segments(a, h_s, n_circle)?;
    let outer = Polygon::circle(c, a, n0)?;
    let mut prev = outer.clone();
    let mut regions = Vec::new();
    let mut cond = Vec::new();
    for (r, s) in rings(0.0, a, h_s, h_c, false)? {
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

/// Foil (layer) winding in a core window, the 1-D portion of Dowell's model: `layers` m foils
/// of `thickness` d (m) and `width` b (m, the full window height: porosity 1), stacked in y with
/// insulation `gap` g (m, ≥ 0, air) between them; foil k (k = 1 … m from the bottom) occupies
/// (k − 1)(d + g) ≤ y ≤ (k − 1)(d + g) + d, 0 ≤ x ≤ b. All foils are solid conductors in series
/// with the loop current (+z). The core is ideal (μ → ∞): bottom y = 0 and both sides carry
/// the natural condition (tangential H = 0, so H = 0 below the first layer); the top line
/// y = m·d + (m − 1)·g carries A = 0, so that Ampère gives H_x = m·I/b there. The field is then
/// one-dimensional and the template reproduces Dowell's assumption exactly.
///
/// Closed forms (P. L. Dowell, "Effects of eddy currents in transformer windings",
/// Proc. IEE 113 (8), 1966, pp. 1387–1394; Δ = d/δ): R'_dc = m/(σ·d·b),
/// F_R = Δ·[(sinh 2Δ + sin 2Δ)/(cosh 2Δ − cos 2Δ) + 2(m² − 1)/3·(sinh Δ − sin Δ)/(cosh Δ + cos Δ)];
/// at DC L' = μ0/b·[d·Σ_k((k − 1)² + (k − 1) + 1/3) + g·Σ_{k<m} k²].
/// Mesh: each foil graded by δ from both surfaces (module docs). Material (`sigma` in S/m,
/// relative `mu_r` of the foils) and fineness as for [`round_wire`].
///
/// Errors ([`Error::InvalidParameter`]): `layers` not in 1 … [`MAX_FOIL_LAYERS`], a thickness
/// or width not finite and > 0, a gap not finite and ≥ 0, σ, μ_r or fineness out of range.
#[allow(clippy::too_many_arguments)]
pub fn foil_winding(
    layers: usize,
    thickness: f64,
    gap: f64,
    width: f64,
    sigma: f64,
    mu_r: f64,
    fineness: f64,
) -> Result<EddyCurrentModel> {
    if !(1..=MAX_FOIL_LAYERS).contains(&layers) {
        return Err(Error::InvalidParameter(format!(
            "layers must be 1 ... {MAX_FOIL_LAYERS}, got {layers}"
        )));
    }
    positive(thickness, "foil thickness in m")?;
    positive(width, "foil width in m")?;
    if !(gap >= 0.0 && gap.is_finite()) {
        return Err(Error::InvalidParameter(format!(
            "gap must be finite and >= 0 m, got {gap}"
        )));
    }
    EddyCurrentModel::new(
        Kind::Foil {
            m: layers,
            d: thickness,
            g: gap,
            w: width,
        },
        sigma,
        mu_r,
        fineness,
    )
}

/// Largest number of layers of [`foil_winding`].
pub const MAX_FOIL_LAYERS: usize = 32;

/// Rectangular busbar `width` × `thickness` (m), centred at the origin (width along x), with a
/// coaxial return at `r_return` (m, A = 0 on that circle, as [`round_wire`]); air in between.
/// The bar is graded by δ below its whole surface (concentric rectangles). Material and
/// fineness as for [`round_wire`].
///
/// Closed forms at DC: R' = 1/(σ·w·t); L' = μ0/(2π)·ln(r_return/g) with the geometric mean
/// distance g of the rectangle from itself (Grover, *Inductance Calculations*, 1946, ch. 3;
/// exact for a uniform current up to the quadrupole term of the return circle,
/// O((w/r_return)⁴)). No closed form exists for R_ac; use [`rac_sweep`] and a refinement study.
///
/// Errors ([`Error::InvalidParameter`]): a dimension not finite and > 0, `r_return` below twice
/// the half-diagonal √(w² + t²)/2, σ, μ_r or fineness out of range.
pub fn busbar(
    width: f64,
    thickness: f64,
    r_return: f64,
    sigma: f64,
    mu_r: f64,
    fineness: f64,
) -> Result<EddyCurrentModel> {
    positive(width, "width in m")?;
    positive(thickness, "thickness in m")?;
    positive(r_return, "r_return in m")?;
    let hd = 0.5 * width.hypot(thickness);
    if r_return < 2.0 * hd {
        return Err(Error::InvalidParameter(format!(
            "r_return {r_return} m must be at least the diagonal {} m of the busbar",
            2.0 * hd
        )));
    }
    EddyCurrentModel::new(
        Kind::Busbar {
            w: width,
            t: thickness,
            rr: r_return,
        },
        sigma,
        mu_r,
        fineness,
    )
}

/// Two equal busbars `width` × `thickness` (m, width along x) that face each other across the `gap` (m)
/// in y, currents +I (upper bar, y > 0) and −I (lower bar), in open space truncated by A = 0 on a circle
/// of [`BUSBAR_PAIR_DOMAIN`] half-diagonals. A width below the thickness gives bars side by side. Both
/// bars are graded by δ below their surfaces. Result: loop R' and L' of both bars; the field outside is
/// the subject of [`crate::stray`]. Material and fineness as for [`round_wire`].
///
/// Closed forms at DC: R' = 2/(σ·w·t); L' = μ0/π·ln(g_12/g_11) with the geometric mean distances
/// between the bars and of a bar from itself (Grover, *Inductance Calculations*, 1946, ch. 3). For
/// w ≫ gap + thickness, L' → μ0·(gap + 2·t/3)/w.
///
/// Errors ([`Error::InvalidParameter`]): a dimension not finite and > 0, σ, μ_r or fineness out of
/// range.
pub fn busbar_pair(
    width: f64,
    thickness: f64,
    gap: f64,
    sigma: f64,
    mu_r: f64,
    fineness: f64,
) -> Result<EddyCurrentModel> {
    positive(width, "width in m")?;
    positive(thickness, "thickness in m")?;
    positive(gap, "gap in m")?;
    EddyCurrentModel::new(
        Kind::BusbarPair {
            w: width,
            t: thickness,
            g: gap,
        },
        sigma,
        mu_r,
        fineness,
    )
}
