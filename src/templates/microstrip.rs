//! Microstrip line (F4 planar, quasi-TEM): capacitance per unit length with and without the
//! substrate, effective permittivity and characteristic impedance.
//!
//! **Model.** Zero-thickness strip of width w at height h on a substrate (ε_r, thickness h)
//! over an infinite ground plane, air above. The line is symmetric about x = 0, so only the
//! quarter disk x ≥ 0, y ≥ 0, r ≤ R is meshed: the plane x = 0 is a symmetry plane (natural
//! condition), y = 0 is the ground (0 V), the strip 0 ≤ x ≤ w/2 on the interface y = h is a
//! line of mesh vertices fixed to 1 V (it needs no area), and the full-line capacitance is
//! twice the half-model charge.
//!
//! **Open boundary.** Far from the line the potential of strip and ground is a multipole
//! expansion φ = Σ b_n·sin(nθ)/rⁿ (θ from the ground plane, odd n only by symmetry), dominated
//! by the line dipole n = 1. On the arc r = R the template imposes the first-order asymptotic
//! (Robin) condition ∂φ/∂r = −φ/R, exact for the dipole term; the error comes from the n = 3
//! term, relative O((d/R)⁴) with d ≈ h + w/2. R ≥ 20·(h + w/2) keeps the truncation below
//! 0.1 % (checked in the tests against a domain of twice the radius).
//!
//! **Mesh.** A core quarter disk r ≤ 2·(h + w/2) and quarter rings with doubling radii up to
//! R, each arc sampled with 64·fineness segments, grade the elements with the distance from
//! the line. The interface points are graded geometrically towards the strip edge, where the
//! field is singular (φ − 1 ∝ r^½; smallest spacing min(w/2, h)/(128·fineness), ratio 1.2).
//! The quality mesh (minimum angle 30°) is refined uniformly once more as part of the template
//! mesh. Uniform refinement keeps the grading; P1 energy quantities then converge at an
//! observed order between 1 (the r^½ singularity) and 2.
//!
//! **Results** (Hammerstad & Jensen 1980 is the verification reference): C' (F/m) with the
//! substrate, C'_air (F/m) with ε_r = 1 on the same mesh, ε_eff = C'/C'_air and
//! Z0 = 1/(c0·√(C'·C'_air)) (Ω).

use jouleon_core::{Error, Result};

use super::{circle_segments, point_count, positive, MAX_STEINER_POINTS};
use crate::constants::EPSILON_0;
use crate::field_map::{electrostatic_field_map, FieldMap, FieldMaps, FieldQuantity, NodalField};
use crate::geometry::{Geometry, MaterialId, ModelKind, Point2, Polygon, Region, RegionId};
use crate::mesh::{mesh_geometry, Mesh, MeshOptions};
use crate::observe::{unobserved, Control, Observer, Tracker};
use crate::poisson::{assemble_stiffness, solve_dirichlet_tracked};
use crate::probe::{electric_points, ElectricProbe, MeshProbe};
use crate::sparse::{CgOptions, CsrMatrix};

/// Speed of light in vacuum c0 in m/s (exact, SI defining constant).
const C_0: f64 = 299_792_458.0;

/// Outer radius of the quarter-disk domain in units of (h + w/2).
const DOMAIN_RADIUS_FACTOR: f64 = 20.0;

/// Largest height to width ratio h/w (dimensionless). The mesh grows in proportion to it (the
/// strip edge sets the element size along the whole interface): h/w = 200 gives 0.2 million
/// triangles and takes seconds, h/w = 1000 has no result after 45 s. The closed form ends
/// earlier (Hammerstad & Jensen 1980: 0.01 ≤ w/h ≤ 100).
const MAX_HEIGHT_TO_WIDTH: f64 = 200.0;

/// Largest width to height ratio w/h (dimensionless), as [`MAX_HEIGHT_TO_WIDTH`]: 1000 (a
/// 50 mm busbar 50 µm above its return plane) gives 0.7 million triangles.
const MAX_WIDTH_TO_HEIGHT: f64 = 1000.0;

/// Largest number of polygon vertices of the half model (count). The mesh has 23 to 74
/// triangles per vertex, so this is about a million triangles; a fineness of 16 at the usual
/// ratios needs 16 000.
const MAX_OUTLINE_POINTS: usize = 30_000;

/// Uniform refinements that are part of the template mesh: the quality mesher grades the
/// triangles away from the boundary features too quickly for the field around a narrow strip,
/// one uniform refinement brings the default mesh within about 0.4 % of Hammerstad–Jensen.
const BUILT_IN_REFINEMENTS: u32 = 1;

/// A ready-to-solve microstrip model (planar, per unit length), see the module documentation.
#[derive(Debug, Clone, PartialEq)]
pub struct MicrostripModel {
    /// Strip width w in m.
    pub width: f64,
    /// Substrate thickness h in m.
    pub height: f64,
    /// Relative permittivity of the substrate (dimensionless).
    pub eps_r: f64,
    /// Radius R of the quarter-disk domain in m (Robin condition on r = R).
    pub domain_radius: f64,
    /// Half-model geometry: region 0 substrate (material 0), region 1 air (material 1).
    pub geometry: Geometry,
    /// Mesh options at the requested fineness.
    pub mesh_options: MeshOptions,
    /// Physical circles (centre in m, radius in m) for [`super::refine_uniform_on_circles`]:
    /// the outer arc.
    pub circles: Vec<(Point2, f64)>,
}

/// Result of [`MicrostripModel::solve`].
#[derive(Debug, Clone, PartialEq)]
pub struct MicrostripResult {
    /// Capacitance per unit length C' with the substrate, F/m (full line).
    pub c_f_per_m: f64,
    /// Capacitance per unit length C'_air with the substrate replaced by air, F/m.
    pub c_air_f_per_m: f64,
    /// Effective permittivity ε_eff = C'/C'_air (dimensionless).
    pub eps_eff: f64,
    /// Quasi-TEM characteristic impedance Z0 = 1/(c0·√(C'·C'_air)), Ω.
    pub z0_ohm: f64,
    /// Number of vertices of the half-model mesh.
    pub vertices: usize,
    /// Number of triangles of the half-model mesh.
    pub triangles: usize,
}

/// Gauss's-law check of one microstrip solve (full line), from
/// [`MicrostripModel::gauss_law`] or [`MicrostripModel::field_map_gauss_observed`].
///
/// Gauss's law: the free charge on the strip is the flux of D = −ε·∇φ through any closed
/// contour around it, Q' = ∮ D·n ds, and Q' = C'·V by the definition of capacitance. For P1 the
/// contour flux converges with the field, the residual C' with its square, so `mismatch`
/// measures the field error (reference case `field2d/microstrip-field-gauss`: |mismatch| ≤ 1 %).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicrostripGauss {
    /// Strip charge per unit length Q' = ∮ D·n ds in C/m (full line): the flux of the P1 field
    /// through rectangles around the strip at distance d, averaged over d ∈ [0.3·h, 0.7·h].
    pub charge_c_per_m: f64,
    /// Capacitance per unit length C' in F/m of the same solve (residual charge at the strip
    /// vertices divided by V; equals [`MicrostripResult::c_f_per_m`] of the same mesh).
    pub c_f_per_m: f64,
    /// Q'/(C'·V) − 1 (dimensionless).
    pub mismatch: f64,
}

/// Number of contours of the band average in [`MicrostripGauss::charge_c_per_m`] (count).
const GAUSS_CONTOURS: usize = 41;

/// ∫ D·n ds = ∫ −ε·∇φ·n ds along the straight segment p → q (m) with the unit normal `normal`,
/// exact for the P1 field φ (V) with ε (F/m) per triangle: the segment is clipped against every
/// triangle; a piece on a mesh edge counts half for each of its two triangles.
fn segment_flux(
    mesh: &Mesh,
    phi: &[f64],
    eps: &[f64],
    p: Point2,
    q: Point2,
    normal: [f64; 2],
) -> f64 {
    let len = (q.x - p.x).hypot(q.y - p.y);
    let mut total = 0.0;
    for (t, tri) in mesh.triangles.iter().enumerate() {
        let v = tri.map(|i| mesh.vertices[i]);
        let u = tri.map(|i| phi[i]);
        let area2 = (v[1].x - v[0].x) * (v[2].y - v[0].y) - (v[2].x - v[0].x) * (v[1].y - v[0].y);
        // Barycentric λ_i(s) along the segment is affine in s ∈ [0, 1]: clip to all λ_i ≥ 0.
        let (mut lo, mut hi) = (0.0f64, 1.0f64);
        let mut grad = [0.0; 2];
        let mut weight = 1.0;
        for i in 0..3 {
            let (b, c) = (v[(i + 1) % 3], v[(i + 2) % 3]);
            let lam = |x: Point2| ((b.x - x.x) * (c.y - x.y) - (c.x - x.x) * (b.y - x.y)) / area2;
            let (l0, l1) = (lam(p), lam(q));
            grad[0] += u[i] * (b.y - c.y) / area2;
            grad[1] += u[i] * (c.x - b.x) / area2;
            if l0.abs() < 1e-12 && l1.abs() < 1e-12 {
                weight = 0.5;
                continue;
            }
            if (l1 - l0).abs() < 1e-300 {
                if l0 < 0.0 {
                    hi = -1.0;
                }
            } else {
                let s = -l0 / (l1 - l0);
                if l1 > l0 {
                    lo = lo.max(s);
                } else {
                    hi = hi.min(s);
                }
            }
        }
        if hi > lo {
            total +=
                -eps[t] * (grad[0] * normal[0] + grad[1] * normal[1]) * (hi - lo) * len * weight;
        }
    }
    total
}

/// Microstrip template: strip `width` w (m) on a substrate of thickness `height` h (m) and
/// relative permittivity `eps_r`, zero strip thickness (`strip_thickness` must be 0 m).
///
/// Errors ([`Error::InvalidParameter`]): w, h or ε_r not finite and > 0, h/w above 200 or w/h
/// above 1000 (often a wrong length unit; a real conductor that wide is a
/// [`super::parallel_plate`]), a strip thickness other than 0 m (not supported yet), fineness
/// out of (0, 16] or too high for the ratio of the sizes (above about a million triangles).
pub fn microstrip(
    width: f64,
    height: f64,
    strip_thickness: f64,
    eps_r: f64,
    fineness: f64,
) -> Result<MicrostripModel> {
    positive(width, "width in m")?;
    positive(height, "height in m")?;
    positive(eps_r, "eps_r")?;
    if strip_thickness != 0.0 {
        return Err(Error::InvalidParameter(format!(
            "microstrip supports only a zero-thickness strip (strip_thickness = 0 m), got \
             {strip_thickness} m"
        )));
    }
    if width > MAX_WIDTH_TO_HEIGHT * height {
        // Real for a laminated busbar or a pair of power planes, and there the fringing field
        // that the other template leaves out is small.
        return Err(Error::InvalidParameter(format!(
            "microstrip: width {width} m is more than {MAX_WIDTH_TO_HEIGHT} times the height \
             {height} m; check that both are in m, and use parallel_plate for a conductor that \
             wide (its error, the missing fringing field, is below 1 %)"
        )));
    }
    if height > MAX_HEIGHT_TO_WIDTH * width {
        return Err(Error::InvalidParameter(format!(
            "microstrip: height {height} m is more than {MAX_HEIGHT_TO_WIDTH} times the width \
             {width} m, too much for a mesh; check that both are in m"
        )));
    }
    let model = build(width, height, eps_r, fineness, DOMAIN_RADIUS_FACTOR)?;
    let points: usize = model
        .geometry
        .regions
        .iter()
        .map(|r| r.outer.vertices().len())
        .sum();
    if points > MAX_OUTLINE_POINTS {
        return Err(Error::InvalidParameter(format!(
            "microstrip: fineness {fineness} with width {width} m and height {height} m needs \
             {points} points along the outlines (limit {MAX_OUTLINE_POINTS}); use a smaller \
             fineness"
        )));
    }
    Ok(model)
}

/// The template with the domain radius R ≥ `radius_factor`·(h + w/2): a core quarter disk of
/// radius r_1 = 2·(h + w/2) around the strip and quarter rings r_k = 2^(k−1)·r_1 up to R.
fn build(
    width: f64,
    height: f64,
    eps_r: f64,
    fineness: f64,
    radius_factor: f64,
) -> Result<MicrostripModel> {
    use std::f64::consts::FRAC_PI_2;
    let n_quarter = (circle_segments(fineness)? / 4).max(16);
    let dt = FRAC_PI_2 / n_quarter as f64;
    let (a, h) = (0.5 * width, height);
    let mut radii = vec![2.0 * (h + a)];
    while radii[radii.len() - 1] < radius_factor * (h + a) * (1.0 - 1e-12) {
        radii.push(2.0 * radii[radii.len() - 1]);
    }
    // Where each circle crosses the interface y = h (r > h for every circle).
    let theta: Vec<f64> = radii.iter().map(|&r| (h / r).asin()).collect();
    let x_cross: Vec<f64> = radii.iter().zip(&theta).map(|(r, t)| r * t.cos()).collect();

    // Interface points: graded geometrically towards the strip edge x = a inside the core
    // (spacing from s0, ratio 1.2, at most the core arc spacing), then uniform in each ring
    // with the arc spacing of its inner circle. The crossing points are added separately.
    let s0 = a.min(h) / (128.0 * fineness);
    let q = 1.2;
    let cap = (radii[0] * dt).min(0.25 * a.min(h) / fineness);
    // The uniform part of the interface has about x_cross[0]/cap points: check it before the
    // loops below run (an extreme width/height ratio would otherwise allocate without bound).
    point_count(x_cross[0] / cap, "the microstrip substrate interface")?;
    let mut xs = vec![a];
    let (mut x, mut d) = (a, s0);
    while x - d > 0.5 * d {
        x -= d;
        xs.push(x);
        d = (d * q).min(cap);
    }
    let (mut x, mut d) = (a, s0);
    while x + d < x_cross[0] - 0.5 * d {
        x += d;
        xs.push(x);
        d = (d * q).min(cap);
    }
    for k in 1..radii.len() {
        let d = radii[k - 1] * dt;
        let m = point_count(
            ((x_cross[k] - x_cross[k - 1]) / d).round(),
            "a microstrip interface segment",
        )?;
        for i in 0..=m {
            xs.push(x_cross[k - 1] + (x_cross[k] - x_cross[k - 1]) * i as f64 / m as f64);
        }
    }
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    let between = |lo: f64, hi: f64| -> Vec<f64> {
        xs.iter()
            .copied()
            .filter(|&x| x > lo + 1e-9 * hi && x < hi - 1e-9 * hi)
            .collect()
    };
    // Points of the arc of radius r strictly between the angles lo and hi, rising (or falling
    // with `rev`).
    let arc = |r: f64, lo: f64, hi: f64, rev: bool| -> Vec<Point2> {
        let mut p: Vec<Point2> = (1..n_quarter)
            .map(|k| k as f64 * dt)
            .filter(|&t| t > lo + 0.3 * dt && t < hi - 0.3 * dt)
            .map(|t| Point2::new(r * t.cos(), r * t.sin()))
            .collect();
        if rev {
            p.reverse();
        }
        p
    };
    let on_interface = |xs: &[f64]| xs.iter().map(|&x| Point2::new(x, h)).collect::<Vec<_>>();

    let mut regions = Vec::with_capacity(2 * radii.len());
    for k in 0..radii.len() {
        let (r1, t1, x1) = (radii[k], theta[k], x_cross[k]);
        let (r0, t0, x0) = if k == 0 {
            (0.0, 0.0, 0.0)
        } else {
            (radii[k - 1], theta[k - 1], x_cross[k - 1])
        };
        let mid = between(x0, x1);
        // Substrate part: ground, outer arc up to the interface, interface back, inner arc down.
        let mut sub = vec![Point2::new(r0, 0.0), Point2::new(r1, 0.0)];
        sub.extend(arc(r1, 0.0, t1, false));
        sub.push(Point2::new(x1, h));
        sub.extend(on_interface(&mid).into_iter().rev());
        sub.push(Point2::new(x0, h));
        if k > 0 {
            sub.extend(arc(r0, 0.0, t0, true));
        }
        // Air part: interface, outer arc up to the axis, axis down, inner arc back.
        let mut air = vec![Point2::new(x0, h)];
        air.extend(on_interface(&mid));
        air.push(Point2::new(x1, h));
        air.extend(arc(r1, t1, FRAC_PI_2, false));
        air.push(Point2::new(0.0, r1));
        if k > 0 {
            air.push(Point2::new(0.0, r0));
            air.extend(arc(r0, t0, FRAC_PI_2, true));
        }
        let id = 2 * k as u32;
        regions.push(Region::new(RegionId(id), MaterialId(0), Polygon::new(sub)?));
        regions.push(Region::new(
            RegionId(id + 1),
            MaterialId(1),
            Polygon::new(air)?,
        ));
    }
    let r_dom = radii[radii.len() - 1];
    Ok(MicrostripModel {
        width,
        height,
        eps_r,
        domain_radius: r_dom,
        geometry: Geometry::new(ModelKind::Planar { length_z: 1.0 }, regions)?,
        mesh_options: MeshOptions {
            min_angle_deg: 30.0,
            max_steiner_points: MAX_STEINER_POINTS,
            ..MeshOptions::default()
        },
        circles: radii.iter().map(|&r| (Point2::new(0.0, 0.0), r)).collect(),
    })
}

impl MicrostripModel {
    /// Meshes the half model and computes C', C'_air, ε_eff and Z0.
    ///
    /// Errors: meshing and solver errors.
    pub fn solve(&self) -> Result<MicrostripResult> {
        self.solve_refined(0)
    }

    /// As [`MicrostripModel::solve`] after `refinements` uniform refinements
    /// ([`super::refine_uniform_on_circles`], the outer arc re-sampled on the true circle).
    ///
    /// Errors: as [`MicrostripModel::solve`] and [`super::refine_uniform_on_circles`].
    pub fn solve_refined(&self, refinements: u32) -> Result<MicrostripResult> {
        unobserved(1, |t| self.solve_tracked(refinements, t))
    }

    /// [`MicrostripModel::solve_refined`] with a progress observer ([`crate::observe`],
    /// called inside both CG solves); [`crate::observe::Control::Stop`] ends the solve with
    /// [`Error::Cancelled`].
    ///
    /// Errors: those of [`MicrostripModel::solve_refined`], plus [`Error::Cancelled`].
    pub fn solve_refined_observed(
        &self,
        refinements: u32,
        observer: Observer<'_>,
    ) -> Result<MicrostripResult> {
        let mut t = Tracker::new(observer, 1);
        let r = self.solve_tracked(refinements, &mut t)?;
        t.finish()?;
        Ok(r)
    }

    /// The half-model mesh (x ≥ 0) after the built-in and `refinements` further uniform
    /// refinements; its refinement level count above the quality mesh is
    /// `refinements` + 1.
    fn refined_mesh(&self, refinements: u32) -> Result<Mesh> {
        let mesh = mesh_geometry(&self.geometry, &self.mesh_options)?;
        super::refine_uniform_on_circles(&mesh, &self.circles, BUILT_IN_REFINEMENTS + refinements)
    }

    fn solve_tracked(&self, refinements: u32, t: &mut Tracker<'_>) -> Result<MicrostripResult> {
        let mesh = self.refined_mesh(refinements)?;
        t.report(0.0, 0)?;
        let c = t.part(0, 2, |t| self.half_charge(&mesh, self.eps_r, t))? * 2.0;
        let c_air = t.part(1, 2, |t| self.half_charge(&mesh, 1.0, t))? * 2.0;
        Ok(MicrostripResult {
            c_f_per_m: c,
            c_air_f_per_m: c_air,
            eps_eff: c / c_air,
            z0_ohm: 1.0 / (C_0 * (c * c_air).sqrt()),
            vertices: mesh.vertices.len(),
            triangles: mesh.triangles.len(),
        })
    }

    /// Charge per unit length (C/m) on the half strip at 1 V with substrate permittivity
    /// `eps_r`, by the residual method (as [`crate::electrostatics`]).
    fn half_charge(&self, mesh: &Mesh, eps_r: f64, t: &mut Tracker<'_>) -> Result<f64> {
        let (k, phi, strip) = self.half_potential(mesh, eps_r, t)?;
        let r = k.mul_vec(&phi)?;
        Ok(strip.iter().map(|&v| r[v]).sum())
    }

    /// Field map of the half model (quarter disk x ≥ 0, y ≥ 0; the line is symmetric about
    /// x = 0) with the strip at `voltage` (V, finite) and the ground at 0 V, after
    /// `refinements` uniform refinements (as [`MicrostripModel::solve_refined`]):
    /// [`FieldQuantity::ElectricField`] |E| = |∇φ| in V/m (constant per triangle) or
    /// [`FieldQuantity::Potential`] φ in V (triangle mean); with `max_triangles` decimated
    /// for display ([`FieldMap::decimate`]). D = ε0·ε_r·E with ε_r of the substrate
    /// (material 0) below y = h and 1 above.
    ///
    /// Errors: as [`MicrostripModel::solve_refined`], a non-finite voltage
    /// ([`Error::InvalidParameter`]), errors of [`electrostatic_field_map`] and
    /// [`FieldMap::decimate`].
    pub fn field_map(
        &self,
        refinements: u32,
        voltage: f64,
        quantity: FieldQuantity,
        max_triangles: Option<usize>,
    ) -> Result<FieldMap> {
        let m =
            self.field_map_observed(refinements, voltage, quantity, max_triangles, &mut |_| {
                Control::Continue
            })?;
        Ok(m.map)
    }

    /// As [`MicrostripModel::field_map`] with a progress observer ([`crate::observe`];
    /// [`Control::Stop`] → [`Error::Cancelled`]), returning the map together with the nodal
    /// potential φ in V ([`NodalField`]), both decimated with the same cap.
    ///
    /// Errors: those of [`MicrostripModel::field_map`], plus [`Error::Cancelled`].
    pub fn field_map_observed(
        &self,
        refinements: u32,
        voltage: f64,
        quantity: FieldQuantity,
        max_triangles: Option<usize>,
        observer: Observer<'_>,
    ) -> Result<FieldMaps> {
        let mut t = Tracker::new(observer, 1);
        let (mesh, _, phi, _) = self.potential_at(refinements, voltage, &mut t)?;
        let maps = self.maps(&mesh, phi, refinements, quantity, max_triangles)?;
        t.finish()?;
        Ok(maps)
    }

    /// φ and E at `points` (m, in the half model x ≥ 0) with the strip at `voltage` (V,
    /// finite) after `refinements` uniform refinements ([`crate::probe`], gradients recovered
    /// inside substrate and air separately). The field is unbounded at the strip edge
    /// x = w/2; probe a few elements away from it.
    ///
    /// Errors: as [`MicrostripModel::field_map`], a point outside the half model
    /// ([`Error::InvalidParameter`]).
    pub fn probe(
        &self,
        refinements: u32,
        voltage: f64,
        points: &[Point2],
    ) -> Result<Vec<ElectricProbe>> {
        unobserved(1, |t| {
            let (mesh, _, phi, _) = self.potential_at(refinements, voltage, t)?;
            electric_points(&MeshProbe::by_material(&mesh)?, &phi, points)
        })
    }

    /// As [`MicrostripModel::field_map_observed`], plus the Gauss's-law check
    /// ([`MicrostripGauss`]) of the same solve on the full (not decimated) mesh.
    ///
    /// Errors: those of [`MicrostripModel::field_map_observed`].
    pub fn field_map_gauss_observed(
        &self,
        refinements: u32,
        voltage: f64,
        quantity: FieldQuantity,
        max_triangles: Option<usize>,
        observer: Observer<'_>,
    ) -> Result<(FieldMaps, MicrostripGauss)> {
        let mut t = Tracker::new(observer, 1);
        let (mesh, k, phi, strip) = self.potential_at(refinements, voltage, &mut t)?;
        let gauss = self.gauss_of(&mesh, &k, &phi, &strip, voltage)?;
        let maps = self.maps(&mesh, phi, refinements, quantity, max_triangles)?;
        t.finish()?;
        Ok((maps, gauss))
    }

    /// Gauss's-law check of the solve with the strip at `voltage` (V, finite and ≠ 0) after
    /// `refinements` uniform refinements: [`MicrostripGauss`].
    ///
    /// Errors: as [`MicrostripModel::field_map`]; [`Error::InvalidParameter`] for
    /// `voltage` = 0 V (the mismatch is undefined).
    pub fn gauss_law(&self, refinements: u32, voltage: f64) -> Result<MicrostripGauss> {
        unobserved(1, |t| {
            let (mesh, k, phi, strip) = self.potential_at(refinements, voltage, t)?;
            self.gauss_of(&mesh, &k, &phi, &strip, voltage)
        })
    }

    /// Mesh, stiffness matrix, nodal potential φ in V with the strip at `voltage` (V) and the
    /// strip vertices.
    fn potential_at(
        &self,
        refinements: u32,
        voltage: f64,
        t: &mut Tracker<'_>,
    ) -> Result<(Mesh, CsrMatrix, Vec<f64>, Vec<usize>)> {
        if !voltage.is_finite() {
            return Err(Error::InvalidParameter(format!(
                "voltage must be finite, got {voltage} V"
            )));
        }
        let mesh = self.refined_mesh(refinements)?;
        t.report(0.0, 0)?;
        let (k, phi, strip) = self.half_potential(&mesh, self.eps_r, t)?;
        let phi: Vec<f64> = phi.into_iter().map(|p| p * voltage).collect();
        Ok((mesh, k, phi, strip))
    }

    /// Element map and nodal potential of φ (V), decimated with `max_triangles`.
    fn maps(
        &self,
        mesh: &Mesh,
        phi: Vec<f64>,
        refinements: u32,
        quantity: FieldQuantity,
        max_triangles: Option<usize>,
    ) -> Result<FieldMaps> {
        let levels = BUILT_IN_REFINEMENTS + refinements;
        FieldMaps {
            map: electrostatic_field_map(mesh, &phi, quantity, levels)?,
            nodal: NodalField::new(mesh, FieldQuantity::Potential, phi, levels)?,
        }
        .decimated(max_triangles)
    }

    /// [`MicrostripGauss`] of the half-model solution φ (V) at `voltage` (V).
    fn gauss_of(
        &self,
        mesh: &Mesh,
        k: &CsrMatrix,
        phi: &[f64],
        strip: &[usize],
        voltage: f64,
    ) -> Result<MicrostripGauss> {
        if voltage == 0.0 {
            return Err(Error::InvalidParameter(
                "the Gauss's-law check needs a voltage other than 0 V".into(),
            ));
        }
        // C' of the same solve: residual (energy-consistent) charge at the strip vertices,
        // full line = 2 × half model, divided by the voltage.
        let r = k.mul_vec(phi)?;
        let c = 2.0 * strip.iter().map(|&v| r[v]).sum::<f64>() / voltage;
        // Q' = ∮ D·n ds on rectangles at distance d around the half strip, closed by the
        // symmetry plane x = 0 (no normal flux), averaged over GAUSS_CONTOURS values of d in
        // [0.3·h, 0.7·h] (band form of the identity: O(h²) instead of the O(h) of one line).
        let (a, h) = (0.5 * self.width, self.height);
        let eps: Vec<f64> = mesh
            .triangle_materials
            .iter()
            .map(|&m| EPSILON_0 * if m == MaterialId(0) { self.eps_r } else { 1.0 })
            .collect();
        let mut q_sum = 0.0;
        for i in 0..GAUSS_CONTOURS {
            let d = h * (0.3 + 0.4 * i as f64 / (GAUSS_CONTOURS - 1) as f64);
            let (x1, y0, y1) = (a + d, h - d, h + d);
            let p = [
                Point2::new(0.0, y0),
                Point2::new(x1, y0),
                Point2::new(x1, y1),
                Point2::new(0.0, y1),
            ];
            let half = segment_flux(mesh, phi, &eps, p[0], p[1], [0.0, -1.0])
                + segment_flux(mesh, phi, &eps, p[1], p[2], [1.0, 0.0])
                + segment_flux(mesh, phi, &eps, p[2], p[3], [0.0, 1.0]);
            q_sum += 2.0 * half;
        }
        let q = q_sum / GAUSS_CONTOURS as f64;
        Ok(MicrostripGauss {
            charge_c_per_m: q,
            c_f_per_m: c,
            mismatch: q / (c * voltage) - 1.0,
        })
    }

    /// Stiffness matrix (with the Robin term), the potential at 1 V on the strip and the strip
    /// vertices of the half model with substrate permittivity `eps_r`.
    fn half_potential(
        &self,
        mesh: &Mesh,
        eps_r: f64,
        tracker: &mut Tracker<'_>,
    ) -> Result<(CsrMatrix, Vec<f64>, Vec<usize>)> {
        let (a, h, r_dom) = (0.5 * self.width, self.height, self.domain_radius);
        let eps = |m: MaterialId| EPSILON_0 * if m == MaterialId(0) { eps_r } else { 1.0 };
        let coeff: Vec<f64> = mesh.triangle_materials.iter().map(|&m| eps(m)).collect();
        let k = assemble_stiffness(mesh, &coeff)?;

        // Robin term (ε/R)·∮ φ·v ds on the boundary edges of the arc r = R.
        let mut edges: Vec<([usize; 2], usize)> = Vec::with_capacity(3 * mesh.triangles.len());
        for (t, tri) in mesh.triangles.iter().enumerate() {
            for i in 0..3 {
                let (p, q) = (tri[i], tri[(i + 1) % 3]);
                edges.push(([p.min(q), p.max(q)], t));
            }
        }
        edges.sort_unstable_by_key(|e| e.0);
        let on_arc = |v: usize| {
            let p = mesh.vertices[v];
            (p.x.hypot(p.y) / r_dom - 1.0).abs() < 1e-9
        };
        let mut triplets: Vec<(usize, usize, f64)> = (0..k.size())
            .flat_map(|i| k.row(i).map(move |(j, v)| (i, j, v)))
            .collect();
        for (i, &([p, q], t)) in edges.iter().enumerate() {
            let shared = (i > 0 && edges[i - 1].0 == [p, q])
                || (i + 1 < edges.len() && edges[i + 1].0 == [p, q]);
            if shared || !on_arc(p) || !on_arc(q) {
                continue;
            }
            let (vp, vq) = (mesh.vertices[p], mesh.vertices[q]);
            let len = (vq.x - vp.x).hypot(vq.y - vp.y);
            let g = eps(mesh.triangle_materials[t]) / r_dom * len;
            triplets.extend([
                (p, p, g / 3.0),
                (q, q, g / 3.0),
                (p, q, g / 6.0),
                (q, p, g / 6.0),
            ]);
        }
        let k = CsrMatrix::from_triplets(k.size(), triplets)?;

        // Fixed vertices: ground y = 0 and the strip y = h, 0 ≤ x ≤ w/2 (segment vertices).
        let mut seg: Vec<usize> = mesh.segment_edges.iter().flatten().copied().collect();
        seg.sort_unstable();
        seg.dedup();
        let tol = 1e-12 * h;
        let strip: Vec<usize> = seg
            .iter()
            .copied()
            .filter(|&v| {
                let p = mesh.vertices[v];
                (p.y - h).abs() <= tol && p.x <= a + tol
            })
            .collect();
        let ground: Vec<usize> = seg
            .iter()
            .copied()
            .filter(|&v| mesh.vertices[v].y.abs() <= tol)
            .collect();
        if strip.is_empty() || ground.is_empty() {
            return Err(Error::InvalidParameter(
                "microstrip mesh has no strip or ground vertex".into(),
            ));
        }
        let fixed: Vec<usize> = strip.iter().chain(&ground).copied().collect();
        let values: Vec<f64> = strip
            .iter()
            .map(|_| 1.0)
            .chain(ground.iter().map(|_| 0.0))
            .collect();
        let n = mesh.vertices.len();
        let phi = solve_dirichlet_tracked(
            &k,
            &vec![0.0; n],
            &fixed,
            &values,
            &CgOptions::default(),
            tracker,
        )?;
        Ok((k, phi, strip))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::MU_0;

    /// Hammerstad & Jensen, "Accurate models for microstrip computer-aided design", IEEE MTT-S
    /// Digest 1980, pp. 407–409, eqs. (2)–(4), zero strip thickness: returns (C' F/m,
    /// C'_air F/m, ε_eff, Z0 Ω). Stated accuracy: Z01 0.01 %, ε_eff 0.2 %.
    fn hammerstad_jensen(w: f64, h: f64, er: f64) -> (f64, f64, f64, f64) {
        let u = w / h;
        let pi = std::f64::consts::PI;
        let eta0 = MU_0 * C_0;
        let f = 6.0 + (2.0 * pi - 6.0) * (-(30.666 / u).powf(0.7528)).exp();
        let z01 = eta0 / (2.0 * pi) * (f / u + (1.0 + (2.0 / u).powi(2)).sqrt()).ln();
        let a = 1.0
            + ((u.powi(4) + (u / 52.0).powi(2)) / (u.powi(4) + 0.432)).ln() / 49.0
            + (1.0 + (u / 18.1).powi(3)).ln() / 18.7;
        let b = 0.564 * ((er - 0.9) / (er + 3.0)).powf(0.053);
        let eps_eff = (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * (1.0 + 10.0 / u).powf(-a * b);
        let c_air = 1.0 / (C_0 * z01);
        (eps_eff * c_air, c_air, eps_eff, z01 / eps_eff.sqrt())
    }

    #[test]
    fn sizes_in_mixed_units_are_an_error_and_not_a_long_run() {
        // jouleon/jouleon-fem2d#11: a height of 1 mm given as 1 (m), and the width as 1.9 (m).
        for (w, h) in [(1.9e-3, 1.0), (1.9e-3, 2.0), (1.9, 1e-3), (1e-9, 1e9)] {
            let e = microstrip(w, h, 0.0, 4.4, 1.0).unwrap_err().to_string();
            assert!(e.contains("check that both are in m"), "{e}");
        }
        // A real busbar can be that wide: the message names the template that fits.
        let e = microstrip(0.1, 50e-6, 0.0, 4.4, 1.0).unwrap_err();
        assert!(e.to_string().contains("use parallel_plate"), "{e}");
        // Inside the limits, but with too fine a mesh for the ratio.
        let e = microstrip(1e-3, 0.2, 0.0, 4.4, 16.0).unwrap_err();
        assert!(e.to_string().contains("use a smaller fineness"), "{e}");
        assert!(microstrip(1.9e-3, 1e-3, 0.0, 4.4, 16.0).is_ok());
        assert!(microstrip(1e-3, 0.2, 0.0, 4.4, 1.0).is_ok());
        assert!(microstrip(50e-3, 50e-6, 0.0, 4.4, 1.0).is_ok());
    }

    #[test]
    fn matches_hammerstad_jensen_at_the_end_of_its_range() {
        // w/h = 0.01, near the height limit of the template.
        let (w, h, er) = (1e-3, 0.1, 4.4);
        let r = microstrip(w, h, 0.0, er, 0.25).unwrap().solve().unwrap();
        let (c, _, _, z0) = hammerstad_jensen(w, h, er);
        assert!((r.c_f_per_m / c - 1.0).abs() < 0.02, "{} {c}", r.c_f_per_m);
        assert!((r.z0_ohm / z0 - 1.0).abs() < 0.02, "{} {z0}", r.z0_ohm);
    }

    #[test]
    fn matches_hammerstad_jensen_over_the_catalogue_range() {
        // Cases field2d/microstrip-c-narrow, microstrip-c, microstrip-c-wide (tolerance 2 %).
        for w in [0.2e-3, 1.9e-3, 8e-3] {
            let r = microstrip(w, 1e-3, 0.0, 4.4, 1.0).unwrap().solve().unwrap();
            let (c, c_air, eps_eff, z0) = hammerstad_jensen(w, 1e-3, 4.4);
            let e = [
                r.c_f_per_m / c - 1.0,
                r.c_air_f_per_m / c_air - 1.0,
                r.eps_eff / eps_eff - 1.0,
                r.z0_ohm / z0 - 1.0,
            ];
            // Default mesh: about 0.35 % at most (P1 at the r^(-1/2) edge singularity); H-J
            // itself is good to 0.2 % in ε_eff, so 0.6 % leaves room for both.
            assert!(e.iter().all(|x| x.abs() < 6e-3), "w = {w} m: {e:?} {r:?}");
        }
    }

    #[test]
    fn parallel_plate_bound_and_air_line() {
        // Lower bound: the parallel-plate part under the strip, C' > ε0·ε_r·w/h (fringing only
        // adds charge). Upper bound for ε_eff: ε_r (all field in the substrate); lower: 1.
        let r = microstrip(8e-3, 1e-3, 0.0, 4.4, 1.0)
            .unwrap()
            .solve()
            .unwrap();
        assert!(r.c_f_per_m > EPSILON_0 * 4.4 * 8.0);
        assert!(r.eps_eff > 1.0 && r.eps_eff < 4.4);
        // ε_r = 1: both solves coincide.
        let r = microstrip(1.9e-3, 1e-3, 0.0, 1.0, 0.25)
            .unwrap()
            .solve()
            .unwrap();
        assert!((r.eps_eff - 1.0).abs() < 1e-9);
    }

    #[test]
    fn domain_truncation_is_negligible() {
        // Doubling R (Robin condition on the arc) changes C' and C'_air by far less than the
        // 2 % tolerance; the mesh near the strip is the same for both radii.
        for w in [0.2e-3, 8e-3] {
            let r1 = microstrip(w, 1e-3, 0.0, 4.4, 1.0).unwrap().solve().unwrap();
            let r2 = build(w, 1e-3, 4.4, 1.0, 2.0 * DOMAIN_RADIUS_FACTOR)
                .unwrap()
                .solve()
                .unwrap();
            let d = r2.c_f_per_m / r1.c_f_per_m - 1.0;
            let d_air = r2.c_air_f_per_m / r1.c_air_f_per_m - 1.0;
            assert!(
                d.abs() < 1e-3 && d_air.abs() < 1e-3,
                "w = {w} m: {d}, {d_air}"
            );
        }
    }

    #[test]
    fn converges_under_uniform_refinement() {
        // Edge singularity r^½: P1 energy error between O(h) and O(h²) on a uniformly refined
        // graded mesh. Observed order from three levels, and the error against H-J shrinks.
        // Coarse fineness 0.25 keeps the third level small for a debug-build test.
        let m = microstrip(1.9e-3, 1e-3, 0.0, 4.4, 0.25).unwrap();
        let q: Vec<f64> = (0..3)
            .map(|k| m.solve_refined(k).unwrap().c_air_f_per_m)
            .collect();
        let order = ((q[0] - q[1]) / (q[1] - q[2])).log2();
        assert!(order > 0.8 && order < 2.2, "values {q:?}, order {order}");
        let (_, c_air, _, _) = hammerstad_jensen(1.9e-3, 1e-3, 4.4);
        assert!((q[2] / c_air - 1.0).abs() < (q[0] / c_air - 1.0).abs());
    }

    #[test]
    fn rejects_bad_input() {
        assert!(microstrip(0.0, 1e-3, 0.0, 4.4, 1.0).is_err());
        assert!(microstrip(1e-3, -1.0, 0.0, 4.4, 1.0).is_err());
        assert!(microstrip(1e-3, 1e-3, 35e-6, 4.4, 1.0).is_err());
        assert!(microstrip(1e-3, 1e-3, 0.0, 0.0, 1.0).is_err());
        assert!(microstrip(1e-3, 1e-3, 0.0, 4.4, 17.0).is_err());
    }
}
