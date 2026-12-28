//! Stray field around conductors: flux density along a line, the distance at which it falls below a
//! value, and what it induces in another circuit.
//!
//! The base is a solved planar model with currents in z ([`crate::templates::EddyCurrentModel::stray_field`],
//! or any mesh with its nodal vector potential: [`StrayField::new`]), or a body of revolution, e.g. a
//! cylindrical coil ([`crate::templates::AxisymmetricInductanceModel::stray_field`],
//! [`StrayField::axisymmetric`]).
//!
//! **Induced voltage.** Two long conductors parallel to z at the points p and q close a loop of the
//! length l. The flux through it is the difference of the vector potentials (J. D. Jackson, *Classical
//! Electrodynamics*, 3rd ed., section 5.3: Φ = ∮A·dl), and with N turns
//!
//! ```text
//! Φ = l·(A_z(p) − A_z(q)),   M = N·Φ/I,   V = jω·N·Φ = jω·M·I,   v(t) = M·di/dt
//! ```
//!
//! The two conductors of a victim line are such a loop, so M also is the coupling between two pairs of
//! conductors. It counts the source current only: the loop carries no current itself, and its eddy
//! currents and those of a shield that is not in the model are missing.
//!
//! In a body of revolution the loop is a circle around the axis: Φ = 2π·ψ with the flux function
//! ψ = r·A_φ of [`crate::axisymmetric`].
//!
//! **Limits of the planar model.** The conductors are taken as straight and endless in z. Near an
//! arrangement that is short against the distance the field falls faster than calculated here, near
//! its ends and bends it differs, and a loop whose plane is perpendicular to z has no flux here
//! at all. A compact coil belongs into the axisymmetric model: its field falls with 1/r³, that of a planar
//! section of it only with 1/r². The outer boundary of the model carries A = 0 and pushes the field back: at a tenth of its
//! distance the field of a pair of conductors is about 1 % off. Everything that is not in the model
//! (enclosures, ground planes, other cables) changes the stray field.

use jouleon_core::{Error, Result};
use num_complex::Complex64;

use crate::geometry::Point2;
use crate::mesh::Mesh;
use crate::probe::{probe_eddy, HarmonicMagneticProbe, MeshProbe};

/// Largest number of points on a line (count).
pub const MAX_LINE_POINTS: usize = 10_000;

/// Bisections of the interval in which the field crosses the limit (count).
const BISECTIONS: usize = 30;

/// The solved field around the conductors of a model.
#[derive(Debug, Clone)]
pub struct StrayField {
    /// Mesh in which the potential is linear per triangle: that of the model, or that in the plane
    /// (r²/`scale`, z) for a body of revolution.
    mesh: Mesh,
    /// Largest radius of a body of revolution in m; `None` for a planar model.
    scale: Option<f64>,
    /// Potential per vertex for 1 A: Â_z in Wb/m, or the flux function ψ in Wb/rad.
    a: Vec<Complex64>,
    frequency: f64,
    current_peak: f64,
}

/// A point of [`StrayField::along`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrayPoint {
    /// Distance from the start of the line in m.
    pub distance: f64,
    /// Field there; peak phasors for the current of the model.
    pub field: HarmonicMagneticProbe,
}

/// Where the flux density stays below a limit on a line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BelowFrom {
    /// On the whole line.
    Start,
    /// From this distance in m from the start of the line on.
    Distance(f64),
    /// Not even at the end of the line.
    Beyond,
}

/// Loop of two conductors parallel to z.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VictimLoop {
    /// Place of the conductor whose current counts in +z, in m.
    pub go: Point2,
    /// Place of the return conductor in m.
    pub back: Point2,
    /// Length in z in m (finite, > 0).
    pub length: f64,
    /// Turns (finite, > 0).
    pub turns: f64,
}

/// What the field induces in a [`VictimLoop`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Induced {
    /// Flux linkage N·Φ in Wb, peak phasor.
    pub flux_linkage: Complex64,
    /// Mutual inductance N·Φ/I in H, referred to the current as a phasor: its imaginary part comes from
    /// the eddy currents in the conductors.
    pub mutual: Complex64,
    /// Voltage around the loop in V, peak phasor (0 for a static field).
    pub voltage: Complex64,
}

impl StrayField {
    /// The field on `mesh` with the nodal vector potential `a` for 1 A (peak phasor in Wb/m, real for a
    /// static solution), at the frequency `frequency` (Hz, ≥ 0) and for the current `current_peak` (A,
    /// peak amplitude).
    ///
    /// Errors ([`Error::InvalidParameter`]): not one finite value per vertex, a frequency or a current
    /// that is not valid.
    pub fn new(mesh: Mesh, a: Vec<Complex64>, frequency: f64, current_peak: f64) -> Result<Self> {
        let bad = |m: String| Err(Error::InvalidParameter(format!("stray field: {m}")));
        if a.len() != mesh.vertices.len() || a.iter().any(|a| !(a.re + a.im).is_finite()) {
            return bad("needs one finite potential per vertex".into());
        }
        if !(frequency.is_finite() && frequency >= 0.0) {
            return bad(format!(
                "the frequency must be finite and >= 0 Hz, got {frequency}"
            ));
        }
        if !current_peak.is_finite() {
            return bad(format!("the current must be finite, got {current_peak} A"));
        }
        Ok(Self {
            mesh,
            scale: None,
            a,
            frequency,
            current_peak,
        })
    }

    /// The static field on `mesh` with the nodal vector potential `a` for 1 A (Wb/m,
    /// [`crate::magnetostatics::vector_potential`]) and for the current `current` (A).
    ///
    /// Errors: as [`Self::new`].
    pub fn magnetostatic(mesh: Mesh, a: &[f64], current: f64) -> Result<Self> {
        let a = a.iter().map(|&a| Complex64::from(a)).collect();
        Self::new(mesh, a, 0.0, current)
    }

    /// The field of a body of revolution on the r–z `mesh` with the nodal flux function `psi` for 1 A
    /// (Wb/rad, [`crate::axisymmetric::axisymmetric_flux_function`]). `frequency` and `current_peak` as in
    /// [`Self::new`].
    ///
    /// Errors: as [`Self::new`], and for a vertex with r < 0.
    pub fn axisymmetric(
        mut mesh: Mesh,
        psi: &[f64],
        frequency: f64,
        current_peak: f64,
    ) -> Result<Self> {
        let radii = mesh.vertices.iter().map(|v| v.x);
        let (low, scale) = radii.fold((0.0f64, 0.0f64), |(l, h), r| (l.min(r), h.max(r)));
        if low < 0.0 || !(scale.is_finite() && scale > 0.0) {
            return Err(Error::InvalidParameter(
                "stray field: a body of revolution needs radii >= 0 m".into(),
            ));
        }
        for v in &mut mesh.vertices {
            *v = in_plane(*v, scale);
        }
        let a = psi.iter().map(|p| Complex64::new(*p, 0.0)).collect();
        let field = Self::new(mesh, a, frequency, current_peak)?;
        Ok(Self {
            scale: Some(scale),
            ..field
        })
    }

    /// Field at `points` (m). In a body of revolution a point is (r, z), the components of B are (B_r,
    /// B_z), and the potential is A_φ.
    ///
    /// Errors: as [`probe_eddy`], for a point outside the mesh.
    pub fn at(&self, points: &[Point2]) -> Result<Vec<HarmonicMagneticProbe>> {
        let Some(scale) = self.scale else {
            return probe_eddy(&self.mesh, &self.a, self.current_peak, points);
        };
        let places: Vec<Point2> = points.iter().map(|p| in_plane(*p, scale)).collect();
        let raw = probe_eddy(&self.mesh, &self.a, self.current_peak, &places)?;
        let out = raw.into_iter().zip(points).map(|(p, &point)| {
            // With u = r²/R: B_r = −∂ψ/∂z/r and B_z = ∂ψ/∂r/r = 2·∂ψ/∂u/R. The probe gives
            // (∂ψ/∂z, −∂ψ/∂u); on the axis ψ = 0 for all z.
            let per_radius = |x: Complex64| match point.x {
                r if r > 0.0 => x / r,
                _ => Complex64::ZERO,
            };
            let b_t = [-per_radius(p.b_t[0]), p.b_t[1] * (-2.0 / scale)];
            HarmonicMagneticProbe {
                point,
                a_wb_per_m: per_radius(p.a_wb_per_m),
                b_t,
                b_abs_t: (b_t[0].norm_sqr() + b_t[1].norm_sqr()).sqrt(),
                ..p
            }
        });
        Ok(out.collect())
    }

    /// Field at `n` points (2 … [`MAX_LINE_POINTS`]) with equal distances from `from` to `to` (m), both
    /// ends included.
    ///
    /// Errors: [`Error::InvalidParameter`] for another `n`, a line without a length, or a point outside
    /// the mesh.
    pub fn along(&self, from: Point2, to: Point2, n: usize) -> Result<Vec<StrayPoint>> {
        let length = (to.x - from.x).hypot(to.y - from.y);
        if !(2..=MAX_LINE_POINTS).contains(&n) || !(length.is_finite() && length > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "stray field: a line needs a length > 0 m and 2 to {MAX_LINE_POINTS} points, got \
                 {length} m and {n} points"
            )));
        }
        let at = |k: usize| k as f64 / (n - 1) as f64;
        let points: Vec<Point2> = (0..n).map(|k| between(from, to, at(k))).collect();
        let fields = self.at(&points)?.into_iter().enumerate();
        Ok(fields
            .map(|(k, field)| StrayPoint {
                distance: at(k) * length,
                field,
            })
            .collect())
    }

    /// From where on |B̂| stays at or below `limit` (T, finite, > 0) on the line from `from` to `to` (m).
    /// `n` points find the last crossing, bisection locates it. The peak amplitude counts, not the RMS
    /// value.
    ///
    /// Errors: as [`Self::along`]; [`Error::InvalidParameter`] for another limit.
    pub fn below_from(&self, from: Point2, to: Point2, limit: f64, n: usize) -> Result<BelowFrom> {
        if !(limit.is_finite() && limit > 0.0) {
            return Err(Error::InvalidParameter(format!(
                "stray field: the limit must be finite and > 0 T, got {limit}"
            )));
        }
        let line = self.along(from, to, n)?;
        let Some(last) = line.iter().rposition(|p| p.field.b_abs_t > limit) else {
            return Ok(BelowFrom::Start);
        };
        if last + 1 == n {
            return Ok(BelowFrom::Beyond);
        }
        let length = line[n - 1].distance;
        let (mut above, mut below) = (line[last].distance, line[last + 1].distance);
        for _ in 0..BISECTIONS {
            let middle = 0.5 * (above + below);
            let b = self.at(&[between(from, to, middle / length)])?[0].b_abs_t;
            if b > limit {
                above = middle;
            } else {
                below = middle;
            }
        }
        Ok(BelowFrom::Distance(below))
    }

    /// Flux linkage, mutual inductance and voltage of `victim` in a planar model.
    ///
    /// Errors: [`Error::InvalidParameter`] for a conductor outside the mesh, a length or number of turns
    /// that is not finite and > 0, a body of revolution.
    pub fn induced(&self, victim: &VictimLoop) -> Result<Induced> {
        if self.scale.is_some() {
            return Err(Error::InvalidParameter(
                "stray field: a loop of two straight conductors needs a planar model".into(),
            ));
        }
        positive(victim.length, "length in m")?;
        positive(victim.turns, "number of turns")?;
        let per_metre = self.potential(victim.go)? - self.potential(victim.back)?;
        Ok(self.linked(per_metre * (victim.length * victim.turns)))
    }

    /// Flux linkage, mutual inductance and voltage of a circular loop around the axis of a body of
    /// revolution, through the point `at` = (r, z) (m), with `turns` turns.
    ///
    /// Errors: [`Error::InvalidParameter`] for a point outside the mesh, a radius or number of turns that
    /// is not finite and > 0, a planar model.
    pub fn induced_coaxial(&self, at: Point2, turns: f64) -> Result<Induced> {
        if self.scale.is_none() {
            return Err(Error::InvalidParameter(
                "stray field: a loop around the axis needs a body of revolution".into(),
            ));
        }
        positive(at.x, "radius in m")?;
        positive(turns, "number of turns")?;
        let psi = self.potential(at)?;
        Ok(self.linked(psi * (2.0 * std::f64::consts::PI * turns)))
    }

    /// The potential Â_z or ψ for 1 A at `p`.
    fn potential(&self, p: Point2) -> Result<Complex64> {
        let p = self.scale.map_or(p, |scale| in_plane(p, scale));
        let probe = MeshProbe::by_material(&self.mesh)?;
        let part = |f: fn(&Complex64) -> f64| -> Result<f64> {
            let nodal: Vec<f64> = self.a.iter().map(f).collect();
            probe.value(&nodal, p)
        };
        Ok(Complex64::new(part(|a| a.re)?, part(|a| a.im)?))
    }

    fn linked(&self, mutual: Complex64) -> Induced {
        let flux_linkage = mutual * self.current_peak;
        let w = 2.0 * std::f64::consts::PI * self.frequency;
        Induced {
            flux_linkage,
            mutual,
            voltage: Complex64::new(0.0, w) * flux_linkage,
        }
    }
}

/// The point (r²/`scale`, z); one left of the axis stays outside the mesh.
fn in_plane(p: Point2, scale: f64) -> Point2 {
    Point2::new(p.x * p.x.abs() / scale, p.y)
}

fn positive(v: f64, what: &str) -> Result<()> {
    if v.is_finite() && v > 0.0 {
        return Ok(());
    }
    Err(Error::InvalidParameter(format!(
        "stray field: the {what} of the loop must be finite and > 0, got {v}"
    )))
}

fn between(a: Point2, b: Point2, x: f64) -> Point2 {
    Point2::new(a.x + x * (b.x - a.x), a.y + x * (b.y - a.y))
}
