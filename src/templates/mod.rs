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

use jouleon_core::{Error, Result};

use crate::geometry::{MaterialId, Point2, Polygon, Region, RegionId};
use crate::mesh::MeshOptions;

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
