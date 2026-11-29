//! Stationary current-flow (F1, planar, in-plane current) templates.

use jouleon_core::{Error, Result};

use super::{circle_segments, mesh_options, positive};
use crate::current_flow::{
    potential, potential_tracked, resistance, CurrentFlowProblem, CurrentFlowResult,
};
use crate::field_map::{current_flow_field_map, FieldMap, FieldMaps, FieldQuantity, NodalField};
use crate::geometry::{Geometry, MaterialId, ModelKind, Point2, Polygon, Region, RegionId};
use crate::mesh::{mesh_geometry, Mesh, MeshOptions};
use crate::observe::{Observer, Tracker};

/// A ready-to-solve current-flow model: a conducting sheet of thickness `length_z` with two
/// electrodes on its boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct CurrentFlowModel {
    /// Geometry (planar, length_z = sheet thickness in m).
    pub geometry: Geometry,
    /// σ in S/m per material.
    pub sigma: Vec<(MaterialId, f64)>,
    /// Electrodes 0 (1 V) and 1 (0 V) as straight boundary pieces (end points in m): every
    /// domain-boundary vertex on the piece belongs to the electrode.
    pub electrodes: [(Point2, Point2); 2],
    /// Mesh options of the template at the requested fineness.
    pub mesh_options: MeshOptions,
    /// Physical circles (centre in m, radius in m) for [`super::refine_uniform_on_circles`];
    /// empty for a template without curved boundaries.
    pub circles: Vec<(Point2, f64)>,
}

impl CurrentFlowModel {
    /// Meshes the model and computes the resistance between the electrodes (Ω).
    ///
    /// Errors: meshing errors and errors of [`resistance`].
    pub fn solve(&self) -> Result<CurrentFlowResult> {
        self.solve_refined(0)
    }

    /// As [`CurrentFlowModel::solve`] after `refinements` uniform refinements
    /// ([`super::refine_uniform_on_circles`] with [`CurrentFlowModel::circles`]); element size
    /// h_template/2^refinements.
    ///
    /// Errors: as [`CurrentFlowModel::solve`] and [`super::refine_uniform_on_circles`].
    pub fn solve_refined(&self, refinements: u32) -> Result<CurrentFlowResult> {
        let ModelKind::Planar { length_z } = self.geometry.kind else {
            return Err(Error::InvalidParameter(
                "current flow needs a planar model".into(),
            ));
        };
        let mesh = mesh_geometry(&self.geometry, &self.mesh_options)?;
        let mesh = super::refine_uniform_on_circles(&mesh, &self.circles, refinements)?;
        let [e0, e1] = self.electrodes.map(|(a, b)| on_segment(&mesh, a, b));
        resistance(&CurrentFlowProblem {
            mesh: &mesh,
            sigma: &self.sigma,
            thickness: length_z,
            electrodes: [&e0, &e1],
        })
    }

    /// Field map ([`current_flow_field_map`]: |J| in A/m², |E| in V/m, loss density in W/m³
    /// or φ in V) after `refinements` uniform refinements (as
    /// [`CurrentFlowModel::solve_refined`]) with electrode 0 at `voltage` (V) and electrode 1
    /// at 0 V; with `max_triangles` decimated for display ([`FieldMap::decimate`]).
    ///
    /// Errors: as [`CurrentFlowModel::solve_refined`], [`potential`],
    /// [`current_flow_field_map`] and [`FieldMap::decimate`].
    pub fn field_map(
        &self,
        refinements: u32,
        voltage: f64,
        quantity: FieldQuantity,
        max_triangles: Option<usize>,
    ) -> Result<FieldMap> {
        let ModelKind::Planar { length_z } = self.geometry.kind else {
            return Err(Error::InvalidParameter(
                "current flow needs a planar model".into(),
            ));
        };
        let mesh = mesh_geometry(&self.geometry, &self.mesh_options)?;
        let mesh = super::refine_uniform_on_circles(&mesh, &self.circles, refinements)?;
        let [e0, e1] = self.electrodes.map(|(a, b)| on_segment(&mesh, a, b));
        let phi = potential(
            &CurrentFlowProblem {
                mesh: &mesh,
                sigma: &self.sigma,
                thickness: length_z,
                electrodes: [&e0, &e1],
            },
            voltage,
        )?;
        let map = current_flow_field_map(&mesh, &self.sigma, &phi, quantity, refinements)?;
        match max_triangles {
            Some(n) => map.decimate(n),
            None => Ok(map),
        }
    }

    /// As [`CurrentFlowModel::field_map`] with a progress observer ([`crate::observe`], called inside the CG
    /// solve; [`crate::observe::Control::Stop`] → [`Error::Cancelled`]), returning the map
    /// together with the nodal potential φ in V ([`NodalField`]), both decimated with the same cap.
    ///
    /// Errors: those of [`CurrentFlowModel::field_map`], plus [`Error::Cancelled`].
    pub fn field_map_observed(
        &self,
        refinements: u32,
        voltage: f64,
        quantity: FieldQuantity,
        max_triangles: Option<usize>,
        observer: Observer<'_>,
    ) -> Result<FieldMaps> {
        let ModelKind::Planar { length_z } = self.geometry.kind else {
            return Err(Error::InvalidParameter(
                "current flow needs a planar model".into(),
            ));
        };
        let mut t = Tracker::new(observer, 1);
        let mesh = mesh_geometry(&self.geometry, &self.mesh_options)?;
        let mesh = super::refine_uniform_on_circles(&mesh, &self.circles, refinements)?;
        t.report(0.0, 0)?;
        let [e0, e1] = self.electrodes.map(|(a, b)| on_segment(&mesh, a, b));
        let phi = potential_tracked(
            &CurrentFlowProblem {
                mesh: &mesh,
                sigma: &self.sigma,
                thickness: length_z,
                electrodes: [&e0, &e1],
            },
            voltage,
            &mut t,
        )?;
        let maps = FieldMaps {
            map: current_flow_field_map(&mesh, &self.sigma, &phi, quantity, refinements)?,
            nodal: NodalField::new(&mesh, FieldQuantity::Potential, phi, refinements)?,
        }
        .decimated(max_triangles)?;
        t.finish()?;
        Ok(maps)
    }
}

/// Domain-boundary vertices of `mesh` on the segment a–b (m; relative tolerance 1e-9 of its
/// length).
fn on_segment(mesh: &Mesh, a: Point2, b: Point2) -> Vec<usize> {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let len2 = dx * dx + dy * dy;
    let tol = 1e-9 * len2.sqrt();
    mesh.boundary_vertices()
        .into_iter()
        .filter(|&v| {
            let p = mesh.vertices[v];
            let s = ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2;
            let cross = (dx * (p.y - a.y) - dy * (p.x - a.x)).abs() / len2.sqrt();
            cross <= tol && (-1e-9..=1.0 + 1e-9).contains(&s)
        })
        .collect()
}

/// Straight bar: in-plane `length` (m, current direction x) × `width` (m), sheet `thickness`
/// (m, the planar length_z), conductivity `sigma` (S/m). Electrode 0 is the end face x = 0,
/// electrode 1 the end face x = length; the long sides are insulating.
/// Closed form: R = length/(σ·width·thickness), which P1 reproduces exactly (linear potential).
///
/// Errors ([`Error::InvalidParameter`]): a dimension or σ not finite and > 0, fineness out of
/// range.
pub fn bar(
    length: f64,
    width: f64,
    thickness: f64,
    sigma: f64,
    fineness: f64,
) -> Result<CurrentFlowModel> {
    positive(length, "length in m")?;
    positive(width, "width in m")?;
    positive(thickness, "thickness in m")?;
    positive(sigma, "sigma in S/m")?;
    circle_segments(fineness)?;
    let region = Region::new(
        RegionId(0),
        MaterialId(0),
        Polygon::rectangle(0.0, 0.0, length, width)?,
    );
    // The exact potential is linear, so the mesh only needs to resolve the aspect ratio.
    let h = length.min(width) / (4.0 * fineness);
    Ok(CurrentFlowModel {
        geometry: Geometry::new(
            ModelKind::Planar {
                length_z: thickness,
            },
            vec![region],
        )?,
        sigma: vec![(MaterialId(0), sigma)],
        electrodes: [
            (Point2::new(0.0, 0.0), Point2::new(0.0, width)),
            (Point2::new(length, 0.0), Point2::new(length, width)),
        ],
        mesh_options: mesh_options(h),
        circles: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bar_resistance_is_exact() {
        // Case field2d/bar-rdc: R = l/(σ·w·t) = 0.1/(5.8e7·0.01·0.002) Ω on every mesh level.
        let exact = 0.1 / (5.8e7 * 0.01 * 0.002);
        let m = bar(0.1, 0.01, 0.002, 5.8e7, 1.0).unwrap();
        for k in 0..3 {
            let r = m.solve_refined(k).unwrap();
            assert!(
                (r.r_ohm / exact - 1.0).abs() < 1e-9,
                "level {k}: {}",
                r.r_ohm
            );
            assert!((r.power_at_1v_w * r.r_ohm - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn bar_rejects_bad_input() {
        assert!(bar(0.0, 0.01, 0.002, 5.8e7, 1.0).is_err());
        assert!(bar(0.1, -0.01, 0.002, 5.8e7, 1.0).is_err());
        assert!(bar(0.1, 0.01, f64::NAN, 5.8e7, 1.0).is_err());
        assert!(bar(0.1, 0.01, 0.002, 0.0, 1.0).is_err());
        assert!(bar(0.1, 0.01, 0.002, 5.8e7, 0.0).is_err());
    }
}
