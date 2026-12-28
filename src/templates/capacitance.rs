//! Electrostatic (F4, planar) templates for the capacitance matrix.

use jouleon_core::{Error, Result};

use super::{annulus, centred, circle_segments, disk, increasing, mesh_options, positive};
use crate::electrostatics::potential_tracked;
use crate::electrostatics::{
    capacitance_matrix, potential, CapacitanceMatrix, ElectrostaticProblem,
};
use crate::field_map::{electrostatic_field_map, FieldMap, FieldMaps, FieldQuantity, NodalField};
use crate::geometry::{Geometry, MaterialId, ModelKind, Point2, Polygon, Region, RegionId};
use crate::mesh::{mesh_geometry, MeshOptions};
use crate::observe::{Observer, Tracker};
use crate::probe::{probe_electrostatic, ElectricProbe};

/// A ready-to-solve electrostatic model (planar, per unit length).
#[derive(Debug, Clone, PartialEq)]
pub struct CapacitanceModel {
    /// Geometry (planar, length_z = 1 m; results are per unit length).
    pub geometry: Geometry,
    /// ε_r (dimensionless) per dielectric material.
    pub eps_r: Vec<(MaterialId, f64)>,
    /// Conductors in matrix order, each a set of regions.
    pub conductors: Vec<Vec<RegionId>>,
    /// Ground regions (0 V).
    pub ground: Vec<RegionId>,
    /// Mesh options of the template at the requested fineness.
    pub mesh_options: MeshOptions,
    /// Physical circles of the geometry as (centre in m, radius in m): the mesh vertices on
    /// their polygons are moved onto the true circles ([`super::refine_uniform_on_circles`]).
    /// Empty for a template without curved boundaries.
    pub circles: Vec<(Point2, f64)>,
}

impl CapacitanceModel {
    /// Meshes the model and computes the Maxwell capacitance matrix (F/m).
    ///
    /// Errors: meshing errors and errors of [`capacitance_matrix`].
    pub fn solve(&self) -> Result<CapacitanceMatrix> {
        self.solve_refined(0)
    }

    /// As [`CapacitanceModel::solve`], on the template mesh after `refinements` uniform
    /// refinements with the circles re-sampled on the true curve
    /// ([`super::refine_uniform_on_circles`] with [`CapacitanceModel::circles`]); 0 is the template
    /// mesh itself (its chord Steiner points snapped onto the circles). Element size
    /// h_template/2^refinements.
    ///
    /// Errors: as [`CapacitanceModel::solve`] and [`super::refine_uniform_on_circles`].
    pub fn solve_refined(&self, refinements: u32) -> Result<CapacitanceMatrix> {
        let mesh = mesh_geometry(&self.geometry, &self.mesh_options)?;
        let mesh = super::refine_uniform_on_circles(&mesh, &self.circles, refinements)?;
        capacitance_matrix(&ElectrostaticProblem {
            mesh: &mesh,
            eps_r: &self.eps_r,
            conductors: &self.conductors,
            ground: &self.ground,
        })
    }

    /// Field map ([`electrostatic_field_map`]: |E| in V/m or φ in V) on the template mesh
    /// after `refinements` uniform refinements (as [`CapacitanceModel::solve_refined`]) with
    /// conductor i at `voltages[i]` (V) and ground at 0 V; with `max_triangles` decimated for
    /// display ([`FieldMap::decimate`]).
    ///
    /// Errors: as [`CapacitanceModel::solve_refined`], [`potential`],
    /// [`electrostatic_field_map`] and [`FieldMap::decimate`].
    pub fn field_map(
        &self,
        refinements: u32,
        voltages: &[f64],
        quantity: FieldQuantity,
        max_triangles: Option<usize>,
    ) -> Result<FieldMap> {
        let mesh = mesh_geometry(&self.geometry, &self.mesh_options)?;
        let mesh = super::refine_uniform_on_circles(&mesh, &self.circles, refinements)?;
        let phi = potential(
            &ElectrostaticProblem {
                mesh: &mesh,
                eps_r: &self.eps_r,
                conductors: &self.conductors,
                ground: &self.ground,
            },
            voltages,
        )?;
        let map = electrostatic_field_map(&mesh, &phi, quantity, refinements)?;
        match max_triangles {
            Some(n) => map.decimate(n),
            None => Ok(map),
        }
    }

    /// φ and E at `points` (m) on the template mesh after `refinements` uniform refinements
    /// (as [`CapacitanceModel::solve_refined`]) with conductor i at `voltages[i]` (V) and
    /// ground at 0 V: [`probe_electrostatic`].
    ///
    /// Errors: as [`CapacitanceModel::solve_refined`], [`potential`] and
    /// [`probe_electrostatic`] (a point outside the mesh).
    pub fn probe(
        &self,
        refinements: u32,
        voltages: &[f64],
        points: &[Point2],
    ) -> Result<Vec<ElectricProbe>> {
        let mesh = mesh_geometry(&self.geometry, &self.mesh_options)?;
        let mesh = super::refine_uniform_on_circles(&mesh, &self.circles, refinements)?;
        let problem = ElectrostaticProblem {
            mesh: &mesh,
            eps_r: &self.eps_r,
            conductors: &self.conductors,
            ground: &self.ground,
        };
        let phi = potential(&problem, voltages)?;
        probe_electrostatic(&problem, &phi, points)
    }

    /// As [`CapacitanceModel::field_map`] with a progress observer ([`crate::observe`], called inside the CG
    /// solve; [`crate::observe::Control::Stop`] → [`Error::Cancelled`]), returning the map
    /// together with the nodal potential φ in V ([`NodalField`]), both decimated with the same cap.
    ///
    /// Errors: those of [`CapacitanceModel::field_map`], plus [`Error::Cancelled`].
    pub fn field_map_observed(
        &self,
        refinements: u32,
        voltages: &[f64],
        quantity: FieldQuantity,
        max_triangles: Option<usize>,
        observer: Observer<'_>,
    ) -> Result<FieldMaps> {
        let mut t = Tracker::new(observer, 1);
        let mesh = mesh_geometry(&self.geometry, &self.mesh_options)?;
        let mesh = super::refine_uniform_on_circles(&mesh, &self.circles, refinements)?;
        t.report(0.0, 0)?;
        let phi = potential_tracked(
            &ElectrostaticProblem {
                mesh: &mesh,
                eps_r: &self.eps_r,
                conductors: &self.conductors,
                ground: &self.ground,
            },
            voltages,
            &mut t,
        )?;
        let maps = FieldMaps {
            map: electrostatic_field_map(&mesh, &phi, quantity, refinements)?,
            nodal: NodalField::new(&mesh, FieldQuantity::Potential, phi, refinements)?,
        }
        .decimated(max_triangles)?;
        t.finish()?;
        Ok(maps)
    }
}

const PLANAR: ModelKind = ModelKind::Planar { length_z: 1.0 };

/// Coaxial line: solid inner conductor of radius `r_inner` (m, conductor 0), dielectric of
/// relative permittivity `eps_r` up to `r_outer` (m), grounded outer conductor (modelled as a
/// shell r_outer … 1.2·r_outer). Closed form: C' = 2π·ε0·ε_r/ln(r_outer/r_inner).
///
/// Errors ([`Error::InvalidParameter`]): radii not 0 < r_inner < r_outer, ε_r or fineness out
/// of range.
pub fn coax_capacitance(
    r_inner: f64,
    r_outer: f64,
    eps_r: f64,
    fineness: f64,
) -> Result<CapacitanceModel> {
    increasing(&[r_inner, r_outer], "r_inner < r_outer in m")?;
    positive(eps_r, "eps_r")?;
    let n = circle_segments(fineness)?;
    let regions = vec![
        disk(0, 0, r_inner, n)?,
        annulus(1, 1, r_inner, r_outer, n)?,
        annulus(2, 0, r_outer, 1.2 * r_outer, n)?,
    ];
    Ok(CapacitanceModel {
        geometry: Geometry::new(PLANAR, regions)?,
        eps_r: vec![(MaterialId(1), eps_r)],
        conductors: vec![vec![RegionId(0)]],
        ground: vec![RegionId(2)],
        mesh_options: mesh_options((r_outer - r_inner) / (16.0 * fineness)),
        circles: centred(&[r_inner, r_outer, 1.2 * r_outer]),
    })
}

/// Two conductors and ground, concentric: rod r < `r_inner` (conductor 0), dielectric gap 1
/// (`eps_r_gap1`) up to `r_shell_inner`, conductor shell `r_shell_inner` … `r_shell_outer`
/// (conductor 1), dielectric gap 2 (`eps_r_gap2`) up to `r_ground`, grounded outer conductor
/// (shell r_ground … 1.1·r_ground). Radii in m.
///
/// Closed form (each gap is a coax capacitor C_g = 2π·ε0·ε_r/ln(r_out/r_in)):
/// C' = [[C_1, −C_1], [−C_1, C_1 + C_2]].
///
/// Errors ([`Error::InvalidParameter`]): radii not strictly increasing, ε_r or fineness out of
/// range.
pub fn concentric_shells(
    r_inner: f64,
    r_shell_inner: f64,
    r_shell_outer: f64,
    r_ground: f64,
    eps_r_gap1: f64,
    eps_r_gap2: f64,
    fineness: f64,
) -> Result<CapacitanceModel> {
    increasing(
        &[r_inner, r_shell_inner, r_shell_outer, r_ground],
        "r_inner < r_shell_inner < r_shell_outer < r_ground in m",
    )?;
    positive(eps_r_gap1, "eps_r_gap1")?;
    positive(eps_r_gap2, "eps_r_gap2")?;
    let n = circle_segments(fineness)?;
    let regions = vec![
        disk(0, 0, r_inner, n)?,
        annulus(1, 1, r_inner, r_shell_inner, n)?,
        annulus(2, 0, r_shell_inner, r_shell_outer, n)?,
        annulus(3, 2, r_shell_outer, r_ground, n)?,
        annulus(4, 0, r_ground, 1.1 * r_ground, n)?,
    ];
    let gap = (r_shell_inner - r_inner).min(r_ground - r_shell_outer);
    Ok(CapacitanceModel {
        geometry: Geometry::new(PLANAR, regions)?,
        eps_r: vec![(MaterialId(1), eps_r_gap1), (MaterialId(2), eps_r_gap2)],
        conductors: vec![vec![RegionId(0)], vec![RegionId(2)]],
        ground: vec![RegionId(4)],
        mesh_options: mesh_options(gap / (16.0 * fineness)),
        circles: centred(&[
            r_inner,
            r_shell_inner,
            r_shell_outer,
            r_ground,
            1.1 * r_ground,
        ]),
    })
}

/// Largest height of the layers of [`parallel_plate`] in units of the width (dimensionless):
/// 1e4 takes a second, 1e5 minutes.
const MAX_STACK_TO_WIDTH: f64 = 1e4;

/// Parallel plates of width `width` (m) with a stack of dielectric `layers`
/// (thickness in m, ε_r), bottom up, between a grounded bottom plate and the top plate
/// (conductor 0). The sides x = 0 and x = width are insulating (Neumann, ∂φ/∂n = 0), so there
/// is no fringing field. Closed form: 1/C' = Σ_k t_k/(ε0·ε_r,k·w).
///
/// Errors ([`Error::InvalidParameter`]): no layer, a width, thickness or ε_r not finite and
/// > 0, a stack more than 10 000 times as high as it is wide, fineness out of range.
pub fn parallel_plate(
    width: f64,
    layers: &[(f64, f64)],
    fineness: f64,
) -> Result<CapacitanceModel> {
    positive(width, "width in m")?;
    circle_segments(fineness)?;
    if layers.is_empty() {
        return Err(Error::InvalidParameter(
            "parallel_plate needs at least one layer".into(),
        ));
    }
    let mut regions = Vec::with_capacity(layers.len() + 2);
    let mut eps = Vec::with_capacity(layers.len());
    let mut y = 0.0;
    let mut t_min = f64::INFINITY;
    for (k, &(t, e)) in layers.iter().enumerate() {
        positive(t, &format!("layers[{k}].thickness in m"))?;
        positive(e, &format!("layers[{k}].eps_r"))?;
        let id = 2 + k as u32;
        regions.push(Region::new(
            RegionId(id),
            MaterialId(id),
            Polygon::rectangle(0.0, y, width, y + t)?,
        ));
        eps.push((MaterialId(id), e));
        y += t;
        t_min = t_min.min(t);
    }
    // A long chain of elements: the iterations of the solver grow with its length.
    if y > MAX_STACK_TO_WIDTH * width {
        return Err(Error::InvalidParameter(format!(
            "parallel_plate: the layers are {y} m high at a width of {width} m (at most \
             {MAX_STACK_TO_WIDTH} times the width); check that both are in m"
        )));
    }
    // Electrode plates as thick as the thinnest layer: their interior is fixed, so they only
    // need to be meshable, not fine.
    let plate = t_min;
    regions.push(Region::new(
        RegionId(0),
        MaterialId(0),
        Polygon::rectangle(0.0, -plate, width, 0.0)?,
    ));
    regions.push(Region::new(
        RegionId(1),
        MaterialId(0),
        Polygon::rectangle(0.0, y, width, y + plate)?,
    ));
    // The exact potential is piecewise linear in y, which P1 reproduces on any mesh that
    // conforms to the layer interfaces, so the element size only needs to resolve the width
    // coarsely (the angle limit grades the elements near thin layers). This keeps the vertex
    // count ~ width/t_min instead of (width/t_min)².
    let h = (width / 32.0).max(t_min) / fineness;
    Ok(CapacitanceModel {
        geometry: Geometry::new(PLANAR, regions)?,
        eps_r: eps,
        conductors: vec![vec![RegionId(1)]],
        ground: vec![RegionId(0)],
        mesh_options: mesh_options(h),
        circles: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::EPSILON_0;
    use std::f64::consts::PI;

    fn coax_exact(a: f64, b: f64, eps_r: f64) -> f64 {
        2.0 * PI * EPSILON_0 * eps_r / (b / a).ln()
    }

    #[test]
    fn coax_default_mesh_within_half_percent() {
        let c = coax_capacitance(1e-3, 3.3e-3, 2.1, 1.0)
            .unwrap()
            .solve()
            .unwrap();
        let exact = coax_exact(1e-3, 3.3e-3, 2.1);
        let rel = c.c[0][0] / exact - 1.0;
        assert!(
            rel.abs() < 0.005 / 5.0,
            "rel error {rel}, {} vertices",
            c.vertices
        );
        assert!((2.0 * c.energy_j_per_m[0] / c.c[0][0] - 1.0).abs() < 1e-8);
    }

    #[test]
    fn coax_uniform_refinement_converges_to_the_circle_at_second_order() {
        // Red refinement with the circles re-sampled: h halves exactly, so the error of the
        // energy quantity C' against the closed form falls by 4 per level (P1, O(h²)), and it
        // tends to the circle, not to the 64-gon of the coarse mesh (Richardson removes the
        // O(h²) term, so the extrapolated value must match the closed form of the circle).
        let exact = coax_exact(1e-3, 3.3e-3, 2.1);
        let model = coax_capacitance(1e-3, 3.3e-3, 2.1, 0.25).unwrap();
        let q: Vec<f64> = (0..3)
            .map(|k| model.solve_refined(k).unwrap().c[0][0])
            .collect();
        let e: Vec<f64> = q.iter().map(|c| c - exact).collect();
        for w in e.windows(2) {
            let order = (w[0] / w[1]).log2();
            assert!((order - 2.0).abs() < 0.2, "order {order}, errors {e:?}");
        }
        let est = crate::verification::richardson_halving(&q).unwrap();
        let rel = est.extrapolated / exact - 1.0;
        assert!(rel.abs() < 1e-4, "extrapolated rel {rel}, values {q:?}");
        assert_eq!(model.solve().unwrap(), model.solve_refined(0).unwrap());
    }

    #[test]
    fn coax_converges_at_second_order() {
        // Remeshing with doubled fineness halves h and doubles the circle segments; the
        // capacitance (energy quantity) and the polygon error are both O(h²). The mesher grades
        // the elements, so the vertex count does not grow by exactly 4: the order is measured
        // against the effective mesh size h_eff ~ 1/√(vertices).
        let exact = coax_exact(1e-3, 3.3e-3, 2.1);
        let runs: Vec<(f64, f64)> = [0.5, 1.0, 2.0]
            .iter()
            .map(|&f| {
                let c = coax_capacitance(1e-3, 3.3e-3, 2.1, f)
                    .unwrap()
                    .solve()
                    .unwrap();
                ((c.c[0][0] - exact).abs(), c.vertices as f64)
            })
            .collect();
        for w in runs.windows(2) {
            let order = (w[0].0 / w[1].0).ln() / (0.5 * (w[1].1 / w[0].1).ln());
            assert!((order - 2.0).abs() < 0.3, "order {order}, runs {runs:?}");
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn concentric_shells_matrix() {
        let m = concentric_shells(1e-3, 2e-3, 2.5e-3, 4e-3, 2.1, 1.0, 1.0)
            .unwrap()
            .solve()
            .unwrap();
        let c1 = coax_exact(1e-3, 2e-3, 2.1);
        let c2 = coax_exact(2.5e-3, 4e-3, 1.0);
        let exact = [[c1, -c1], [-c1, c1 + c2]];
        for i in 0..2 {
            for j in 0..2 {
                let rel = m.c[i][j] / exact[i][j] - 1.0;
                assert!(rel.abs() < 0.001, "C[{i}][{j}] rel {rel}");
            }
        }
        // Matrix properties: symmetric, diagonal > 0, off-diagonal < 0, row sums >= 0 (the
        // rod is screened by the shell, its row sum vanishes up to discretisation).
        assert_eq!(m.c[0][1], m.c[1][0]);
        assert!(m.c[0][0] > 0.0 && m.c[1][1] > 0.0 && m.c[0][1] < 0.0);
        assert!((m.c[0][0] + m.c[0][1]).abs() < 1e-9 * m.c[0][0]);
        assert!(m.c[1][0] + m.c[1][1] > 0.0);
    }

    #[test]
    fn parallel_plate_exact() {
        let c = parallel_plate(0.01, &[(0.001, 4.4)], 1.0)
            .unwrap()
            .solve()
            .unwrap();
        let exact = EPSILON_0 * 4.4 * 0.01 / 0.001;
        assert!((c.c[0][0] / exact - 1.0).abs() < 1e-9);
        let c = parallel_plate(0.01, &[(0.0002, 2.0), (0.0008, 6.0)], 1.0)
            .unwrap()
            .solve()
            .unwrap();
        let exact = 1.0 / (0.0002 / (EPSILON_0 * 2.0 * 0.01) + 0.0008 / (EPSILON_0 * 6.0 * 0.01));
        assert!((c.c[0][0] / exact - 1.0).abs() < 1e-9);
    }

    #[test]
    fn thin_wide_plate_stays_small_and_exact() {
        // Width/thickness 1000: the mesh grows ~ width/t, not (width/t)².
        let c = parallel_plate(0.1, &[(1e-4, 3.0)], 1.0)
            .unwrap()
            .solve()
            .unwrap();
        let exact = EPSILON_0 * 3.0 * 0.1 / 1e-4;
        assert!((c.c[0][0] / exact - 1.0).abs() < 1e-9);
        assert!(c.vertices < 50_000, "{} vertices", c.vertices);
    }

    #[test]
    fn oversized_mesh_is_an_error() {
        assert!(coax_capacitance(1e-3, 3.3e-3, 2.1, 16.0)
            .unwrap()
            .solve()
            .is_err());
    }

    #[test]
    fn templates_reject_bad_input() {
        assert!(coax_capacitance(3e-3, 1e-3, 2.1, 1.0).is_err());
        assert!(coax_capacitance(1e-3, 3e-3, 0.0, 1.0).is_err());
        assert!(coax_capacitance(1e-3, 3e-3, 1.0, 0.0).is_err());
        assert!(coax_capacitance(1e-3, 3e-3, 1.0, f64::NAN).is_err());
        assert!(concentric_shells(1e-3, 2e-3, 1.5e-3, 4e-3, 1.0, 1.0, 1.0).is_err());
        assert!(parallel_plate(0.01, &[], 1.0).is_err());
        assert!(parallel_plate(0.01, &[(-1e-3, 1.0)], 1.0).is_err());
        assert!(parallel_plate(-0.01, &[(1e-3, 1.0)], 1.0).is_err());
        assert!(parallel_plate(1e-3, &[(9.0, 1.0)], 1.0).is_ok());
        assert!(parallel_plate(1e-3, &[(9.0, 1.0), (2.0, 1.0)], 1.0).is_err());
    }
}
