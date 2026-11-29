//! Magnetostatic (F2, planar) templates for inductance and DC resistance.

use jouleon_core::Result;

use super::{annulus, centred, circle_segments, disk, increasing, mesh_options, positive};
use crate::field_map::{magnetostatic_field_map, FieldMap, FieldMaps, FieldQuantity, NodalField};
use crate::geometry::{Geometry, MaterialId, ModelKind, Point2, RegionId};
use crate::magnetostatics::vector_potential_tracked;
use crate::magnetostatics::{
    coil_dc_resistance, inductance_matrix, vector_potential, Coil, CoilPart, InductanceMatrix,
    MagnetostaticProblem,
};
use crate::mesh::{mesh_geometry, MeshOptions};
use crate::observe::{Observer, Tracker};

/// A ready-to-solve magnetostatic model (planar).
#[derive(Debug, Clone, PartialEq)]
pub struct InductanceModel {
    /// Geometry (planar).
    pub geometry: Geometry,
    /// μ_r (dimensionless) per material.
    pub mu_r: Vec<(MaterialId, f64)>,
    /// σ in S/m per conductor material; empty when the template has no resistive conductors
    /// (stranded winding without wire data), then no DC resistance is computed.
    pub sigma: Vec<(MaterialId, f64)>,
    /// Coils in matrix order.
    pub coils: Vec<Coil>,
    /// Regions whose domain-boundary edges carry A = 0.
    pub dirichlet: Vec<RegionId>,
    /// Mesh options of the template at the requested fineness.
    pub mesh_options: MeshOptions,
    /// Physical circles of the geometry as (centre in m, radius in m): the mesh vertices on
    /// their polygons are moved onto the true circles ([`super::refine_uniform_on_circles`]).
    /// Empty for a template without curved boundaries.
    pub circles: Vec<(Point2, f64)>,
    /// Physical model depth in m when the template has one (e.g. the core height of a toroid);
    /// `None` for a per-unit-length model (cables, busbars).
    pub length_z: Option<f64>,
}

/// Result of [`InductanceModel::solve`].
#[derive(Debug, Clone, PartialEq)]
pub struct InductanceResult {
    /// Inductance matrix per unit length (H/m) and solver data.
    pub matrix: InductanceMatrix,
    /// DC resistance per unit length of every coil, Ω/m; `None` when the model has no σ.
    pub r_dc_ohm_per_m: Option<Vec<f64>>,
    /// Model depth in m, copied from [`InductanceModel::length_z`].
    pub length_z: Option<f64>,
}

impl InductanceModel {
    /// Meshes the model, computes the inductance matrix (H/m) and, when σ is given, the DC
    /// resistance of every coil (Ω/m).
    ///
    /// Errors: meshing errors and errors of [`inductance_matrix`] / [`coil_dc_resistance`].
    pub fn solve(&self) -> Result<InductanceResult> {
        self.solve_refined(0)
    }

    /// As [`InductanceModel::solve`], on the template mesh after `refinements` uniform
    /// refinements with the circles re-sampled on the true curve
    /// ([`super::refine_uniform_on_circles`] with [`InductanceModel::circles`]); 0 is the template
    /// mesh itself (its chord Steiner points snapped onto the circles). Element size
    /// h_template/2^refinements.
    ///
    /// Errors: as [`InductanceModel::solve`] and [`super::refine_uniform_on_circles`].
    pub fn solve_refined(&self, refinements: u32) -> Result<InductanceResult> {
        let mesh = mesh_geometry(&self.geometry, &self.mesh_options)?;
        let mesh = super::refine_uniform_on_circles(&mesh, &self.circles, refinements)?;
        let matrix = inductance_matrix(&MagnetostaticProblem {
            mesh: &mesh,
            mu_r: &self.mu_r,
            coils: &self.coils,
            dirichlet: &self.dirichlet,
        })?;
        let r_dc = if self.sigma.is_empty() {
            None
        } else {
            Some(
                self.coils
                    .iter()
                    .map(|c| coil_dc_resistance(&mesh, c, &self.sigma))
                    .collect::<Result<Vec<f64>>>()?,
            )
        };
        Ok(InductanceResult {
            matrix,
            r_dc_ohm_per_m: r_dc,
            length_z: self.length_z,
        })
    }

    /// Field map ([`magnetostatic_field_map`]: |B| in T or A_z in Wb/m) on the template mesh
    /// after `refinements` uniform refinements (as [`InductanceModel::solve_refined`]) for the
    /// coil currents `currents` (A per turn, one per coil, DC); with `max_triangles` decimated
    /// for display ([`FieldMap::decimate`]).
    ///
    /// Errors: as [`InductanceModel::solve_refined`], [`vector_potential`],
    /// [`magnetostatic_field_map`] and [`FieldMap::decimate`].
    pub fn field_map(
        &self,
        refinements: u32,
        currents: &[f64],
        quantity: FieldQuantity,
        max_triangles: Option<usize>,
    ) -> Result<FieldMap> {
        let mesh = mesh_geometry(&self.geometry, &self.mesh_options)?;
        let mesh = super::refine_uniform_on_circles(&mesh, &self.circles, refinements)?;
        let a = vector_potential(
            &MagnetostaticProblem {
                mesh: &mesh,
                mu_r: &self.mu_r,
                coils: &self.coils,
                dirichlet: &self.dirichlet,
            },
            currents,
        )?;
        let map = magnetostatic_field_map(&mesh, &a, quantity, refinements)?;
        match max_triangles {
            Some(n) => map.decimate(n),
            None => Ok(map),
        }
    }

    /// As [`InductanceModel::field_map`] with a progress observer ([`crate::observe`], called inside the CG
    /// solve; [`crate::observe::Control::Stop`] → [`jouleon_core::Error::Cancelled`]), returning the map
    /// together with the nodal vector potential A_z in Wb/m ([`NodalField`], contours = flux lines), both decimated with the same cap.
    ///
    /// Errors: those of [`InductanceModel::field_map`], plus [`jouleon_core::Error::Cancelled`].
    pub fn field_map_observed(
        &self,
        refinements: u32,
        currents: &[f64],
        quantity: FieldQuantity,
        max_triangles: Option<usize>,
        observer: Observer<'_>,
    ) -> Result<FieldMaps> {
        let mut t = Tracker::new(observer, 1);
        let mesh = mesh_geometry(&self.geometry, &self.mesh_options)?;
        let mesh = super::refine_uniform_on_circles(&mesh, &self.circles, refinements)?;
        t.report(0.0, 0)?;
        let a = vector_potential_tracked(
            &MagnetostaticProblem {
                mesh: &mesh,
                mu_r: &self.mu_r,
                coils: &self.coils,
                dirichlet: &self.dirichlet,
            },
            currents,
            &mut t,
        )?;
        let maps = FieldMaps {
            map: magnetostatic_field_map(&mesh, &a, quantity, refinements)?,
            nodal: NodalField::new(&mesh, FieldQuantity::VectorPotential, a, refinements)?,
        }
        .decimated(max_triangles)?;
        t.finish()?;
        Ok(maps)
    }
}

fn part(region: u32, turns: f64, positive: bool) -> CoilPart {
    CoilPart {
        regions: vec![RegionId(region)],
        turns,
        positive,
    }
}

/// Coaxial cable at DC: solid inner conductor r < `r_inner` (+I), gap up to `r_outer_inner`,
/// return conductor `r_outer_inner` … `r_outer_outer` (−I), radii in m; both conductors have
/// conductivity `sigma` (S/m) and permeability `mu_r`, the gap is air (μ_r = 1). A = 0 on the
/// outer surface (the field outside a coax with zero net current vanishes). One coil (the
/// loop), per unit length.
///
/// Closed form with a = r_inner, b = r_outer_inner, c = r_outer_outer (μ_r = 1):
/// L' = μ0/(8π) + μ0/(2π)·ln(b/a) + μ0/(2π)·[c⁴·ln(c/b)/(c² − b²)² − (3c² − b²)/(4(c² − b²))],
/// R' = 1/(σπa²) + 1/(σπ(c² − b²)).
///
/// Errors ([`jouleon_core::Error::InvalidParameter`]): radii not strictly increasing, σ, μ_r
/// or fineness out of range.
pub fn coax_inductance(
    r_inner: f64,
    r_outer_inner: f64,
    r_outer_outer: f64,
    sigma: f64,
    mu_r: f64,
    fineness: f64,
) -> Result<InductanceModel> {
    increasing(
        &[r_inner, r_outer_inner, r_outer_outer],
        "r_inner < r_outer_inner < r_outer_outer in m",
    )?;
    positive(sigma, "sigma in S/m")?;
    positive(mu_r, "mu_r")?;
    let n = circle_segments(fineness)?;
    let regions = vec![
        disk(0, 0, r_inner, n)?,
        annulus(1, 1, r_inner, r_outer_inner, n)?,
        annulus(2, 0, r_outer_inner, r_outer_outer, n)?,
    ];
    let h = r_inner
        .min(r_outer_inner - r_inner)
        .min(r_outer_outer - r_outer_inner)
        / (8.0 * fineness);
    Ok(InductanceModel {
        geometry: Geometry::new(ModelKind::Planar { length_z: 1.0 }, regions)?,
        mu_r: vec![(MaterialId(0), mu_r), (MaterialId(1), 1.0)],
        sigma: vec![(MaterialId(0), sigma)],
        coils: vec![Coil {
            parts: vec![part(0, 1.0, true), part(2, 1.0, false)],
        }],
        dirichlet: vec![RegionId(2)],
        mesh_options: mesh_options(h),
        circles: centred(&[r_inner, r_outer_inner, r_outer_outer]),
        length_z: None,
    })
}

/// Toroid in the planar top view: ring core `r_core_inner` … `r_core_outer` (m) of linear
/// permeability `mu_r_core` and height `height` (m, = model depth length_z), `turns` N turns
/// modelled as two uniform current layers of thickness `winding_thickness` (m): +N·I in
/// r1 − t … r1 (inside the core) and −N·I in r2 … r2 + t (outside). The winding layers are
/// non-magnetic (μ_r = 1); the hole r < r1 − t is not meshed (natural boundary: B_φ = 0 there,
/// as Ampère's law gives for an ideal toroid) and A = 0 on r = r2 + t (no net current inside,
/// so no field outside). End turns on the top and bottom faces are not part of the planar
/// model. No σ: the winding resistance needs wire data.
///
/// Closed form of the core part: L = μ0·μ_r·N²·h/(2π)·ln(r2/r1). The winding layers add a
/// positive part of relative size ≈ (t/r)/(3·μ_r·ln(r2/r1)) (t/r: layer thickness over its
/// radius): 2.9e-5 for the ferrite case `toroid-l` (μ_r = 2000), but about 6 % for an air core
/// of the same dimensions, so it is not negligible at low μ_r.
///
/// Errors ([`jouleon_core::Error::InvalidParameter`]): radii not increasing, winding thicker
/// than the hole radius, a non-positive or non-finite dimension, N or μ_r, fineness out of
/// range.
pub fn toroid_top_view(
    r_core_inner: f64,
    r_core_outer: f64,
    height: f64,
    winding_thickness: f64,
    turns: f64,
    mu_r_core: f64,
    fineness: f64,
) -> Result<InductanceModel> {
    positive(winding_thickness, "winding_thickness in m")?;
    increasing(
        &[r_core_inner - winding_thickness, r_core_inner, r_core_outer],
        "0 < r_core_inner - winding_thickness < r_core_inner < r_core_outer in m",
    )?;
    positive(height, "height in m")?;
    positive(turns, "turns")?;
    positive(mu_r_core, "mu_r_core")?;
    let n = circle_segments(fineness)?;
    let (ri, ro) = (
        r_core_inner - winding_thickness,
        r_core_outer + winding_thickness,
    );
    let regions = vec![
        annulus(0, 0, ri, r_core_inner, n)?,
        annulus(1, 1, r_core_inner, r_core_outer, n)?,
        annulus(2, 0, r_core_outer, ro, n)?,
    ];
    let h = (r_core_outer - r_core_inner) / (16.0 * fineness);
    Ok(InductanceModel {
        geometry: Geometry::new(ModelKind::Planar { length_z: height }, regions)?,
        mu_r: vec![(MaterialId(0), 1.0), (MaterialId(1), mu_r_core)],
        sigma: Vec::new(),
        coils: vec![Coil {
            parts: vec![part(0, turns, true), part(2, turns, false)],
        }],
        dirichlet: vec![RegionId(2)],
        mesh_options: mesh_options(h),
        circles: centred(&[ri, r_core_inner, r_core_outer, ro]),
        length_z: Some(height),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::MU_0;
    use std::f64::consts::PI;

    /// Closed form of the coax loop inductance with a solid inner and a thick outer conductor
    /// (μ_r = 1), from Ampère's H(r) and L' = 2W'/I².
    fn coax_l_exact(a: f64, b: f64, c: f64) -> f64 {
        let (b2, c2) = (b * b, c * c);
        MU_0 / (8.0 * PI)
            + MU_0 / (2.0 * PI) * (b / a).ln()
            + MU_0 / (2.0 * PI)
                * (c2 * c2 * (c / b).ln() / (c2 - b2).powi(2) - (3.0 * c2 - b2) / (4.0 * (c2 - b2)))
    }

    #[test]
    fn coax_l_and_r_default_mesh() {
        let (a, b, c, sigma) = (1e-3, 3.3e-3, 4e-3, 5.8e7);
        let r = coax_inductance(a, b, c, sigma, 1.0, 1.0)
            .unwrap()
            .solve()
            .unwrap();
        let l = r.matrix.l[0][0];
        let rel = l / coax_l_exact(a, b, c) - 1.0;
        assert!(
            rel.abs() < 0.001,
            "L' rel {rel}, {} vertices",
            r.matrix.vertices
        );
        assert!((2.0 * r.matrix.energy_j_per_m[0] / l - 1.0).abs() < 1e-8);
        let r_exact = 1.0 / (sigma * PI * a * a) + 1.0 / (sigma * PI * (c * c - b * b));
        let rel = r.r_dc_ohm_per_m.unwrap()[0] / r_exact - 1.0;
        assert!(rel.abs() < 0.001, "R' rel {rel}");
        assert_eq!(r.length_z, None);
    }

    #[test]
    fn coax_l_converges_at_second_order() {
        // Order against h_eff ~ 1/√(vertices), see the capacitance convergence test.
        let (a, b, c) = (1e-3, 3.3e-3, 4e-3);
        let exact = coax_l_exact(a, b, c);
        let runs: Vec<(f64, f64)> = [0.5, 1.0, 2.0]
            .iter()
            .map(|&f| {
                let r = coax_inductance(a, b, c, 5.8e7, 1.0, f)
                    .unwrap()
                    .solve()
                    .unwrap();
                ((r.matrix.l[0][0] - exact).abs(), r.matrix.vertices as f64)
            })
            .collect();
        for w in runs.windows(2) {
            let order = (w[0].0 / w[1].0).ln() / (0.5 * (w[1].1 / w[0].1).ln());
            assert!((order - 2.0).abs() < 0.3, "order {order}, runs {runs:?}");
        }
    }

    #[test]
    fn toroid_core_formula() {
        let (r1, r2, h, tw, n, mu_r) = (0.01, 0.016, 0.008, 0.0005, 20.0, 2000.0);
        let r = toroid_top_view(r1, r2, h, tw, n, mu_r, 1.0)
            .unwrap()
            .solve()
            .unwrap();
        let l = r.matrix.l[0][0] * r.length_z.unwrap();
        let l_core = MU_0 * mu_r * n * n * h / (2.0 * PI) * (r2 / r1).ln();
        let rel = l / l_core - 1.0;
        // The winding layers add 2.9e-5 relative (see tests/reference/field2d/toroid-l).
        assert!(
            rel.abs() < 0.001,
            "rel {rel}, {} vertices",
            r.matrix.vertices
        );
        assert!(r.r_dc_ohm_per_m.is_none());
        // L ∝ N².
        let r2x = toroid_top_view(r1, r2, h, tw, 2.0 * n, mu_r, 1.0)
            .unwrap()
            .solve()
            .unwrap();
        assert!((r2x.matrix.l[0][0] / r.matrix.l[0][0] / 4.0 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn toroid_with_winding_thinner_than_the_chord_sag_refines() {
        // Regression (issue #72): a 40 µm winding layer at r = 10 mm with 32 circle segments
        // (fineness 0.125): the chord sag 10 mm·(1 − cos(π/32)) = 48 µm exceeds the layer
        // thickness. The former band heuristic assigned vertices to the wrong circle and
        // refinement 1 failed with an inverted triangle. Closed form of the core part:
        // L = μ0·μ_r·N²·h/(2π)·ln(r2/r1); the layers add ≈ (t/r)/(3·μ_r·ln(r2/r1)) = 1.9e-6
        // relative, far below the tolerance.
        let (r1, r2, h, n, mu_r) = (10e-3, 20e-3, 5e-3, 10.0, 1000.0);
        let model = toroid_top_view(r1, r2, h, 0.04e-3, n, mu_r, 0.125).unwrap();
        let l_core = MU_0 * mu_r * n * n * h / (2.0 * PI) * (r2 / r1).ln();
        let rel: Vec<f64> = (0..2)
            .map(|k| {
                let r = model.solve_refined(k).unwrap();
                r.matrix.l[0][0] * r.length_z.unwrap() / l_core - 1.0
            })
            .collect();
        assert!(rel.iter().all(|e| e.abs() < 0.005), "rel errors {rel:?}");
        assert!(rel[1].abs() < rel[0].abs(), "rel errors {rel:?}");
    }

    #[test]
    fn templates_reject_bad_input() {
        assert!(coax_inductance(1e-3, 3e-3, 2e-3, 5.8e7, 1.0, 1.0).is_err());
        assert!(coax_inductance(1e-3, 3e-3, 4e-3, 0.0, 1.0, 1.0).is_err());
        assert!(coax_inductance(1e-3, 3e-3, 4e-3, 5.8e7, -1.0, 1.0).is_err());
        assert!(toroid_top_view(0.01, 0.016, 0.008, 0.011, 20.0, 2000.0, 1.0).is_err());
        assert!(toroid_top_view(0.01, 0.016, 0.0, 0.0005, 20.0, 2000.0, 1.0).is_err());
        assert!(toroid_top_view(0.01, 0.016, 0.008, 0.0005, 0.0, 2000.0, 1.0).is_err());
        assert!(toroid_top_view(0.016, 0.01, 0.008, 0.0005, 20.0, 2000.0, 1.0).is_err());
    }
}
