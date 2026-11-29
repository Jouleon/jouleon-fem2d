//! Field maps for display: one scalar value per mesh triangle (P5-FEM-09).
//!
//! A [`FieldMap`] carries the mesh (vertex coordinates in m, triangles as vertex-index
//! triples), one value per triangle, the [`FieldQuantity`] with its SI unit, the value range
//! and the region of every triangle. It is plain data for the app (P5-APP-02) and the tools;
//! the values are computed here, in the solver crate, never by the caller.
//!
//! **Values per triangle.** P1 potentials are linear on a triangle, so their gradients
//! (|B| = |∇A|, |E| = |∇φ|, |J| = σ|∇φ|) are constant there and the map value is exact for the
//! discrete solution. A potential is shown as its triangle mean (mean of the three vertex
//! values). Eddy-current quantities ([`crate::eddy::eddy_field_map`]) are triangle means of the
//! P1 field J = σ·(u − jω·A): |J| by the degree-4 rule [`crate::fe::TRI_QUAD_DEG4`], the loss
//! density ½|J|²/σ exactly, so that Σ_t p_t·A_t equals the ohmic loss of the solve.
//!
//! **Decimation** ([`FieldMap::decimate`]) is merge-free: a map on a mesh that was refined
//! uniformly ([`crate::mesh::Mesh::refine_uniform`], each triangle split into four children
//! 4t … 4t + 3) is mapped back onto the coarser parent mesh, the parent value being the
//! area-weighted mean of its four children (the integral over the children is kept). No
//! triangle is merged geometrically, so region boundaries stay exact. Near curved boundaries
//! ([`crate::mesh::Mesh::refine_uniform_on_circles`]) the children's midpoints lie on the
//! circle, so the straight parent misses the chord sag and [`FieldMap::integral`] of the
//! decimated map differs from the fine one by about that area fraction (≈ 1e-3 for a skin
//! layer on a 128-segment circle): fine for display, not for loss extraction.
//!
//! Reference: Brenner & Scott, *The Mathematical Theory of Finite Element Methods*, 3rd ed.,
//! Springer 2008, §0.4 (P1 gradients are constant per element).

use jouleon_core::{Error, Result};

use crate::fe::P1Element;
use crate::geometry::{MaterialId, Point2, RegionId};
use crate::mesh::Mesh;

/// The physical quantity of a [`FieldMap`] (all values are magnitudes or real potentials).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FieldQuantity {
    /// Current density magnitude |J| in A/m² (eddy: peak amplitude of the phasor; current
    /// flow: DC).
    CurrentDensity,
    /// Ohmic loss density in W/m³ (eddy: time average ½·|Ĵ|²/σ of the peak phasor).
    LossDensity,
    /// Magnetic flux density magnitude |B| = |∇A| in T (magnetostatics).
    FluxDensity,
    /// Magnetic vector potential A_z in Wb/m (magnetostatics; its contours are flux lines).
    VectorPotential,
    /// Electric field magnitude |E| = |∇φ| in V/m (electrostatics, current flow).
    ElectricField,
    /// Electric potential φ in V (electrostatics, current flow).
    Potential,
}

impl FieldQuantity {
    /// SI unit symbol of the quantity.
    pub fn unit(self) -> &'static str {
        match self {
            Self::CurrentDensity => "A/m^2",
            Self::LossDensity => "W/m^3",
            Self::FluxDensity => "T",
            Self::VectorPotential => "Wb/m",
            Self::ElectricField => "V/m",
            Self::Potential => "V",
        }
    }

    /// Short symbol of the quantity, e.g. `|J|`.
    pub fn symbol(self) -> &'static str {
        match self {
            Self::CurrentDensity => "|J|",
            Self::LossDensity => "p",
            Self::FluxDensity => "|B|",
            Self::VectorPotential => "A_z",
            Self::ElectricField => "|E|",
            Self::Potential => "phi",
        }
    }
}

/// A scalar field on a triangle mesh, one value per triangle.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldMap {
    /// Vertex coordinates in m (planar x, y).
    pub nodes: Vec<Point2>,
    /// Triangles as indices into `nodes` (counter-clockwise for meshes of
    /// [`crate::mesh::mesh_geometry`]).
    pub triangles: Vec<[u32; 3]>,
    /// One value per triangle in [`FieldMap::unit`].
    pub values: Vec<f64>,
    /// The quantity of `values`.
    pub quantity: FieldQuantity,
    /// SI unit of `values` (same as `quantity.unit()`).
    pub unit: String,
    /// Smallest value (unit of `values`).
    pub min: f64,
    /// Largest value (unit of `values`).
    pub max: f64,
    /// Region of every triangle.
    pub region_of_triangle: Vec<RegionId>,
    /// Number of uniform refinements the mesh carries above its base mesh; this many levels
    /// are available to [`FieldMap::decimate`] (0 = no coarser level).
    pub refinement_levels: u32,
}

impl FieldMap {
    /// Map of the per-triangle `values` (unit of `quantity`) on `mesh`. `refinement_levels` is
    /// the number of uniform refinements ([`Mesh::refine_uniform`] or
    /// [`Mesh::refine_uniform_on_circles`]) that produced `mesh` from its base mesh (0 if
    /// unknown or none).
    ///
    /// Errors ([`Error::InvalidParameter`]): `values` not one per triangle, a non-finite value,
    /// an empty mesh, more than `u32::MAX` vertices.
    pub fn new(
        mesh: &Mesh,
        quantity: FieldQuantity,
        values: Vec<f64>,
        refinement_levels: u32,
    ) -> Result<Self> {
        if mesh.triangles.is_empty() {
            return Err(Error::InvalidParameter("field map of an empty mesh".into()));
        }
        if values.len() != mesh.triangles.len() || mesh.triangle_regions.len() != values.len() {
            return Err(Error::InvalidParameter(format!(
                "field map needs one value per triangle: {} values, {} triangles",
                values.len(),
                mesh.triangles.len()
            )));
        }
        if u32::try_from(mesh.vertices.len()).is_err() {
            return Err(Error::InvalidParameter(format!(
                "field map: {} vertices exceed the u32 index range",
                mesh.vertices.len()
            )));
        }
        let triangles = mesh.triangles.iter().map(|t| t.map(|i| i as u32)).collect();
        Self::from_parts(
            mesh.vertices.clone(),
            triangles,
            values,
            quantity,
            mesh.triangle_regions.clone(),
            refinement_levels,
        )
    }

    fn from_parts(
        nodes: Vec<Point2>,
        triangles: Vec<[u32; 3]>,
        values: Vec<f64>,
        quantity: FieldQuantity,
        region_of_triangle: Vec<RegionId>,
        refinement_levels: u32,
    ) -> Result<Self> {
        if let Some((t, v)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "field map value of triangle {t} is not finite: {v}"
            )));
        }
        let min = values.iter().copied().fold(f64::INFINITY, f64::min);
        let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Ok(Self {
            nodes,
            triangles,
            values,
            quantity,
            unit: quantity.unit().to_string(),
            min,
            max,
            region_of_triangle,
            refinement_levels,
        })
    }

    /// Area of triangle `t` in m².
    pub fn triangle_area(&self, t: usize) -> f64 {
        let [a, b, c] = self.triangles[t].map(|i| self.nodes[i as usize]);
        0.5 * ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)).abs()
    }

    /// ∫ value dA over all triangles (unit of the value times m²; e.g. W/m for a loss density
    /// of a planar model, the loss per unit length).
    pub fn integral(&self) -> f64 {
        (0..self.triangles.len())
            .map(|t| self.values[t] * self.triangle_area(t))
            .sum()
    }

    /// The map on the coarsest available mesh level with at most `max_triangles` triangles:
    /// merges the four children of every parent triangle (area-weighted mean value) for one
    /// refinement level after the other ([`FieldMap::refinement_levels`] levels are available).
    /// If even the base mesh has more than `max_triangles` triangles, the base-mesh map is
    /// returned (decimation never changes the geometry of the base mesh). The integral is kept
    /// exactly only on straight-edged parents; see the module docs for curved boundaries.
    ///
    /// Errors ([`Error::InvalidParameter`]): `max_triangles` = 0, a map whose triangles do not
    /// have the child structure of a uniform refinement for the claimed levels.
    pub fn decimate(&self, max_triangles: usize) -> Result<FieldMap> {
        if max_triangles == 0 {
            return Err(Error::InvalidParameter(
                "max_triangles must be at least 1".into(),
            ));
        }
        let mut map = self.clone();
        while map.triangles.len() > max_triangles && map.refinement_levels > 0 {
            map = map.coarsen_once()?;
        }
        Ok(map)
    }

    /// One level of [`FieldMap::decimate`]: parent triangle p has the children 4p … 4p + 3
    /// [a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca] (the order of
    /// [`Mesh::refine_uniform`]); the parent vertices a, b, c are the old vertices, which keep
    /// their indices 0 … n0 − 1.
    fn coarsen_once(&self) -> Result<FieldMap> {
        let nt = self.triangles.len();
        let bad = || {
            Error::InvalidParameter(
                "field map: the triangles are not a uniform refinement of a coarser mesh".into(),
            )
        };
        if !nt.is_multiple_of(4) {
            return Err(bad());
        }
        let np = nt / 4;
        let mut triangles = Vec::with_capacity(np);
        let mut values = Vec::with_capacity(np);
        let mut regions = Vec::with_capacity(np);
        let mut n0 = 0u32;
        for p in 0..np {
            let c = &self.triangles[4 * p..4 * p + 4];
            let (a, ab, ca) = (c[0][0], c[0][1], c[0][2]);
            let (b, bc) = (c[1][1], c[1][2]);
            let cc = c[2][2];
            if c[1][0] != ab || c[2][0] != ca || c[2][1] != bc || c[3] != [ab, bc, ca] {
                return Err(bad());
            }
            let region = self.region_of_triangle[4 * p];
            if (1..4).any(|k| self.region_of_triangle[4 * p + k] != region) {
                return Err(bad());
            }
            let mut area = 0.0;
            let mut sum = 0.0;
            for k in 0..4 {
                let ak = self.triangle_area(4 * p + k);
                area += ak;
                sum += ak * self.values[4 * p + k];
            }
            n0 = n0.max(a).max(b).max(cc);
            triangles.push([a, b, cc]);
            values.push(if area > 0.0 { sum / area } else { 0.0 });
            regions.push(region);
        }
        let n0 = n0 as usize + 1;
        // Midpoints are numbered after the old vertices.
        if triangles.iter().flatten().any(|&i| (i as usize) >= n0)
            || self
                .triangles
                .iter()
                .flatten()
                .any(|&i| (i as usize) >= self.nodes.len())
        {
            return Err(bad());
        }
        Self::from_parts(
            self.nodes[..n0].to_vec(),
            triangles,
            values,
            self.quantity,
            regions,
            self.refinement_levels - 1,
        )
    }
}

/// Gradient magnitude |∇u| per triangle of the nodal P1 field `u` (unit of u per m).
fn gradient_magnitudes(mesh: &Mesh, u: &[f64]) -> Result<Vec<f64>> {
    if u.len() != mesh.vertices.len() {
        return Err(Error::InvalidParameter(format!(
            "nodal field has {} values, the mesh {} vertices",
            u.len(),
            mesh.vertices.len()
        )));
    }
    (0..mesh.triangles.len())
        .map(|t| {
            let e = P1Element::of(mesh, t)?;
            let g = e.gradient(mesh.triangles[t].map(|v| u[v]));
            Ok(g[0].hypot(g[1]))
        })
        .collect()
}

fn triangle_means(mesh: &Mesh, u: &[f64]) -> Result<Vec<f64>> {
    if u.len() != mesh.vertices.len() {
        return Err(Error::InvalidParameter(format!(
            "nodal field has {} values, the mesh {} vertices",
            u.len(),
            mesh.vertices.len()
        )));
    }
    Ok(mesh
        .triangles
        .iter()
        .map(|t| (u[t[0]] + u[t[1]] + u[t[2]]) / 3.0)
        .collect())
}

/// Magnetostatic map of the nodal vector potential `a` (Wb/m, P1, e.g. from
/// [`crate::magnetostatics::vector_potential`]): [`FieldQuantity::FluxDensity`]
/// |B| = |∇A| (T, constant per triangle) or [`FieldQuantity::VectorPotential`] (triangle mean,
/// Wb/m). `refinement_levels` as in [`FieldMap::new`].
///
/// Errors ([`Error::InvalidParameter`]): another quantity, `a` not one value per vertex, a
/// degenerate triangle, errors of [`FieldMap::new`].
pub fn magnetostatic_field_map(
    mesh: &Mesh,
    a: &[f64],
    quantity: FieldQuantity,
    refinement_levels: u32,
) -> Result<FieldMap> {
    let values = match quantity {
        FieldQuantity::FluxDensity => gradient_magnitudes(mesh, a)?,
        FieldQuantity::VectorPotential => triangle_means(mesh, a)?,
        q => {
            return Err(Error::InvalidParameter(format!(
                "magnetostatics has no field map of {q:?} (use FluxDensity or VectorPotential)"
            )))
        }
    };
    FieldMap::new(mesh, quantity, values, refinement_levels)
}

/// Electrostatic map of the nodal potential `phi` (V, P1, e.g. from
/// [`crate::electrostatics::potential`]): [`FieldQuantity::ElectricField`] |E| = |∇φ| (V/m,
/// constant per triangle, 0 inside the perfect conductors) or [`FieldQuantity::Potential`]
/// (triangle mean, V). `refinement_levels` as in [`FieldMap::new`].
///
/// Errors ([`Error::InvalidParameter`]): another quantity, `phi` not one value per vertex, a
/// degenerate triangle, errors of [`FieldMap::new`].
pub fn electrostatic_field_map(
    mesh: &Mesh,
    phi: &[f64],
    quantity: FieldQuantity,
    refinement_levels: u32,
) -> Result<FieldMap> {
    let values = match quantity {
        FieldQuantity::ElectricField => gradient_magnitudes(mesh, phi)?,
        FieldQuantity::Potential => triangle_means(mesh, phi)?,
        q => {
            return Err(Error::InvalidParameter(format!(
                "electrostatics has no field map of {q:?} (use ElectricField or Potential)"
            )))
        }
    };
    FieldMap::new(mesh, quantity, values, refinement_levels)
}

/// Stationary current-flow map of the nodal potential `phi` (V, P1, e.g. from
/// [`crate::current_flow::potential`]) with σ in S/m per material (`sigma`, every material of
/// the mesh): [`FieldQuantity::CurrentDensity`] |J| = σ·|∇φ| (A/m², in-plane, constant per
/// triangle), [`FieldQuantity::ElectricField`] |E| = |∇φ| (V/m), [`FieldQuantity::LossDensity`]
/// σ·|∇φ|² (W/m³, DC) or [`FieldQuantity::Potential`] (triangle mean, V). `refinement_levels`
/// as in [`FieldMap::new`].
///
/// Errors ([`Error::InvalidParameter`]): another quantity, `phi` not one value per vertex, a
/// material without σ, a degenerate triangle, errors of [`FieldMap::new`].
pub fn current_flow_field_map(
    mesh: &Mesh,
    sigma: &[(MaterialId, f64)],
    phi: &[f64],
    quantity: FieldQuantity,
    refinement_levels: u32,
) -> Result<FieldMap> {
    let sig = |t: usize| -> Result<f64> {
        let m = mesh.triangle_materials[t];
        sigma
            .iter()
            .find(|(id, _)| *id == m)
            .map(|&(_, s)| s)
            .ok_or_else(|| Error::InvalidParameter(format!("no sigma for material {}", m.0)))
    };
    let values = match quantity {
        FieldQuantity::Potential => triangle_means(mesh, phi)?,
        FieldQuantity::ElectricField => gradient_magnitudes(mesh, phi)?,
        FieldQuantity::CurrentDensity | FieldQuantity::LossDensity => {
            let g = gradient_magnitudes(mesh, phi)?;
            g.iter()
                .enumerate()
                .map(|(t, &e)| {
                    let s = sig(t)?;
                    Ok(if quantity == FieldQuantity::CurrentDensity {
                        s * e
                    } else {
                        s * e * e
                    })
                })
                .collect::<Result<Vec<f64>>>()?
        }
        q => {
            return Err(Error::InvalidParameter(format!(
                "current flow has no field map of {q:?}"
            )))
        }
    };
    FieldMap::new(mesh, quantity, values, refinement_levels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Geometry, ModelKind, Polygon, Region};
    use crate::mesh::{mesh_geometry, MeshOptions};

    fn square() -> Mesh {
        let g = Geometry::new(
            ModelKind::Planar { length_z: 1.0 },
            vec![
                Region::new(
                    RegionId(0),
                    MaterialId(0),
                    Polygon::rectangle(0.0, 0.0, 1.0, 1.0).unwrap(),
                ),
                Region::new(
                    RegionId(1),
                    MaterialId(1),
                    Polygon::rectangle(1.0, 0.0, 2.0, 1.0).unwrap(),
                ),
            ],
        )
        .unwrap();
        mesh_geometry(
            &g,
            &MeshOptions {
                max_area: Some(0.05),
                ..MeshOptions::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn linear_potential_gives_exact_constant_gradient() {
        // u = 3x − 4y + 1: |∇u| = 5 on every triangle, the triangle mean is u at the centroid.
        let m = square();
        let u: Vec<f64> = m
            .vertices
            .iter()
            .map(|p| 3.0 * p.x - 4.0 * p.y + 1.0)
            .collect();
        let e = electrostatic_field_map(&m, &u, FieldQuantity::ElectricField, 0).unwrap();
        assert!(e.values.iter().all(|&v| (v - 5.0).abs() < 1e-12));
        assert_eq!(e.unit, "V/m");
        let p = electrostatic_field_map(&m, &u, FieldQuantity::Potential, 0).unwrap();
        for (t, tri) in m.triangles.iter().enumerate() {
            let c = tri.map(|v| m.vertices[v]);
            let (cx, cy) = (
                (c[0].x + c[1].x + c[2].x) / 3.0,
                (c[0].y + c[1].y + c[2].y) / 3.0,
            );
            assert!((p.values[t] - (3.0 * cx - 4.0 * cy + 1.0)).abs() < 1e-12);
        }
        // σ = 2 S/m in region 0 and 5 S/m in region 1: |J| = σ·5, p = σ·25.
        let sigma = [(MaterialId(0), 2.0), (MaterialId(1), 5.0)];
        let j = current_flow_field_map(&m, &sigma, &u, FieldQuantity::CurrentDensity, 0).unwrap();
        assert!((j.min - 10.0).abs() < 1e-11 && (j.max - 25.0).abs() < 1e-11);
        let l = current_flow_field_map(&m, &sigma, &u, FieldQuantity::LossDensity, 0).unwrap();
        // ∫ σ|∇u|² dA = 2·25·1 + 5·25·1 = 175 W/m.
        assert!((l.integral() - 175.0).abs() < 1e-9);
        assert!(magnetostatic_field_map(&m, &u, FieldQuantity::Potential, 0).is_err());
        assert!(electrostatic_field_map(&m, &u[1..], FieldQuantity::Potential, 0).is_err());
        assert!(current_flow_field_map(&m, &[], &u, FieldQuantity::CurrentDensity, 0).is_err());
    }

    #[test]
    fn decimation_restores_the_base_mesh_and_keeps_the_integral() {
        // Two uniform refinements of the base mesh: decimating to the base triangle count
        // returns exactly the base mesh (vertices, triangles, regions), the area-weighted
        // mean keeps ∫ value dA (straight edges: parent area = sum of the children).
        let base = square();
        let fine = base.refine_uniform().unwrap().refine_uniform().unwrap();
        let values: Vec<f64> = (0..fine.triangles.len())
            .map(|t| {
                let c = fine.triangles[t].map(|v| fine.vertices[v]);
                (c[0].x + c[1].x + c[2].x).sin() + 2.0
            })
            .collect();
        let map = FieldMap::new(&fine, FieldQuantity::LossDensity, values, 2).unwrap();
        let one = map.decimate(map.triangles.len() - 1).unwrap();
        assert_eq!(one.triangles.len(), 4 * base.triangles.len());
        assert_eq!(one.refinement_levels, 1);
        let coarse = map.decimate(base.triangles.len()).unwrap();
        assert_eq!(coarse.nodes, base.vertices);
        let base_tri: Vec<[u32; 3]> = base.triangles.iter().map(|t| t.map(|i| i as u32)).collect();
        assert_eq!(coarse.triangles, base_tri);
        assert_eq!(coarse.region_of_triangle, base.triangle_regions);
        assert!((coarse.integral() / map.integral() - 1.0).abs() < 1e-12);
        assert!(coarse.min >= map.min && coarse.max <= map.max);
        // No level left: the base map is returned; a fake level count is an error.
        assert_eq!(coarse.decimate(1).unwrap(), coarse);
        let fake = FieldMap {
            refinement_levels: 1,
            ..coarse.clone()
        };
        assert!(fake.decimate(1).is_err());
        assert!(map.decimate(0).is_err());
    }

    #[test]
    fn rejects_bad_values() {
        let m = square();
        let n = m.triangles.len();
        assert!(FieldMap::new(&m, FieldQuantity::Potential, vec![0.0; n - 1], 0).is_err());
        let mut v = vec![0.0; n];
        v[3] = f64::NAN;
        assert!(FieldMap::new(&m, FieldQuantity::Potential, v, 0).is_err());
    }
}
