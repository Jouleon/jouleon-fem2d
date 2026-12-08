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
//! **Nodal values** ([`NodalField`]): the P1 potential itself, one value per vertex (A_z,
//! φ), with contour lines ([`NodalField::iso_lines`]; contours of A_z are flux lines).
//! [`FieldMaps`] pairs both maps of one solve.
//!
//! **Decimation** ([`FieldMap::decimate`], [`NodalField::decimate`]) always returns at most
//! the cap: a map on a mesh that was refined uniformly ([`crate::mesh::Mesh::refine_uniform`],
//! each triangle split into four children 4t … 4t + 3) is first mapped back onto the coarser
//! parent mesh, the parent value being the area-weighted mean of its four children; if the
//! base mesh still exceeds the cap, its shortest edges are collapsed with region borders kept
//! where possible (see `crate::decimate`). Near curved boundaries
//! ([`crate::mesh::Mesh::refine_uniform_on_circles`]) the straight parent misses the chord sag
//! (≈ 1e-3 of a skin layer on a 128-segment circle): fine for display, not for loss
//! extraction. After an edge collapse a coarse triangle carries the mean of fine triangles
//! whose total area differs from its own (it took over collapsed neighbours), so the plain
//! remap misses the loss (busbar at 100 kHz: −1.3 % at a cap of 10 000, +1.0 % at 3 000,
//! +16 % at 500); the loss density is therefore rescaled by one factor per region so that
//! the loss of the decimated map equals the fine one. That equality holds by construction
//! and is no accuracy statement: a decimated map is for display only, losses (W/m) are
//! taken from the solve or the undecimated map.
//!
//! Reference: Brenner & Scott, *The Mathematical Theory of Finite Element Methods*, 3rd ed.,
//! Springer 2008, §0.4 (P1 gradients are constant per element).

use jouleon_core::{Error, Result};

use crate::decimate::coarsen;
pub use crate::decimate::MIN_DECIMATE_TRIANGLES;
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
    /// Temperature T in °C (heat conduction F6, [`crate::thermal`]); a nodal quantity whose
    /// contours are isotherms.
    Temperature,
    /// Heat flux density magnitude |q| = |λ·∇T| in W/m² (F6,
    /// [`crate::thermal::heat_flux_field_map`]), constant per P1 triangle.
    HeatFluxDensity,
    /// Magnetic flux Φ = 2π·r·A_φ in Wb through the circle of radius r at height z
    /// (axisymmetric magnetics, [`crate::axisymmetric`]); its contours are flux lines.
    MagneticFlux,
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
            Self::Temperature => "°C",
            Self::HeatFluxDensity => "W/m^2",
            Self::MagneticFlux => "Wb",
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
            Self::Temperature => "T",
            Self::HeatFluxDensity => "|q|",
            Self::MagneticFlux => "Phi",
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

    /// The map on a mesh with at most `max_triangles` triangles, for display. One rule for
    /// every caller (app, tools): first the uniform refinement levels are undone one after
    /// the other (the four children of every parent are merged, area-weighted mean value);
    /// if even the base mesh has more than `max_triangles` triangles, its shortest edges are
    /// collapsed until the cap is met (region borders keep their shape as long as the cap
    /// allows it; see `crate::decimate`). The result always has at most `max_triangles`
    /// triangles; a map already within the cap is returned unchanged.
    ///
    /// Values are area-weighted means of the fine triangles each coarse triangle stands for
    /// (un-refinement alone keeps the integral up to the chord sag of curved borders, see
    /// the module docs). If edges were collapsed, the values of a
    /// [`FieldQuantity::LossDensity`] map are then scaled per region so that
    /// [`FieldMap::integral`] per region (the loss, W/m) equals the fine loss that went to
    /// that region's coarse triangles (a coarse triangle covers a different area than the
    /// fine triangles merged into it); the total loss is kept to rounding by construction.
    /// Local values are then off by that factor (busbar at 100 kHz: within 5 % at a cap of
    /// 10 000, 11 % at 3 000, up to about 2 below 1 000). The decimated map is for display; take
    /// losses from the solve or the undecimated map.
    ///
    /// Errors ([`Error::InvalidParameter`]): `max_triangles` = 0, or below
    /// [`MIN_DECIMATE_TRIANGLES`] (64) for a map with more triangles than that; a map whose
    /// triangles do not have the child structure of a uniform refinement for the claimed
    /// levels; a cap the edge collapse cannot meet (not seen for caps ≥ 64 on the templates).
    pub fn decimate(&self, max_triangles: usize) -> Result<FieldMap> {
        if max_triangles == 0 {
            return Err(Error::InvalidParameter(
                "max_triangles must be at least 1".into(),
            ));
        }
        if self.triangles.len() <= max_triangles {
            return Ok(self.clone());
        }
        let c = coarsen(
            &self.nodes,
            &self.triangles,
            &self.region_of_triangle,
            self.refinement_levels,
            max_triangles,
        )?;
        let nc = c.triangles.len();
        let mut sum = vec![0.0; nc];
        let mut area = vec![0.0; nc];
        for (t, &o) in c.owner.iter().enumerate() {
            let a = self.triangle_area(t);
            sum[o] += a * self.values[t];
            area[o] += a;
        }
        let mut values: Vec<f64> = (0..nc)
            .map(|p| if area[p] > 0.0 { sum[p] / area[p] } else { 0.0 })
            .collect();
        let mut map = Self::from_parts(
            c.nodes,
            c.triangles,
            values.clone(),
            self.quantity,
            c.regions,
            c.levels,
        )?;
        if self.quantity == FieldQuantity::LossDensity && c.collapsed {
            // Per-region integral of the fine and of the coarse map.
            let mut fine: Vec<(RegionId, f64, f64)> = Vec::new();
            let slot = |r: RegionId, fine: &mut Vec<(RegionId, f64, f64)>| match fine
                .iter()
                .position(|e| e.0 == r)
            {
                Some(i) => i,
                None => {
                    fine.push((r, 0.0, 0.0));
                    fine.len() - 1
                }
            };
            // The fine loss is counted in the region of the coarse triangle it went to.
            for (t, &o) in c.owner.iter().enumerate() {
                let i = slot(map.region_of_triangle[o], &mut fine);
                fine[i].1 += self.values[t] * self.triangle_area(t);
            }
            for (p, &v) in values.iter().enumerate() {
                let i = slot(map.region_of_triangle[p], &mut fine);
                fine[i].2 += v * map.triangle_area(p);
            }
            for (p, v) in values.iter_mut().enumerate() {
                let i = slot(map.region_of_triangle[p], &mut fine);
                let (_, f, c) = fine[i];
                if c > 0.0 && f.is_finite() {
                    *v *= f / c;
                }
            }
            map = Self::from_parts(
                map.nodes,
                map.triangles,
                values,
                self.quantity,
                map.region_of_triangle,
                map.refinement_levels,
            )?;
        }
        Ok(map)
    }
}

/// A potential on a triangle mesh, one value per vertex (P1): A_z of magnetostatics (its
/// contours are flux lines), φ of electrostatics and current flow. Same mesh data as a
/// [`FieldMap`] of the same solve; [`NodalField::decimate`] follows the same rule as
/// [`FieldMap::decimate`] and gives the same coarse mesh for the same cap.
#[derive(Debug, Clone, PartialEq)]
pub struct NodalField {
    /// Vertex coordinates in m (planar x, y).
    pub nodes: Vec<Point2>,
    /// Triangles as indices into `nodes`.
    pub triangles: Vec<[u32; 3]>,
    /// One value per vertex in [`NodalField::unit`].
    pub values: Vec<f64>,
    /// The quantity of `values` ([`FieldQuantity::VectorPotential`] or
    /// [`FieldQuantity::Potential`]).
    pub quantity: FieldQuantity,
    /// SI unit of `values` (same as `quantity.unit()`).
    pub unit: String,
    /// Smallest value (unit of `values`).
    pub min: f64,
    /// Largest value (unit of `values`).
    pub max: f64,
    /// Region of every triangle.
    pub region_of_triangle: Vec<RegionId>,
    /// Uniform refinement levels above the base mesh, as [`FieldMap::refinement_levels`].
    pub refinement_levels: u32,
}

/// One contour level of a [`NodalField`]: straight segments, one per crossed triangle.
#[derive(Debug, Clone, PartialEq)]
pub struct IsoLine {
    /// The contour value (unit of the nodal field).
    pub level: f64,
    /// Segments (start, end) in m; the segments of neighbouring triangles meet at the shared
    /// edge, so they form the polylines of the contour.
    pub segments: Vec<[Point2; 2]>,
}

impl NodalField {
    /// Field of the per-vertex `values` (unit of `quantity`, a potential; the axisymmetric
    /// flux Φ = 2π·r·A_φ counts as one, its contours are flux lines) on `mesh`;
    /// `refinement_levels` as in [`FieldMap::new`].
    ///
    /// Errors ([`Error::InvalidParameter`]): a quantity that is not a potential, `values` not
    /// one finite value per vertex, an empty mesh, more than `u32::MAX` vertices.
    pub fn new(
        mesh: &Mesh,
        quantity: FieldQuantity,
        values: Vec<f64>,
        refinement_levels: u32,
    ) -> Result<Self> {
        if !matches!(
            quantity,
            FieldQuantity::VectorPotential
                | FieldQuantity::Potential
                | FieldQuantity::Temperature
                | FieldQuantity::MagneticFlux
        ) {
            return Err(Error::InvalidParameter(format!(
                "nodal fields are potentials (VectorPotential, Potential, Temperature or \
                 MagneticFlux), got {quantity:?}"
            )));
        }
        if mesh.triangles.is_empty() || u32::try_from(mesh.vertices.len()).is_err() {
            return Err(Error::InvalidParameter(
                "nodal field needs a non-empty mesh with at most u32::MAX vertices".into(),
            ));
        }
        if values.len() != mesh.vertices.len() {
            return Err(Error::InvalidParameter(format!(
                "nodal field has {} values, the mesh {} vertices",
                values.len(),
                mesh.vertices.len()
            )));
        }
        Self::from_parts(
            mesh.vertices.clone(),
            mesh.triangles.iter().map(|t| t.map(|i| i as u32)).collect(),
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
        if let Some((v, x)) = values.iter().enumerate().find(|(_, x)| !x.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "nodal value of vertex {v} is not finite: {x}"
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

    /// The field on the coarse mesh of [`FieldMap::decimate`] with the same cap (at most
    /// `max_triangles` triangles); the coarse vertices are fine vertices and keep their
    /// values.
    ///
    /// Errors: as [`FieldMap::decimate`].
    pub fn decimate(&self, max_triangles: usize) -> Result<NodalField> {
        if max_triangles == 0 {
            return Err(Error::InvalidParameter(
                "max_triangles must be at least 1".into(),
            ));
        }
        if self.triangles.len() <= max_triangles {
            return Ok(self.clone());
        }
        let c = coarsen(
            &self.nodes,
            &self.triangles,
            &self.region_of_triangle,
            self.refinement_levels,
            max_triangles,
        )?;
        let values = c.vertex_source.iter().map(|&v| self.values[v]).collect();
        Self::from_parts(
            c.nodes,
            c.triangles,
            values,
            self.quantity,
            c.regions,
            c.levels,
        )
    }

    /// `n` contour levels evenly spaced strictly inside [min, max]:
    /// min + (max − min)·k/(n + 1), k = 1 … n (unit of the values; empty for n = 0 or a
    /// constant field).
    pub fn iso_levels(&self, n: usize) -> Vec<f64> {
        if self.max.partial_cmp(&self.min) != Some(std::cmp::Ordering::Greater) {
            return Vec::new();
        }
        (1..=n)
            .map(|k| self.min + (self.max - self.min) * k as f64 / (n as f64 + 1.0))
            .collect()
    }

    /// Contours of the P1 field at the given `levels` (unit of the values): on every triangle
    /// the exact zero set of the linear interpolant minus the level, a straight segment
    /// between the two edge crossings (a vertex equal to the level counts as above it, so
    /// every triangle has 0 or 2 crossings). For [`FieldQuantity::VectorPotential`] the
    /// contours are the flux lines (B is tangential to A_z = const), equally spaced levels
    /// carry equal flux per unit length between them.
    ///
    /// Errors ([`Error::InvalidParameter`]): a non-finite level.
    pub fn iso_lines(&self, levels: &[f64]) -> Result<Vec<IsoLine>> {
        if let Some(l) = levels.iter().find(|l| !l.is_finite()) {
            return Err(Error::InvalidParameter(format!(
                "contour level must be finite, got {l}"
            )));
        }
        Ok(levels
            .iter()
            .map(|&level| {
                let mut segments = Vec::new();
                for tri in &self.triangles {
                    let v = tri.map(|i| self.values[i as usize]);
                    let p = tri.map(|i| self.nodes[i as usize]);
                    let mut cut = [Point2::new(0.0, 0.0); 2];
                    let mut n = 0;
                    for i in 0..3 {
                        let j = (i + 1) % 3;
                        if (v[i] >= level) != (v[j] >= level) && n < 2 {
                            let s = (level - v[i]) / (v[j] - v[i]);
                            cut[n] = Point2::new(
                                p[i].x + s * (p[j].x - p[i].x),
                                p[i].y + s * (p[j].y - p[i].y),
                            );
                            n += 1;
                        }
                    }
                    if n == 2 {
                        segments.push(cut);
                    }
                }
                IsoLine { level, segments }
            })
            .collect())
    }
}

/// A per-triangle field map and the nodal potential of the same solve on the same mesh
/// (both decimated with the same cap), as the templates' `field_map_observed` return them.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldMaps {
    /// The requested per-triangle quantity.
    pub map: FieldMap,
    /// The nodal potential of the solve (A_z in Wb/m or φ in V); for eddy currents the
    /// instantaneous Re(Â)·I at ωt = 0 in Wb/m.
    pub nodal: NodalField,
}

impl FieldMaps {
    /// Both maps decimated with the cap `max_triangles` (see [`FieldMap::decimate`]); `None`
    /// keeps them.
    ///
    /// Errors: as [`FieldMap::decimate`].
    pub fn decimated(self, max_triangles: Option<usize>) -> Result<Self> {
        match max_triangles {
            Some(n) => Ok(Self {
                map: self.map.decimate(n)?,
                nodal: self.nodal.decimate(n)?,
            }),
            None => Ok(self),
        }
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
        // No level left (the fine map taken as a base mesh): its edges are collapsed, the
        // cap holds and the loss is kept; a cap below the minimum is an error.
        let flat = FieldMap {
            refinement_levels: 0,
            ..map.clone()
        };
        assert!(flat.triangles.len() > 2 * MIN_DECIMATE_TRIANGLES);
        assert!(flat.decimate(MIN_DECIMATE_TRIANGLES - 1).is_err());
        for cap in [flat.triangles.len() / 2, MIN_DECIMATE_TRIANGLES] {
            let c = flat.decimate(cap).unwrap();
            assert!(c.triangles.len() <= cap, "cap {cap}: {}", c.triangles.len());
            assert_eq!(c.refinement_levels, 0);
            assert!((c.integral() / map.integral() - 1.0).abs() < 1e-12);
            assert!((0..c.triangles.len()).all(|t| c.triangle_area(t) > 0.0));
            // Straight region borders keep the area of both unit squares.
            for r in [RegionId(0), RegionId(1)] {
                let area: f64 = (0..c.triangles.len())
                    .filter(|&t| c.region_of_triangle[t] == r)
                    .map(|t| c.triangle_area(t))
                    .sum();
                assert!(
                    (area - 1.0).abs() < 1e-12,
                    "cap {cap}: region {r:?} area {area}"
                );
            }
        }
        assert_eq!(coarse.decimate(coarse.triangles.len()).unwrap(), coarse);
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
