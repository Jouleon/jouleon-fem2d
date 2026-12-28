//! Free geometry input: a serializable model description ([`CustomModel`], JSON through serde)
//! that is converted into a [`Geometry`], a [`Mesh`] and the problem structs of the field
//! formulations (F2 [`crate::magnetostatics`], axisymmetric F2 [`crate::axisymmetric`],
//! F3 [`crate::eddy`], F4 [`crate::electrostatics`]).
//!
//! **Model.** All lengths are in m. A model has named materials and named shapes (rectangle,
//! circle, polygon). Shapes may be nested but must not partly overlap:
//!
//! - A shape that lies inside another shape becomes a hole of the *smallest* shape that
//!   contains it; the hole is filled by the inner shape's own region (an inclusion). Shapes may
//!   touch (shared edges or vertices), also the inside of their container.
//! - Two shapes whose boundaries cross (partial overlap) are an error that names both shapes;
//!   so are two shapes with the same outline.
//! - A shape without a material is a void: it is a hole of its container and is not meshed
//!   (shapes inside a void are meshed again).
//!
//! **Outer boundary.** [`OuterBoundary::OutermostShape`] (default): exactly one top-level shape
//! must contain all others, its outline is the domain boundary. [`OuterBoundary::AirBox`]: a
//! square box around the bounding box of all shapes (side = `factor` × the larger bounding-box
//! side, same centre; axisymmetric: from the axis r = 0 outwards) is added as the outermost
//! shape.
//!
//! **Boundary conditions** are named and select either a shape (the domain-boundary edges of
//! its region, see [`Mesh::region_boundary_vertices`]) or a straight segment of the domain
//! boundary. Every boundary edge without a condition is natural (Neumann).
//!
//! **Conductors** (F2, F3): solid (one turn, eddy currents in F3) or stranded windings (N turns
//! spread uniformly, F2 only), each with a direction. Conductors with the same `coil` name are
//! in series and form one coil (one row of the inductance matrix, one F3 loop).
//!
//! **Electrodes** (F4): perfect conductors on a fixed potential; ground electrodes are the
//! 0 V reference, the others are the conductors of the capacitance matrix in their order.
//!
//! **Material defaults** (a property the model does not give): σ = 0 S/m (insulator),
//! μ_r = 1 (non-magnetic), ε_r = 1 (vacuum), q = 0 W/m³ (no heat source). The thermal
//! conductivity λ has no default: [`MaterialProperty::Lambda`] is an error for a meshed
//! material without it.
//!
//! **Non-linear magnetic materials** (V20-FEM-01): an optional `bh_curve`, a list of points
//! `[H in A/m, B in T]` (both strictly increasing, see [`BhCurve`]), e.g.
//! `"bh_curve": [[0, 0], [100, 1.0], [1000, 1.5]]`. Models without it read and write as
//! before (layout version unchanged). The curve is used by the non-linear F2
//! ([`BuiltModel::nonlinear_magnetostatic_problem`]) and F5
//! ([`CustomTransient::bh`] with [`crate::transient::FieldCircuitDevice::new_nonlinear`]);
//! the linear formulations (F2, F3) use μ_r.
//!
//! **Mesh.** Circles are regular polygons with [`MeshSettings::fineness`] × 256 segments
//! (at least 32) unless a shape gives `segments`; the maximum element edge length is
//! `max_element_size` or, by default, min(diameter/20, t_min/8)/fineness with the thickness
//! t = 2·area/perimeter of the thinnest region (one global size, as in the templates; a very
//! thin region in a large model needs an explicit `max_element_size`). After meshing, the
//! Steiner points on circle chords are moved onto the true circles and `refinements` uniform
//! refinements keep new boundary vertices on the circles (as in the templates,
//! [`crate::templates::refine_uniform_on_circles`]).
//!
//! The JSON layout (version [`CUSTOM_MODEL_VERSION`]) is documented by the serde attributes of
//! the types in this module; an example is in the tests (`coax_json`).

use jouleon_core::{Error, Result};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::axisymmetric::{axisymmetric_flux_function, AxisymmetricProblem};
use crate::bh::BhCurve;
use crate::eddy::{solve_eddy_current, DirichletBoundary, EddyConductor, EddyCurrentProblem};
use crate::electrostatics::ElectrostaticProblem;
use crate::geometry::{
    distance_to_segment, Geometry, MaterialId, ModelKind, Point2, Polygon, Region, RegionId,
};
use crate::magnetostatics::{vector_potential, Coil, CoilPart, MagnetostaticProblem};
use crate::mesh::{mesh_geometry, Mesh, MeshOptions};
use crate::nonlinear::{
    solve_nonlinear, solve_nonlinear_axisymmetric, AxisymmetricNonlinearProblem, NewtonOptions,
    NonlinearMagnetostaticProblem,
};
use crate::stray::StrayField;
use crate::templates::{circle_segments, refine_uniform_on_circles, MAX_STEINER_POINTS};
use crate::thermal::{
    BoundarySelection as ThermalSelection, ConductorMaterial, ThermalBoundary, ThermalCondition,
    ThermalProblem,
};
use crate::transient::{AxiFieldProblem, TransientProblem, Winding};

/// Version of the JSON layout of [`CustomModel`] that this crate reads and writes.
pub const CUSTOM_MODEL_VERSION: u32 = 1;

/// A free 2D model description (serde, JSON). Convert it with [`CustomModel::build`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomModel {
    /// Layout version; must equal [`CUSTOM_MODEL_VERSION`].
    pub version: u32,
    /// Planar (with depth) or axisymmetric.
    pub model_kind: CustomModelKind,
    /// Named materials; names are unique.
    pub materials: Vec<CustomMaterial>,
    /// Named shapes (lengths in m); names are unique.
    pub shapes: Vec<Shape>,
    /// Domain boundary: the outermost shape (default) or an automatic air box.
    #[serde(default)]
    pub outer_boundary: OuterBoundary,
    /// Named boundary conditions; boundary edges without one are natural (Neumann).
    #[serde(default)]
    pub boundary_conditions: Vec<BoundaryCondition>,
    /// Current-carrying conductors for F2/F3.
    #[serde(default)]
    pub conductors: Vec<Conductor>,
    /// Electrodes for F4.
    #[serde(default)]
    pub electrodes: Vec<Electrode>,
    /// Mesh settings.
    #[serde(default)]
    pub mesh: MeshSettings,
}

/// How the 2D model maps to 3D (JSON: `{"kind": "planar", "length_z": 1.0}` or
/// `{"kind": "axisymmetric"}`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CustomModelKind {
    /// Planar model with depth `length_z` in m (finite, > 0); x, y in m.
    Planar {
        /// Model depth along z, m (finite, > 0).
        length_z: f64,
    },
    /// Axisymmetric model: x = r ≥ 0 in m, y = z in m.
    Axisymmetric,
}

/// A named material. A property left out takes the default of the module docs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CustomMaterial {
    /// Unique name.
    pub name: String,
    /// Electrical conductivity σ in S/m (finite, ≥ 0). Default 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma: Option<f64>,
    /// Relative permeability μ_r (dimensionless, finite, > 0). Default 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mu_r: Option<f64>,
    /// Relative permittivity ε_r (dimensionless, finite, > 0). Default 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eps_r: Option<f64>,
    /// Thermal conductivity λ in W/(m·K) (finite, > 0). No default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda: Option<f64>,
    /// Volumetric heat source q in W/m³ (finite). Default 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q: Option<f64>,
    /// Temperature coefficient α of the resistivity at 20 °C in 1/K (finite), for
    /// σ(T) = σ/(1 + α·(T − 20 °C)) in the electro-thermal solve
    /// ([`BuiltModel::conductor_materials`]); e.g. 3.93e-3 for copper. Default: the caller's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f64>,
    /// B-H curve of a non-linear magnetic material, JSON `[[H in A/m, B in T], …]`
    /// (module docs). Default: none (linear with μ_r).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bh_curve: Option<BhCurve>,
    /// Volumetric heat capacity ρ·c in J/(m³·K) (finite, > 0), for transient heat conduction
    /// ([`BuiltModel::rho_c_table`]); e.g. copper 3.45e6. No default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rho_c: Option<f64>,
}

/// A named shape with an optional material (`None`: void, not meshed).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Shape {
    /// Unique name (also used by boundary conditions, conductors and electrodes).
    pub name: String,
    /// Material name; `None` (JSON: left out or `null`) makes the shape a void.
    #[serde(default)]
    pub material: Option<String>,
    /// The outline (JSON: the fields of the variant next to `name`, with `"type"`).
    #[serde(flatten)]
    pub geometry: ShapeGeometry,
}

/// Outline of a [`Shape`]; coordinates in m (axisymmetric: x = r, y = z).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ShapeGeometry {
    /// Axis-aligned rectangle with corners (x0, y0) and (x1, y1), m; any corner order.
    Rectangle {
        /// First corner x, m.
        x0: f64,
        /// First corner y, m.
        y0: f64,
        /// Opposite corner x, m.
        x1: f64,
        /// Opposite corner y, m.
        y1: f64,
    },
    /// Circle (regular polygon inscribed in it, first vertex at angle 0).
    Circle {
        /// Centre [x, y] in m.
        center: [f64; 2],
        /// Radius in m (finite, > 0).
        radius: f64,
        /// Number of polygon segments (≥ 3); default from [`MeshSettings::fineness`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        segments: Option<usize>,
    },
    /// Simple polygon, vertices [x, y] in m without a repeated closing vertex.
    Polygon {
        /// Vertices in m (at least 3).
        vertices: Vec<[f64; 2]>,
    },
}

/// Domain boundary (JSON: `{"kind": "outermost_shape"}` or
/// `{"kind": "air_box", "name": "air", "material": "air", "factor": 3.0}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OuterBoundary {
    /// Exactly one top-level shape contains all other shapes; its outline is the boundary.
    #[default]
    OutermostShape,
    /// Automatic box around all shapes, added as the outermost shape `name`.
    AirBox {
        /// Shape name of the box (unique among the shapes).
        name: String,
        /// Material name of the box.
        material: String,
        /// Box side / larger side of the bounding box of all shapes (dimensionless, finite,
        /// > 1). Axisymmetric: the box spans r = 0 … centre + factor·side/2.
        factor: f64,
    },
}

/// A named boundary condition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundaryCondition {
    /// Unique name.
    pub name: String,
    /// Where it applies.
    pub on: BoundarySelection,
    /// What it imposes.
    pub condition: BoundaryKind,
}

/// Selection of boundary edges (JSON: `{"shape": "air"}` or
/// `{"segment": {"from": [x, y], "to": [x, y]}}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundarySelection {
    /// The domain-boundary edges of the shape's region (its outer edges on the domain
    /// boundary and the edges of void holes in it).
    Shape(String),
    /// The domain-boundary vertices on the straight segment from `from` to `to` (m), within
    /// 1e-9 of the segment length.
    Segment {
        /// Start point [x, y] in m.
        from: [f64; 2],
        /// End point [x, y] in m.
        to: [f64; 2],
    },
}

/// Type of a boundary condition (JSON: `{"type": "dirichlet", "value": 0.0}`,
/// `{"type": "neumann"}`, `{"type": "convection", "h": 10.0, "t_amb": 25.0}` or
/// `{"type": "fixed_temperature", "t": 40.0}`).
///
/// `convection` and `fixed_temperature` are heat-conduction (F6) conditions: the magnetic and
/// electrostatic formulations ignore them (natural boundary there), so one model can carry the
/// A = 0 wall of F3 and the thermal boundaries of F6 (see [`BuiltModel::thermal`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BoundaryKind {
    /// Fixed potential. The unit is that of the formulation's unknown: A_z in Wb/m (F2, F3,
    /// only 0 is supported: flux wall), temperature in °C (F6, only in a model without
    /// `convection` and `fixed_temperature` conditions). Finite.
    Dirichlet {
        /// Fixed value (unit of the formulation's unknown, see above).
        value: f64,
    },
    /// Natural boundary (zero normal flux); the same as no condition.
    Neumann,
    /// Convection (Robin, F6 only): −λ·∂T/∂n = h·(T − T_amb).
    Convection {
        /// Heat transfer coefficient h in W/(m²·K) (finite, > 0).
        h: f64,
        /// Ambient (fluid) temperature T_amb in °C (finite, above −273.15 °C).
        t_amb: f64,
    },
    /// Fixed temperature (F6 only), e.g. a heat sink.
    FixedTemperature {
        /// Temperature in °C (finite, above −273.15 °C).
        t: f64,
    },
}

/// Current direction of a conductor (JSON: `"positive"` or `"negative"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    /// +z (planar) or +φ (axisymmetric).
    Positive,
    /// −z (planar) or −φ (axisymmetric), e.g. a return conductor.
    Negative,
}

/// Kind of a conductor (JSON next to the other fields: `"kind": "solid"` or
/// `"kind": "stranded", "turns": 20`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ConductorKind {
    /// Solid conductor: one turn; eddy currents in F3.
    Solid,
    /// Stranded winding: `turns` turns spread uniformly over the shapes (fill factor 1, no eddy
    /// currents). F2 only.
    Stranded {
        /// Number of turns (finite, > 0; may be non-integer).
        turns: f64,
    },
}

/// A conductor (one series part of a coil).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Conductor {
    /// Unique name.
    pub name: String,
    /// Coil name; conductors with the same coil are in series. Default: the conductor's name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coil: Option<String>,
    /// Shapes whose regions form the conductor cross-section (each with a material).
    pub shapes: Vec<String>,
    /// Current direction.
    pub direction: Direction,
    /// Solid or stranded.
    #[serde(flatten)]
    pub kind: ConductorKind,
}

/// An electrode for F4: a perfect conductor on a fixed potential.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Electrode {
    /// Unique name.
    pub name: String,
    /// Shapes whose regions form the electrode (each with a material).
    pub shapes: Vec<String>,
    /// Potential in V (finite) used for a potential solve; default 0. Ground electrodes are at
    /// 0 V whatever this says.
    #[serde(default)]
    pub voltage: f64,
    /// `true`: part of the 0 V reference (at least one ground electrode is required for F4).
    #[serde(default)]
    pub ground: bool,
}

/// Mesh settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeshSettings {
    /// Fineness (dimensionless, in (0, 16]): scales the circle segments (256·fineness, at
    /// least 32) and divides the default element size. Default 1.
    #[serde(default = "default_fineness")]
    pub fineness: f64,
    /// Maximum element edge length in m (finite, > 0); default min(diameter/20,
    /// t_min/8)/fineness, t_min = smallest 2·area/perimeter of a region.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_element_size: Option<f64>,
    /// Minimum triangle angle in degrees, (0, 30]. Default 25.
    #[serde(default = "default_min_angle")]
    pub min_angle_deg: f64,
    /// Uniform refinements after meshing (each halves h; at most 6). Default 0.
    #[serde(default)]
    pub refinements: u32,
}

fn default_fineness() -> f64 {
    1.0
}

fn default_min_angle() -> f64 {
    25.0
}

impl Default for MeshSettings {
    fn default() -> Self {
        Self {
            fineness: default_fineness(),
            max_element_size: None,
            min_angle_deg: default_min_angle(),
            refinements: 0,
        }
    }
}

/// A material property for [`BuiltModel::material_table`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialProperty {
    /// σ in S/m (default 0).
    Sigma,
    /// μ_r, dimensionless (default 1).
    MuR,
    /// ε_r, dimensionless (default 1).
    EpsR,
    /// λ in W/(m·K) (no default).
    Lambda,
    /// q in W/m³ (default 0).
    HeatSource,
}

/// A [`CustomModel`] converted to geometry and mesh, with the tables and problem structs of
/// the formulations. Region ids are the shape indices (the air box, if any, is the last
/// shape); material ids are the material indices.
#[derive(Debug, Clone, PartialEq)]
pub struct BuiltModel {
    model: CustomModel,
    geometry: Geometry,
    mesh: Mesh,
    circles: Vec<(Point2, f64)>,
    /// (shape name, region id or `None` for a void), in shape order (air box last).
    shapes: Vec<(String, Option<RegionId>)>,
    coil_names: Vec<String>,
    coils: Vec<Coil>,
    eddy_conductors: Vec<Option<Vec<EddyConductor>>>,
    conductor_electrodes: Vec<Vec<RegionId>>,
    ground: Vec<RegionId>,
    voltages: Vec<f64>,
    mu_r: Vec<(MaterialId, f64)>,
    bh: Vec<(MaterialId, BhCurve)>,
    sigma: Vec<(MaterialId, f64)>,
    eps_r: Vec<(MaterialId, f64)>,
    dirichlet_regions: std::result::Result<Vec<RegionId>, Error>,
    dirichlet_boundary: std::result::Result<DirichletBoundary, Error>,
}

fn invalid<T>(msg: String) -> Result<T> {
    Err(Error::InvalidParameter(msg))
}

fn pt(p: [f64; 2]) -> Point2 {
    Point2::new(p[0], p[1])
}

fn check_finite(v: f64, what: &str) -> Result<()> {
    if v.is_finite() {
        Ok(())
    } else {
        invalid(format!("{what} must be finite, got {v}"))
    }
}

/// Checks a temperature in °C: finite and above absolute zero (−273.15 °C).
fn check_temperature(t: f64, what: &str) -> Result<()> {
    if t.is_finite() && t > -273.15 {
        Ok(())
    } else {
        invalid(format!(
            "{what} must be finite and above -273.15 °C, got {t}"
        ))
    }
}

/// Largest number of uniform refinements of [`MeshSettings::refinements`].
const MAX_REFINEMENTS: u32 = 6;

impl CustomModel {
    /// Converts the description into geometry and mesh and prepares the problem data.
    ///
    /// Errors ([`Error::InvalidParameter`], each naming the offending item): wrong version,
    /// length_z not finite and > 0, duplicate or empty names, a material value out of range,
    /// an unknown material, a zero-size or invalid shape, two shapes that partly overlap or
    /// coincide, no single outermost shape (missing boundary), an invalid air box, a boundary
    /// condition, conductor or electrode that names an unknown shape or a void, a shape in two
    /// conductors or two electrodes, invalid mesh settings; meshing errors of
    /// [`mesh_geometry`] and [`refine_uniform_on_circles`].
    pub fn build(&self) -> Result<BuiltModel> {
        if self.version != CUSTOM_MODEL_VERSION {
            return invalid(format!(
                "custom model version {} is not supported (expected {CUSTOM_MODEL_VERSION})",
                self.version
            ));
        }
        let kind = match self.model_kind {
            CustomModelKind::Planar { length_z } => {
                if !(length_z > 0.0 && length_z.is_finite()) {
                    return invalid(format!("length_z must be finite and > 0 m, got {length_z}"));
                }
                ModelKind::Planar { length_z }
            }
            CustomModelKind::Axisymmetric => ModelKind::Axisymmetric,
        };
        self.check_materials()?;
        let settings = &self.mesh;
        let n_circle = circle_segments(settings.fineness)?;
        if settings.refinements > MAX_REFINEMENTS {
            return invalid(format!(
                "mesh refinements must be at most {MAX_REFINEMENTS}, got {}",
                settings.refinements
            ));
        }

        // Shapes (plus the air box) as polygons with material ids.
        let mut names: Vec<String> = Vec::with_capacity(self.shapes.len() + 1);
        let mut polys: Vec<Polygon> = Vec::with_capacity(self.shapes.len() + 1);
        let mut mats: Vec<Option<MaterialId>> = Vec::with_capacity(self.shapes.len() + 1);
        let mut circles = Vec::new();
        for s in &self.shapes {
            if s.name.trim().is_empty() {
                return invalid("a shape has an empty name".into());
            }
            if names.contains(&s.name) {
                return invalid(format!("duplicate shape name '{}'", s.name));
            }
            let mat = match &s.material {
                Some(m) => Some(self.material_id(m).map_err(|_| {
                    Error::InvalidParameter(format!("shape '{}': unknown material '{m}'", s.name))
                })?),
                None => None,
            };
            let (poly, circle) = shape_polygon(s, n_circle)?;
            if let Some(c) = circle {
                circles.push(c);
            }
            names.push(s.name.clone());
            polys.push(poly);
            mats.push(mat);
        }
        if polys.is_empty() {
            return invalid("custom model has no shapes".into());
        }
        if let OuterBoundary::AirBox {
            name,
            material,
            factor,
        } = &self.outer_boundary
        {
            if !(*factor > 1.0 && factor.is_finite()) {
                return invalid(format!(
                    "air box factor must be finite and > 1, got {factor}"
                ));
            }
            if name.trim().is_empty() || names.contains(name) {
                return invalid(format!(
                    "air box name '{name}' is empty or already used by a shape"
                ));
            }
            let mat = self.material_id(material).map_err(|_| {
                Error::InvalidParameter(format!("air box '{name}': unknown material '{material}'"))
            })?;
            polys.push(air_box(&polys, *factor, kind)?);
            names.push(name.clone());
            mats.push(Some(mat));
        }

        let parent = nesting(&names, &polys)?;
        let roots: Vec<usize> = (0..polys.len()).filter(|&i| parent[i].is_none()).collect();
        if roots.len() != 1 {
            let list: Vec<&str> = roots.iter().map(|&i| names[i].as_str()).collect();
            return invalid(format!(
                "missing outer boundary: {} top-level shapes ({}); one shape must contain all \
                 others, or use an air box",
                roots.len(),
                list.join(", ")
            ));
        }
        if mats[roots[0]].is_none() {
            return invalid(format!(
                "the outermost shape '{}' has no material",
                names[roots[0]]
            ));
        }

        let mut regions = Vec::new();
        let mut shapes = Vec::with_capacity(polys.len());
        for i in 0..polys.len() {
            let id = mats[i].map(|m| {
                let id = RegionId(i as u32);
                let mut region = Region::new(id, m, polys[i].clone());
                for (j, p) in parent.iter().enumerate() {
                    if *p == Some(i) {
                        region.holes.push(polys[j].clone());
                    }
                }
                regions.push(region);
                id
            });
            shapes.push((names[i].clone(), id));
        }
        let geometry = Geometry::new(kind, regions)?;

        let h = match settings.max_element_size {
            Some(h) if h > 0.0 && h.is_finite() => h,
            Some(h) => {
                return invalid(format!(
                    "max_element_size must be finite and > 0 m, got {h}"
                ))
            }
            None => default_element_size(&geometry) / settings.fineness,
        };
        let options = MeshOptions {
            min_angle_deg: settings.min_angle_deg,
            max_area: Some(3f64.sqrt() / 4.0 * h * h),
            max_steiner_points: MAX_STEINER_POINTS,
        };
        let mesh = mesh_geometry(&geometry, &options)?;
        let mesh = refine_uniform_on_circles(&mesh, &circles, settings.refinements)?;

        let mut built = BuiltModel {
            model: self.clone(),
            geometry,
            mesh,
            circles,
            shapes,
            coil_names: Vec::new(),
            coils: Vec::new(),
            eddy_conductors: Vec::new(),
            conductor_electrodes: Vec::new(),
            ground: Vec::new(),
            voltages: Vec::new(),
            mu_r: Vec::new(),
            bh: Vec::new(),
            sigma: Vec::new(),
            eps_r: Vec::new(),
            dirichlet_regions: Ok(Vec::new()),
            dirichlet_boundary: Ok(DirichletBoundary::Regions(Vec::new())),
        };
        built.mu_r = built.material_table(MaterialProperty::MuR)?;
        built.bh = built
            .mu_r
            .iter()
            .filter_map(|&(id, _)| {
                let m = &built.model.materials[id.0 as usize];
                m.bh_curve.clone().map(|c| (id, c))
            })
            .collect();
        built.sigma = built.material_table(MaterialProperty::Sigma)?;
        built.eps_r = built.material_table(MaterialProperty::EpsR)?;
        built.prepare_boundaries()?;
        built.prepare_conductors()?;
        built.prepare_electrodes()?;
        Ok(built)
    }

    /// Material id (index) of the material `name`.
    ///
    /// Errors ([`Error::InvalidParameter`]): no material with this name.
    pub fn material_id(&self, name: &str) -> Result<MaterialId> {
        self.materials
            .iter()
            .position(|m| m.name == name)
            .map(|i| MaterialId(i as u32))
            .ok_or_else(|| Error::InvalidParameter(format!("unknown material '{name}'")))
    }

    fn check_materials(&self) -> Result<()> {
        for (i, m) in self.materials.iter().enumerate() {
            if m.name.trim().is_empty() {
                return invalid(format!("material {i} has an empty name"));
            }
            if self.materials[..i].iter().any(|o| o.name == m.name) {
                return invalid(format!("duplicate material name '{}'", m.name));
            }
            let bad = |what: &str, v: f64, rule: &str| {
                invalid::<()>(format!(
                    "material '{}': {what} must be {rule}, got {v}",
                    m.name
                ))
            };
            if let Some(v) = m.sigma {
                if !(v >= 0.0 && v.is_finite()) {
                    return bad("sigma (S/m)", v, "finite and ≥ 0");
                }
            }
            for (what, v) in [
                ("mu_r", m.mu_r),
                ("eps_r", m.eps_r),
                ("lambda (W/(m·K))", m.lambda),
                ("rho_c (J/(m³·K))", m.rho_c),
            ] {
                if let Some(v) = v {
                    if !(v > 0.0 && v.is_finite()) {
                        return bad(what, v, "finite and > 0");
                    }
                }
            }
            if let Some(v) = m.q {
                if !v.is_finite() {
                    return bad("q (W/m³)", v, "finite");
                }
            }
            if let Some(v) = m.alpha {
                if !v.is_finite() {
                    return bad("alpha (1/K)", v, "finite");
                }
            }
        }
        Ok(())
    }
}

/// Polygon of a shape and, for a circle, its (centre, radius) in m.
fn shape_polygon(s: &Shape, n_circle: usize) -> Result<(Polygon, Option<(Point2, f64)>)> {
    let named = |e: Error| match e {
        Error::InvalidParameter(m) => Error::InvalidParameter(format!("shape '{}': {m}", s.name)),
        other => other,
    };
    match &s.geometry {
        ShapeGeometry::Rectangle { x0, y0, x1, y1 } => {
            for v in [x0, y0, x1, y1] {
                check_finite(*v, "rectangle corner (m)").map_err(named)?;
            }
            if x0 == x1 || y0 == y1 {
                return invalid(format!(
                    "shape '{}': rectangle has zero size ({} m × {} m)",
                    s.name,
                    (x1 - x0).abs(),
                    (y1 - y0).abs()
                ));
            }
            Ok((Polygon::rectangle(*x0, *y0, *x1, *y1).map_err(named)?, None))
        }
        ShapeGeometry::Circle {
            center,
            radius,
            segments,
        } => {
            check_finite(center[0], "circle centre x (m)").map_err(named)?;
            check_finite(center[1], "circle centre y (m)").map_err(named)?;
            if !(*radius > 0.0 && radius.is_finite()) {
                return invalid(format!(
                    "shape '{}': circle radius must be finite and > 0 m (zero size), got {radius}",
                    s.name
                ));
            }
            let n = segments.unwrap_or(n_circle);
            if !(3..=100_000).contains(&n) {
                return invalid(format!(
                    "shape '{}': circle segments must be in 3..=100000, got {n}",
                    s.name
                ));
            }
            let c = pt(*center);
            Ok((
                Polygon::circle(c, *radius, n).map_err(named)?,
                Some((c, *radius)),
            ))
        }
        ShapeGeometry::Polygon { vertices } => {
            let pts: Vec<Point2> = vertices.iter().map(|&p| pt(p)).collect();
            let poly = Polygon::new(pts).map_err(|e| match e {
                Error::InvalidParameter(m) if m.contains("zero area") => Error::InvalidParameter(
                    format!("shape '{}': polygon has zero size (zero area)", s.name),
                ),
                other => named(other),
            })?;
            check_simple(&poly).map_err(named)?;
            Ok((poly, None))
        }
    }
}

/// Checks that no two non-adjacent edges of a polygon intersect (simple polygon).
fn check_simple(p: &Polygon) -> Result<()> {
    let v = p.vertices();
    let n = v.len();
    let tol = 1e-12 * diameter_of(std::slice::from_ref(p));
    for i in 0..n {
        for j in i + 1..n {
            if j == i + 1 || (i == 0 && j == n - 1) {
                continue;
            }
            let (a, b) = (v[i], v[(i + 1) % n]);
            let (c, d) = (v[j], v[(j + 1) % n]);
            if segments_touch(a, b, c, d, tol) {
                return invalid(format!(
                    "polygon edges {i} and {j} intersect (not a simple polygon)"
                ));
            }
        }
    }
    Ok(())
}

fn cross(o: Point2, a: Point2, b: Point2) -> f64 {
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
}

/// Whether the closed segments a–b and c–d have a common point (within `tol`, m).
fn segments_touch(a: Point2, b: Point2, c: Point2, d: Point2, tol: f64) -> bool {
    let d1 = cross(c, d, a);
    let d2 = cross(c, d, b);
    let d3 = cross(a, b, c);
    let d4 = cross(a, b, d);
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    distance_to_segment(a, c, d) <= tol
        || distance_to_segment(b, c, d) <= tol
        || distance_to_segment(c, a, b) <= tol
        || distance_to_segment(d, a, b) <= tol
}

/// Diagonal of the bounding box of all polygons, m.
fn diameter_of(polys: &[Polygon]) -> f64 {
    let (lo, hi) = bbox_of(polys);
    (hi.x - lo.x).hypot(hi.y - lo.y)
}

fn bbox_of(polys: &[Polygon]) -> (Point2, Point2) {
    let mut lo = Point2::new(f64::INFINITY, f64::INFINITY);
    let mut hi = Point2::new(f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in polys {
        let (a, b) = p.bounding_box();
        lo = Point2::new(lo.x.min(a.x), lo.y.min(a.y));
        hi = Point2::new(hi.x.max(b.x), hi.y.max(b.y));
    }
    (lo, hi)
}

/// Default maximum element edge length at fineness 1, m: the smaller of diameter/20 and
/// t_min/8, with the thickness t = 2·S/P of every region (area S, perimeter P of all its
/// rings; t = r for a disk, r_out − r_in for an annulus, about the smaller side for a thin
/// rectangle). So the thinnest region gets at least about 8 elements across, as the templates
/// do for their gaps and shells.
fn default_element_size(geometry: &Geometry) -> f64 {
    let t_min = geometry
        .regions
        .iter()
        .map(|r| {
            let perimeter: f64 = r
                .rings()
                .flat_map(|p| p.edges())
                .map(|(a, b)| (b.x - a.x).hypot(b.y - a.y))
                .sum();
            2.0 * r.area() / perimeter
        })
        .fold(f64::INFINITY, f64::min);
    (geometry.diameter() / 20.0).min(t_min / 8.0)
}

/// Square air box around all polygons (see [`OuterBoundary::AirBox`]).
fn air_box(polys: &[Polygon], factor: f64, kind: ModelKind) -> Result<Polygon> {
    let (lo, hi) = bbox_of(polys);
    let half = 0.5 * factor * (hi.x - lo.x).max(hi.y - lo.y);
    let (cx, cy) = (0.5 * (lo.x + hi.x), 0.5 * (lo.y + hi.y));
    let x0 = match kind {
        ModelKind::Axisymmetric => 0.0,
        ModelKind::Planar { .. } => cx - half,
    };
    Polygon::rectangle(x0, cy - half, cx + half, cy + half)
}

/// Where the boundary of one polygon lies relative to another.
#[derive(Debug, Clone, Copy, Default)]
struct Relation {
    /// Some boundary piece lies strictly inside.
    inside: bool,
    /// Some boundary piece lies strictly outside.
    outside: bool,
}

/// Splits every edge of `b` at its intersections with the boundary of `a` and classifies the
/// midpoint of every piece as inside, outside or on the boundary of `a` (within `tol`, m).
fn relation(b: &Polygon, a: &Polygon, tol: f64) -> Relation {
    let mut rel = Relation::default();
    let av = a.vertices();
    for (p, q) in b.edges() {
        let len = (q.x - p.x).hypot(q.y - p.y);
        let (dx, dy) = (q.x - p.x, q.y - p.y);
        let mut ts = vec![0.0, 1.0];
        for (c, d) in a.edges() {
            let (ex, ey) = (d.x - c.x, d.y - c.y);
            let denom = dx * ey - dy * ex;
            if denom.abs() > 1e-14 * len * (ex.hypot(ey)) {
                let t = ((c.x - p.x) * ey - (c.y - p.y) * ex) / denom;
                let u = ((c.x - p.x) * dy - (c.y - p.y) * dx) / denom;
                if t > 0.0 && t < 1.0 && (-1e-12..=1.0 + 1e-12).contains(&u) {
                    ts.push(t);
                }
            }
        }
        for &c in av {
            if distance_to_segment(c, p, q) <= tol {
                let t = ((c.x - p.x) * dx + (c.y - p.y) * dy) / (len * len);
                if t > 0.0 && t < 1.0 {
                    ts.push(t);
                }
            }
        }
        ts.sort_by(f64::total_cmp);
        for w in ts.windows(2) {
            if (w[1] - w[0]) * len <= tol {
                continue;
            }
            let t = 0.5 * (w[0] + w[1]);
            let m = Point2::new(p.x + t * dx, p.y + t * dy);
            if a.on_boundary(m, tol) {
                continue;
            }
            if a.contains(m) {
                rel.inside = true;
            } else {
                rel.outside = true;
            }
        }
        if rel.inside && rel.outside {
            break;
        }
    }
    rel
}

/// Containment tree: the parent of every polygon is the smallest polygon that contains it.
///
/// Errors: two polygons that partly overlap or coincide (both names in the message).
fn nesting(names: &[String], polys: &[Polygon]) -> Result<Vec<Option<usize>>> {
    // 1e-9 of the model size: far above coordinate rounding, far below any feature size
    // (the same rule as `Geometry::validate`).
    let tol = 1e-9 * diameter_of(polys);
    let n = polys.len();
    let boxes: Vec<(Point2, Point2)> = polys.iter().map(Polygon::bounding_box).collect();
    let mut parent: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        for j in i + 1..n {
            let (a0, a1) = boxes[i];
            let (b0, b1) = boxes[j];
            if a1.x < b0.x - tol || b1.x < a0.x - tol || a1.y < b0.y - tol || b1.y < a0.y - tol {
                continue;
            }
            let j_in_i = relation(&polys[j], &polys[i], tol);
            let i_in_j = relation(&polys[i], &polys[j], tol);
            let overlap = || {
                invalid::<()>(format!(
                    "shapes '{}' and '{}' overlap partly; a shape must lie completely inside \
                     another shape (it becomes a hole) or outside of it",
                    names[i], names[j]
                ))
            };
            if (j_in_i.inside && j_in_i.outside) || (i_in_j.inside && i_in_j.outside) {
                overlap()?;
            }
            let (inner, outer) =
                match (j_in_i.inside, j_in_i.outside, i_in_j.inside, i_in_j.outside) {
                    (false, false, false, false) => {
                        return invalid(format!(
                            "shapes '{}' and '{}' have the same outline",
                            names[i], names[j]
                        ))
                    }
                    (true, false, _, _) => (j, i),
                    (_, _, true, false) => (i, j),
                    (false, true, false, true) => continue,
                    // One outline on the other's boundary only, the other partly outside: the
                    // smaller one is inside (all of j's boundary on i's: j ⊂ i).
                    (false, false, _, true) => (j, i),
                    (_, true, false, false) => (i, j),
                    _ => {
                        overlap()?;
                        continue;
                    }
                };
            let better = match parent[inner] {
                None => true,
                Some(p) => polys[outer].area() < polys[p].area(),
            };
            if better {
                parent[inner] = Some(outer);
            }
        }
    }
    Ok(parent)
}

impl BuiltModel {
    /// The model description this was built from.
    pub fn model(&self) -> &CustomModel {
        &self.model
    }

    /// The geometry (regions with holes; region id = shape index).
    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    /// The mesh (coordinates in m), circle vertices on the true circles, refined as set.
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }

    /// The circles of the model as (centre in m, radius in m), e.g. for
    /// [`refine_uniform_on_circles`] in a convergence study.
    pub fn circles(&self) -> &[(Point2, f64)] {
        &self.circles
    }

    /// The model kind (planar with length_z in m, or axisymmetric).
    pub fn kind(&self) -> ModelKind {
        self.geometry.kind
    }

    /// (shape name, region id) of every shape in shape order, the air box last; `None` for a
    /// void shape.
    pub fn shape_regions(&self) -> &[(String, Option<RegionId>)] {
        &self.shapes
    }

    /// Region id of the shape `name`.
    ///
    /// Errors ([`Error::InvalidParameter`]): unknown shape, or a void shape (no region).
    pub fn region_id(&self, name: &str) -> Result<RegionId> {
        match self.shapes.iter().find(|(n, _)| n == name) {
            Some((_, Some(id))) => Ok(*id),
            Some((_, None)) => invalid(format!("shape '{name}' is a void (no material)")),
            None => invalid(format!("unknown shape '{name}'")),
        }
    }

    /// Region ids of several shapes, in order.
    ///
    /// Errors: as [`BuiltModel::region_id`].
    pub fn region_ids(&self, names: &[String]) -> Result<Vec<RegionId>> {
        names.iter().map(|n| self.region_id(n)).collect()
    }

    /// Material id of the material `name`.
    ///
    /// Errors ([`Error::InvalidParameter`]): unknown material.
    pub fn material_id(&self, name: &str) -> Result<MaterialId> {
        self.model.material_id(name)
    }

    /// Table (material id, value) of one property for every material used by a meshed region,
    /// with the defaults of the module docs for a property that is not given. Units: σ in S/m,
    /// μ_r and ε_r dimensionless, λ in W/(m·K), q in W/m³.
    ///
    /// Errors ([`Error::InvalidParameter`]): λ asked for and a meshed material has none.
    pub fn material_table(&self, property: MaterialProperty) -> Result<Vec<(MaterialId, f64)>> {
        let mut used: Vec<MaterialId> = self.geometry.regions.iter().map(|r| r.material).collect();
        used.sort_unstable();
        used.dedup();
        used.into_iter()
            .map(|id| {
                let m = &self.model.materials[id.0 as usize];
                let v = match property {
                    MaterialProperty::Sigma => m.sigma.unwrap_or(0.0),
                    MaterialProperty::MuR => m.mu_r.unwrap_or(1.0),
                    MaterialProperty::EpsR => m.eps_r.unwrap_or(1.0),
                    MaterialProperty::HeatSource => m.q.unwrap_or(0.0),
                    MaterialProperty::Lambda => m.lambda.ok_or_else(|| {
                        Error::InvalidParameter(format!(
                            "material '{}' has no thermal conductivity lambda (W/(m·K))",
                            m.name
                        ))
                    })?,
                };
                Ok((id, v))
            })
            .collect()
    }

    /// The conducting materials of the electro-thermal solve: every meshed material with
    /// σ > 0, with σ_20 = its σ (S/m, taken as the value at 20 °C) and its own α (1/K), or
    /// `default_alpha` (1/K, finite) when the material has none. Material order as in
    /// [`BuiltModel::material_table`].
    ///
    /// Errors ([`Error::InvalidParameter`]): a non-finite `default_alpha`.
    pub fn conductor_materials(&self, default_alpha: f64) -> Result<Vec<ConductorMaterial>> {
        if !default_alpha.is_finite() {
            return Err(Error::InvalidParameter(format!(
                "alpha must be finite 1/K, got {default_alpha}"
            )));
        }
        Ok(self
            .material_table(MaterialProperty::Sigma)?
            .into_iter()
            .filter(|&(_, s)| s > 0.0)
            .map(|(id, sigma_20)| ConductorMaterial {
                material: id,
                sigma_20,
                alpha: self.model.materials[id.0 as usize]
                    .alpha
                    .unwrap_or(default_alpha),
            })
            .collect())
    }

    /// The boundary condition `name`.
    ///
    /// Errors ([`Error::InvalidParameter`]): unknown name.
    pub fn boundary_condition(&self, name: &str) -> Result<&BoundaryCondition> {
        self.model
            .boundary_conditions
            .iter()
            .find(|b| b.name == name)
            .ok_or_else(|| Error::InvalidParameter(format!("unknown boundary condition '{name}'")))
    }

    /// The boundary selection of the condition `name` as an F3 [`DirichletBoundary`] (also
    /// usable as a plain edge selection by other formulations).
    ///
    /// Errors: as [`BuiltModel::boundary_condition`] and [`BuiltModel::region_id`].
    pub fn boundary_selection(&self, name: &str) -> Result<DirichletBoundary> {
        self.selection(&self.boundary_condition(name)?.on)
    }

    /// Mesh vertex indices (sorted, unique) of the boundary condition `name`.
    ///
    /// Errors: as [`BuiltModel::boundary_selection`]; no vertex selected.
    pub fn boundary_vertices(&self, name: &str) -> Result<Vec<usize>> {
        let v = self.boundary_selection(name)?.vertices(&self.mesh);
        if v.is_empty() {
            return invalid(format!(
                "boundary condition '{name}' selects no domain-boundary vertex"
            ));
        }
        Ok(v)
    }

    fn selection(&self, on: &BoundarySelection) -> Result<DirichletBoundary> {
        match on {
            BoundarySelection::Shape(s) => Ok(DirichletBoundary::Regions(vec![self.region_id(s)?])),
            BoundarySelection::Segment { from, to } => {
                let (a, b) = (pt(*from), pt(*to));
                if [a.x, a.y, b.x, b.y].iter().any(|v| !v.is_finite()) || a == b {
                    return invalid(
                        "boundary segment needs finite, distinct end points (m)".into(),
                    );
                }
                Ok(DirichletBoundary::Segment { from: a, to: b })
            }
        }
    }

    fn prepare_boundaries(&mut self) -> Result<()> {
        let bcs = &self.model.boundary_conditions;
        for (i, b) in bcs.iter().enumerate() {
            if b.name.trim().is_empty() || bcs[..i].iter().any(|o| o.name == b.name) {
                return invalid(format!(
                    "boundary condition name '{}' is empty or duplicate",
                    b.name
                ));
            }
            match b.condition {
                BoundaryKind::Dirichlet { value } => {
                    check_finite(value, &format!("boundary condition '{}' value", b.name))?;
                }
                BoundaryKind::Neumann => {}
                BoundaryKind::Convection { h, t_amb } => {
                    if !(h > 0.0 && h.is_finite()) {
                        return invalid(format!(
                            "boundary condition '{}': h must be finite and > 0 W/(m²·K), got {h}",
                            b.name
                        ));
                    }
                    check_temperature(t_amb, &format!("boundary condition '{}' t_amb", b.name))?;
                }
                BoundaryKind::FixedTemperature { t } => {
                    check_temperature(t, &format!("boundary condition '{}' t", b.name))?;
                }
            }
            let sel = self.selection(&b.on).map_err(|e| match e {
                Error::InvalidParameter(m) => {
                    Error::InvalidParameter(format!("boundary condition '{}': {m}", b.name))
                }
                o => o,
            })?;
            if sel.vertices(&self.mesh).is_empty() {
                return invalid(format!(
                    "boundary condition '{}' selects no domain-boundary vertex",
                    b.name
                ));
            }
        }
        let dirichlet: Vec<&BoundaryCondition> = bcs
            .iter()
            .filter(|b| matches!(b.condition, BoundaryKind::Dirichlet { .. }))
            .collect();
        let zero = || -> std::result::Result<(), Error> {
            if dirichlet.is_empty() {
                return invalid(
                    "missing boundary condition: the magnetic formulations need at least one \
                     Dirichlet boundary condition (A = 0)"
                        .into(),
                );
            }
            if let Some(b) = dirichlet
                .iter()
                .find(|b| !matches!(b.condition, BoundaryKind::Dirichlet { value } if value == 0.0))
            {
                return invalid(format!(
                    "boundary condition '{}': the magnetic formulations support only A = 0 \
                     (Dirichlet value 0)",
                    b.name
                ));
            }
            Ok(())
        };
        let mut regions = Vec::new();
        let mut segments = Vec::new();
        for b in &dirichlet {
            match self.selection(&b.on)? {
                DirichletBoundary::Regions(r) => regions.extend(r),
                s @ DirichletBoundary::Segment { .. } => segments.push((b.name.clone(), s)),
            }
        }
        regions.sort_unstable();
        regions.dedup();
        self.dirichlet_regions = zero().and_then(|_| match segments.first() {
            Some((name, _)) => invalid(format!(
                "boundary condition '{name}': F2 needs Dirichlet boundaries selected by shape, \
                 not by segment"
            )),
            None => Ok(regions.clone()),
        });
        self.dirichlet_boundary = zero().and_then(|_| match (regions.is_empty(), segments.len()) {
            (false, 0) => Ok(DirichletBoundary::Regions(regions)),
            (true, 1) => Ok(segments.swap_remove(0).1),
            _ => invalid(
                "F3 needs either Dirichlet boundaries selected by shape or exactly one by \
                 segment"
                    .into(),
            ),
        });
        Ok(())
    }

    fn prepare_conductors(&mut self) -> Result<()> {
        let conductors = &self.model.conductors;
        let mut used: Vec<(RegionId, &str)> = Vec::new();
        let mut coil_names: Vec<String> = Vec::new();
        let mut coils: Vec<Coil> = Vec::new();
        let mut solid: Vec<bool> = Vec::new();
        for (i, c) in conductors.iter().enumerate() {
            if c.name.trim().is_empty() || conductors[..i].iter().any(|o| o.name == c.name) {
                return invalid(format!("conductor name '{}' is empty or duplicate", c.name));
            }
            if c.shapes.is_empty() {
                return invalid(format!("conductor '{}' has no shapes", c.name));
            }
            let regions = self.region_ids(&c.shapes).map_err(|e| match e {
                Error::InvalidParameter(m) => {
                    Error::InvalidParameter(format!("conductor '{}': {m}", c.name))
                }
                o => o,
            })?;
            for (r, s) in regions.iter().zip(&c.shapes) {
                if let Some((_, other)) = used.iter().find(|(u, _)| u == r) {
                    return invalid(format!(
                        "shape '{s}' is used by conductors '{other}' and '{}'",
                        c.name
                    ));
                }
                used.push((*r, &c.name));
            }
            let turns = match c.kind {
                ConductorKind::Solid => 1.0,
                ConductorKind::Stranded { turns } => {
                    if !(turns > 0.0 && turns.is_finite()) {
                        return invalid(format!(
                            "conductor '{}': turns must be finite and > 0, got {turns}",
                            c.name
                        ));
                    }
                    turns
                }
            };
            let coil = c.coil.clone().unwrap_or_else(|| c.name.clone());
            let k = match coil_names.iter().position(|n| *n == coil) {
                Some(k) => k,
                None => {
                    coil_names.push(coil);
                    coils.push(Coil { parts: Vec::new() });
                    solid.push(true);
                    coil_names.len() - 1
                }
            };
            coils[k].parts.push(CoilPart {
                regions,
                turns,
                positive: c.direction == Direction::Positive,
            });
            solid[k] &= c.kind == ConductorKind::Solid;
        }
        self.eddy_conductors = coils
            .iter()
            .zip(&solid)
            .map(|(coil, &s)| {
                s.then(|| {
                    coil.parts
                        .iter()
                        .map(|p| EddyConductor {
                            regions: p.regions.clone(),
                            positive: p.positive,
                        })
                        .collect()
                })
            })
            .collect();
        self.coil_names = coil_names;
        self.coils = coils;
        Ok(())
    }

    fn prepare_electrodes(&mut self) -> Result<()> {
        let electrodes = &self.model.electrodes;
        let mut used: Vec<(RegionId, &str)> = Vec::new();
        let (mut conductors, mut ground, mut voltages) = (Vec::new(), Vec::new(), Vec::new());
        for (i, e) in electrodes.iter().enumerate() {
            if e.name.trim().is_empty() || electrodes[..i].iter().any(|o| o.name == e.name) {
                return invalid(format!("electrode name '{}' is empty or duplicate", e.name));
            }
            if e.shapes.is_empty() {
                return invalid(format!("electrode '{}' has no shapes", e.name));
            }
            check_finite(e.voltage, &format!("electrode '{}' voltage (V)", e.name))?;
            let regions = self.region_ids(&e.shapes).map_err(|err| match err {
                Error::InvalidParameter(m) => {
                    Error::InvalidParameter(format!("electrode '{}': {m}", e.name))
                }
                o => o,
            })?;
            for (r, s) in regions.iter().zip(&e.shapes) {
                if let Some((_, other)) = used.iter().find(|(u, _)| u == r) {
                    return invalid(format!(
                        "shape '{s}' is used by electrodes '{other}' and '{}'",
                        e.name
                    ));
                }
                used.push((*r, &e.name));
            }
            if e.ground {
                ground.extend(regions);
            } else {
                conductors.push(regions);
                voltages.push(e.voltage);
            }
        }
        self.conductor_electrodes = conductors;
        self.ground = ground;
        self.voltages = voltages;
        Ok(())
    }

    /// Coil names in matrix order (first appearance among the conductors).
    pub fn coil_names(&self) -> &[String] {
        &self.coil_names
    }

    /// Coils in matrix order (series parts with turns and direction).
    pub fn coils(&self) -> &[Coil] {
        &self.coils
    }

    /// Index of the coil `name` in [`BuiltModel::coils`].
    ///
    /// Errors ([`Error::InvalidParameter`]): unknown coil.
    pub fn coil_index(&self, name: &str) -> Result<usize> {
        self.coil_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| Error::InvalidParameter(format!("unknown coil '{name}'")))
    }

    /// Regions of the non-ground electrodes, in capacitance-matrix order.
    pub fn electrode_conductors(&self) -> &[Vec<RegionId>] {
        &self.conductor_electrodes
    }

    /// Ground electrode regions (0 V).
    pub fn ground_regions(&self) -> &[RegionId] {
        &self.ground
    }

    /// Voltages (V) of the non-ground electrodes, in the order of
    /// [`BuiltModel::electrode_conductors`], for [`crate::electrostatics::potential`].
    pub fn electrode_voltages(&self) -> &[f64] {
        &self.voltages
    }

    /// Regions of all Dirichlet boundary conditions (all selected by shape, value 0), as F2
    /// and axisymmetric F2 need them.
    ///
    /// Errors ([`Error::InvalidParameter`]): no Dirichlet condition, a value ≠ 0, a selection
    /// by segment.
    pub fn dirichlet_regions(&self) -> Result<&[RegionId]> {
        self.dirichlet_regions.as_deref().map_err(|e| e.clone())
    }

    /// The Dirichlet boundary of F3: all shape selections, or the one segment selection.
    ///
    /// Errors ([`Error::InvalidParameter`]): no Dirichlet condition, a value ≠ 0, a mix of
    /// shape and segment selections or several segments.
    pub fn dirichlet_boundary(&self) -> Result<&DirichletBoundary> {
        self.dirichlet_boundary.as_ref().map_err(|e| e.clone())
    }

    fn require_planar(&self, what: &str) -> Result<()> {
        match self.geometry.kind {
            ModelKind::Planar { .. } => Ok(()),
            ModelKind::Axisymmetric => invalid(format!("{what} needs a planar model")),
        }
    }

    fn require_coils(&self) -> Result<()> {
        if self.coils.is_empty() {
            invalid("the model has no conductors".into())
        } else {
            Ok(())
        }
    }

    /// The F2 problem (planar magnetostatics, all coils, results per unit length).
    ///
    /// Errors ([`Error::InvalidParameter`]): axisymmetric model, no conductor, the errors of
    /// [`BuiltModel::dirichlet_regions`].
    pub fn magnetostatic_problem(&self) -> Result<MagnetostaticProblem<'_>> {
        self.require_planar("F2 magnetostatics")?;
        self.require_coils()?;
        Ok(MagnetostaticProblem {
            mesh: &self.mesh,
            mu_r: &self.mu_r,
            coils: &self.coils,
            dirichlet: self.dirichlet_regions()?,
        })
    }

    /// B-H curves (material id, curve) of the meshed materials that have one, in material
    /// order.
    pub fn bh_curves(&self) -> &[(MaterialId, BhCurve)] {
        &self.bh
    }

    /// The non-linear F2 problem ([`crate::nonlinear`]): [`BuiltModel::magnetostatic_problem`]
    /// with the B-H curves of the materials (a model without curves gives the linear
    /// solution).
    ///
    /// Errors: those of [`BuiltModel::magnetostatic_problem`].
    pub fn nonlinear_magnetostatic_problem(&self) -> Result<NonlinearMagnetostaticProblem<'_>> {
        Ok(NonlinearMagnetostaticProblem {
            linear: self.magnetostatic_problem()?,
            bh: &self.bh,
        })
    }

    /// Dirichlet regions of an axisymmetric magnetic problem: none when the model has no
    /// Dirichlet condition (ψ = 0 on the axis only, natural boundary elsewhere), else
    /// [`BuiltModel::dirichlet_regions`].
    fn axisymmetric_dirichlet(&self) -> Result<&[RegionId]> {
        let any = self
            .model
            .boundary_conditions
            .iter()
            .any(|b| matches!(b.condition, BoundaryKind::Dirichlet { .. }));
        if any {
            self.dirichlet_regions()
        } else {
            Ok(&[])
        }
    }

    fn require_axisymmetric(&self, what: &str) -> Result<()> {
        if matches!(self.geometry.kind, ModelKind::Axisymmetric) {
            Ok(())
        } else {
            invalid(format!("{what} needs an axisymmetric model"))
        }
    }

    /// The axisymmetric F2 problem (all coils). The axis is ψ = r·A_φ = 0; a model without
    /// Dirichlet condition has a natural boundary everywhere else (since v2.9.0, e.g. a
    /// closed magnetic core or a long solenoid cut by symmetry planes).
    ///
    /// Errors ([`Error::InvalidParameter`]): planar model, no conductor, the errors of
    /// [`BuiltModel::dirichlet_regions`] when the model has Dirichlet conditions.
    pub fn axisymmetric_problem(&self) -> Result<AxisymmetricProblem<'_>> {
        self.require_axisymmetric("the axisymmetric problem")?;
        self.require_coils()?;
        Ok(AxisymmetricProblem {
            mesh: &self.mesh,
            mu_r: &self.mu_r,
            coils: &self.coils,
            dirichlet: self.axisymmetric_dirichlet()?,
        })
    }

    /// The non-linear axisymmetric F2 problem ([`crate::nonlinear::solve_nonlinear_axisymmetric`]):
    /// [`BuiltModel::axisymmetric_problem`] with the B-H curves of the materials.
    ///
    /// Errors: those of [`BuiltModel::axisymmetric_problem`].
    pub fn axisymmetric_nonlinear_problem(&self) -> Result<AxisymmetricNonlinearProblem<'_>> {
        Ok(AxisymmetricNonlinearProblem {
            linear: self.axisymmetric_problem()?,
            bh: &self.bh,
        })
    }

    /// The F3 problem of coil `coil` at `frequency` (Hz, finite, ≥ 0): its solid conductors in
    /// series carry the loop current; conducting regions of other coils float (zero net
    /// current).
    ///
    /// Errors ([`Error::InvalidParameter`]): axisymmetric model, unknown coil, a stranded
    /// conductor in the coil, the errors of [`BuiltModel::dirichlet_boundary`]; the frequency
    /// is checked by [`crate::eddy::solve_eddy_current`].
    pub fn eddy_problem(&self, coil: &str, frequency: f64) -> Result<EddyCurrentProblem<'_>> {
        self.require_planar("F3 eddy currents")?;
        let k = self.coil_index(coil)?;
        let conductors = self.eddy_conductors[k].as_deref().ok_or_else(|| {
            Error::InvalidParameter(format!(
                "coil '{coil}' has a stranded conductor; F3 supports solid conductors only"
            ))
        })?;
        Ok(EddyCurrentProblem {
            mesh: &self.mesh,
            mu_r: &self.mu_r,
            sigma: &self.sigma,
            conductors,
            dirichlet: self.dirichlet_boundary()?,
            frequency,
        })
    }

    /// The field around the conductors for the current `current_peak` (A, peak amplitude, per turn) in
    /// the coil `coil` (`None`: the first one) at `frequency` (Hz, ≥ 0). A planar coil of solid conductors
    /// is solved with eddy currents (F3). A coil with a stranded conductor, and every coil of a body of
    /// revolution, is solved as static field: `frequency` then counts for the induced voltages only, and
    /// eddy currents in other conducting parts are missing. The same holds for a model with a B-H curve,
    /// which is solved with this curve at the peak of the current ([`crate::nonlinear`]).
    ///
    /// Errors: those of [`BuiltModel::eddy_problem`], [`BuiltModel::magnetostatic_problem`],
    /// [`BuiltModel::axisymmetric_problem`], [`solve_nonlinear`] and [`StrayField::new`].
    pub fn stray_field(
        &self,
        coil: Option<&str>,
        frequency: f64,
        current_peak: f64,
    ) -> Result<StrayField> {
        self.require_coils()?;
        if !(current_peak.is_finite() && current_peak != 0.0) {
            return invalid(format!(
                "the current must be finite and not 0 A, got {current_peak}"
            ));
        }
        let k = coil.map_or(Ok(0), |name| self.coil_index(name))?;
        let mut currents = vec![0.0; self.coils.len()];
        let mesh = self.mesh.clone();
        if !self.bh.is_empty() {
            currents[k] = current_peak;
            let options = NewtonOptions::default();
            let axisymmetric = matches!(self.kind(), ModelKind::Axisymmetric);
            let solution = if axisymmetric {
                let problem = self.axisymmetric_nonlinear_problem()?;
                solve_nonlinear_axisymmetric(&problem, &currents, &options)?
            } else {
                solve_nonlinear(
                    &self.nonlinear_magnetostatic_problem()?,
                    &currents,
                    &options,
                )?
            };
            // Per A: `StrayField` multiplies with the current again.
            let a = solution.a_wb_per_m.into_iter().map(|a| a / current_peak);
            if axisymmetric {
                let psi: Vec<f64> = a.collect();
                return StrayField::axisymmetric(mesh, &psi, frequency, current_peak);
            }
            return StrayField::new(
                mesh,
                a.map(Complex64::from).collect(),
                frequency,
                current_peak,
            );
        }
        currents[k] = 1.0;
        if matches!(self.kind(), ModelKind::Axisymmetric) {
            let psi = axisymmetric_flux_function(&self.axisymmetric_problem()?, &currents)?;
            return StrayField::axisymmetric(mesh, &psi, frequency, current_peak);
        }
        let a = if frequency > 0.0 && self.eddy_conductors[k].is_some() {
            solve_eddy_current(&self.eddy_problem(&self.coil_names[k], frequency)?)?.a
        } else {
            let a = vector_potential(&self.magnetostatic_problem()?, &currents)?;
            a.into_iter().map(Complex64::from).collect()
        };
        StrayField::new(mesh, a, frequency, current_peak)
    }

    /// The F4 problem (planar electrostatics): non-ground electrodes are the conductors of the
    /// capacitance matrix, ground electrodes the 0 V reference.
    ///
    /// Errors ([`Error::InvalidParameter`]): axisymmetric model, no non-ground electrode, no
    /// ground electrode.
    pub fn electrostatic_problem(&self) -> Result<ElectrostaticProblem<'_>> {
        self.require_planar("F4 electrostatics")?;
        self.electrostatics()
    }

    /// The axisymmetric F4 problem, for
    /// [`crate::electrostatics::axisymmetric_capacitance_matrix`] and
    /// [`crate::electrostatics::axisymmetric_potential`]: non-ground electrodes are the
    /// conductors (bodies of revolution), ground electrodes the 0 V reference.
    ///
    /// Errors ([`Error::InvalidParameter`]): planar model, no non-ground electrode, no ground
    /// electrode.
    pub fn axisymmetric_electrostatic_problem(&self) -> Result<ElectrostaticProblem<'_>> {
        self.require_axisymmetric("axisymmetric electrostatics")?;
        self.electrostatics()
    }

    fn electrostatics(&self) -> Result<ElectrostaticProblem<'_>> {
        if self.conductor_electrodes.is_empty() {
            return invalid("F4 needs at least one electrode that is not ground".into());
        }
        if self.ground.is_empty() {
            return invalid("F4 needs at least one ground electrode".into());
        }
        Ok(ElectrostaticProblem {
            mesh: &self.mesh,
            eps_r: &self.eps_r,
            conductors: &self.conductor_electrodes,
            ground: &self.ground,
        })
    }
}

/// The heat-conduction (F6) data of a custom model (owned), from [`BuiltModel::thermal`].
#[derive(Debug, Clone, PartialEq)]
pub struct CustomThermal {
    /// Thermal conductivity λ in W/(m·K) per meshed material.
    pub lambda: Vec<(MaterialId, f64)>,
    /// Heat source density q in W/m³ per meshed material (0 where not given).
    pub q: Vec<(MaterialId, f64)>,
    /// The thermal boundary conditions, in model order.
    pub boundaries: Vec<ThermalBoundary>,
    /// Names of the boundary conditions behind [`CustomThermal::boundaries`] (same order).
    pub boundary_names: Vec<String>,
}

impl CustomThermal {
    /// The F6 problem on `mesh` (the model's mesh, [`BuiltModel::mesh`]) with an optional
    /// extra heat source density per triangle in W/m³ (e.g.
    /// [`crate::thermal::eddy_heat_source`]).
    pub fn problem<'a>(
        &'a self,
        mesh: &'a Mesh,
        q_triangle: Option<&'a [f64]>,
    ) -> ThermalProblem<'a> {
        ThermalProblem {
            mesh,
            lambda: &self.lambda,
            q: &self.q,
            q_triangle,
            boundaries: &self.boundaries,
        }
    }
}

/// The transient (F5) data of a custom model (owned), from [`BuiltModel::transient`].
#[derive(Debug, Clone, PartialEq)]
pub struct CustomTransient {
    /// μ_r (dimensionless) per meshed material.
    pub mu_r: Vec<(MaterialId, f64)>,
    /// σ in S/m per meshed material.
    pub sigma: Vec<(MaterialId, f64)>,
    /// The windings (ports) in the order asked for.
    pub windings: Vec<Winding>,
    /// Boundary with A = 0 (as F3, [`BuiltModel::dirichlet_boundary`]).
    pub dirichlet: DirichletBoundary,
    /// Model depth l_z in m.
    pub length_z: f64,
    /// B-H curves of the meshed materials (empty: linear); pass them to
    /// [`crate::transient::FieldCircuitDevice::new_nonlinear`].
    pub bh: Vec<(MaterialId, BhCurve)>,
}

impl CustomTransient {
    /// The F5 problem on `mesh` (the model's mesh, [`BuiltModel::mesh`]).
    pub fn problem<'a>(&'a self, mesh: &'a Mesh) -> TransientProblem<'a> {
        TransientProblem {
            mesh,
            mu_r: &self.mu_r,
            sigma: &self.sigma,
            windings: &self.windings,
            dirichlet: &self.dirichlet,
            length_z: self.length_z,
        }
    }
}

impl BuiltModel {
    /// The heat-conduction (F6, planar) data: λ and q per material and the thermal boundary
    /// conditions. These are the `convection` and `fixed_temperature` conditions; a model
    /// without any of them uses its `dirichlet` conditions as fixed temperatures (value in
    /// °C) instead. `neumann` conditions are adiabatic (no entry). A shape selection acts on
    /// the domain-boundary edges of the shape's region, a segment on the domain-boundary edges
    /// on it.
    ///
    /// Errors ([`Error::InvalidParameter`]): axisymmetric model, a meshed material without λ,
    /// no thermal boundary condition (the temperature would not be fixed), a Dirichlet
    /// temperature below −273.15 °C.
    pub fn thermal(&self) -> Result<CustomThermal> {
        self.require_planar("F6 heat conduction")?;
        self.thermal_data()
    }

    /// The heat-conduction (F6) data of an axisymmetric model (x = r, y = z), as
    /// [`BuiltModel::thermal`] for a planar one; solve it with
    /// [`crate::thermal::solve_thermal_axisymmetric`] (heat flows in W of the whole body).
    ///
    /// Errors ([`Error::InvalidParameter`]): planar model, and the errors of
    /// [`BuiltModel::thermal`] other than the axisymmetric one.
    pub fn thermal_axisymmetric(&self) -> Result<CustomThermal> {
        if let ModelKind::Planar { .. } = self.geometry.kind {
            return invalid("axisymmetric F6 heat conduction needs an axisymmetric model".into());
        }
        self.thermal_data()
    }

    /// The volumetric heat capacity ρ·c in J/(m³·K) per meshed material (transient F6,
    /// [`crate::thermal_transient::TransientThermalProblem::rho_c`]), in the order of
    /// [`BuiltModel::material_table`].
    ///
    /// Errors ([`Error::InvalidParameter`]): a meshed material without `rho_c`.
    pub fn rho_c_table(&self) -> Result<Vec<(MaterialId, f64)>> {
        let mut used: Vec<MaterialId> = self.geometry.regions.iter().map(|r| r.material).collect();
        used.sort_unstable();
        used.dedup();
        used.into_iter()
            .map(|id| {
                let m = &self.model.materials[id.0 as usize];
                let c = m.rho_c.ok_or_else(|| {
                    Error::InvalidParameter(format!(
                        "material '{}' has no heat capacity rho_c (J/(m³·K)); transient heat \
                         conduction needs it for every meshed material",
                        m.name
                    ))
                })?;
                Ok((id, c))
            })
            .collect()
    }

    /// λ, q and the thermal boundary conditions (any model kind), see [`BuiltModel::thermal`].
    fn thermal_data(&self) -> Result<CustomThermal> {
        let lambda = self.material_table(MaterialProperty::Lambda)?;
        let q = self.material_table(MaterialProperty::HeatSource)?;
        let bcs = &self.model.boundary_conditions;
        let thermal_only = bcs.iter().any(|b| {
            matches!(
                b.condition,
                BoundaryKind::Convection { .. } | BoundaryKind::FixedTemperature { .. }
            )
        });
        let mut boundaries = Vec::new();
        let mut boundary_names = Vec::new();
        for b in bcs {
            let condition = match b.condition {
                BoundaryKind::Convection { h, t_amb } => {
                    ThermalCondition::Convection { h, t_amb_c: t_amb }
                }
                BoundaryKind::FixedTemperature { t } => {
                    ThermalCondition::FixedTemperature { t_c: t }
                }
                BoundaryKind::Dirichlet { value } if !thermal_only => {
                    check_temperature(value, &format!("boundary condition '{}' value", b.name))?;
                    ThermalCondition::FixedTemperature { t_c: value }
                }
                _ => continue,
            };
            let selection = match self.selection(&b.on)? {
                DirichletBoundary::Regions(r) => ThermalSelection::Regions(r),
                DirichletBoundary::Segment { from, to } => ThermalSelection::Segment { from, to },
            };
            boundaries.push(ThermalBoundary {
                selection,
                condition,
            });
            boundary_names.push(b.name.clone());
        }
        if boundaries.is_empty() {
            return invalid(
                "missing boundary condition: F6 needs at least one convection or \
                 fixed_temperature (or dirichlet) boundary condition"
                    .into(),
            );
        }
        Ok(CustomThermal {
            lambda,
            q,
            boundaries,
            boundary_names,
        })
    }

    /// The transient magnetodynamic (F5, planar) data with one winding (circuit port) per
    /// entry of `windings` = (coil name, R_s in Ω): the coil's solid conductors become solid
    /// winding conductors (eddy currents), its stranded conductors stranded parts with their
    /// turns; R_s is the DC resistance of the stranded parts and leads for the model depth
    /// ([`Winding::r_dc`]). Conducting regions of coils that are not listed float (zero net
    /// current, as in [`BuiltModel::eddy_problem`]). A = 0 on the F3 Dirichlet boundary.
    ///
    /// Errors ([`Error::InvalidParameter`]): axisymmetric model, no winding, an unknown or
    /// repeated coil, the errors of [`BuiltModel::dirichlet_boundary`]; R_s and turns are
    /// checked by [`crate::transient::FieldCircuitDevice::new`].
    pub fn transient(&self, windings: &[(String, f64)]) -> Result<CustomTransient> {
        self.require_planar("F5 transient magnetodynamics")?;
        let out = self.windings(windings)?;
        let ModelKind::Planar { length_z } = self.geometry.kind else {
            return invalid("F5 transient magnetodynamics needs a planar model".into());
        };
        Ok(CustomTransient {
            mu_r: self.mu_r.clone(),
            sigma: self.sigma.clone(),
            windings: out,
            dirichlet: self.dirichlet_boundary()?.clone(),
            length_z,
            bh: self.bh.clone(),
        })
    }

    /// The axisymmetric F5 data (v2.9.0) with one winding per entry of `windings` =
    /// (coil name, R_s in Ω), as [`BuiltModel::transient`]: solid conductors of a listed coil
    /// are rings with terminals (loop voltage), solid conductors of unlisted coils and other
    /// conducting regions are closed rings (free ring current). ψ = 0 on the axis and on the
    /// Dirichlet boundary, if the model has Dirichlet conditions (natural boundary otherwise).
    /// Solve it with [`crate::transient::FieldCircuitDevice::new_axisymmetric`].
    ///
    /// Errors ([`Error::InvalidParameter`]): planar model, the winding errors of
    /// [`BuiltModel::transient`], the errors of [`BuiltModel::dirichlet_boundary`] when the
    /// model has Dirichlet conditions.
    pub fn transient_axisymmetric(&self, windings: &[(String, f64)]) -> Result<CustomAxiTransient> {
        self.require_axisymmetric("axisymmetric F5 transient magnetodynamics")?;
        let out = self.windings(windings)?;
        let any = self
            .model
            .boundary_conditions
            .iter()
            .any(|b| matches!(b.condition, BoundaryKind::Dirichlet { .. }));
        Ok(CustomAxiTransient {
            mu_r: self.mu_r.clone(),
            sigma: self.sigma.clone(),
            windings: out,
            dirichlet: if any {
                Some(self.dirichlet_boundary()?.clone())
            } else {
                None
            },
            bh: self.bh.clone(),
        })
    }

    /// One [`Winding`] per (coil name, R_s in Ω).
    fn windings(&self, windings: &[(String, f64)]) -> Result<Vec<Winding>> {
        if windings.is_empty() {
            return invalid("F5 needs at least one winding (coil)".into());
        }
        let mut out = Vec::with_capacity(windings.len());
        for (i, (coil, r_dc)) in windings.iter().enumerate() {
            self.coil_index(coil)?;
            if windings[..i].iter().any(|(c, _)| c == coil) {
                return invalid(format!("coil '{coil}' is listed twice as a winding"));
            }
            let mut w = Winding {
                solid: Vec::new(),
                stranded: Vec::new(),
                r_dc: *r_dc,
                r_lead: 0.0,
            };
            for c in &self.model.conductors {
                if c.coil.as_deref().unwrap_or(&c.name) != coil {
                    continue;
                }
                let regions = self.region_ids(&c.shapes)?;
                let positive = c.direction == Direction::Positive;
                match c.kind {
                    ConductorKind::Solid => w.solid.push(EddyConductor { regions, positive }),
                    ConductorKind::Stranded { turns } => w.stranded.push(CoilPart {
                        regions,
                        turns,
                        positive,
                    }),
                }
            }
            out.push(w);
        }
        Ok(out)
    }
}

/// The axisymmetric transient (F5) data of a custom model (owned), from
/// [`BuiltModel::transient_axisymmetric`]; ports, losses and energies of the whole body.
#[derive(Debug, Clone, PartialEq)]
pub struct CustomAxiTransient {
    /// μ_r (dimensionless) per meshed material.
    pub mu_r: Vec<(MaterialId, f64)>,
    /// σ in S/m per meshed material.
    pub sigma: Vec<(MaterialId, f64)>,
    /// The windings (ports) in the order asked for.
    pub windings: Vec<Winding>,
    /// Boundary with ψ = 0 besides the axis (`None`: natural boundary).
    pub dirichlet: Option<DirichletBoundary>,
    /// B-H curves of the meshed materials (empty: linear).
    pub bh: Vec<(MaterialId, BhCurve)>,
}

impl CustomAxiTransient {
    /// The axisymmetric F5 problem on `mesh` (the model's mesh, [`BuiltModel::mesh`]).
    pub fn problem<'a>(&'a self, mesh: &'a Mesh) -> AxiFieldProblem<'a> {
        AxiFieldProblem {
            mesh,
            mu_r: &self.mu_r,
            sigma: &self.sigma,
            windings: &self.windings,
            dirichlet: self.dirichlet.as_ref(),
        }
    }
}

#[cfg(test)]
mod tests {
    //! F6 and F5 builders against closed forms (Incropera §3.5 for the heated cylinder; the
    //! coax inductance of Grover / the `stranded_coax_loop` template docs). Expected values
    //! are closed forms, never results of the code under test.

    use super::*;
    use crate::constants::MU_0;
    use crate::thermal::solve_thermal;
    use crate::transient::run_current_driven;
    use std::f64::consts::PI;

    /// Copper-like rod of radius 5 mm, λ = 2 W/(m·K), q = 1e6 W/m³, with the given boundary
    /// conditions on its surface (plus an unused magnetic wall where asked).
    fn rod(conditions: &[(&str, BoundaryKind)]) -> CustomModel {
        let json = serde_json::json!({
            "version": 1,
            "model_kind": { "kind": "planar", "length_z": 1.0 },
            "materials": [ { "name": "m", "lambda": 2.0, "q": 1e6, "sigma": 5.8e7 } ],
            "shapes": [
                { "name": "rod", "material": "m", "type": "circle", "center": [0.0, 0.0], "radius": 5e-3 }
            ]
        });
        let mut m: CustomModel = serde_json::from_value(json).unwrap();
        m.boundary_conditions = conditions
            .iter()
            .map(|(n, k)| BoundaryCondition {
                name: (*n).into(),
                on: BoundarySelection::Shape("rod".into()),
                condition: *k,
            })
            .collect();
        m
    }

    fn centre_temperature(m: &CustomModel) -> (f64, CustomThermal) {
        let built = m.build().unwrap();
        let th = built.thermal().unwrap();
        let s = solve_thermal(&th.problem(built.mesh(), None)).unwrap();
        (
            s.temperature_at(built.mesh(), Point2::new(0.0, 0.0))
                .unwrap(),
            th,
        )
    }

    #[test]
    fn heated_cylinder_with_fixed_surface_temperature_matches_closed_form() {
        // T(0) = T_s + q·R²/(4λ) = 40 + 1e6·25e-6/8 = 43.125 °C (Incropera §3.5).
        let (t0, th) = centre_temperature(&rod(&[(
            "skin",
            BoundaryKind::FixedTemperature { t: 40.0 },
        )]));
        let rise = 1e6 * 25e-6 / 8.0;
        assert!(((t0 - 40.0) / rise - 1.0).abs() < 0.01, "T(0) = {t0}");
        assert_eq!(th.boundary_names, vec!["skin".to_string()]);
        // A model with only Dirichlet conditions uses them as temperatures.
        let (t0, _) =
            centre_temperature(&rod(&[("skin", BoundaryKind::Dirichlet { value: 40.0 })]));
        assert!(((t0 - 40.0) / rise - 1.0).abs() < 0.01, "T(0) = {t0}");
    }

    #[test]
    fn heated_cylinder_with_convection_matches_closed_form() {
        // Surface: T_s = T_amb + q·R/(2h) (energy balance q·πR² = h·2πR·(T_s − T_amb));
        // T(0) = T_s + q·R²/(4λ). The A = 0 wall (Dirichlet 0) is ignored by F6 because the
        // model has a thermal-only condition.
        let (h, t_amb, q, r, lambda) = (50.0, 25.0, 1e6, 5e-3, 2.0);
        let (t0, th) = centre_temperature(&rod(&[
            ("wall", BoundaryKind::Dirichlet { value: 0.0 }),
            ("air", BoundaryKind::Convection { h, t_amb }),
        ]));
        let expected = t_amb + q * r / (2.0 * h) + q * r * r / (4.0 * lambda);
        assert!(
            ((t0 - t_amb) / (expected - t_amb) - 1.0).abs() < 0.01,
            "T(0) = {t0}, {expected}"
        );
        assert_eq!(th.boundary_names, vec!["air".to_string()]);
    }

    #[test]
    fn conductor_materials_carry_their_own_alpha() {
        let mut m = rod(&[("s", BoundaryKind::FixedTemperature { t: 0.0 })]);
        let b = m.build().unwrap();
        let c = b.conductor_materials(3.93e-3).unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].sigma_20, c[0].alpha), (5.8e7, 3.93e-3));
        assert!(b.conductor_materials(f64::NAN).is_err());
        m.materials[0].alpha = Some(4.0e-3);
        let c = m.build().unwrap().conductor_materials(3.93e-3).unwrap();
        assert_eq!(c[0].alpha, 4.0e-3);
        let json = serde_json::to_string(&m).unwrap();
        assert!(json.contains("\"alpha\":0.004"));
        m.materials[0].alpha = Some(f64::INFINITY);
        assert!(format!("{:?}", m.build().unwrap_err()).contains("alpha"));
    }

    #[test]
    fn axisymmetric_hollow_cylinder_matches_the_log_profile() {
        // Wall r_i = 10 mm … r_o = 30 mm, height H = 10 mm, λ = 50 W/(m·K), T_i = 100 °C,
        // T_o = 20 °C, insulated end faces: T(r) = T_i + (T_o − T_i)·ln(r/r_i)/ln(r_o/r_i),
        // Q = 2π·λ·H·(T_i − T_o)/ln(r_o/r_i) (Incropera, 6th ed., §3.3.1).
        let json = serde_json::json!({
            "version": 1,
            "model_kind": { "kind": "axisymmetric" },
            "materials": [ { "name": "steel", "lambda": 50.0, "rho_c": 3.6e6 } ],
            "shapes": [ { "name": "wall", "material": "steel", "type": "rectangle",
                          "x0": 0.01, "y0": 0.0, "x1": 0.03, "y1": 0.01 } ],
            "boundary_conditions": [
                { "name": "inner", "on": { "segment": { "from": [0.01, 0.0], "to": [0.01, 0.01] } },
                  "condition": { "type": "fixed_temperature", "t": 100.0 } },
                { "name": "outer", "on": { "segment": { "from": [0.03, 0.0], "to": [0.03, 0.01] } },
                  "condition": { "type": "fixed_temperature", "t": 20.0 } }
            ],
            "mesh": { "max_element_size": 0.001 }
        });
        let m: CustomModel = serde_json::from_value(json).unwrap();
        let built = m.build().unwrap();
        assert!(format!("{:?}", built.thermal().unwrap_err()).contains("planar"));
        let th = built.thermal_axisymmetric().unwrap();
        let s =
            crate::thermal::solve_thermal_axisymmetric(&th.problem(built.mesh(), None)).unwrap();
        let ln = 3.0_f64.ln();
        let t_mid = s
            .temperature_at(built.mesh(), Point2::new((0.01_f64 * 0.03).sqrt(), 0.005))
            .unwrap();
        assert!((t_mid - 60.0).abs() < 0.2, "T(√(r_i·r_o)) = {t_mid}");
        let q = 2.0 * PI * 50.0 * 0.01 * 80.0 / ln;
        let q_in = s.boundary_heat_w_per_m[0];
        assert!((q_in.abs() / q - 1.0).abs() < 0.01, "Q = {q_in}, {q}");
        assert_eq!(built.rho_c_table().unwrap()[0].1, 3.6e6);
        // A planar model has no axisymmetric data; a material without rho_c no heat capacity.
        let planar = rod(&[("s", BoundaryKind::FixedTemperature { t: 0.0 })])
            .build()
            .unwrap();
        assert!(planar.thermal_axisymmetric().is_err());
        assert!(format!("{:?}", planar.rho_c_table().unwrap_err()).contains("rho_c"));
        let mut bad = m.clone();
        bad.materials[0].rho_c = Some(-1.0);
        assert!(format!("{:?}", bad.build().unwrap_err()).contains("rho_c"));
    }

    #[test]
    fn thermal_inputs_are_checked() {
        let bad_h = rod(&[(
            "air",
            BoundaryKind::Convection {
                h: 0.0,
                t_amb: 25.0,
            },
        )]);
        assert!(format!("{:?}", bad_h.build().unwrap_err()).contains("h must be"));
        let bad_t = rod(&[("s", BoundaryKind::FixedTemperature { t: -300.0 })]);
        assert!(format!("{:?}", bad_t.build().unwrap_err()).contains("-273.15"));
        let none = rod(&[("n", BoundaryKind::Neumann)]).build().unwrap();
        assert!(format!("{:?}", none.thermal().unwrap_err()).contains("missing boundary"));
        let mut no_lambda = rod(&[("s", BoundaryKind::FixedTemperature { t: 0.0 })]);
        no_lambda.materials[0].lambda = None;
        let e = no_lambda.build().unwrap().thermal().unwrap_err();
        assert!(format!("{e:?}").contains("lambda"));
        // JSON form of the new conditions.
        let k: BoundaryKind =
            serde_json::from_str(r#"{"type": "convection", "h": 10.0, "t_amb": 25.0}"#).unwrap();
        assert_eq!(
            k,
            BoundaryKind::Convection {
                h: 10.0,
                t_amb: 25.0
            }
        );
        let k: BoundaryKind =
            serde_json::from_str(r#"{"type": "fixed_temperature", "t": 40.0}"#).unwrap();
        assert_eq!(k, BoundaryKind::FixedTemperature { t: 40.0 });
    }

    /// Coax a = 1 mm, b = 3 mm, c = 4 mm with `kind` conductors (+ inner, − return), A = 0 on
    /// the outer surface, l_z = 0.5 m.
    fn coax(kind: &str) -> CustomModel {
        let k = if kind == "solid" {
            serde_json::json!({ "kind": "solid" })
        } else {
            serde_json::json!({ "kind": "stranded", "turns": 10.0 })
        };
        let mut go = serde_json::json!({ "name": "go", "coil": "loop", "shapes": ["inner"], "direction": "positive" });
        let mut back = serde_json::json!({ "name": "back", "coil": "loop", "shapes": ["shield"], "direction": "negative" });
        for c in [&mut go, &mut back] {
            for (key, v) in k.as_object().unwrap() {
                c[key] = v.clone();
            }
        }
        serde_json::from_value(serde_json::json!({
            "version": 1,
            "model_kind": { "kind": "planar", "length_z": 0.5 },
            "materials": [ { "name": "cu", "sigma": 5.8e7 }, { "name": "air" } ],
            "shapes": [
                { "name": "inner", "material": "cu", "type": "circle", "center": [0.0, 0.0], "radius": 1e-3 },
                { "name": "gap", "material": "air", "type": "circle", "center": [0.0, 0.0], "radius": 3e-3 },
                { "name": "shield", "material": "cu", "type": "circle", "center": [0.0, 0.0], "radius": 4e-3 }
            ],
            "boundary_conditions": [
                { "name": "wall", "on": { "shape": "shield" }, "condition": { "type": "dirichlet", "value": 0.0 } }
            ],
            "conductors": [go, back],
            "mesh": { "max_element_size": 2.5e-4 }
        }))
        .unwrap()
    }

    #[test]
    fn electrostatics_follows_the_model_kind() {
        // Cylindrical capacitor in the r–z plane: rod, dielectric, grounded shell (nested).
        let model: CustomModel = serde_json::from_value(serde_json::json!({
            "version": 1,
            "model_kind": { "kind": "axisymmetric" },
            "materials": [ { "name": "cu", "sigma": 5.8e7 }, { "name": "pe", "eps_r": 2.25 } ],
            "shapes": [
                { "name": "rod", "material": "cu", "type": "rectangle", "x0": 0.0, "y0": 0.0, "x1": 1e-3, "y1": 5e-3 },
                { "name": "gap", "material": "pe", "type": "rectangle", "x0": 0.0, "y0": 0.0, "x1": 3e-3, "y1": 5e-3 },
                { "name": "shell", "material": "cu", "type": "rectangle", "x0": 0.0, "y0": 0.0, "x1": 4e-3, "y1": 5e-3 }
            ],
            "electrodes": [
                { "name": "core", "shapes": ["rod"], "voltage": 1.0 },
                { "name": "gnd", "shapes": ["shell"], "ground": true }
            ]
        }))
        .unwrap();
        let b = model.build().unwrap();
        assert!(b.axisymmetric_electrostatic_problem().is_ok());
        let e = b.electrostatic_problem().unwrap_err();
        assert!(e.to_string().contains("needs a planar model"), "{e}");
        let planar = coax("stranded").build().unwrap();
        let e = planar.axisymmetric_electrostatic_problem().unwrap_err();
        assert!(e.to_string().contains("needs an axisymmetric model"), "{e}");
    }

    #[test]
    fn bh_curve_is_optional_and_drives_the_nonlinear_solvers() {
        // Old JSON (no bh_curve) round-trips without the key.
        let plain = coax("stranded");
        let text = serde_json::to_string(&plain).unwrap();
        assert!(!text.contains("bh_curve"));
        // The gap material gets the straight line B = μ0·H (a linear curve with μ_r = 1): the
        // non-linear F2 and F5 must give the closed-form coax values of the stranded loop
        // (L' of the stranded_coax_loop docs, N = 10, l_z = 0.5 m).
        let mut m = plain.clone();
        m.materials[1].bh_curve =
            Some(serde_json::from_value(serde_json::json!([[1000.0, MU_0 * 1000.0]])).unwrap());
        let text = serde_json::to_string(&m).unwrap();
        assert!(text.contains("\"bh_curve\""));
        let back: CustomModel = serde_json::from_str(&text).unwrap();
        assert_eq!(back, m);
        let bad = text.replace(&format!("{}", MU_0 * 1000.0), "-1.0");
        assert!(serde_json::from_str::<CustomModel>(&bad).is_err());

        let (a, b, c, n, l_z): (f64, f64, f64, f64, f64) = (1e-3, 3e-3, 4e-3, 10.0, 0.5);
        let (b2, c2) = (b * b, c * c);
        let l_per_m = MU_0 / (8.0 * PI)
            + MU_0 / (2.0 * PI) * (b / a).ln()
            + MU_0 / (2.0 * PI)
                * (c2 * c2 * (c / b).ln() / (c2 - b2).powi(2)
                    - (3.0 * c2 - b2) / (4.0 * (c2 - b2)));
        let built = m.build().unwrap();
        assert_eq!(built.bh_curves().len(), 1);
        let p = built.nonlinear_magnetostatic_problem().unwrap();
        let sol = crate::nonlinear::solve_nonlinear(
            &p,
            &[2.0],
            &crate::nonlinear::NewtonOptions::default(),
        )
        .unwrap();
        let l_diff = sol.l_differential_h_per_m[0][0];
        assert!((l_diff / (n * n * l_per_m) - 1.0).abs() < 0.01, "{l_diff}");
        let tr = built.transient(&[("loop".into(), 0.1)]).unwrap();
        assert_eq!(tr.bh.len(), 1);
        let problem = tr.problem(built.mesh());
        let mut dev =
            crate::transient::FieldCircuitDevice::new_nonlinear(&problem, &tr.bh, 0.0).unwrap();
        assert!(dev.is_nonlinear());
        let rec = crate::transient::drive(&mut dev, 1e-6, &[vec![2.0], vec![2.0]]).unwrap();
        let l = n * n * l_z * l_per_m;
        let w = *rec.w_mag_j.last().unwrap();
        assert!((w / (0.5 * l * 4.0) - 1.0).abs() < 0.01, "W {w}");
        assert!(rec.newton_iterations >= 2);
    }

    /// Between the conductors of a coax H = N·I/(2π·r) for any material (Ampère's law). The gap has the
    /// curve B = 5·μ0·H up to 1 kA/m and continues with μ0, so B follows in closed form far from the knee.
    #[test]
    fn stray_field_follows_the_bh_curve() {
        let mut m = coax("stranded");
        let knee = 5.0 * MU_0 * 1000.0;
        let curve = [
            [500.0, 0.5 * knee],
            [1000.0, knee],
            [2000.0, knee + MU_0 * 1000.0],
        ];
        m.materials[1].bh_curve = Some(serde_json::from_value(serde_json::json!(curve)).unwrap());
        let built = m.build().unwrap();
        // N = 10, r = 2 mm: 398 A/m and 7958 A/m.
        for i in [0.5, 10.0] {
            let h = 10.0 * i / (2.0 * PI * 2e-3);
            let want = (5.0 * MU_0 * h).min(knee + MU_0 * (h - 1000.0));
            let field = built.stray_field(None, 50.0, i).unwrap();
            let b = field.at(&[Point2 { x: 2e-3, y: 0.0 }]).unwrap()[0].b_abs_t;
            assert!((b / want - 1.0).abs() < 0.03, "{i} A: {b} T, {want} T");
        }
    }

    #[test]
    fn stranded_coax_transient_stores_the_closed_form_energy() {
        // Stranded windings have no eddy currents: at a constant current the field is the
        // static one, W = ½·L·i² with L = N²·l_z·L' (coax L' of the stranded_coax_loop docs).
        let (a, b, c, n, l_z): (f64, f64, f64, f64, f64) = (1e-3, 3e-3, 4e-3, 10.0, 0.5);
        let (b2, c2) = (b * b, c * c);
        let l_per_m = MU_0 / (8.0 * PI)
            + MU_0 / (2.0 * PI) * (b / a).ln()
            + MU_0 / (2.0 * PI)
                * (c2 * c2 * (c / b).ln() / (c2 - b2).powi(2)
                    - (3.0 * c2 - b2) / (4.0 * (c2 - b2)));
        let l = n * n * l_z * l_per_m;
        let built = coax("stranded").build().unwrap();
        let tr = built.transient(&[("loop".into(), 0.1)]).unwrap();
        assert_eq!(tr.windings.len(), 1);
        assert_eq!(tr.windings[0].stranded.len(), 2);
        assert!(tr.windings[0].solid.is_empty());
        assert!(tr.windings[0].stranded[0].positive && !tr.windings[0].stranded[1].positive);
        assert_eq!(tr.length_z, 0.5);
        let rec = run_current_driven(
            &tr.problem(built.mesh()),
            1e-6,
            &[vec![2.0], vec![2.0]],
            0.0,
        )
        .unwrap();
        let w = *rec.w_mag_j.last().unwrap();
        assert!(
            (w / (0.5 * l * 4.0) - 1.0).abs() < 0.01,
            "W {w} vs {}",
            0.5 * l * 4.0
        );
    }

    #[test]
    fn solid_coax_transient_maps_solid_conductors() {
        let built = coax("solid").build().unwrap();
        let tr = built.transient(&[("loop".into(), 0.0)]).unwrap();
        let w = &tr.windings[0];
        assert_eq!(w.solid.len(), 2);
        assert!(w.stranded.is_empty());
        assert_eq!(w.solid[0].regions, vec![built.region_id("inner").unwrap()]);
        assert!(w.solid[0].positive && !w.solid[1].positive);
        assert!(built.transient(&[]).is_err());
        assert!(built.transient(&[("nope".into(), 0.0)]).is_err());
        assert!(built
            .transient(&[("loop".into(), 0.0), ("loop".into(), 0.0)])
            .is_err());
    }
}
