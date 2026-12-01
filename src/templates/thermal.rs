//! Heat-conduction (F6, planar) templates: an insulated round wire with a convective surface
//! and a busbar on a heat-spreading plate (V12-FEM-01).
//!
//! Every template has one conductor material ([`CONDUCTOR`]) that carries the heat source
//! (a uniform q, or the ohmic loss of the electro-thermal DC solve).

use jouleon_core::{Error, Result};

use super::{annulus, centred, circle_segments, disk, increasing, mesh_options, positive};
use crate::eddy::{
    solve_eddy_current_tracked, DirichletBoundary, EddyConductor, EddyCurrentProblem,
};
use crate::field_map::FieldMaps;
use crate::geometry::{Geometry, MaterialId, ModelKind, Point2, Polygon, Region, RegionId};
use crate::mesh::{mesh_geometry, Mesh, MeshOptions};
use crate::observe::{Observer, Tracker};
use crate::thermal::{
    eddy_heat_source, solve_electro_thermal, solve_electro_thermal_observed, solve_thermal,
    solve_thermal_tracked, thermal_field_maps, BoundarySelection, ConductorMaterial,
    ElectroThermalOptions, ElectroThermalProblem, ElectroThermalSolution, ThermalBoundary,
    ThermalCondition, ThermalProblem, ThermalSolution,
};

/// Material of the heat-producing conductor in every thermal template.
pub const CONDUCTOR: MaterialId = MaterialId(0);
/// Material of the electrical insulation (wire insulation, thermal interface layer).
pub const INSULATION: MaterialId = MaterialId(1);
/// Material of the heat-spreading plate.
pub const PLATE: MaterialId = MaterialId(2);

/// Maximum number of uniform refinements in the [`ThermalModel`] solves.
pub const MAX_THERMAL_REFINEMENT: u32 = 4;

const PLANAR: ModelKind = ModelKind::Planar { length_z: 1.0 };

/// Result of [`ThermalModel::solve_losses_observed`]: the temperature field of the F3 loss and
/// the loop resistance that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalLossSolution {
    /// Temperature field with the loss density as source.
    pub thermal: ThermalSolution,
    /// Loop resistance per unit length R' of the F3 solve at σ, Ω/m (loss = I_rms²·R').
    pub r_ohm_per_m: f64,
}

/// The F3 data of a thermal template (see [`ThermalModel::solve_losses_observed`]).
struct EddySetup {
    mu_r: Vec<(MaterialId, f64)>,
    dirichlet: DirichletBoundary,
    conductors: [EddyConductor; 1],
}

/// A ready-to-solve heat-conduction model (per unit length).
#[derive(Debug, Clone, PartialEq)]
pub struct ThermalModel {
    /// Geometry (planar, per unit length).
    pub geometry: Geometry,
    /// Thermal conductivity λ in W/(m·K) per material.
    pub lambda: Vec<(MaterialId, f64)>,
    /// Boundary conditions (first owner wins on shared edges, see
    /// [`ThermalProblem::boundaries`]).
    pub boundaries: Vec<ThermalBoundary>,
    /// Regions of the conductor (material [`CONDUCTOR`]).
    pub conductor_regions: Vec<RegionId>,
    /// Mesh options at the template's fineness.
    pub mesh_options: MeshOptions,
    /// Physical circles (centre in m, radius in m) for [`super::refine_uniform_on_circles`].
    pub circles: Vec<(Point2, f64)>,
}

impl ThermalModel {
    /// The model mesh after `refinements` uniform refinements (0 … [`MAX_THERMAL_REFINEMENT`];
    /// circles re-sampled on the true circles, h halves per level).
    ///
    /// Errors ([`Error::InvalidParameter`]): `refinements` out of range, meshing and
    /// refinement errors.
    pub fn mesh(&self, refinements: u32) -> Result<Mesh> {
        if refinements > MAX_THERMAL_REFINEMENT {
            return Err(Error::InvalidParameter(format!(
                "refinement must be 0 ... {MAX_THERMAL_REFINEMENT}, got {refinements}"
            )));
        }
        let mesh = mesh_geometry(&self.geometry, &self.mesh_options)?;
        super::refine_uniform_on_circles(&mesh, &self.circles, refinements)
    }

    fn problem<'a>(&'a self, mesh: &'a Mesh, q: &'a [(MaterialId, f64)]) -> ThermalProblem<'a> {
        ThermalProblem {
            mesh,
            lambda: &self.lambda,
            q,
            q_triangle: None,
            boundaries: &self.boundaries,
        }
    }

    /// The F3 problem data of the losses on this model: its own mesh and conductor
    /// (+z), μ_r = 1 for every material and A = 0 on the whole domain boundary (at f > 0 the
    /// boundary acts as a closed return around the model).
    fn eddy_setup(&self) -> EddySetup {
        EddySetup {
            mu_r: self.lambda.iter().map(|&(m, _)| (m, 1.0)).collect(),
            dirichlet: DirichletBoundary::Regions(
                self.geometry.regions.iter().map(|r| r.id).collect(),
            ),
            conductors: [EddyConductor {
                regions: self.conductor_regions.clone(),
                positive: true,
            }],
        }
    }

    /// Uniform source on `mesh` (a mesh of [`ThermalModel::mesh`]): as
    /// [`ThermalModel::solve`] with a progress observer ([`crate::observe`]).
    ///
    /// Errors: those of [`solve_thermal`], plus [`Error::Cancelled`].
    pub fn solve_uniform_observed(
        &self,
        mesh: &Mesh,
        q_conductor: f64,
        observer: Observer<'_>,
    ) -> Result<ThermalSolution> {
        let mut t = Tracker::new(observer, 1);
        let q = [(CONDUCTOR, q_conductor)];
        let s = solve_thermal_tracked(&self.problem(mesh, &q), &mut t)?;
        t.finish()?;
        Ok(s)
    }

    /// "Losses on the thermal template": the F3 loss of the RMS current `current_rms` (A,
    /// finite) at `f_hz` (Hz, finite, ≥ 0; 0 = DC) in the conductor with the constant σ =
    /// `sigma` (S/m, finite, > 0) heats the model on `mesh` (a mesh of [`ThermalModel::mesh`]).
    /// The F3 problem uses the model's own mesh, μ_r = 1 and A = 0 on the whole domain
    /// boundary; the source is [`eddy_heat_source`] (time average ½·|Ĵ|²/σ of the peak phasor
    /// √2·I_rms). Progress: two observer steps, the F3 solve (step 0) and the F6 solve (step 1).
    ///
    /// Errors: those of [`crate::eddy::solve_eddy_current`], [`eddy_heat_source`] and
    /// [`solve_thermal`], plus [`Error::Cancelled`].
    pub fn solve_losses_observed(
        &self,
        mesh: &Mesh,
        sigma: f64,
        f_hz: f64,
        current_rms: f64,
        observer: Observer<'_>,
    ) -> Result<ThermalLossSolution> {
        let mut t = Tracker::new(observer, 2);
        let e = self.eddy_setup();
        let sigma = [(CONDUCTOR, sigma)];
        let eddy = EddyCurrentProblem {
            mesh,
            mu_r: &e.mu_r,
            sigma: &sigma,
            conductors: &e.conductors,
            dirichlet: &e.dirichlet,
            frequency: f_hz,
        };
        t.begin_step(0)?;
        let es = solve_eddy_current_tracked(&eddy, &mut t)?;
        let heat = eddy_heat_source(&eddy, &es, current_rms)?;
        t.begin_step(1)?;
        let thermal = {
            solve_thermal_tracked(
                &ThermalProblem {
                    mesh,
                    lambda: &self.lambda,
                    q: &[],
                    q_triangle: Some(&heat),
                    boundaries: &self.boundaries,
                },
                &mut t,
            )?
        };
        t.finish()?;
        Ok(ThermalLossSolution {
            thermal,
            r_ohm_per_m: es.r_ohm_per_m,
        })
    }

    /// Electro-thermal fixed point on `mesh` (a mesh of [`ThermalModel::mesh`]) at `f_hz` (Hz,
    /// finite, ≥ 0) for the RMS current `current_rms` (A) with σ(T) =
    /// `sigma_20`/(1 + `alpha`·(T − 20 °C)) (S/m, 1/K) in the conductor; the F3 problem as in
    /// [`ThermalModel::solve_losses_observed`]. Progress as
    /// [`solve_electro_thermal_observed`].
    ///
    /// Errors: those of [`solve_electro_thermal_observed`].
    #[allow(clippy::too_many_arguments)]
    pub fn solve_electro_thermal_observed(
        &self,
        mesh: &Mesh,
        sigma_20: f64,
        alpha: f64,
        f_hz: f64,
        current_rms: f64,
        options: &ElectroThermalOptions,
        observer: Observer<'_>,
    ) -> Result<ElectroThermalSolution> {
        let e = self.eddy_setup();
        solve_electro_thermal_observed(
            &ElectroThermalProblem {
                mesh,
                lambda: &self.lambda,
                q: &[],
                boundaries: &self.boundaries,
                mu_r: &e.mu_r,
                conductor_materials: &[ConductorMaterial {
                    material: CONDUCTOR,
                    sigma_20,
                    alpha,
                }],
                conductors: &e.conductors,
                dirichlet: &e.dirichlet,
                frequency: f_hz,
                current_rms,
            },
            options,
            observer,
        )
    }

    /// Temperature field for the uniform heat source density `q_conductor` (W/m³, finite) in
    /// the conductor, on the mesh of [`ThermalModel::mesh`] at `refinements`.
    ///
    /// Errors: those of [`ThermalModel::mesh`] and [`solve_thermal`].
    pub fn solve(&self, q_conductor: f64, refinements: u32) -> Result<ThermalSolution> {
        let mesh = self.mesh(refinements)?;
        solve_thermal(&self.problem(&mesh, &[(CONDUCTOR, q_conductor)]))
    }

    /// Field maps of [`ThermalModel::solve`] ([`thermal_field_maps`]: triangle-mean and nodal
    /// temperature in °C, isotherms from the nodal field) with a progress observer
    /// ([`crate::observe`]; [`crate::observe::Control::Stop`] → [`Error::Cancelled`]), both
    /// decimated to at most `max_triangles` for display.
    ///
    /// Errors: those of [`ThermalModel::solve`], [`thermal_field_maps`] and
    /// [`crate::field_map::FieldMap::decimate`], plus [`Error::Cancelled`].
    pub fn field_map_observed(
        &self,
        q_conductor: f64,
        refinements: u32,
        max_triangles: Option<usize>,
        observer: Observer<'_>,
    ) -> Result<FieldMaps> {
        let mut t = Tracker::new(observer, 1);
        let mesh = self.mesh(refinements)?;
        t.report(0.0, 0)?;
        let q = [(CONDUCTOR, q_conductor)];
        let s = solve_thermal_tracked(&self.problem(&mesh, &q), &mut t)?;
        let maps = thermal_field_maps(&mesh, &s, refinements)?.decimated(max_triangles)?;
        t.finish()?;
        Ok(maps)
    }

    /// Electro-thermal DC fixed point ([`solve_electro_thermal`] at f = 0) for the DC current
    /// `current` (A) through the conductor with σ(T) = `sigma_20`/(1 + `alpha`·(T − 20 °C))
    /// (S/m, 1/K), on the mesh at `refinements`. The F3 problem uses μ_r = 1 everywhere and
    /// A = 0 on the whole domain boundary; at DC that only affects the field, not the uniform
    /// current density or the loss. For AC losses solve an F3 template with air around the
    /// conductor and couple with [`crate::thermal::eddy_heat_source`] or
    /// [`solve_electro_thermal`] directly.
    ///
    /// Errors: those of [`ThermalModel::mesh`] and [`solve_electro_thermal`].
    pub fn solve_electro_thermal_dc(
        &self,
        current: f64,
        sigma_20: f64,
        alpha: f64,
        refinements: u32,
        options: &ElectroThermalOptions,
    ) -> Result<ElectroThermalSolution> {
        let mesh = self.mesh(refinements)?;
        let e = self.eddy_setup();
        solve_electro_thermal(
            &ElectroThermalProblem {
                mesh: &mesh,
                lambda: &self.lambda,
                q: &[],
                boundaries: &self.boundaries,
                mu_r: &e.mu_r,
                conductor_materials: &[ConductorMaterial {
                    material: CONDUCTOR,
                    sigma_20,
                    alpha,
                }],
                conductors: &e.conductors,
                dirichlet: &e.dirichlet,
                frequency: 0.0,
                current_rms: current,
            },
            options,
        )
    }
}

/// Round wire of radius `r_wire` (m, material [`CONDUCTOR`], λ = `lambda_wire`) in an
/// insulation annulus up to `r_insulation` (m, material [`INSULATION`], λ =
/// `lambda_insulation`, W/(m·K)), with convection h (W/(m²·K)) to `t_amb_c` (°C) on the outer
/// surface. Region 0 is the wire, region 1 the insulation. Mesh `fineness` dimensionless in
/// (0, 16] (circles with 256·fineness segments).
///
/// Closed form for a uniform source q in the wire (Incropera §3.3, §3.5), Q' = q·π·r1²:
/// T(0) = T_amb + Q'/(2π·r2·h) + Q'/(2π·λ2)·ln(r2/r1) + q·r1²/(4λ1).
///
/// Errors ([`Error::InvalidParameter`]): radii not 0 < r_wire < r_insulation, λ or h not finite
/// and > 0, a temperature not finite, fineness out of range.
pub fn insulated_round_wire(
    r_wire: f64,
    r_insulation: f64,
    lambda_wire: f64,
    lambda_insulation: f64,
    h: f64,
    t_amb_c: f64,
    fineness: f64,
) -> Result<ThermalModel> {
    increasing(&[r_wire, r_insulation], "r_wire < r_insulation in m")?;
    positive(lambda_wire, "lambda_wire in W/(m·K)")?;
    positive(lambda_insulation, "lambda_insulation in W/(m·K)")?;
    positive(h, "h in W/(m^2·K)")?;
    if !t_amb_c.is_finite() {
        return Err(Error::InvalidParameter(format!(
            "t_amb must be finite, got {t_amb_c} °C"
        )));
    }
    let n = circle_segments(fineness)?;
    let regions = vec![
        disk(0, CONDUCTOR.0, r_wire, n)?,
        annulus(1, INSULATION.0, r_wire, r_insulation, n)?,
    ];
    Ok(ThermalModel {
        geometry: Geometry::new(PLANAR, regions)?,
        lambda: vec![(CONDUCTOR, lambda_wire), (INSULATION, lambda_insulation)],
        boundaries: vec![ThermalBoundary {
            selection: BoundarySelection::Regions(vec![RegionId(1)]),
            condition: ThermalCondition::Convection { h, t_amb_c },
        }],
        conductor_regions: vec![RegionId(0)],
        mesh_options: mesh_options(r_insulation / (16.0 * fineness)),
        circles: centred(&[r_wire, r_insulation]),
    })
}

/// Dimensions (m), conductivities (W/(m·K)) and boundary data of [`busbar_on_plate`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BusbarOnPlate {
    /// Busbar width in m (> 0).
    pub width: f64,
    /// Busbar thickness in m (> 0).
    pub thickness: f64,
    /// Thickness of the insulation (thermal interface) layer under the busbar, m (> 0).
    pub insulation_thickness: f64,
    /// Plate width in m (> `width`).
    pub plate_width: f64,
    /// Plate thickness in m (> 0).
    pub plate_thickness: f64,
    /// λ of the busbar in W/(m·K) (> 0), e.g. 390 for copper.
    pub lambda_bar: f64,
    /// λ of the insulation layer in W/(m·K) (> 0).
    pub lambda_insulation: f64,
    /// λ of the plate in W/(m·K) (> 0), e.g. 200 for aluminium.
    pub lambda_plate: f64,
    /// Heat transfer coefficient of all free surfaces in W/(m²·K) (> 0).
    pub h: f64,
    /// Ambient temperature of the free surfaces in °C (finite).
    pub t_amb_c: f64,
    /// Temperature of the plate's bottom face (heat sink) in °C (finite).
    pub t_sink_c: f64,
}

/// Busbar on a heat-spreading plate: the plate (region 2, material [`PLATE`]) spans
/// x ∈ [−W/2, W/2], y ∈ [−t_p, 0]; the insulation layer (region 1, [`INSULATION`]) and the
/// busbar (region 0, [`CONDUCTOR`]) sit centred on it, x ∈ [−w/2, w/2], y ∈ [0, d] and
/// [d, d + t]. The plate's bottom face is held at `t_sink_c` (first boundary), every other
/// outer surface convects to `t_amb_c` (second boundary). Mesh `fineness` in (0, 16] divides
/// the element size min(w/8, t/2, t_p/2).
///
/// No closed form exists (2D spreading); bound: with t_amb = t_sink, the mean busbar rise for
/// a uniform q is at most that of the adiabatic 1D column under the busbar (Thomson's
/// principle, extra conduction paths only lower the compliance ∫q·ΔT dA).
///
/// Errors ([`Error::InvalidParameter`]): a dimension, λ or h not finite and > 0, the plate not
/// wider than the busbar, a temperature not finite, fineness out of range.
pub fn busbar_on_plate(p: &BusbarOnPlate, fineness: f64) -> Result<ThermalModel> {
    let w = positive(p.width, "width in m")?;
    let t = positive(p.thickness, "thickness in m")?;
    let d = positive(p.insulation_thickness, "insulation_thickness in m")?;
    let wp = positive(p.plate_width, "plate_width in m")?;
    let tp = positive(p.plate_thickness, "plate_thickness in m")?;
    positive(p.lambda_bar, "lambda_bar in W/(m·K)")?;
    positive(p.lambda_insulation, "lambda_insulation in W/(m·K)")?;
    positive(p.lambda_plate, "lambda_plate in W/(m·K)")?;
    positive(p.h, "h in W/(m^2·K)")?;
    if wp <= w {
        return Err(Error::InvalidParameter(format!(
            "plate_width {wp} m must exceed the busbar width {w} m"
        )));
    }
    if !(p.t_amb_c.is_finite() && p.t_sink_c.is_finite()) {
        return Err(Error::InvalidParameter(
            "t_amb and t_sink must be finite (°C)".into(),
        ));
    }
    circle_segments(fineness)?;
    let pt = Point2::new;
    let (hw, hp) = (0.5 * w, 0.5 * wp);
    let plate = Polygon::new(vec![
        pt(-hp, -tp),
        pt(hp, -tp),
        pt(hp, 0.0),
        pt(hw, 0.0),
        pt(-hw, 0.0),
        pt(-hp, 0.0),
    ])?;
    let regions = vec![
        Region::new(
            RegionId(0),
            CONDUCTOR,
            Polygon::rectangle(-hw, d, hw, d + t)?,
        ),
        Region::new(
            RegionId(1),
            INSULATION,
            Polygon::rectangle(-hw, 0.0, hw, d)?,
        ),
        Region::new(RegionId(2), PLATE, plate),
    ];
    let h_el = (w / 8.0).min(t / 2.0).min(tp / 2.0) / fineness;
    Ok(ThermalModel {
        geometry: Geometry::new(PLANAR, regions)?,
        lambda: vec![
            (CONDUCTOR, p.lambda_bar),
            (INSULATION, p.lambda_insulation),
            (PLATE, p.lambda_plate),
        ],
        boundaries: vec![
            ThermalBoundary {
                selection: BoundarySelection::Segment {
                    from: pt(-hp, -tp),
                    to: pt(hp, -tp),
                },
                condition: ThermalCondition::FixedTemperature { t_c: p.t_sink_c },
            },
            ThermalBoundary {
                selection: BoundarySelection::Regions(vec![RegionId(0), RegionId(1), RegionId(2)]),
                condition: ThermalCondition::Convection {
                    h: p.h,
                    t_amb_c: p.t_amb_c,
                },
            },
        ],
        conductor_regions: vec![RegionId(0)],
        mesh_options: mesh_options(h_el),
        circles: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observe::{Control, SolveProgress};

    #[test]
    fn field_map_observed_reports_and_decimates() {
        let m = insulated_round_wire(1e-3, 1.5e-3, 400.0, 0.2, 10.0, 25.0, 0.25).unwrap();
        let mut calls = 0;
        let mut obs = |_: SolveProgress| {
            calls += 1;
            Control::Continue
        };
        let maps = m.field_map_observed(1e6, 1, Some(500), &mut obs).unwrap();
        assert!(calls > 1);
        assert!(maps.map.triangles.len() <= 500);
        assert_eq!(maps.map.unit, "°C");
        assert!(maps.nodal.min >= 25.0);
        assert!(!maps.nodal.iso_lines(&maps.nodal.iso_levels(3)).unwrap()[0]
            .segments
            .is_empty());
        let mut stop = |_: SolveProgress| Control::Stop;
        assert_eq!(
            m.field_map_observed(1e6, 0, None, &mut stop),
            Err(Error::Cancelled)
        );
    }

    #[test]
    fn losses_on_the_template_match_the_dc_closed_form() {
        // DC current I = 20 A in the wire (σ = 5.8e7 S/m): uniform J = I/S over the meshed
        // (polygonal) wire area S, so R' = 1/(σ·S) and the source is the uniform
        // q = I²/(σ·S²) of the constant-source solve (Joule heating, ½·|Ĵ|²/σ with Î = √2·I).
        let m = insulated_round_wire(1e-3, 1.5e-3, 400.0, 0.2, 10.0, 25.0, 0.25).unwrap();
        let mesh = m.mesh(0).unwrap();
        let s_wire = mesh.region_area(RegionId(0));
        let (sigma, i) = (5.8e7, 20.0);
        let mut steps = Vec::new();
        let mut obs = |p: SolveProgress| {
            steps.push((p.step, p.steps));
            Control::Continue
        };
        let l = m
            .solve_losses_observed(&mesh, sigma, 0.0, i, &mut obs)
            .unwrap();
        assert!((l.r_ohm_per_m * sigma * s_wire - 1.0).abs() < 1e-9);
        let q = i * i / (sigma * s_wire * s_wire);
        let u = m
            .solve_uniform_observed(&mesh, q, &mut |_| Control::Continue)
            .unwrap();
        assert!((l.thermal.t_max_c - u.t_max_c).abs() < 1e-6 * (u.t_max_c - 25.0));
        assert!((l.thermal.source_w_per_m - i * i / (sigma * s_wire)).abs() < 1e-9);
        assert!(steps.contains(&(0, 2)) && steps.contains(&(1, 2)));
        let e = m
            .solve_electro_thermal_observed(
                &mesh,
                sigma,
                0.0,
                0.0,
                i,
                &ElectroThermalOptions::default(),
                &mut |_| Control::Continue,
            )
            .unwrap();
        assert!((e.r_ohm_per_m - l.r_ohm_per_m).abs() < 1e-12 * l.r_ohm_per_m);
        let mut stop = |_: SolveProgress| Control::Stop;
        assert_eq!(
            m.solve_losses_observed(&mesh, sigma, 0.0, i, &mut stop),
            Err(Error::Cancelled)
        );
    }

    #[test]
    fn templates_reject_bad_input() {
        assert!(insulated_round_wire(2e-3, 1e-3, 400.0, 0.2, 10.0, 25.0, 1.0).is_err());
        assert!(insulated_round_wire(1e-3, 2e-3, 0.0, 0.2, 10.0, 25.0, 1.0).is_err());
        assert!(insulated_round_wire(1e-3, 2e-3, 400.0, 0.2, 10.0, f64::NAN, 1.0).is_err());
        assert!(insulated_round_wire(1e-3, 2e-3, 400.0, 0.2, 10.0, 25.0, 0.0).is_err());
        let ok = insulated_round_wire(1e-3, 2e-3, 400.0, 0.2, 10.0, 25.0, 0.25).unwrap();
        assert!(ok.mesh(MAX_THERMAL_REFINEMENT + 1).is_err());
        let p = BusbarOnPlate {
            width: 0.02,
            thickness: 0.003,
            insulation_thickness: 2e-4,
            plate_width: 0.06,
            plate_thickness: 0.005,
            lambda_bar: 390.0,
            lambda_insulation: 1.0,
            lambda_plate: 200.0,
            h: 10.0,
            t_amb_c: 40.0,
            t_sink_c: 40.0,
        };
        assert!(busbar_on_plate(&p, 1.0).is_ok());
        assert!(busbar_on_plate(
            &BusbarOnPlate {
                plate_width: 0.02,
                ..p
            },
            1.0
        )
        .is_err());
        assert!(busbar_on_plate(&BusbarOnPlate { h: -1.0, ..p }, 1.0).is_err());
    }
}
