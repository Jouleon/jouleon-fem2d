//! # jouleon-fem2d
//!
//! 2D finite-element field solver of Jouleon (planar and axisymmetric). Pure Rust, no I/O,
//! no threads, so it builds for desktop, mobile and WebAssembly.
//!
//! Current contents:
//! - [`geometry`]: points, polygons, regions with material tags and holes, model kind.
//! - [`mesh`]: constrained Delaunay triangulation with quality refinement (minimum angle,
//!   maximum area), region tagging, uniform (red) refinement (P5-FEM-00, P5-FEM-01).
//! - [`fe`]: P1 triangle (shape-function gradients, element stiffness), degree-4 quadrature.
//! - [`sparse`]: CSR matrix, conjugate gradients and COCG with the IC(0) (default) or Jacobi
//!   preconditioner (V20-FEM-01); the formulations use a complete sparse factorisation (nested
//!   dissection, multifrontal; module `direct`) with these solvers as residual test and fallback.
//! - [`poisson`]: assembly and Dirichlet solve of −∇·(k∇u) = f, L2/H1 error norms.
//! - [`verification`]: manufactured-solution convergence studies (P5-FEM-01), observed order
//!   and Richardson extrapolation of refinement studies (P5-AI-05).
//! - [`constants`]: ε0 and μ0 (CODATA 2018).
//! - [`electrostatics`]: F4 planar, Maxwell capacitance matrix by residual charge (P5-FEM-02).
//! - [`magnetostatics`]: F2 planar with current-driven (solid or stranded) conductors,
//!   inductance matrix by flux linkage, DC resistance (P5-FEM-03).
//! - [`eddy`]: F3 time-harmonic eddy currents with current-driven solid conductors, R_ac(f),
//!   L(f), complex symmetric solve (P5-FEM-04).
//! - [`current_flow`]: F1 planar stationary current flow, resistance between two electrodes
//!   (P5-FEM-07).
//! - [`templates`]: parametric models (coax, concentric shells, parallel plate, coax loop,
//!   toroid top view, round wire, tube, slot conductor, two wires, foil winding, busbar) with a
//!   mesh fineness that re-samples curved boundaries at every level; R_ac(f) sweeps
//!   ([`templates::rac_sweep`], P5-FEM-09).
//! - [`field_map`]: per-triangle field maps for display (|J|, loss density, |B|, A_z, |E|, φ),
//!   nodal potentials with iso-lines (flux lines of A_z) and decimation that always meets the
//!   display cap (un-refinement, then edge collapse; P5-FEM-09, BETA-FEM-01).
//! - [`transient`]: F5 transient magnetodynamics (backward Euler) with solid, stranded and
//!   floating conductors as a field-circuit device of the core MNA solver (V12-FEM-02).
//! - [`custom`]: free geometry input, a serializable (JSON) model of named shapes, materials,
//!   boundary conditions, conductors and electrodes, built into geometry, mesh and the F2, F3
//!   and F4 problems (V12-FEM-03).
//! - [`gmsh`]: import of Gmsh `.msh` ASCII files (v4.1 and v2.2, file text only) into a
//!   [`Mesh`] with physical groups as regions (V12-FEM-03).
//! - [`dxf`]: import of 2D DXF drawings (ASCII, file text only) as closed shapes for [`custom`].
//! - [`thermal`]: F6 planar steady-state heat conduction (fixed temperature, convection,
//!   adiabatic), heat flow per boundary, F3 → F6 coupling and the electro-thermal σ(T) fixed
//!   point (V12-FEM-01); axisymmetric F6, σ(T) per conductor region, heat-flux density,
//!   edge-list boundaries (V20-FEM-02).
//! - [`axisymmetric_transient`]: axisymmetric F5 (solid rings and stranded coils, current
//!   driven, backward Euler; V20-FEM-02).
//! - [`thermal_transient`]: transient F6 (backward Euler / Crank–Nicolson, planar and
//!   axisymmetric) and F5 → F6 with window-averaged losses (V20-FEM-02).
//! - [`bh`]: monotone B-H curves of non-linear magnetic materials; [`nonlinear`]: F2 with
//!   B-H curves (damped Newton), flux linkage and L(I) tables (V20-FEM-01).
//! - [`probe`]: field values at points, A_z and B (F2, F3), φ and E (F4), with a recovered
//!   second-order gradient (polynomial preserving recovery).
//! - [`observe`]: progress observer and cancellation (`*_observed` variants of the field
//!   solves and of [`templates::rac_sweep`], BETA-FEM-01).
//!
//! Units: coordinates in m, areas in m², angles in degrees where stated.

pub mod axisymmetric;
pub mod axisymmetric_transient;
pub mod bh;
pub mod constants;
pub mod current_flow;
pub mod custom;
pub(crate) mod decimate;
pub(crate) mod direct;
pub mod dxf;
pub mod eddy;
pub mod electrostatics;
pub mod fe;
pub mod field_map;
pub mod geometry;
pub mod gmsh;
pub mod magnetostatics;
pub mod mesh;
pub mod nonlinear;
pub mod observe;
pub mod poisson;
pub mod probe;
pub mod sparse;
pub mod stray;
pub mod templates;
pub mod thermal;
pub mod thermal_transient;
pub mod transient;
pub mod verification;

pub use field_map::{FieldMap, FieldMaps, FieldQuantity, IsoLine, NodalField};
pub use geometry::{Geometry, MaterialId, ModelKind, Point2, Polygon, Region, RegionId};
pub use mesh::{mesh_geometry, Mesh, MeshOptions};
pub use observe::{Control, SolveProgress};
pub use verification::{
    laplace_manufactured_study, richardson_halving, ConvergenceLevel, ConvergenceStudy,
    RichardsonEstimate,
};
