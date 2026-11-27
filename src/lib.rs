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
//! - [`sparse`]: CSR matrix and Jacobi-preconditioned conjugate gradients.
//! - [`poisson`]: assembly and Dirichlet solve of −∇·(k∇u) = f, L2/H1 error norms.
//! - [`verification`]: manufactured-solution convergence studies (P5-FEM-01).
//!
//! Units: coordinates in m, areas in m², angles in degrees where stated.

pub mod fe;
pub mod geometry;
pub mod mesh;
pub mod poisson;
pub mod sparse;
pub mod verification;

pub use geometry::{Geometry, MaterialId, ModelKind, Point2, Polygon, Region, RegionId};
pub use mesh::{mesh_geometry, Mesh, MeshOptions};
pub use verification::{laplace_manufactured_study, ConvergenceLevel, ConvergenceStudy};
