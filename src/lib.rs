//! # jouleon-fem2d
//!
//! 2D finite-element field solver of Jouleon (planar and axisymmetric). Pure Rust, no I/O,
//! no threads, so it builds for desktop, mobile and WebAssembly.
//!
//! Current contents (P5-FEM-00):
//! - [`geometry`]: points, polygons, regions with material tags and holes, model kind.
//! - [`mesh`]: constrained Delaunay triangulation with quality refinement (minimum angle,
//!   maximum area), region tagging.
//!
//! Units: coordinates in m, areas in m², angles in degrees where stated.

pub mod geometry;
pub mod mesh;

pub use geometry::{Geometry, MaterialId, ModelKind, Point2, Polygon, Region, RegionId};
pub use mesh::{mesh_geometry, Mesh, MeshOptions};
