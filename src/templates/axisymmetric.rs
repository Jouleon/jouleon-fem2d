//! Axisymmetric magnetostatic (F2, r–z) templates: coaxial air coils in open space.
//!
//! **Open boundary.** The domain is truncated by a box with A_φ = 0 on it (flux wall). Far
//! from the coils the field of coil 1 is a magnetic dipole m_1 = N_1·I·π·a_1². For a dipole at
//! the centre of a sphere of radius R with A_φ = 0 (B_n = 0) the boundary adds the uniform
//! field B = −μ0·m_1/(2π·R³) inside, so the mutual inductance changes by
//! ΔM = μ0·π·N_1·N_2·a_1²·a_2²/(2R³) and a self inductance by ΔL = μ0·π·N²·a⁴/(2R³). With
//! M ~ μ0·N_1·N_2·a (a few tenths of the loop size for neighbouring coils) the relative
//! error is ~ (D/R)³, D the largest distance of a coil corner from the centre. The template
//! puts the box at R ≥ [`R_OVER_D`]·D, so (D/R)³ ≤ 1/40³ ≈ 1.6e-5 and the truncation error is
//! a few 1e-5 at most: well inside the 1 % tolerance and below the P1 discretisation error.
//! For the case `field2d/coaxial-coils-m` the formula above gives ΔM/M ≈ 1.3e-5
//! (a_1 = 11 mm, a_2 = 15 mm, R = 40·16.4 mm).
//!
//! **Mesh.** A structured tensor grid on [0, R] × [z_c − R, z_c + R], each cell split into two
//! right triangles. The grid lines contain every coil edge, are uniform with spacing h0 inside
//! the coil bands and grow as h0 + g·d with the distance d from the nearest coil band, so the
//! element size stays a fixed fraction g of the distance to the coils (the near field of a
//! thin coil decays like 1/ρ and needs the same resolution in every octave of ρ; a quality
//! Delaunay mesh grades much faster, about h ~ d, and was found to under-resolve it by
//! several percent). From h0 to R the grid needs ~ ln(g·R/h0)/g lines per side, a few
//! hundred, so the far field is cheap. Right triangles have no obtuse angles, so the P1
//! stiffness matrix keeps its M-matrix sign pattern despite the anisotropic cells.

use jouleon_core::{Error, Result};

use super::positive;
use crate::axisymmetric::{
    axisymmetric_flux_function, axisymmetric_inductance_matrix, AxisymmetricInductance,
    AxisymmetricProblem,
};
use crate::geometry::{MaterialId, Point2, RegionId};
use crate::magnetostatics::{Coil, CoilPart};
use crate::mesh::Mesh;
use crate::stray::StrayField;

/// Ratio of the truncation-box size (inscribed half-size) to the largest coil-corner
/// distance D from the model centre (dimensionless); see the module docs for the estimate.
pub const R_OVER_D: f64 = 40.0;

/// Element edges across the thinnest coil dimension at fineness 1 (dimensionless).
const ELEMENTS_ACROSS_COIL: f64 = 8.0;

/// Growth g of the grid spacing with the distance from the coils at fineness 1
/// (dimensionless): spacing h0 + g·d.
const GROWTH: f64 = 0.15;

/// Region id of the air around the coils (coil i is region i + 1).
pub const AIR: u32 = 0;

/// Largest number of triangles of a template mesh (before refinement).
const MAX_TRIANGLES: usize = 2_000_000;

/// One coaxial coil: a stranded winding with a filled rectangular r–z cross-section and
/// uniform current density (fill factor 1), current along +φ.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoaxialCoil {
    /// Inner radius in m (> 0).
    pub r_min: f64,
    /// Outer radius in m (> `r_min`).
    pub r_max: f64,
    /// Lower axial end in m.
    pub z_min: f64,
    /// Upper axial end in m (> `z_min`).
    pub z_max: f64,
    /// Number of turns (dimensionless, finite and > 0).
    pub turns: f64,
}

/// A ready-to-solve axisymmetric magnetostatic model.
#[derive(Debug, Clone, PartialEq)]
pub struct AxisymmetricInductanceModel {
    /// The template mesh on the r–z half plane (m).
    pub mesh: Mesh,
    /// μ_r (dimensionless) per material.
    pub mu_r: Vec<(MaterialId, f64)>,
    /// Coils in matrix order.
    pub coils: Vec<Coil>,
    /// Regions whose domain-boundary edges carry A_φ = 0 (the truncation box).
    pub dirichlet: Vec<RegionId>,
    /// Inscribed half-size R of the truncation box, m.
    pub r_truncation: f64,
}

impl AxisymmetricInductanceModel {
    /// Meshes and solves the model: inductance matrix in H.
    ///
    /// Errors: errors of [`axisymmetric_inductance_matrix`].
    pub fn solve(&self) -> Result<AxisymmetricInductance> {
        self.solve_refined(0)
    }

    /// As [`AxisymmetricInductanceModel::solve`] after `refinements` uniform refinements of the
    /// template mesh (element size h_template/2^refinements).
    ///
    /// Errors: as [`AxisymmetricInductanceModel::solve`] and
    /// [`super::refine_uniform_on_circles`].
    pub fn solve_refined(&self, refinements: u32) -> Result<AxisymmetricInductance> {
        let mesh = super::refine_uniform_on_circles(&self.mesh, &[], refinements)?;
        axisymmetric_inductance_matrix(&AxisymmetricProblem {
            mesh: &mesh,
            mu_r: &self.mu_r,
            coils: &self.coils,
            dirichlet: &self.dirichlet,
        })
    }

    /// The field around the coils for the current `current_peak` (A, peak amplitude) in all coils, one
    /// after the other in series, at `frequency` (Hz, for the induced voltages; the windings are
    /// stranded, without eddy currents). `refinements` as in
    /// [`AxisymmetricInductanceModel::solve_refined`]. The elements grow with the distance from the
    /// coils: some coil radii away B is about 10 % to 30 % off without a refinement, 1 % to 5 % with one
    /// and 1 % with two; fluxes and voltages are good to 1 % without one.
    ///
    /// Errors: as [`AxisymmetricInductanceModel::solve_refined`] and [`StrayField::axisymmetric`].
    pub fn stray_field(
        &self,
        frequency: f64,
        refinements: u32,
        current_peak: f64,
    ) -> Result<StrayField> {
        let mesh = super::refine_uniform_on_circles(&self.mesh, &[], refinements)?;
        let problem = AxisymmetricProblem {
            mesh: &mesh,
            mu_r: &self.mu_r,
            coils: &self.coils,
            dirichlet: &self.dirichlet,
        };
        let psi = axisymmetric_flux_function(&problem, &vec![1.0; self.coils.len()])?;
        StrayField::axisymmetric(mesh, &psi, frequency, current_peak)
    }
}

/// Steps of a graded 1D grid over a length `len` (m) that starts at a coil edge: step k is
/// h0 + g·x_k (x_k the distance from the start, m), all steps scaled so that they fill `len`.
fn graded_steps(len: f64, h0: f64, g: f64) -> Vec<f64> {
    let mut steps = Vec::new();
    let mut x = 0.0;
    while x < len {
        let s = h0 + g * x;
        steps.push(s);
        x += s;
    }
    // Scale to fit; drop a last step shorter than half a step to keep the ratio bounded.
    if steps.len() > 1 && x - len > 0.5 * steps[steps.len() - 1] {
        let last = steps.pop().unwrap_or(0.0);
        x -= last;
    }
    let f = len / x;
    steps.iter().map(|s| s * f).collect()
}

/// Graded grid lines (m, increasing) on [`lo`, `hi`]: uniform with spacing ≤ `h0` inside the
/// coil intervals `bands`, growing as h0 + g·distance away from them (from both sides in a
/// gap between two bands). Every band end is a grid line.
fn graded_lines(lo: f64, hi: f64, bands: &[(f64, f64)], h0: f64, g: f64) -> Vec<f64> {
    let mut breaks = vec![lo, hi];
    for &(a, b) in bands {
        breaks.push(a);
        breaks.push(b);
    }
    breaks.sort_by(f64::total_cmp);
    breaks.dedup();
    let in_band = |x: f64| bands.iter().any(|&(a, b)| a <= x && x <= b);
    let mut lines = vec![lo];
    for w in breaks.windows(2) {
        let (p, q) = (w[0], w[1]);
        let mid = 0.5 * (p + q);
        let (from_p, from_q) = (in_band(p) && p > lo, in_band(q) && q < hi);
        let mut pts = Vec::new();
        if bands.iter().any(|&(a, b)| a <= mid && mid <= b) {
            let n = ((q - p) / h0).ceil().max(1.0) as usize;
            pts.extend((1..n).map(|i| p + (q - p) * i as f64 / n as f64));
        } else if from_p && from_q {
            let half = graded_steps(0.5 * (q - p), h0, g);
            let mut x = p;
            for s in &half {
                x += s;
                pts.push(x);
            }
            pts.pop();
            pts.push(mid);
            let mut x = q;
            let mut right = Vec::new();
            for s in &half {
                x -= s;
                right.push(x);
            }
            right.pop();
            pts.extend(right.into_iter().rev());
        } else if from_p {
            let mut x = p;
            for s in graded_steps(q - p, h0, g) {
                x += s;
                pts.push(x);
            }
            pts.pop();
        } else {
            let mut x = q;
            let mut left = Vec::new();
            for s in graded_steps(q - p, h0, g) {
                x -= s;
                left.push(x);
            }
            left.pop();
            pts.extend(left.into_iter().rev());
        }
        lines.extend(pts.into_iter().filter(|&x| x > p && x < q));
        lines.push(q);
    }
    lines
}

/// Structured triangle mesh on the tensor grid `rs` × `zs` (m): every cell split into two
/// right triangles (alternating diagonal), region `tag(r, z)` of the cell centre.
fn tensor_mesh(rs: &[f64], zs: &[f64], tag: impl Fn(f64, f64) -> u32) -> Mesh {
    let nr = rs.len();
    let idx = |i: usize, j: usize| j * nr + i;
    let mut vertices = Vec::with_capacity(nr * zs.len());
    for &z in zs {
        for &r in rs {
            vertices.push(Point2::new(r, z));
        }
    }
    let mut triangles = Vec::new();
    let mut regions = Vec::new();
    for j in 0..zs.len() - 1 {
        for i in 0..nr - 1 {
            let id = RegionId(tag(0.5 * (rs[i] + rs[i + 1]), 0.5 * (zs[j] + zs[j + 1])));
            let (a, b, c, d) = (idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1));
            if (i + j) % 2 == 0 {
                triangles.extend([[a, b, c], [a, c, d]]);
            } else {
                triangles.extend([[a, b, d], [b, c, d]]);
            }
            regions.extend([id, id]);
        }
    }
    // Segment edges: domain boundary and region interfaces.
    let mut edges: Vec<([usize; 2], RegionId)> = Vec::with_capacity(3 * triangles.len());
    for (tri, &r) in triangles.iter().zip(&regions) {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            edges.push(([a.min(b), a.max(b)], r));
        }
    }
    edges.sort_unstable_by_key(|e| e.0);
    let mut segment_edges = Vec::new();
    let mut k = 0;
    while k < edges.len() {
        if k + 1 < edges.len() && edges[k + 1].0 == edges[k].0 {
            if edges[k + 1].1 != edges[k].1 {
                segment_edges.push(edges[k].0);
            }
            k += 2;
        } else {
            segment_edges.push(edges[k].0);
            k += 1;
        }
    }
    Mesh {
        vertices,
        triangle_materials: vec![MaterialId(0); triangles.len()],
        triangles,
        triangle_regions: regions,
        segment_edges,
    }
}

fn check_coil(c: &CoaxialCoil, i: usize) -> Result<()> {
    let what = |s: &str| format!("coil {i}: {s}");
    positive(c.r_min, &what("r_min in m"))?;
    positive(c.turns, &what("turns"))?;
    if !(c.r_max > c.r_min && c.z_max > c.z_min && c.r_max.is_finite() && c.z_min.is_finite())
        || !c.z_max.is_finite()
    {
        return Err(Error::InvalidParameter(format!(
            "coil {i}: need finite r_min < r_max and z_min < z_max in m, got r {}..{} m, z {}..{} m",
            c.r_min, c.r_max, c.z_min, c.z_max
        )));
    }
    Ok(())
}
/// Coaxial coils in open space (air, μ_r = 1), axisymmetric. Coil i is region i + 1 and
/// coil i of the inductance matrix (one part, +φ). The cross-sections must be disjoint
/// (closed rectangles, no shared edges) and have r_min > 0. The air (μ_r = 1) is region
/// [`AIR`], A_φ = 0 on its outer boundary and on the axis.
///
/// Mesh: spacing h0 = min(coil width, height)/(8·`fineness`) in the coil bands, growing as
/// h0 + (0.15/`fineness`)·distance up to the truncation box at [`R_OVER_D`] times the coil
/// extent (see the module docs for the mesh and the truncation estimate).
///
/// Closed forms: two filaments, Maxwell M = μ0·√(r1·r2)·[(2/k − k)·K(k) − (2/k)·E(k)],
/// k² = 4r1r2/((r1 + r2)² + Δz²) (Grover 1946, eq. 77); a thin loop of radius a with square
/// section b×b, L = μ0·a·[ln(8a/g) − 2], g = 0.44705·b the geometric mean distance of the
/// square (Grover 1946, eq. 7 and table 5).
///
/// Errors ([`Error::InvalidParameter`]): no coil, a coil dimension not finite or out of
/// order, r_min ≤ 0, turns not finite and > 0, overlapping or touching coils, fineness not in
/// (0, 16], a mesh above 2 000 000 triangles.
pub fn coaxial_coils(coils: &[CoaxialCoil], fineness: f64) -> Result<AxisymmetricInductanceModel> {
    if coils.is_empty() {
        return Err(Error::InvalidParameter(
            "coaxial_coils needs at least one coil".into(),
        ));
    }
    if !(fineness > 0.0 && fineness <= 16.0) {
        return Err(Error::InvalidParameter(format!(
            "fineness must be in (0, 16], got {fineness}"
        )));
    }
    for (i, c) in coils.iter().enumerate() {
        check_coil(c, i)?;
        for (j, d) in coils.iter().enumerate().take(i) {
            if c.r_min <= d.r_max && d.r_min <= c.r_max && c.z_min <= d.z_max && d.z_min <= c.z_max
            {
                return Err(Error::InvalidParameter(format!(
                    "coils {j} and {i} overlap or touch"
                )));
            }
        }
    }
    let h0 = coils
        .iter()
        .map(|c| (c.r_max - c.r_min).min(c.z_max - c.z_min))
        .fold(f64::INFINITY, f64::min)
        / (ELEMENTS_ACROSS_COIL * fineness);
    let g = GROWTH / fineness;
    let z_lo = coils.iter().map(|c| c.z_min).fold(f64::INFINITY, f64::min);
    let z_hi = coils
        .iter()
        .map(|c| c.z_max)
        .fold(f64::NEG_INFINITY, f64::max);
    let zc = 0.5 * (z_lo + z_hi);
    let d = coils
        .iter()
        .map(|c| {
            c.r_max
                .hypot((c.z_min - zc).abs().max((c.z_max - zc).abs()))
        })
        .fold(0.0, f64::max);
    let r_trunc = R_OVER_D * d;
    // Grid lines inside the coils (uniform at h0) and the graded lines outside must fit the
    // mesh limit before they are generated: an extreme coil aspect ratio would otherwise
    // allocate without bound.
    let uniform: f64 = coils
        .iter()
        .map(|c| (c.r_max - c.r_min) / h0 + (c.z_max - c.z_min) / h0)
        .sum();
    if !(uniform.is_finite() && uniform <= MAX_TRIANGLES as f64) {
        return Err(Error::InvalidParameter(format!(
            "coaxial_coils needs about {uniform:.3e} grid lines inside the coils (limit \
             {MAX_TRIANGLES}); use a smaller fineness or less disparate coil sizes"
        )));
    }
    let rs = graded_lines(
        0.0,
        r_trunc,
        &coils.iter().map(|c| (c.r_min, c.r_max)).collect::<Vec<_>>(),
        h0,
        g,
    );
    let zs = graded_lines(
        zc - r_trunc,
        zc + r_trunc,
        &coils.iter().map(|c| (c.z_min, c.z_max)).collect::<Vec<_>>(),
        h0,
        g,
    );
    let cells = (rs.len() - 1) * (zs.len() - 1);
    if 2 * cells > MAX_TRIANGLES {
        return Err(Error::InvalidParameter(format!(
            "coaxial_coils mesh would have {} triangles (limit {MAX_TRIANGLES}); use a smaller \
             fineness or less disparate coil sizes",
            2 * cells
        )));
    }
    let mesh = tensor_mesh(&rs, &zs, |r, z| {
        coils
            .iter()
            .position(|c| c.r_min < r && r < c.r_max && c.z_min < z && z < c.z_max)
            .map_or(AIR, |i| i as u32 + 1)
    });
    Ok(AxisymmetricInductanceModel {
        mesh,
        mu_r: vec![(MaterialId(0), 1.0)],
        coils: (0..coils.len())
            .map(|i| Coil {
                parts: vec![CoilPart {
                    regions: vec![RegionId(i as u32 + 1)],
                    turns: coils[i].turns,
                    positive: true,
                }],
            })
            .collect(),
        dirichlet: vec![RegionId(AIR)],
        r_truncation: r_trunc,
    })
}
