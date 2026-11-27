//! Linear (P1) Lagrange triangles: shape-function gradients, element matrices and a
//! degree-4 quadrature rule for error norms and load vectors.
//!
//! On a triangle with vertices p0, p1, p2 the shape functions are the barycentric coordinates
//! λ0, λ1, λ2. Their gradients are constant:
//! ∇λ_i = (y_j − y_k, x_k − x_j) / (2·A) with (i, j, k) cyclic and A the (positive) area,
//! so the element stiffness matrix of −∇·(k∇u) with a constant coefficient k is
//! K_ij = k·A·∇λ_i·∇λ_j.
//!
//! Reference: Brenner & Scott, *The Mathematical Theory of Finite Element Methods*, 3rd ed.,
//! Springer 2008, §3.1 and §0.4 (Courant element); Dunavant, "High degree efficient symmetrical
//! Gaussian quadrature rules for the triangle", Int. J. Numer. Meth. Eng. 21 (1985) 1129–1148.

use jouleon_core::{Error, Result};

use crate::geometry::Point2;
use crate::mesh::Mesh;

/// Geometry of one P1 triangle: positive area and the constant gradients of the three
/// barycentric shape functions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct P1Element {
    /// Triangle area in m² (> 0).
    pub area: f64,
    /// Gradients ∇λ_i in 1/m, one per vertex in the order of the triangle.
    pub grads: [[f64; 2]; 3],
}

impl P1Element {
    /// Element of the triangle with vertices `p` (any orientation).
    ///
    /// Errors ([`Error::InvalidParameter`]): degenerate triangle (area ≤ 1e-14 of the squared
    /// longest edge, or not finite).
    pub fn new(p: [Point2; 3]) -> Result<Self> {
        let two_a = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[2].x - p[0].x) * (p[1].y - p[0].y);
        let l2 = (0..3)
            .map(|k| {
                let (a, b) = (p[k], p[(k + 1) % 3]);
                (b.x - a.x).powi(2) + (b.y - a.y).powi(2)
            })
            .fold(0.0, f64::max);
        if !(two_a.is_finite() && two_a.abs() > 2e-14 * l2) {
            return Err(Error::InvalidParameter(format!(
                "degenerate triangle ({:?}, {:?}, {:?})",
                p[0], p[1], p[2]
            )));
        }
        let mut grads = [[0.0; 2]; 3];
        for (i, g) in grads.iter_mut().enumerate() {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            *g = [(p[j].y - p[k].y) / two_a, (p[k].x - p[j].x) / two_a];
        }
        Ok(Self {
            area: 0.5 * two_a.abs(),
            grads,
        })
    }

    /// Element `t` of `mesh`.
    ///
    /// Errors: as [`P1Element::new`], plus a vertex index out of range.
    pub fn of(mesh: &Mesh, t: usize) -> Result<Self> {
        let tri = mesh
            .triangles
            .get(t)
            .ok_or_else(|| Error::InvalidParameter(format!("triangle {t} does not exist")))?;
        let mut p = [Point2::new(0.0, 0.0); 3];
        for (k, &i) in tri.iter().enumerate() {
            p[k] = *mesh.vertices.get(i).ok_or_else(|| {
                Error::InvalidParameter(format!("triangle {t} refers to vertex {i} out of range"))
            })?;
        }
        Self::new(p)
    }

    /// Element stiffness matrix K_ij = k·A·∇λ_i·∇λ_j for −∇·(k∇u) with the constant
    /// coefficient `k` (unit of the coefficient, e.g. S/m, F/m or 1/(H/m); the matrix then has
    /// the unit of k, since ∇λ ~ 1/m and A ~ m²).
    pub fn stiffness(&self, k: f64) -> [[f64; 3]; 3] {
        let mut m = [[0.0; 3]; 3];
        for (i, row) in m.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                let (gi, gj) = (self.grads[i], self.grads[j]);
                *v = k * self.area * (gi[0] * gj[0] + gi[1] * gj[1]);
            }
        }
        m
    }

    /// Gradient of the P1 interpolant with nodal values `u` (unit of u per m).
    pub fn gradient(&self, u: [f64; 3]) -> [f64; 2] {
        let mut g = [0.0; 2];
        for (i, &ui) in u.iter().enumerate() {
            g[0] += ui * self.grads[i][0];
            g[1] += ui * self.grads[i][1];
        }
        g
    }
}

/// Symmetric 6-point quadrature rule on the triangle, exact for polynomials of degree ≤ 4
/// (Dunavant 1985, degree 4). Entries: barycentric coordinates (λ0, λ1, λ2) and the weight
/// relative to the triangle area (weights sum to 1).
pub const TRI_QUAD_DEG4: [([f64; 3], f64); 6] = {
    const A: f64 = 0.445_948_490_915_965;
    const B: f64 = 0.091_576_213_509_771;
    const WA: f64 = 0.223_381_589_678_011;
    const WB: f64 = 0.109_951_743_655_322;
    [
        ([1.0 - 2.0 * A, A, A], WA),
        ([A, 1.0 - 2.0 * A, A], WA),
        ([A, A, 1.0 - 2.0 * A], WA),
        ([1.0 - 2.0 * B, B, B], WB),
        ([B, 1.0 - 2.0 * B, B], WB),
        ([B, B, 1.0 - 2.0 * B], WB),
    ]
};

/// Point with barycentric coordinates `l` in the triangle `p`, m.
pub fn barycentric_point(p: [Point2; 3], l: [f64; 3]) -> Point2 {
    Point2::new(
        l[0] * p[0].x + l[1] * p[1].x + l[2] * p[2].x,
        l[0] * p[0].y + l[1] * p[1].y + l[2] * p[2].y,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri() -> [Point2; 3] {
        [
            Point2::new(0.0, 0.0),
            Point2::new(2.0, 0.0),
            Point2::new(0.0, 1.0),
        ]
    }

    #[test]
    fn gradients_reproduce_linear_functions() {
        // u = 3 + 2x − 5y has the exact gradient (2, −5); P1 reproduces linear functions.
        let p = tri();
        let e = P1Element::new(p).unwrap();
        assert!((e.area - 1.0).abs() < 1e-15);
        let u = p.map(|q| 3.0 + 2.0 * q.x - 5.0 * q.y);
        let g = e.gradient(u);
        assert!((g[0] - 2.0).abs() < 1e-14 && (g[1] + 5.0).abs() < 1e-14);
    }

    #[test]
    fn stiffness_rows_sum_to_zero_and_match_hand_values() {
        // Right triangle with legs 2 (x) and 1 (y), A = 1:
        // ∇λ0 = (−1/2, −1), ∇λ1 = (1/2, 0), ∇λ2 = (0, 1).
        let k = P1Element::new(tri()).unwrap().stiffness(1.0);
        let expected = [[1.25, -0.25, -1.0], [-0.25, 0.25, 0.0], [-1.0, 0.0, 1.0]];
        for i in 0..3 {
            assert!(k[i].iter().sum::<f64>().abs() < 1e-15);
            for j in 0..3 {
                assert!((k[i][j] - expected[i][j]).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn orientation_does_not_matter() {
        let p = tri();
        let a = P1Element::new(p).unwrap();
        let b = P1Element::new([p[0], p[2], p[1]]).unwrap();
        assert_eq!(a.area, b.area);
        assert_eq!(a.grads[0], b.grads[0]);
        assert_eq!(a.grads[1], b.grads[2]);
    }

    #[test]
    fn degenerate_triangle_is_an_error() {
        let p = [
            Point2::new(0.0, 0.0),
            Point2::new(1.0, 1.0),
            Point2::new(2.0, 2.0),
        ];
        assert!(P1Element::new(p).is_err());
    }

    #[test]
    fn quadrature_is_exact_to_degree_four() {
        // ∫_T λ0^a λ1^b λ2^c dA = 2A·a!b!c!/(a+b+c+2)! (Eisenberg & Malvern 1973).
        let fact = |n: u32| (1..=n).product::<u32>().max(1) as f64;
        for (a, b, c) in [
            (0, 0, 0),
            (1, 0, 0),
            (2, 1, 0),
            (4, 0, 0),
            (2, 2, 0),
            (1, 1, 2),
        ] {
            let q: f64 = TRI_QUAD_DEG4
                .iter()
                .map(|(l, w)| w * l[0].powi(a) * l[1].powi(b) * l[2].powi(c))
                .sum();
            let exact = 2.0 * fact(a as u32) * fact(b as u32) * fact(c as u32)
                / fact((a + b + c) as u32 + 2);
            assert!((q - exact).abs() < 1e-14, "{a}{b}{c}: {q} vs {exact}");
        }
    }
}
