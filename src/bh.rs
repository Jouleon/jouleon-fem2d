//! Non-linear magnetic material: an isotropic, single-valued B-H curve (no hysteresis).
//!
//! **Interpolation.** The curve is given as points (H_k, B_k), H in A/m and B in T, both
//! strictly increasing (the origin is added when missing). It is stored as H(B), the
//! piecewise cubic Hermite interpolant with Fritsch–Butland tangents (since v2.9.0): secants
//! δ_k = (H_{k+1} − H_k)/(B_{k+1} − B_k) > 0, inside the weighted harmonic mean
//! m_k = (w1 + w2)/(w1/δ_{k−1} + w2/δ_k) with w1 = 2·Δ_k + Δ_{k−1}, w2 = Δ_k + 2·Δ_{k−1}
//! (Δ the B steps), at the ends the one-sided secant. Every tangent is at most 3 times the
//! smaller adjacent secant, inside the monotonicity region of Fritsch & Carlson, so the
//! interpolant is monotone (dH/dB ≥ 0) without a limiter; it passes through every point and
//! reproduces straight-line data exactly (F. N. Fritsch, R. E. Carlson, "Monotone piecewise
//! cubic interpolation", SIAM J. Numer. Anal. 17 (1980) 238–246; F. N. Fritsch, J. Butland,
//! "A method for constructing local monotone piecewise cubic interpolants", SIAM J. Sci.
//! Stat. Comput. 5 (1984) 300–304). Unlike the arithmetic mean with the Fritsch–Carlson
//! limiter (until v2.8.0), a sparse table with a sharp knee keeps a tangent near the small
//! secant below the knee instead of a near-zero dH/dB (μ_r(0) ≈ 10⁸), which made the Newton
//! tangent of F2/F5 almost singular.
//!
//! **Above the last point** H is extended linearly with the slope
//! dH/dB = min(δ_last, 1/μ0): the incremental permeability of a saturated material never drops
//! below μ0 (B = μ0·(H + M) with M non-decreasing), and straight-line data (a linear material
//! with μ_r ≥ 1) stays linear.
//!
//! This extension is only physical when the table reaches saturation (last secant ≈ μ0). A
//! table that ends earlier (e.g. at the knee) keeps the knee's secant permeability above it,
//! while the real curve flattens towards μ0: H(B) is underestimated, i.e. B(H) and the
//! inductance are overestimated (not conservative). The curve does not guess the missing part
//! (the saturation magnetisation is not in the data); instead [`BhCurve::beyond_table`] /
//! [`BhCurve::beyond_table_b`] tell when an operating point lies above the last point, and the
//! non-linear solver counts such elements (`NonlinearSolution::elements_beyond_table`).
//!
//! **ν(B²) form** used by the Newton solvers: ν(B) = H(B)/B (m/H) with ν(0) = dH/dB(0), and
//! the Newton term 2·dν/d(B²) = (dH/dB − ν)/B². The element tangent (Jacobian of the residual
//! ∫ν∇A·∇λ_i dA) of a P1 triangle with constant gradient g = ∇A is
//! J_ij = area·[ν·∇λ_i·∇λ_j + (dH/dB − ν)/B²·(∇λ_i·g)(∇λ_j·g)], symmetric with eigenvalues ν
//! (across g) and dH/dB (along g), so it is positive definite on a monotone curve. The energy
//! density w(B) = ∫_0^B H dB' (J/m³) is convex, which makes the damped Newton method of the
//! static solver globally convergent (O. Bíró, K. Preis, "Finite element analysis of 3-D
//! eddy currents", IEEE Trans. Magn. 26 (1990), and J. Jin, *The Finite Element Method in
//! Electromagnetics*, 3rd ed., §4.5.3).

use jouleon_core::{Error, Result};
use serde::{Deserialize, Serialize};

use crate::constants::MU_0;

/// A monotone B-H curve (see the [module docs](self)).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Vec<[f64; 2]>", into = "Vec<[f64; 2]>")]
pub struct BhCurve {
    /// Knots of B in T, starting with 0.
    b: Vec<f64>,
    /// Knots of H in A/m, starting with 0.
    h: Vec<f64>,
    /// Hermite tangents dH/dB at the knots, A/(m·T).
    m: Vec<f64>,
    /// Slope dH/dB above the last knot, A/(m·T).
    slope_end: f64,
    /// Energy density w(B_k) = ∫_0^{B_k} H dB at the knots, J/m³.
    w: Vec<f64>,
    /// The points as given (H in A/m, B in T), for serialisation.
    points: Vec<[f64; 2]>,
}

impl TryFrom<Vec<[f64; 2]>> for BhCurve {
    type Error = Error;
    fn try_from(points: Vec<[f64; 2]>) -> Result<Self> {
        Self::new(&points)
    }
}

impl From<BhCurve> for Vec<[f64; 2]> {
    fn from(c: BhCurve) -> Self {
        c.points
    }
}

impl BhCurve {
    /// Curve through the points `[H, B]` (H in A/m, B in T, both finite and ≥ 0, strictly
    /// increasing; a leading `[0, 0]` is optional and added when missing). At least one point
    /// with B > 0 is needed.
    ///
    /// Errors ([`Error::InvalidParameter`]): no point with B > 0, a non-finite or negative
    /// value, H or B not strictly increasing.
    pub fn new(points: &[[f64; 2]]) -> Result<Self> {
        let mut h = vec![0.0];
        let mut b = vec![0.0];
        for (k, &[hk, bk]) in points.iter().enumerate() {
            if !(hk.is_finite() && bk.is_finite() && hk >= 0.0 && bk >= 0.0) {
                return Err(Error::InvalidParameter(format!(
                    "B-H point {k}: H = {hk} A/m and B = {bk} T must be finite and >= 0"
                )));
            }
            if k == 0 && hk == 0.0 && bk == 0.0 {
                continue;
            }
            let (hl, bl) = (h[h.len() - 1], b[b.len() - 1]);
            if !(hk > hl && bk > bl) {
                return Err(Error::InvalidParameter(format!(
                    "B-H point {k}: H and B must increase strictly, got ({hk} A/m, {bk} T) \
                     after ({hl} A/m, {bl} T)"
                )));
            }
            h.push(hk);
            b.push(bk);
        }
        if b.len() < 2 {
            return Err(Error::InvalidParameter(
                "a B-H curve needs at least one point with B > 0".into(),
            ));
        }
        let n = b.len();
        let delta: Vec<f64> = (0..n - 1)
            .map(|k| (h[k + 1] - h[k]) / (b[k + 1] - b[k]))
            .collect();
        // Fritsch–Butland tangents: the weighted harmonic mean of the neighbouring secants
        // (MATLAB pchip), ≤ 3·min(δ_{k−1}, δ_k), so α, β ≤ 3 and the interpolant is monotone
        // without a limiter; the ends take the one-sided secant.
        let mut m = vec![0.0; n];
        m[0] = delta[0];
        m[n - 1] = delta[n - 2];
        for k in 1..n - 1 {
            let (hl, hr) = (b[k] - b[k - 1], b[k + 1] - b[k]);
            let (w1, w2) = (2.0 * hr + hl, hr + 2.0 * hl);
            m[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
        }
        let slope_end = delta[n - 2].min(1.0 / MU_0);
        let mut c = Self {
            b,
            h,
            m,
            slope_end,
            w: vec![0.0; n],
            points: points.to_vec(),
        };
        for k in 1..n {
            // Simpson's rule is exact for the cubic H(B) on a segment.
            let (b0, b1) = (c.b[k - 1], c.b[k]);
            let mid = c.h_and_slope(0.5 * (b0 + b1)).0;
            c.w[k] = c.w[k - 1] + (b1 - b0) / 6.0 * (c.h[k - 1] + 4.0 * mid + c.h[k]);
        }
        Ok(c)
    }

    /// The points as given, `[H in A/m, B in T]`.
    pub fn points(&self) -> &[[f64; 2]] {
        &self.points
    }

    /// Field strength H of the last table point in A/m.
    pub fn h_last(&self) -> f64 {
        self.h[self.h.len() - 1]
    }

    /// Flux density B of the last table point in T.
    pub fn b_last(&self) -> f64 {
        self.b[self.b.len() - 1]
    }

    /// `true` when |`h`| (A/m) lies above the last table point, where the curve is the linear
    /// extension of the module docs (not conservative when the table ends before saturation).
    pub fn beyond_table(&self, h: f64) -> bool {
        h.abs() > self.h_last()
    }

    /// `true` when |`b`| (T) lies above the last table point (equivalent to
    /// [`Self::beyond_table`] at H(b), the curve being strictly increasing).
    pub fn beyond_table_b(&self, b: f64) -> bool {
        b.abs() > self.b_last()
    }

    /// Segment index k with B_k ≤ b < B_{k+1}, or `None` above the last knot.
    fn segment(&self, b: f64) -> Option<usize> {
        let k = self.b.partition_point(|&x| x <= b);
        (k < self.b.len()).then(|| k.saturating_sub(1))
    }

    /// (H in A/m, dH/dB in A/(m·T)) at |B| = `b` (T).
    fn h_and_slope(&self, b: f64) -> (f64, f64) {
        let b = b.abs();
        match self.segment(b) {
            None => {
                let n = self.b.len() - 1;
                (self.h[n] + self.slope_end * (b - self.b[n]), self.slope_end)
            }
            Some(k) => {
                let d = self.b[k + 1] - self.b[k];
                let t = (b - self.b[k]) / d;
                let (t2, t3) = (t * t, t * t * t);
                let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                let h10 = t3 - 2.0 * t2 + t;
                let h01 = -2.0 * t3 + 3.0 * t2;
                let h11 = t3 - t2;
                let hv = h00 * self.h[k]
                    + h10 * d * self.m[k]
                    + h01 * self.h[k + 1]
                    + h11 * d * self.m[k + 1];
                let dh = (6.0 * t2 - 6.0 * t) / d * self.h[k]
                    + (3.0 * t2 - 4.0 * t + 1.0) * self.m[k]
                    + (-6.0 * t2 + 6.0 * t) / d * self.h[k + 1]
                    + (3.0 * t2 - 2.0 * t) * self.m[k + 1];
                (hv, dh)
            }
        }
    }

    /// Field strength H(|B|) in A/m for the flux density `b` in T.
    pub fn h(&self, b: f64) -> f64 {
        self.h_and_slope(b).0
    }

    /// Incremental reluctivity dH/dB at |B| = `b` (T), in m/H (= A/(m·T)), ≥ 0.
    pub fn dh_db(&self, b: f64) -> f64 {
        self.h_and_slope(b).1
    }

    /// Reluctivity ν = H/B at |B| = `b` (T), in m/H; ν(0) = dH/dB(0).
    pub fn nu(&self, b: f64) -> f64 {
        self.newton_terms(b * b).0
    }

    /// (ν in m/H, (dH/dB − ν)/B² in m/(H·T²)) at B² = `b2` (T²): the two coefficients of the
    /// element tangent (module docs). Below 1e-9 of the first knot the limits ν(0) and 0.
    pub(crate) fn newton_terms(&self, b2: f64) -> (f64, f64) {
        let b = b2.max(0.0).sqrt();
        if b <= 1e-9 * self.b[1] {
            return (self.m[0], 0.0);
        }
        let (hv, dh) = self.h_and_slope(b);
        let nu = hv / b;
        (nu, (dh - nu) / (b * b))
    }

    /// Magnetic energy density w(|B|) = ∫_0^|B| H dB' in J/m³ for `b` in T.
    pub fn energy_density(&self, b: f64) -> f64 {
        let b = b.abs();
        match self.segment(b) {
            None => {
                let n = self.b.len() - 1;
                let db = b - self.b[n];
                self.w[n] + self.h[n] * db + 0.5 * self.slope_end * db * db
            }
            Some(k) => {
                let mid = self.h(0.5 * (self.b[k] + b));
                self.w[k] + (b - self.b[k]) / 6.0 * (self.h[k] + 4.0 * mid + self.h(b))
            }
        }
    }

    /// Flux density B in T at the field strength `h` (A/m, ≥ 0): the inverse of
    /// [`BhCurve::h`] (bisection on the monotone curve, to 1e-14 relative).
    pub fn b(&self, h: f64) -> f64 {
        let h = h.abs();
        let n = self.b.len() - 1;
        if h >= self.h[n] {
            return self.b[n] + (h - self.h[n]) / self.slope_end;
        }
        let k = self.h.partition_point(|&x| x <= h).saturating_sub(1);
        let (mut lo, mut hi) = (self.b[k], self.b[k + 1]);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if self.h(mid) < h {
                lo = mid;
            } else {
                hi = mid;
            }
            if hi - lo <= 1e-14 * hi {
                break;
            }
        }
        0.5 * (lo + hi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn straight_line_data_is_linear_everywhere() {
        // μ_r = 1000: H = B/(μ0·μ_r) exactly, also above the last point (slope ≤ 1/μ0).
        let mu = MU_0 * 1000.0;
        let c = BhCurve::new(&[[100.0, 100.0 * mu], [300.0, 300.0 * mu]]).unwrap();
        for b in [0.0, 1e-6, 0.05, 0.2, 0.37, 2.0, 10.0] {
            assert!(
                (c.h(b) - b / mu).abs() <= 1e-12 * (b / mu).max(1e-30),
                "{b}"
            );
            assert!((c.dh_db(b) - 1.0 / mu).abs() < 1e-9 / mu);
            assert!((c.nu(b) - 1.0 / mu).abs() < 1e-9 / mu);
            // w = B²/(2μ) for a linear material.
            assert!((c.energy_density(b) - b * b / (2.0 * mu)).abs() <= 1e-12 * b * b / mu);
            assert!((c.b(b / mu) - b).abs() <= 1e-12 * b.max(1e-30));
        }
        let (_, k) = c.newton_terms(0.04);
        assert!(k.abs() < 1e-6 / mu);
    }

    #[test]
    fn fritsch_butland_tangent_matches_the_hand_value() {
        // Sparse sharp-knee table (B in T): (0, 0), (1.6, 20 A/m), (1.6 + μ0·1e6, 1e6 A/m).
        // Secants of H(B): δ0 = 20/1.6 = 12.5, δ1 = (1e6 − 20)/(μ0·1e6); with h_l = 1.6,
        // h_r = μ0·1e6, w1 = 2h_r + h_l, w2 = h_r + 2h_l the interior tangent is
        // m1 = (w1 + w2)/(w1/δ0 + w2/δ1) = 26.043016687949365 A/(m·T) (Fritsch & Butland
        // 1984, by hand with μ0 = 1.25663706212e-6).
        let c = BhCurve::new(&[[0.0, 0.0], [20.0, 1.6], [1e6, 1.6 + MU_0 * 1e6]]).unwrap();
        let m1 = 26.043016687949365;
        assert!((c.dh_db(1.6) / m1 - 1.0).abs() < 1e-9, "{}", c.dh_db(1.6));
        // Cubic Hermite midpoint of segment 0: (H0 + H1)/2 + ΔB·(m0 − m1)/8 with m0 = δ0.
        let mid = 10.0 + 1.6 * (12.5 - m1) / 8.0;
        assert!((c.h(0.8) / mid - 1.0).abs() < 1e-9, "{} vs {mid}", c.h(0.8));
        // Monotone: dH/dB ≥ 0 and H increasing on a fine scan over the whole table.
        let mut h_prev = -1.0;
        for k in 0..=2000 {
            let b = 2.9 * k as f64 / 2000.0;
            assert!(c.dh_db(b) >= 0.0, "dH/dB < 0 at {b} T");
            let h = c.h(b);
            assert!(h > h_prev || k == 0, "H not increasing at {b} T");
            h_prev = h;
        }
    }

    #[test]
    fn passes_through_points_is_monotone_and_saturates_to_mu0() {
        let pts = [
            [0.0, 0.0],
            [50.0, 0.5],
            [100.0, 1.0],
            [300.0, 1.4],
            [2000.0, 1.7],
            [20000.0, 1.9],
        ];
        let c = BhCurve::new(&pts).unwrap();
        for &[h, b] in &pts {
            assert!((c.h(b) - h).abs() < 1e-9 * h.max(1.0));
        }
        let mut last = -1.0;
        for k in 0..=2000 {
            let b = 2.2 * k as f64 / 2000.0;
            let h = c.h(b);
            assert!(h >= last && c.dh_db(b) >= -1e-9, "{b}");
            last = h;
        }
        // Above 1.9 T: secant (20000 − 2000)/0.2 = 90 000 A/(m·T) < 1/μ0 ≈ 795 775, kept.
        assert!((c.dh_db(2.5) - 90_000.0).abs() < 1e-6);
        // A steep last secant is clamped to 1/μ0.
        let c2 = BhCurve::new(&[[10.0, 1.0], [1e6, 1.1]]).unwrap();
        assert!((c2.dh_db(3.0) - 1.0 / MU_0).abs() < 1e-6);
        // Energy: d w/dB = H (central difference).
        for b in [0.3, 1.2, 1.8, 2.4] {
            let e = 1e-6;
            let dw = (c.energy_density(b + e) - c.energy_density(b - e)) / (2.0 * e);
            assert!((dw / c.h(b) - 1.0).abs() < 1e-6, "{b}");
        }
    }

    /// Review #201 finding 7: the flag marks exactly the points above the last given point
    /// (H = 300 A/m, B = 1.4 T here); the curve values there are unchanged.
    #[test]
    fn beyond_table_flags_points_above_the_last_knot() {
        let c = BhCurve::new(&[[100.0, 1.0], [300.0, 1.4]]).unwrap();
        assert_eq!((c.h_last(), c.b_last()), (300.0, 1.4));
        for (h, beyond) in [(0.0, false), (299.9, false), (300.0, false), (300.1, true)] {
            assert_eq!(c.beyond_table(h), beyond, "{h}");
            assert_eq!(c.beyond_table(-h), beyond, "{h}");
        }
        for (b, beyond) in [(0.5, false), (1.4, false), (1.41, true), (-1.5, true)] {
            assert_eq!(c.beyond_table_b(b), beyond, "{b}");
        }
        // Consistent with the inverse: B(H) above the last H is above the last B.
        assert!(c.beyond_table_b(c.b(301.0)) && !c.beyond_table_b(c.b(299.0)));
    }

    #[test]
    fn bad_curves_and_json() {
        assert!(BhCurve::new(&[]).is_err());
        assert!(BhCurve::new(&[[0.0, 0.0]]).is_err());
        assert!(BhCurve::new(&[[10.0, 1.0], [5.0, 1.2]]).is_err());
        assert!(BhCurve::new(&[[10.0, 1.0], [20.0, 1.0]]).is_err());
        assert!(BhCurve::new(&[[f64::NAN, 1.0]]).is_err());
        assert!(BhCurve::new(&[[-1.0, 1.0]]).is_err());
        let c: BhCurve = serde_json::from_str("[[0, 0], [100, 1.0], [1000, 1.5]]").unwrap();
        assert_eq!(c.points().len(), 3);
        assert_eq!(
            serde_json::to_string(&c).unwrap(),
            "[[0.0,0.0],[100.0,1.0],[1000.0,1.5]]"
        );
        assert!(serde_json::from_str::<BhCurve>("[[100, 1.0], [50, 1.5]]").is_err());
    }
}
