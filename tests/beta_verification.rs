//! Verification of the BETA-FEM-01 additions against independent expected values:
//!
//! - observer/cancel: a 20-point R_ac sweep stops within the point in which the observer says
//!   stop, the progress is monotone from 0 to 1, and observing does not change the results;
//! - microstrip field map: Gauss's law, the flux ∮D·n of the nodal potential around the strip
//!   equals the charge C'·V of the extracted capacitance, and Hammerstad–Jensen's C';
//! - flux lines: contours of A_z of a single round wire are the circles of the closed form
//!   A(r) = μ0·I/(2π)·ln(r_return/r) outside and μ0·I/(2π)·(ln(r_return/a) + (1 − r²/a²)/2)
//!   inside the wire (Ampère);
//! - decimation: the default busbar map is brought below the display cap; the full map's loss
//!   equals ½·I²/(σ·w·t) at DC. The decimated loss equals the full one by construction (per
//!   region rescale); the independent checks are the bar cross-section, the plain mean remap
//!   of the loss and of ∫|J| dA, and the size of the rescale factor.

use std::f64::consts::PI;

use jouleon_core::Error;
use jouleon_fem2d::constants::{EPSILON_0, MU_0};
use jouleon_fem2d::templates::{
    bar, busbar, coax_capacitance, coax_inductance, microstrip, rac_sweep, rac_sweep_observed,
    round_wire,
};
use jouleon_fem2d::{Control, FieldQuantity, NodalField, Point2, SolveProgress};

const SIGMA: f64 = 5.8e7;

fn sweep_freqs() -> Vec<f64> {
    (0..20).map(|k| 1e3 * 1.4f64.powi(k)).collect()
}

#[test]
fn sweep_cancel_stops_within_the_point() {
    // Stop at the first iteration inside the 6th frequency (step 6: step 0 is the DC solve).
    let model = round_wire(1e-3, 4e-3, SIGMA, 1.0, 0.25).unwrap();
    let mut calls: Vec<SolveProgress> = Vec::new();
    let mut stopped_at = None;
    let r = rac_sweep_observed(&model, &sweep_freqs(), 0, &mut |p| {
        assert!(stopped_at.is_none(), "observer called after Stop: {p:?}");
        calls.push(p);
        if p.step == 6 && p.iteration > 0 {
            stopped_at = Some(calls.len());
            Control::Stop
        } else {
            Control::Continue
        }
    });
    assert_eq!(r, Err(Error::Cancelled));
    assert_eq!(stopped_at, Some(calls.len()));
    assert!(calls.iter().all(|p| p.step <= 6 && p.steps == 21));
    // Cancel between points: Stop at the start of step 3.
    let r = rac_sweep_observed(&model, &sweep_freqs(), 0, &mut |p| {
        assert!(p.step <= 3);
        if p.step == 3 {
            Control::Stop
        } else {
            Control::Continue
        }
    });
    assert_eq!(r, Err(Error::Cancelled));
}

#[test]
fn sweep_progress_is_monotone_and_results_unchanged() {
    let model = round_wire(1e-3, 4e-3, SIGMA, 1.0, 0.25).unwrap();
    let freqs = sweep_freqs();
    let mut f: Vec<f64> = Vec::new();
    let mut steps: Vec<usize> = Vec::new();
    let pts = rac_sweep_observed(&model, &freqs, 0, &mut |p| {
        f.push(p.fraction);
        steps.push(p.step);
        Control::Continue
    })
    .unwrap();
    assert!(f.len() > 21);
    assert!(f[0] >= 0.0 && *f.last().unwrap() == 1.0);
    assert!(f.windows(2).all(|w| w[1] >= w[0] && w[1] <= 1.0), "{f:?}");
    assert!(steps.windows(2).all(|w| w[1] >= w[0]));
    assert_eq!(*steps.last().unwrap(), 20);
    assert_eq!(pts[..3], rac_sweep(&model, &freqs[..3], 0).unwrap()[..]);
}

/// Hammerstad & Jensen, IEEE MTT-S Digest 1980, pp. 407–409, eqs. (2)–(4), zero strip
/// thickness: C' in F/m.
fn hammerstad_jensen_c(w: f64, h: f64, er: f64) -> f64 {
    let c0 = 299_792_458.0;
    let u = w / h;
    let eta0 = MU_0 * c0;
    let f = 6.0 + (2.0 * PI - 6.0) * (-(30.666 / u).powf(0.7528)).exp();
    let z01 = eta0 / (2.0 * PI) * (f / u + (1.0 + (2.0 / u).powi(2)).sqrt()).ln();
    let a = 1.0
        + ((u.powi(4) + (u / 52.0).powi(2)) / (u.powi(4) + 0.432)).ln() / 49.0
        + (1.0 + (u / 18.1).powi(3)).ln() / 18.7;
    let b = 0.564 * ((er - 0.9) / (er + 3.0)).powf(0.053);
    let eps_eff = (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * (1.0 + 10.0 / u).powf(-a * b);
    eps_eff / (c0 * z01)
}

/// ∫ ε·(−∇φ)·n ds along the straight segment p → q with the unit normal n, exact for the P1
/// field: the segment is clipped against every triangle. `eps` gives ε (F/m) at a point.
fn flux(
    n: &NodalField,
    p: Point2,
    q: Point2,
    normal: [f64; 2],
    eps: impl Fn(Point2) -> f64,
) -> f64 {
    let len = (q.x - p.x).hypot(q.y - p.y);
    let mut total = 0.0;
    for tri in &n.triangles {
        let v = tri.map(|i| n.nodes[i as usize]);
        let u = tri.map(|i| n.values[i as usize]);
        let area2 = (v[1].x - v[0].x) * (v[2].y - v[0].y) - (v[2].x - v[0].x) * (v[1].y - v[0].y);
        // Barycentric λ_i(s) along the segment is affine in s ∈ [0, 1]: clip to all λ_i ≥ 0.
        let (mut lo, mut hi) = (0.0f64, 1.0f64);
        let mut grad = [0.0; 2];
        // A segment along a mesh edge belongs half to each of the two triangles.
        let mut weight = 1.0;
        for i in 0..3 {
            let (b, c) = (v[(i + 1) % 3], v[(i + 2) % 3]);
            let lam = |x: Point2| ((b.x - x.x) * (c.y - x.y) - (c.x - x.x) * (b.y - x.y)) / area2;
            let (l0, l1) = (lam(p), lam(q));
            grad[0] += u[i] * (b.y - c.y) / area2;
            grad[1] += u[i] * (c.x - b.x) / area2;
            if l0.abs() < 1e-12 && l1.abs() < 1e-12 {
                weight = 0.5;
                continue;
            }
            if (l1 - l0).abs() < 1e-300 {
                if l0 < 0.0 {
                    hi = -1.0;
                }
            } else {
                let s = -l0 / (l1 - l0);
                if l1 > l0 {
                    lo = lo.max(s);
                } else {
                    hi = hi.min(s);
                }
            }
        }
        if hi > lo {
            let s = 0.5 * (lo + hi);
            let m = Point2::new(p.x + s * (q.x - p.x), p.y + s * (q.y - p.y));
            total +=
                -eps(m) * (grad[0] * normal[0] + grad[1] * normal[1]) * (hi - lo) * len * weight;
        }
    }
    total
}

#[test]
fn microstrip_gauss_law_matches_the_extracted_capacitance() {
    // Half model x ≥ 0: the rectangular contour at distance d around the half strip
    // (0 ≤ x ≤ w/2, y = h) closes on the symmetry plane x = 0 (no normal flux there), so the
    // full-line charge is twice the contour flux; Q = C'·V with V = 2 V. Gauss's law holds
    // for every d; the P1 gradient on one line is only O(h) accurate (about ±1.5 % here), so
    // the flux is averaged over 41 contours d = 0.3·h … 0.7·h, which is the area (band)
    // form of the same identity and accurate to O(h²).
    let (w, h, er, v) = (1.9e-3, 1e-3, 4.4, 2.0);
    let model = microstrip(w, h, 0.0, er, 1.0).unwrap();
    let c = model.solve().unwrap().c_f_per_m;
    let maps = model
        .field_map_observed(0, v, FieldQuantity::ElectricField, None, &mut |_| {
            Control::Continue
        })
        .unwrap();
    let n = &maps.nodal;
    assert_eq!(n.quantity, FieldQuantity::Potential);
    assert!((n.max - v).abs() < 1e-9 && n.min.abs() < 1e-9);
    let eps = |p: Point2| EPSILON_0 * if p.y < h { er } else { 1.0 };
    let samples = 41;
    let mut q_sum = 0.0;
    for k in 0..samples {
        let d = h * (0.3 + 0.4 * k as f64 / (samples - 1) as f64);
        let (x1, y0, y1) = (0.5 * w + d, h - d, h + d);
        let q_half = flux(
            n,
            Point2::new(0.0, y0),
            Point2::new(x1, y0),
            [0.0, -1.0],
            eps,
        ) + flux(n, Point2::new(x1, y0), Point2::new(x1, y1), [1.0, 0.0], eps)
            + flux(
                n,
                Point2::new(x1, y1),
                Point2::new(0.0, y1),
                [0.0, 1.0],
                eps,
            );
        q_sum += 2.0 * q_half;
    }
    let q = q_sum / samples as f64;
    let rel_c = q / (c * v) - 1.0;
    let rel_hj = q / (hammerstad_jensen_c(w, h, er) * v) - 1.0;
    eprintln!("microstrip Gauss: rel to C' {rel_c:.2e}, rel to H-J {rel_hj:.2e}");
    assert!(rel_c.abs() < 0.01, "{rel_c}");
    // H-J (0.2 % in ε_eff) plus the default-mesh error of C' (≤ 0.6 %, unit tests).
    assert!(rel_hj.abs() < 0.01, "{rel_hj}");
    // The map is |E| per triangle on the same mesh, the plain field map is the same.
    assert_eq!(maps.map.triangles, n.triangles);
    let plain = model
        .field_map(0, v, FieldQuantity::ElectricField, None)
        .unwrap();
    assert_eq!(plain, maps.map);
}

#[test]
fn round_wire_flux_lines_are_circles() {
    // DC, I = 3 A, a = 1 mm, r_return = 5 mm. Levels from the closed form at the radii r_k;
    // every contour point must lie on r_k (P1 interpolation error O(h²)) and the contour
    // length must be 2π·r_k (polygon of the mesh).
    let (a, rr, i) = (1e-3, 5e-3, 3.0);
    let model = round_wire(a, rr, SIGMA, 1.0, 1.0).unwrap();
    let maps = model
        .field_map_observed(0.0, 0, FieldQuantity::CurrentDensity, i, None, &mut |_| {
            Control::Continue
        })
        .unwrap();
    let k = MU_0 * i / (2.0 * PI);
    let a_of = |r: f64| {
        if r < a {
            k * ((rr / a).ln() + 0.5 * (1.0 - r * r / (a * a)))
        } else {
            k * (rr / r).ln()
        }
    };
    let radii = [0.5e-3, 1.5e-3, 2.5e-3, 4e-3];
    let lines = maps.nodal.iso_lines(&radii.map(a_of)).unwrap();
    for (line, &r_k) in lines.iter().zip(&radii) {
        assert!(!line.segments.is_empty());
        let mut worst = 0.0f64;
        let mut length = 0.0;
        for s in &line.segments {
            for p in s {
                worst = worst.max((p.x.hypot(p.y) / r_k - 1.0).abs());
            }
            length += (s[1].x - s[0].x).hypot(s[1].y - s[0].y);
        }
        let rel_len = length / (2.0 * PI * r_k) - 1.0;
        eprintln!("r = {r_k} m: max radius deviation {worst:.1e}, length rel {rel_len:.1e}");
        // P1 interpolation error δA ≈ h²/8·|A''| moves the contour by δr = δA/|A'|; both
        // inside (A'' = −k/a², A' = −k·r/a²) and outside (A'' = k/r², A' = −k/r) this is
        // δr/r ≈ h²/(8·r²). With the local h of the default mesh (about 0.1 mm in the wire,
        // finer near its surface) that is about 7e-3 at r = a/2 and below 1e-3 outside.
        let tol = if r_k < a { 1e-2 } else { 2e-3 };
        assert!(worst < tol, "r = {r_k}: {worst}");
        assert!(rel_len.abs() < 2e-3, "r = {r_k}: {rel_len}");
    }
    // Decimation keeps the contours on the circles (coarser mesh, larger tolerance).
    let coarse = maps.nodal.decimate(maps.nodal.triangles.len() / 3).unwrap();
    assert!(coarse.triangles.len() <= maps.nodal.triangles.len() / 3);
    let line = &coarse.iso_lines(&[a_of(2.5e-3)]).unwrap()[0];
    for p in line.segments.iter().flatten() {
        assert!((p.x.hypot(p.y) / 2.5e-3 - 1.0).abs() < 0.02);
    }
}

#[test]
fn busbar_map_is_decimated_below_the_cap_with_its_loss() {
    // App default busbar (10 mm × 2 mm, return at 30 mm), 100 kHz (δ = 0.21 mm), I = 10 A.
    let (w, t, rr, i) = (10e-3, 2e-3, 30e-3, 10.0);
    let model = busbar(w, t, rr, SIGMA, 1.0, 1.0).unwrap();
    for f in [0.0, 1e5] {
        let maps = model
            .field_map_observed(f, 0, FieldQuantity::LossDensity, i, None, &mut |_| {
                Control::Continue
            })
            .unwrap();
        let full = maps.map.integral();
        if f == 0.0 {
            // Uniform DC current: P' = ½·I²/(σ·w·t) (peak phasor).
            let p_ex = 0.5 * i * i / (SIGMA * w * t);
            assert!((full / p_ex - 1.0).abs() < 1e-9, "{full} vs {p_ex}");
        }
        eprintln!("busbar f = {f} Hz: {} triangles", maps.map.triangles.len());
        if f > 0.0 {
            // The app default at 100 kHz has 18 198 triangles (skin-depth grading).
            assert!(maps.map.triangles.len() > 10_000);
        }
        for cap in [10_000, 3_000, 500] {
            if f > 0.0 && cap < 3_000 {
                continue; // the DC map covers the stages of small caps
            }
            if maps.map.triangles.len() <= cap {
                continue;
            }
            let m = maps.clone().decimated(Some(cap)).unwrap();
            assert!(
                m.map.triangles.len() <= cap,
                "cap {cap}: {}",
                m.map.triangles.len()
            );
            assert_eq!(m.map.triangles, m.nodal.triangles);
            assert_eq!(m.map.nodes, m.nodal.nodes);
            // Exact by construction after an edge collapse (per-region rescale), so this
            // only guards the bookkeeping, not the accuracy of the coarse map.
            let rel = m.map.integral() / full - 1.0;
            assert!(rel.abs() < 1e-9, "cap {cap}: loss rel {rel}");
            assert!((0..m.map.triangles.len()).all(|k| m.map.triangle_area(k) > 0.0));
            // The bar keeps its cross-section w·t up to the cap's border relaxation.
            let bar: f64 = (0..m.map.triangles.len())
                .filter(|&k| m.map.values[k] > 0.0)
                .map(|k| m.map.triangle_area(k))
                .sum();
            let rel_area = bar / (w * t) - 1.0;
            eprintln!(
                "  cap {cap}: {} tri, loss rel {rel:.1e}, bar area rel {rel_area:.1e}",
                m.map.triangles.len()
            );
            assert!(rel_area.abs() < 0.01, "cap {cap}: bar area rel {rel_area}");
            if f == 0.0 || cap < 3_000 {
                continue;
            }
            // Plain area-weighted mean remap of the same loss density (tagged as another
            // quantity, so no rescale): its error is the area mismatch between a coarse
            // triangle and the fine ones merged into it, weighted by the skin-layer loss.
            // Observed −1.3 % at cap 10 000 and +1.0 % at 3 000 (+16 % at 500), so the 1 %
            // loss acceptance of #147 holds only through the rescale; 2 % bounds the plain
            // remap at display caps, and the rescale factor (local display error) must stay
            // within 1/1.15 … 1.15 (observed 1.046 and 1.112).
            let plain = jouleon_fem2d::FieldMap {
                quantity: FieldQuantity::CurrentDensity,
                ..maps.map.clone()
            }
            .decimate(cap)
            .unwrap();
            assert_eq!(plain.triangles, m.map.triangles);
            let rel_plain = plain.integral() / full - 1.0;
            let scale = m
                .map
                .values
                .iter()
                .zip(&plain.values)
                .filter(|(_, p)| **p > 0.0)
                .map(|(s, p)| s / p)
                .fold(1.0f64, |acc, r| acc.max(r).max(1.0 / r));
            eprintln!("  cap {cap}: plain loss remap rel {rel_plain:.1e}, rescale {scale:.3}");
            assert!(
                rel_plain.abs() < 0.02,
                "cap {cap}: plain loss rel {rel_plain}"
            );
            assert!(scale < 1.15, "cap {cap}: rescale factor {scale}");
            // ∫|J| dA by the plain mean remap (observed −0.4 % at 10 000, +0.4 % at 3 000).
            let j_full = model
                .field_map(f, 0, FieldQuantity::CurrentDensity, i, None)
                .unwrap();
            let j = j_full.decimate(cap).unwrap();
            let rel_j = j.integral() / j_full.integral() - 1.0;
            eprintln!("  cap {cap}: integral |J| rel {rel_j:.1e}");
            assert!(rel_j.abs() < 0.01, "cap {cap}: |J| rel {rel_j}");
            assert_eq!(j.triangles, m.map.triangles);
        }
    }
}

#[test]
fn static_field_maps_carry_the_closed_form_potential_and_cancel() {
    // Coax capacitor a = 1 mm, b = 3 mm, inner at 5 V: φ(r) = V·ln(b/r)/ln(b/a) (Gauss).
    let (a, b, v) = (1e-3, 3e-3, 5.0);
    let model = coax_capacitance(a, b, 1.0, 1.0).unwrap();
    let mut last = 0.0;
    let maps = model
        .field_map_observed(0, &[v], FieldQuantity::ElectricField, None, &mut |p| {
            assert!(p.fraction >= last);
            last = p.fraction;
            Control::Continue
        })
        .unwrap();
    assert_eq!(last, 1.0);
    let n = &maps.nodal;
    let mut worst = 0.0f64;
    for (p, &phi) in n.nodes.iter().zip(&n.values) {
        let r = p.x.hypot(p.y).clamp(a, b);
        let exact = v * (b / r).ln() / (b / a).ln();
        // P1 interpolation error h²/8·|φ"| with φ" = V/(ln(b/a)·r²), largest at r = a
        // on the default mesh (observed 9.9e-4·V, largest next to the inner conductor).
        worst = worst.max((phi - exact).abs() / v);
    }
    eprintln!("coax nodal potential: max error {worst:.1e} of V");
    assert!(worst < 2e-3, "{worst}");
    // Stop inside the CG iterations of every static template.
    let stop = |p: SolveProgress| {
        if p.iteration >= 2 {
            Control::Stop
        } else {
            Control::Continue
        }
    };
    let r = model.field_map_observed(0, &[v], FieldQuantity::Potential, None, &mut { stop });
    assert_eq!(r.err(), Some(Error::Cancelled));
    let ind = coax_inductance(1e-3, 3e-3, 3.5e-3, SIGMA, 1.0, 0.5).unwrap();
    let r = ind.field_map_observed(0, &[1.0], FieldQuantity::FluxDensity, None, &mut { stop });
    assert_eq!(r.err(), Some(Error::Cancelled));
    let cf = bar(10e-3, 2e-3, 1e-3, SIGMA, 0.5).unwrap();
    let r = cf.field_map_observed(0, 1.0, FieldQuantity::CurrentDensity, None, &mut { stop });
    assert_eq!(r.err(), Some(Error::Cancelled));
    let ms = microstrip(1.9e-3, 1e-3, 0.0, 4.4, 0.25).unwrap();
    assert_eq!(
        ms.solve_refined_observed(0, &mut { stop }).err(),
        Some(Error::Cancelled)
    );
}
