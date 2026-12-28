//! Progress observer and cancellation of field solves and sweeps (BETA-FEM-01).
//!
//! Long solves have `*_observed` variants that take an observer
//! `&mut dyn FnMut(SolveProgress) -> Control`, the pattern of the `jouleon-core` circuit
//! simulations ([`jouleon_core::circuit::Control`] is reused). The observer is called inside
//! the linear solves (during the factorisation and once per CG/COCG iteration) and between the
//! points of a sweep.
//! Returning [`Control::Stop`] ends the call at once with [`jouleon_core::Error::Cancelled`];
//! the observer runs on the caller's thread, the solver keeps no state between calls.
//!
//! **Fraction done.** A call is split into equal steps (one per sweep point or linear solve).
//! Inside a factorisation the fraction of the current step follows the arithmetic operations
//! done, inside an iterative solve it is estimated from the residual,
//! ln(‖r‖/‖b‖)/ln(rel_tol) clamped to [0, 1]. [`SolveProgress::fraction`] is non-decreasing
//! over the whole call, starts at ≥ 0 and the last call of a completed run reports exactly 1.

use jouleon_core::{Error, Result};

pub use jouleon_core::circuit::Control;

/// Progress of a running field solve, passed to the observer of the `*_observed` functions.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SolveProgress {
    /// Fraction of the call done, dimensionless in [0, 1], non-decreasing over the call;
    /// exactly 1 at the last call of a completed run.
    pub fraction: f64,
    /// Index of the current step (sweep point of [`crate::templates::rac_sweep_observed`],
    /// counting the DC solve as step 0; 0 for a single solve), count from 0.
    pub step: usize,
    /// Number of steps of the call (count, ≥ 1).
    pub steps: usize,
    /// Position inside the current linear solve (count from 1; 0 between solves): the iteration
    /// of an iterative solve, or the number of the report of a complete factorisation (at most
    /// 50 of them, in equal shares of the work).
    pub iteration: usize,
}

/// Observer of a field solve: called with the progress, answers whether to go on.
pub type Observer<'a> = &'a mut dyn FnMut(SolveProgress) -> Control;

/// Maps the progress of nested parts of a call (steps, linear solves, iterations) onto one
/// monotone fraction and forwards it to the observer.
pub(crate) struct Tracker<'a> {
    observer: &'a mut dyn FnMut(SolveProgress) -> Control,
    lo: f64,
    hi: f64,
    last: f64,
    step: usize,
    steps: usize,
}

impl<'a> Tracker<'a> {
    /// A tracker of a call with `steps` steps (at least 1).
    pub(crate) fn new(observer: &'a mut dyn FnMut(SolveProgress) -> Control, steps: usize) -> Self {
        Self {
            observer,
            lo: 0.0,
            hi: 1.0,
            last: 0.0,
            step: 0,
            steps: steps.max(1),
        }
    }

    /// Reports the fraction `inner` (clamped to [0, 1]) of the current range at `iteration`.
    pub(crate) fn report(&mut self, inner: f64, iteration: usize) -> Result<()> {
        let inner = if inner.is_finite() {
            inner.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let f = (self.lo + (self.hi - self.lo) * inner).max(self.last);
        self.last = f;
        let p = SolveProgress {
            fraction: f,
            step: self.step,
            steps: self.steps,
            iteration,
        };
        match (self.observer)(p) {
            Control::Continue => Ok(()),
            Control::Stop => Err(Error::Cancelled),
        }
    }

    /// Starts step `step` of the call: the range becomes [step/steps, (step + 1)/steps] and
    /// the observer is told (fraction at the start of the step).
    pub(crate) fn begin_step(&mut self, step: usize) -> Result<()> {
        self.step = step.min(self.steps - 1);
        let n = self.steps as f64;
        self.lo = self.step as f64 / n;
        self.hi = (self.step as f64 + 1.0) / n;
        self.report(0.0, 0)
    }

    /// Runs `f` with the part `[k/n, (k + 1)/n]` of the current range as its range.
    pub(crate) fn part<T>(
        &mut self,
        k: usize,
        n: usize,
        f: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let (lo, hi) = (self.lo, self.hi);
        let n = n.max(1) as f64;
        self.lo = lo + (hi - lo) * k as f64 / n;
        self.hi = lo + (hi - lo) * (k as f64 + 1.0) / n;
        let r = f(self);
        self.lo = lo;
        self.hi = hi;
        r
    }

    /// Reports the end of the call (fraction 1).
    pub(crate) fn finish(&mut self) -> Result<()> {
        self.lo = 1.0;
        self.hi = 1.0;
        self.report(1.0, 0)
    }
}

/// Fraction of an iterative solve from the residual: ln(r/b)/ln(rel_tol), in [0, 1].
pub(crate) fn residual_fraction(r_over_b: f64, rel_tol: f64) -> f64 {
    if r_over_b <= rel_tol {
        1.0
    } else if r_over_b >= 1.0 {
        0.0
    } else {
        r_over_b.ln() / rel_tol.ln()
    }
}

/// Runs `f` with a tracker that never stops (the plain, unobserved functions).
pub(crate) fn unobserved<T>(
    steps: usize,
    f: impl FnOnce(&mut Tracker<'_>) -> Result<T>,
) -> Result<T> {
    let mut go = |_: SolveProgress| Control::Continue;
    let mut t = Tracker::new(&mut go, steps);
    f(&mut t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fraction_is_monotone_and_stop_cancels() {
        let mut seen = Vec::new();
        let mut obs = |p: SolveProgress| {
            seen.push(p.fraction);
            Control::Continue
        };
        let mut t = Tracker::new(&mut obs, 2);
        t.begin_step(0).unwrap();
        t.part(1, 2, |t| t.report(0.5, 3)).unwrap();
        // A smaller inner fraction later (second part's start is below) never goes back.
        t.part(0, 2, |t| t.report(0.1, 1)).unwrap();
        t.begin_step(1).unwrap();
        t.finish().unwrap();
        assert_eq!(seen, vec![0.0, 0.375, 0.375, 0.5, 1.0]);
        let mut stop = |_: SolveProgress| Control::Stop;
        let mut t = Tracker::new(&mut stop, 1);
        assert_eq!(t.report(0.0, 0), Err(Error::Cancelled));
        assert_eq!(residual_fraction(1e-6, 1e-12), 0.5);
        assert_eq!(residual_fraction(2.0, 1e-12), 0.0);
    }
}
