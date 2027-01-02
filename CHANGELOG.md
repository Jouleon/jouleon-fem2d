# Changelog

All notable changes to `jouleon-fem2d` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the crate follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [3.2.8] - 2027-01-02

### Changed

- Pin jouleon-core 6.0.1.

## [3.2.7] - 2027-01-02

### Changed

- Pin jouleon-core 6.0.0.

## [3.2.6] - 2026-12-31

### Changed

- Pin jouleon-core 5.1.0.

## [3.2.5] - 2026-12-30

### Changed

- Pin jouleon-core 5.0.1: faster circuit simulation, same results.

## [3.2.4] - 2026-12-29

### Changed

- Pin jouleon-core 5.0.0.

## [3.2.3] - 2026-12-29

### Changed

- `inductance_curve` starts each point from the tangent dA/dI of the previous one: about half the Newton steps and 1.5
  times faster for a table of 12 rising currents into saturation. The results stay the same.
- Pin jouleon-core 4.0.0.

## [3.2.2] - 2026-12-29

### Changed

- Pin jouleon-core 3.15.0.

## [3.2.1] - 2026-12-29

### Changed

- Pin jouleon-core 3.14.0.

## [3.2.0] - 2026-12-29

### Added

- `templates::rac_sweep_with`: R_ac(f) table with the solves left to the caller, who may run them side by side.

### Changed

- All field solves use an own direct solver (nested dissection, multifrontal LDLᵀ, real and complex) instead of
  conjugate gradients. A factorisation serves all conductors, coils and time steps with the same matrix.
  Transient eddy currents are about 10 times faster, saturated magnetics 9 times, foil windings 15 to 30
  times. The results agree within 1e-8. Above 256 MB for a factorisation (48 MB on Android and in the
  browser) the solvers use conjugate gradients with IC(0) as before.
- Every solve checks the true residual at the end. A singular model, such as a heated body without cooling, is an
  error at every mesh size; at some sizes it gave a temperature of 1e12 °C.
- `SolveProgress::iteration` counts the reports of a factorisation, or the iterations of an iterative solve.
- Pin jouleon-core 3.13.1.

## [3.1.4] - 2026-12-28

### Changed

- Pin jouleon-core 3.13.0.

## [3.1.3] - 2026-12-28

### Fixed

- `microstrip` and `parallel_plate` refuse sizes that no mesh can hold (often one length in mm, the other
  in m) with an error that names both, instead of running for minutes (#11).

## [3.1.2] - 2026-12-28

### Changed

- Pin jouleon-core 3.12.0.

## [3.1.1] - 2026-12-28

### Changed

- Pin jouleon-core 3.11.0.

## [3.1.0] - 2026-12-28

### Added

- Stray field (`StrayField`, jouleon/jouleon#450): flux density along a line, the distance from which it
  stays below a value, and flux linkage, mutual inductance and induced voltage of a loop, for planar
  and axisymmetric models. `EddyCurrentModel`, `AxisymmetricInductanceModel` and
  `custom::BuiltModel` give it with `stray_field`.
- Template `busbar_pair`: two parallel bars that carry the current there and back.
- `eddy_field_map` gives the flux density too.

### Changed

- Pin jouleon-core 3.10.0.

## [3.0.10] - 2026-12-28

### Changed

- Pin jouleon-core 3.9.0 (EMC filter design), so that every repository above links one
  jouleon-core. No code change.

## [3.0.9] - 2026-12-27

### Changed

- Pin jouleon-core 3.8.0 (conducted emission), so that every repository above links one
  jouleon-core. No code change.

## [3.0.8] - 2026-12-27

### Changed

- Pin jouleon-core 3.7.0 (memory limit for circuit transients), so that every repository above links
  one jouleon-core. No code change.

## [3.0.7] - 2026-12-25

### Changed

- Pin jouleon-core 3.6.1 (full bridge with a large leakage inductance), so that every repository
  above links one jouleon-core. No code change.

## [3.0.6] - 2026-12-25

### Changed

- Pin jouleon-core 3.6.0 (inductor waveforms and output capacitor currents), so that every
  repository above links one jouleon-core. No code change.

## [3.0.5] - 2026-12-24

### Changed

- Pin jouleon-core 3.5.0 (double pulse to the end of the recovery, loss of both edges), so that every
  repository above links one jouleon-core. No code change.

## [3.0.4] - 2026-12-24

### Changed

- Pin jouleon-core 3.4.0 (detailed transient for real switching edges), so that every repository
  above links one jouleon-core. No code change.

## [3.0.3] - 2026-12-24

### Changed

- Pin jouleon-core 3.3.0 (controller design and step figures), so that every repository above
  links one jouleon-core. No code change.

## [3.0.2] - 2026-12-23

### Changed

- Pin jouleon-core 3.2.0 (sampled closed loop of the switching transient), so that every repository above links one
  jouleon-core. No code change.

## [3.0.1] - 2026-12-20

### Changed

- Pin jouleon-core 3.1.0 (new passive-component and filter helpers, jouleon/jouleon-core#4), so
  that every repository above links one jouleon-core for release v3.0.0 of Jouleon. No code change.

## [3.0.0] - 2026-12-19

### Changed

- Moved out of the Jouleon monorepo into its own repository `jouleon/jouleon-fem2d`, with its full
  history (multi-repo split, step R3, jouleon/jouleon#322). The code equals `jouleon-fem2d` 2.17.1
  of the monorepo (main fa8a84a); the major version marks the new way the crate is obtained (Git
  tag of this repo instead of a path in the monorepo).
