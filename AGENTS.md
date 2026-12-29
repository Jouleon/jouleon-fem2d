# jouleon-fem2d – agent notes

Owner role: `fem2d` · Full instructions: [docs/agents/implementation/fem2d.md](https://github.com/jouleon/jouleon/blob/main/docs/agents/implementation/fem2d.md)

- 2D finite-element field solver (planar and axisymmetric): geometry, mesh, later assembly,
  solve and post-processing. Physics lives here and in `jouleon-core` only.
- No I/O, no threads, no global state, no printing. Must build for Android and wasm32 (iOS later).
- Geometry in m, areas in m², SI everywhere; units in every public doc comment.
- Pure Rust only: meshing uses `spade` (MIT/Apache-2.0). No Triangle, no linked Gmsh/GetDP/Elmer.
- Linear systems: `src/direct.rs` (own nested dissection + multifrontal LDLᵀ, written from the papers cited there;
  do not port code of an LGPL solver), `src/sparse.rs` (CSR, CG/COCG with IC(0) above the memory limit). Same
  matrix for several right-hand sides: factorise once (`DirichletSystem`).
- Every extraction function gets a closed-form check and a mesh convergence test.
- Errors via `jouleon_core::Error`; never panic on user geometry.
- Check: `scripts/check.sh` (fmt, clippy, tests, Android and WASM build check).

Repository-wide rules: [AGENTS.md](https://github.com/jouleon/jouleon/blob/main/AGENTS.md).
