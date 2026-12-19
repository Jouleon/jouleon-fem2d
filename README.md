# jouleon-fem2d

2D finite-element field solver of Jouleon (planar and axisymmetric): geometry and constrained Delaunay meshing, stationary current flow, electrostatics, magnetostatics (also nonlinear B-H), time-harmonic and transient eddy currents, thermal fields, R/L/C extraction and parametric model templates.

Pure Rust, no I/O; builds for Android and WASM.

## Licence

AGPL-3.0-or-later, with a commercial licence available; see
[LICENSING.md](https://github.com/jouleon/jouleon/blob/main/LICENSING.md).

Part of [Jouleon](https://github.com/jouleon/jouleon), electro-thermal loss simulation for power
electronics. Units are SI throughout (V, A, W, Ω, H, F, J, s, Hz, K/W); temperatures are in °C at
the API, temperature differences in K.
