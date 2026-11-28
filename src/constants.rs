//! Physical constants (CODATA 2018 recommended values, SI units).
//!
//! Reference: E. Tiesinga et al., "CODATA recommended values of the fundamental physical
//! constants: 2018", Rev. Mod. Phys. 93 (2021) 025010. Since the 2019 SI revision μ0 is a
//! measured quantity; it differs from 4π·1e-7 H/m by 5.5e-10 relative.

/// Vacuum permittivity ε0 in F/m.
pub const EPSILON_0: f64 = 8.854_187_812_8e-12;

/// Vacuum permeability μ0 in H/m.
pub const MU_0: f64 = 1.256_637_062_12e-6;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_of_light_from_eps0_and_mu0() {
        // c = 1/√(ε0·μ0) = 299 792 458 m/s exactly (defining constant); both CODATA values
        // carry ~1.5e-10 relative uncertainty.
        let c = 1.0 / (EPSILON_0 * MU_0).sqrt();
        assert!((c / 299_792_458.0 - 1.0).abs() < 1e-9, "c = {c}");
    }
}
