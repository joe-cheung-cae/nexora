#pragma once

/// @file
/// WCSPH material parameters and forward and inverse Tait relations.

#include <nexora/core/Real.hpp>
#include <nexora/core/Status.hpp>

namespace nexora::sph {

/// Material parameters for the weakly compressible Tait equation of state.
struct WcsphParameters {
    /// Equilibrium density in kg/m^3 at zero gauge pressure.
    real reference_density{};
    /// Sound speed in m/s at the reference density.
    real sound_speed{};
    /// Dimensionless exponent of the Tait power law.
    real gamma{};
    /// @brief Check the material constants before constructing a WCSPH state.
    /// @return Success if all three parameters are finite and positive, or `invalid_argument`.
    Status validate() const;
};

/// Converts between density and gauge pressure using a single WCSPH material.
class TaitEos {
   public:
    /// @brief Cache the material pressure scale `B = rho0*c0^2/gamma`.
    /// @param parameters Material constants copied into the EOS.
    explicit TaitEos(WcsphParameters parameters);
    /// @brief Check the stored material constants.
    /// @return The material parameter validation status. Callers check computed values separately.
    Status validate() const;

    /// @brief Evaluate the Tait pressure, retaining small perturbations near the reference density.
    /// @param density Positive finite mass density in kg/m^3.
    /// @return Gauge pressure `B*((density/rho0)^gamma - 1)` in Pa. The caller checks finiteness.
    real pressure(real density) const;
    /// @brief Invert the Tait law for a reconstructed wall pressure.
    /// @param pressure Gauge pressure in Pa. Positive density requires `pressure > -B`.
    /// @return Density `rho0*(1 + pressure/B)^(1/gamma)` in kg/m^3. The caller checks its range.
    real density_from_pressure(real pressure) const;

   private:
    /// Material constants used by both conversions.
    WcsphParameters parameters_;
    /// Pressure scale B evaluated in the configured real precision.
    real bulk_modulus_;
};

}  // namespace nexora::sph
