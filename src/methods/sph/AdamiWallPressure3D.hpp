#pragma once

/// @file
/// Adami wall pressure reconstruction and its pressure-force coefficient.

#include <array>
#include <optional>

#include "Density3D.hpp"
#include "TaitEos.hpp"

namespace nexora::sph {

/// @brief Reconstruct the Adami gauge pressure at one wall particle.
///
/// Average `p_f + rho_f * dot(gravity - wall_acceleration, x_wall - x_f)` over fluid
/// neighbors using M4 weights. The common kernel normalization cancels in the quotient.
/// @param grid Geometry at the pressure evaluation time.
/// @param wall Sorted wall slot with at least one positively weighted fluid neighbor.
/// @param row_of_slot Map from each fluid source slot to its owned row.
/// @param density Positive fluid densities in owned-row order.
/// @param pressure Completed fluid gauge pressures in the same order.
/// @param wall_acceleration Physical acceleration of this wall particle at the same time.
/// @param gravity Constant gravitational acceleration in the same frame.
/// @return Weighted gauge pressure in Pa. The sum and quotient are evaluated in real precision.
real wall_pressure(const NeighborView3D& grid, LocalIndex wall,
                   const NeighborView3D::Indices& row_of_slot, const Values::const_type& density,
                   const Values::const_type& pressure, const std::array<real, 3>& wall_acceleration,
                   const std::array<real, 3>& gravity);

/// @brief Convert the Adami wall pressure into its symmetric pressure-force coefficient.
/// @param grid Geometry at the pressure evaluation time.
/// @param wall Sorted wall slot with a positively weighted fluid neighbor.
/// @param row_of_slot Map from fluid source slots to owned rows.
/// @param density Fluid densities in owned-row order.
/// @param pressure Completed fluid gauge pressures in the same order.
/// @param wall_acceleration Physical acceleration of the wall particle.
/// @param gravity Constant gravitational acceleration in the same frame.
/// @param eos Material law used to recover wall density from wall_pressure().
/// @return `p_wall/rho_wall^2`, or an empty optional if the inverse Tait density is
/// nonpositive or nonfinite. The force evaluation checks the resulting acceleration.
std::optional<real> wall_coefficient(const NeighborView3D& grid, LocalIndex wall,
                                     const NeighborView3D::Indices& row_of_slot,
                                     const Values::const_type& density,
                                     const Values::const_type& pressure,
                                     const std::array<real, 3>& wall_acceleration,
                                     const std::array<real, 3>& gravity, const TaitEos& eos);

}  // namespace nexora::sph
