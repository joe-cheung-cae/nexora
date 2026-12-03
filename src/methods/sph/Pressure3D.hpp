#pragma once

/// @file
/// Tait pressure and symmetric pressure acceleration for owned fluid rows.

#include <array>
#include <functional>

#include "Density3D.hpp"
#include "TaitEos.hpp"

namespace nexora::sph {

/// Three Cartesian acceleration components in m/s^2 per owned fluid row.
using Acceleration3D = Kokkos::View<real* [3], Kokkos::LayoutLeft, Kokkos::HostSpace>;
/// Wall accelerations in m/s^2 indexed by sorted source slot.
using WallAcceleration3D = Kokkos::View<real* [3], Kokkos::LayoutLeft, Kokkos::HostSpace>;

/// @brief Size the participant's temporary pressure storage.
/// @param has_walls Whether the stage includes ghost wall sources.
/// @return Bytes per sorted source slot for a force coefficient and, with walls, a row index.
/// Multiply by the source count for a nonempty owned set. An empty owned set needs zero bytes.
std::size_t step_pressure_workspace_bytes_per_source(bool has_walls);

/// @brief Compute Tait pressure and symmetric M4 pressure acceleration on owned fluid rows.
///
/// A neighbor j contributes `-m_j * (p_i/rho_i^2 + p_j/rho_j^2) * grad_i(W_ij)`.
/// Coincident particles and particles at the support boundary exert zero pair force.
/// Contributing ghosts obtain density by mass summation at the ghost, then pressure from the EOS.
/// @param exec Serial execution instance.
/// @param grid Geometry whose sources cover the full support of each contributing ghost.
/// @param eos Material law shared by fluid and ghost sources.
/// @param owned_density Positive finite density in this geometry's owned-row order.
/// @param[out] owned_pressure Gauge pressure in Pa, one trial value per owned row.
/// @param[out] owned_acceleration Pressure acceleration in m/s^2 per owned row, excluding gravity.
/// @return Success, `invalid_argument` for invalid material parameters, owned storage or overlap,
/// or a failure status for an invalid numerical result or failed execution/allocation. The three
/// owned fields must be disjoint. Discard both outputs on failure, as either may contain writes.
Status evaluate_pressure_3d(const Kokkos::Serial& exec, const NeighborView3D& grid,
                            const TaitEos& eos, const Values::const_type& owned_density,
                            const Values& owned_pressure, const Acceleration3D& owned_acceleration);

/// @brief Compute owned pressure and pressure forces with Adami reconstruction at ghost walls.
///
/// Only contributing wall particles require a wall_coefficient(). All three owned fields
/// must be disjoint. The operator reads all required wall accelerations before writing fluid
/// accelerations, so those two views may overlap.
/// @param exec Serial execution instance.
/// @param grid Stage geometry in which every ghost represents a wall particle.
/// @param eos Material law for fluid pressure and the inverse wall density.
/// @param owned_density Positive finite fluid density in this geometry's owned-row order.
/// @param[out] owned_pressure Trial gauge pressure in Pa per owned row.
/// @param[out] owned_acceleration Trial pressure acceleration in m/s^2 per owned row.
/// @param wall_acceleration Physical acceleration by sorted source slot, disjoint from owned
/// pressure. Supply the full source extent when both fluid and wall particles are present.
/// @param gravity Body acceleration used only in the wall reconstruction.
/// @return Success or a status for invalid arguments, failed reconstruction, nonfinite results
/// or execution/allocation failure. Discard trial outputs after any failure.
Status evaluate_pressure_3d(const Kokkos::Serial& exec, const NeighborView3D& grid,
                            const TaitEos& eos, const Values::const_type& owned_density,
                            const Values& owned_pressure, const Acceleration3D& owned_acceleration,
                            const WallAcceleration3D::const_type& wall_acceleration,
                            const std::array<real, 3>& gravity);

/// Returns the physical acceleration of a wall particle identified by its sorted source slot.
using WallAccelerationAt3D = std::function<std::array<real, 3>(LocalIndex)>;
/// @brief Evaluate participant pressure forces, sampling each contributing Adami wall on demand.
///
/// The step owns disjoint trial outputs and validates field shapes, material and gravity before
/// entry. The Serial force loop caches each reconstructed wall coefficient for this stage.
/// @param exec Participant's Serial execution instance.
/// @param grid Stage geometry with one Adami wall particle per ghost slot.
/// @param eos Validated material law.
/// @param density Fluid density in this stage's owned-row order, disjoint from both outputs.
/// @param[out] pressure Gauge pressure in Pa per owned row.
/// @param[out] acceleration Pressure acceleration in m/s^2 per owned row, excluding gravity.
/// @param wall_acceleration Wall motion sampler independent of the acceleration output.
/// @param gravity Constant body acceleration for wall pressure reconstruction.
/// @param initial_density True to check positivity of user-supplied initial density. On later
/// steps the density writer has already established positive finite values.
/// @return Success or a failure status if pressure, inverse wall density or force evaluation
/// fails. Discard the trial outputs on failure.
Status evaluate_step_pressure_3d(const Kokkos::Serial& exec, const NeighborView3D& grid,
                                 const TaitEos& eos, const Values::const_type& density,
                                 const Values& pressure, const Acceleration3D& acceleration,
                                 const WallAccelerationAt3D& wall_acceleration,
                                 const std::array<real, 3>& gravity, bool initial_density);

}  // namespace nexora::sph
