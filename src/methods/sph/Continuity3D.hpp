#pragma once

/// @file
/// Owned-fluid density rate and its use of stage wall velocities.

#include <functional>

#include "Verlet3D.hpp"

namespace nexora::sph {

/// Material density derivative in kg/(m^3 s), in the stage's owned-row order.
using DensityRate3D = Kokkos::View<real*, Kokkos::HostSpace>;

/// Per-source flag recording a successful wall velocity sample during one Serial evaluation.
using StageVelocityReady3D = Kokkos::View<std::uint8_t*, Kokkos::HostSpace>;
/// Given a sorted wall slot, fill its three velocity components and return whether sampling
/// succeeded.
using WriteWallVelocity3D = std::function<bool(LocalIndex)>;

/// @brief Sum the SPH continuity equation on each owned fluid row.
///
/// Each neighbor contributes `m_j * dot(v_i - v_j, x_j - x_i) * (-(dw/dq)/q) / h^5`
/// for a normalized distance strictly between zero and two. All fields describe the same time.
/// @param exec Serial execution instance used for the reduction and wall cache.
/// @param grid Sorted geometry including the owned fluid and any wall sources.
/// @param owned_velocity Fluid velocities in owned-row order.
/// @param slot_to_owned_row Map from each fluid slot to its owned row. An empty map denotes
/// identity ordering and requires an all-fluid grid.
/// @param[out] rate Disjoint trial storage for one derivative per owned row.
/// @param[out] wall_velocity Scratch with three components per source slot, filled by `write_wall`.
/// @param[out] wall_ready Separate flag per source slot, cleared before sampling when rows exist.
/// @param write_wall Optional sampler called once per contributing wall slot on success.
/// Without a sampler, walls have zero velocity and both scratch views may be empty.
/// @return Success, including an empty owned set, or `numerical_failure` for a failed wall
/// sample or nonfinite rate. Discard the rate and scratch on failure.
Status evaluate_density_rate_3d(const Kokkos::Serial& exec, const NeighborView3D& grid,
                                const Velocity3D::const_type& owned_velocity,
                                const NeighborView3D::Indices& slot_to_owned_row,
                                const DensityRate3D& rate, const Velocity3D& wall_velocity = {},
                                const StageVelocityReady3D& wall_ready = {},
                                const WriteWallVelocity3D& write_wall = {});

}  // namespace nexora::sph
