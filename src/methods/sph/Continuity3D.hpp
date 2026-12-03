#pragma once

/// @file
/// Owned-fluid density rate and its use of stage wall velocities.

#include <functional>
#include <type_traits>

#include "Verlet3D.hpp"

namespace nexora::sph {

/// Material density derivative in kg/(m^3 s), in the stage's owned-row order.
template <class MemorySpace>
using BasicDensityRate3D = Kokkos::View<real*, MemorySpace>;
using DensityRate3D = BasicDensityRate3D<Kokkos::HostSpace>;

/// Per-source flag marking a contributing wall slot during one evaluation.
template <class MemorySpace>
using BasicStageVelocityReady3D = Kokkos::View<std::uint8_t*, MemorySpace>;
using StageVelocityReady3D = BasicStageVelocityReady3D<Kokkos::HostSpace>;
/// Given a sorted wall slot, fill its three velocity components and return whether sampling
/// succeeded.
using WriteWallVelocity3D = std::function<bool(LocalIndex)>;

/// Temporary bytes per source including the caller's host velocity and device needed flag.
template <class ExecutionSpace>
constexpr std::size_t density_rate_wall_workspace_bytes_per_source() {
    constexpr bool host = std::is_same_v<typename ExecutionSpace::memory_space, Kokkos::HostSpace>;
    return (host ? 3 : 6) * sizeof(real) + (host ? 1 : 2) * sizeof(std::uint8_t);
}

/// @brief Sum the SPH continuity equation on each owned fluid row.
///
/// Each neighbor contributes `m_j * dot(v_i - v_j, x_j - x_i) * (-(dw/dq)/q) / h^5`
/// for a normalized distance strictly between zero and two. All fields describe the same time.
/// @param exec execution instance used for neighbor marking and the owned-row reduction.
/// @param grid Sorted geometry including the owned fluid and any wall sources.
/// @param owned_velocity Fluid velocities in owned-row order.
/// @param slot_to_owned_row Map from each fluid slot to its owned row. An empty map denotes
/// identity ordering and requires an all-fluid grid.
/// @param[out] rate Disjoint trial storage for one derivative per owned row.
/// @param[out] wall_velocity HostSpace scratch with three components per source slot, filled by
/// `write_wall`. Device evaluations explicitly upload the completed samples before the reduction.
/// @param[out] wall_ready Separate flag per source slot, cleared before sampling when rows exist.
/// @param write_wall Optional host sampler called once per contributing wall slot on success.
/// Calls are serialized after marking completes, allowing groups to share a translation cache.
/// Without a sampler, walls have zero velocity and both scratch views may be empty.
/// @return Success, including an empty owned set, or `numerical_failure` for a failed wall
/// sample or nonfinite rate. Discard the rate and scratch on failure.
template <class ExecutionSpace>
Status evaluate_density_rate_3d(
    const ExecutionSpace& exec,
    const BasicNeighborView3D<typename ExecutionSpace::memory_space>& grid,
    const typename BasicVelocity3D<typename ExecutionSpace::memory_space>::const_type&
        owned_velocity,
    const typename BasicNeighborView3D<typename ExecutionSpace::memory_space>::Indices&
        slot_to_owned_row,
    const BasicDensityRate3D<typename ExecutionSpace::memory_space>& rate,
    const Velocity3D& wall_velocity = {},
    const BasicStageVelocityReady3D<typename ExecutionSpace::memory_space>& wall_ready = {},
    const WriteWallVelocity3D& write_wall = {});

}  // namespace nexora::sph
