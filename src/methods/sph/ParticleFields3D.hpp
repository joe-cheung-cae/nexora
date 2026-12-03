#pragma once

/// @file
/// Host views of particle positions, masses, identities and ownership.

#include <Kokkos_Core.hpp>
#include <cstdint>
#include <nexora/core/Types.hpp>

/// Three-dimensional SPH geometry, numerical operators and participant implementation.
namespace nexora::sph {
/// Read-only HostSpace fields for the particles of one geometry stage.
/// All four views share a first extent and row order. External inputs use caller order.
/// CellGrid::fields() uses sorted source slots, including both owned particles and ghosts.
struct ParticleFields3D {
    /// Cartesian particle centers in metres, with axes x, y and z in columns 0 through 2.
    Kokkos::View<const real* [3], Kokkos::LayoutLeft, Kokkos::HostSpace> position;
    /// Finite positive particle masses in kilograms, including ghost sources.
    Kokkos::View<const real*, Kokkos::HostSpace> mass;
    /// Stable particle IDs, unique across all sources of this stage.
    Kokkos::View<const std::uint64_t*, Kokkos::HostSpace> ids;
    /// Ownership flag per source. Zero denotes an owned row and one denotes a ghost.
    Kokkos::View<const std::uint8_t*, Kokkos::HostSpace> ghost;
};
}  // namespace nexora::sph
