#pragma once

/// @file
/// Three-dimensional cubic spline weights and mass-summation density.

#include <nexora/core/Result.hpp>
#include <numbers>

#include "neighbors/NeighborView3D.hpp"

namespace nexora::sph {

/// Writable scalar field, with one value per row of the producing operator.
template <class MemorySpace>
using BasicValues = Kokkos::View<real*, MemorySpace>;
using Values = BasicValues<Kokkos::HostSpace>;

/// @brief Store a trial density only when it is positive and finite.
/// @param value Candidate density in the configured real precision.
/// @param[out] output Destination, preserved when the candidate is rejected.
/// @return True if the value was stored.
KOKKOS_INLINE_FUNCTION bool store_positive_density(real value, real& output) {
    if (!(value > 0 && Kokkos::isfinite(value)))
        return false;
    output = value;
    return true;
}

/// @brief Evaluate the dimensionless 3D cubic spline (M4) kernel.
/// @param q Nonnegative distance divided by the smoothing length h.
/// @return Weight w(q), ranging from 1/pi at the origin to zero at and beyond q = 2.
/// The physical kernel is `w(q)/h^3`.
KOKKOS_INLINE_FUNCTION real m4_weight_3d(real q) {
    if (q >= 2)
        return 0;
    if (q < 1)
        return std::numbers::inv_pi_v<real> * (1 + q * q * (real{0.75} * q - real{1.5}));
    const real tail = 2 - q;
    return (real{0.25} * std::numbers::inv_pi_v<real>)*tail * tail * tail;
}

/// @brief Evaluate the dimensionless M4 gradient factor inside the support.
/// @param q Distance divided by h, in `[0, 2)`. The caller enforces the cutoff.
/// @return `-(dw/dq)/q`, with the finite limiting value 3/pi at the origin.
KOKKOS_INLINE_FUNCTION real m4_negative_radial_derivative_over_q_inside_support_3d(real q) {
    if (q < 1)
        return std::numbers::inv_pi_v<real> * (3 - real{2.25} * q);
    const real tail = 2 - q;
    return (real{.75} * std::numbers::inv_pi_v<real>)*(tail * tail / q);
}

/// @brief Sum mass-weighted M4 contributions at one source particle.
/// @param grid Sorted geometry supplying masses, neighbors and a single smoothing length h.
/// @param slot Center in sorted source order, owned or ghost.
/// @return Density in kg/m^3, including the self mass at q = 0 and neighbors in traversal order.
/// The caller checks representability.
template <class MemorySpace>
KOKKOS_INLINE_FUNCTION real density_at_slot_3d(const NeighborTraversal3D<MemorySpace>& grid,
                                               LocalIndex slot) {
    const auto& mass = grid.fields().mass;
    const real h = grid.smoothing_length();
    real sum = mass(slot) * std::numbers::inv_pi_v<real>;
    grid.for_each_neighbor_of_slot(slot, [&](LocalIndex neighbor, real distance_squared) {
        sum += mass(neighbor) * m4_weight_3d(Kokkos::sqrt(distance_squared) / h);
    });
    return sum / (h * h * h);
}

inline real density_at_slot_3d(const NeighborView3D& grid, LocalIndex slot) {
    return density_at_slot_3d(grid.device(), slot);
}

/// @brief Evaluate the mass-summation density on every owned row.
/// @param exec Execution instance with access to both the grid and output memory.
/// @param grid Geometry supplying both owned and ghost source masses.
/// @param[out] output Disjoint trial field in the order of NeighborView3D::owned_slots().
/// @return Success for finite sums, `invalid_argument` for a row-count mismatch, or
/// `numerical_failure` for a nonfinite sum. Allocation and execution exceptions map to
/// resource and execution failure statuses. Discard the trial on failure because some rows
/// may already hold finite results.
template <class ExecSpace>
Status evaluate_density_3d(const ExecSpace& exec,
                           const BasicNeighborView3D<typename ExecSpace::memory_space>& grid,
                           const BasicValues<typename ExecSpace::memory_space>& output);

}  // namespace nexora::sph
