#pragma once

/// @file
/// Retained particle geometry and owned-row mapping for WCSPH state.

#include <array>
#include <functional>
#include <methods/sph/ParticleFields3D.hpp>
#include <participants/ResourceBudget.hpp>

namespace nexora::sph {

/** @brief Accepted particle geometry independent of the evictable neighbor grid.
 *
 * Particle inputs retain the ordering supplied to this stage's grid. Rows map the
 * four owned numerical fields into this input ordering, even after cache eviction.
 * Fluid and wall particles share input storage. Only fluid particles have owned rows.
 * Views and shared budget tickets keep allocations alive without retaining a CellGrid.
 */
struct Geometry3D {
    /// Read-only host row indices.
    using Indices = Kokkos::View<const LocalIndex*, Kokkos::HostSpace>;
    /// Shared reservation retained with each admitted allocation.
    using Ticket = detail::ResourceBudget::Ticket;
    /// Reservations for position, mass, and shared ID/ghost storage, respectively.
    std::array<Ticket, 3> particle_storage;
    /// Reservation for owned_row_to_input.
    Ticket row_storage;
    /// Host particle arrays in this geometry's input order, including wall ghosts.
    ParticleFields3D input;
    /// Owned numerical row -> input slot containing the same stable particle ID.
    Indices owned_row_to_input;
    /// Particle connectivity generation. Unchanged by position-only stepping.
    TopologyVersion topology{1};
    /// Advances when the grid reports changed positions.
    GeometryVersion geometry{1};
    /// Advances when grid packing requires a new row mapping.
    LayoutVersion layout{1};

    /// Return retained source arrays without rebuilding the neighbor grid.
    const ParticleFields3D& fields() const {
        return input;
    }
};

/** @brief Compose grid-owned rows with the grid's sorted-slot-to-input permutation.
 * @param exec Serial execution instance used to build and fence the mapping.
 * @param geometry Destination. Its row storage is replaced only after completion.
 * @param owned_slots Valid owned slots in sorted grid order.
 * @param sorted_to_input Valid permutation from sorted grid slots to input slots.
 * @param reserve Admission callback for the new LocalIndex array's byte count.
 * @return Success or the reservation failure. Allocation/execution exceptions propagate.
 * @pre Both maps belong to the same validated CellGrid and all referenced slots are valid.
 */
Status establish_owned_rows(const Kokkos::Serial& exec, Geometry3D& geometry,
                            const Geometry3D::Indices& owned_slots,
                            const Geometry3D::Indices& sorted_to_input,
                            const std::function<Result<Geometry3D::Ticket>(std::size_t)>& reserve);

}  // namespace nexora::sph
