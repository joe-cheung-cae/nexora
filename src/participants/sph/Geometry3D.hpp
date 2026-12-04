#pragma once

/// @file
/// Retained particle geometry and owned-row mapping for WCSPH state.

#include <array>
#include <functional>
#include <methods/sph/ParticleFields3D.hpp>
#include <participants/ResourceBudget.hpp>

namespace nexora::sph {

/// Keep the reservation for a staging copy alive until its consumer finishes.
template <class View>
struct StagedView3D {
    detail::ResourceBudget::Ticket storage;
    View view;
};

template <class Space, class Exec, class View>
auto stage_copy(const Exec& exec, const View& source, const detail::ResourceBudget& budget) {
    using Mirror =
        decltype(Kokkos::create_mirror_view(Kokkos::WithoutInitializing, Space{}, source));
    using ResultType = Result<StagedView3D<Mirror>>;
    if constexpr (std::is_same_v<typename View::memory_space, Space>) {
        return ResultType(StagedView3D<Mirror>{{}, source});
    } else {
        auto storage = budget.reserve(source.span() * sizeof(typename View::non_const_value_type));
        if (!storage.ok())
            return ResultType(storage.status());
        const auto allocation_exec = [&] {
            if constexpr (std::is_same_v<Space, typename Exec::memory_space>) {
                return exec;
            } else {
                static_assert(std::is_same_v<Space, Kokkos::HostSpace>);
                return Kokkos::DefaultHostExecutionSpace{};
            }
        }();
        auto mirror = Kokkos::create_mirror(
            Kokkos::view_alloc(allocation_exec, Space{}, Kokkos::WithoutInitializing), source);
        Kokkos::deep_copy(exec, mirror, source);
        exec.fence("sph.geometry.staging_copy_complete");
        return ResultType(StagedView3D<Mirror>{std::move(storage).value(), std::move(mirror)});
    }
}

/** @brief Accepted particle geometry independent of the evictable neighbor grid.
 *
 * Particle inputs retain the ordering supplied to this stage's grid. Rows map the
 * four owned numerical fields into this input ordering, even after cache eviction.
 * Fluid and wall particles share input storage. Only fluid particles have owned rows.
 * Views and shared budget tickets keep allocations alive without retaining a CellGrid.
 */
template <class Space>
struct BasicGeometry3D {
    /// Read-only row indices in the participant's memory space.
    using Indices = Kokkos::View<const LocalIndex*, Space>;
    /// Shared reservation retained with each admitted allocation.
    using Ticket = detail::ResourceBudget::Ticket;
    /// Reservations for position, mass, and shared ID/ghost storage, respectively.
    std::array<Ticket, 3> particle_storage;
    /// Reservation for owned_row_to_input.
    Ticket row_storage;
    /// Separate reservation when initial ghost flags are uploaded independently of IDs.
    Ticket ghost_storage;
    /// Particle arrays in this geometry's input order, including wall ghosts.
    BasicParticleFields3D<Space> input;
    /// Owned numerical row -> input slot containing the same stable particle ID.
    Indices owned_row_to_input;
    /// Particle connectivity generation. Unchanged by position-only stepping.
    TopologyVersion topology{1};
    /// Advances when the grid reports changed positions.
    GeometryVersion geometry{1};
    /// Advances when grid packing requires a new row mapping.
    LayoutVersion layout{1};

    /// Return retained source arrays without rebuilding the neighbor grid.
    const BasicParticleFields3D<Space>& fields() const {
        return input;
    }
};

using Geometry3D = BasicGeometry3D<Kokkos::HostSpace>;

/** @brief Compose grid-owned rows with the grid's sorted-slot-to-input permutation.
 * @param exec Execution instance used to build and fence the mapping.
 * @param geometry Destination. Its row storage is replaced only after completion.
 * @param owned_slots Valid owned slots in sorted grid order.
 * @param sorted_to_input Valid permutation from sorted grid slots to input slots.
 * @param reserve Admission callback for the new LocalIndex array's byte count.
 * @return Success or the reservation failure. Allocation/execution exceptions propagate.
 * @pre Both maps belong to the same validated CellGrid and all referenced slots are valid.
 */
template <class ExecSpace>
Status establish_owned_rows(
    const ExecSpace& exec, BasicGeometry3D<typename ExecSpace::memory_space>& geometry,
    const Kokkos::View<const LocalIndex*, typename ExecSpace::memory_space>& owned_slots,
    const Kokkos::View<const LocalIndex*, typename ExecSpace::memory_space>& sorted_to_input,
    const std::function<Result<Geometry3D::Ticket>(std::size_t)>& reserve);

}  // namespace nexora::sph
