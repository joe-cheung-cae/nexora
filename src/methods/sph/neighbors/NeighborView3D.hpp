#pragma once

/// @file
/// Read-only neighbor traversal over one sorted SPH geometry stage.

#include <array>
#include <memory>
#include <methods/sph/ParticleFields3D.hpp>
#include <utility>

namespace nexora::sph {

/// @brief Read-only, nonperiodic neighbor query over a single geometry stage.
///
/// Copies retain the sorted fields, owned-row map, dense cell offsets and their storage
/// reservations. Traversal enumerates each geometric candidate in increasing sorted slot
/// order by scanning adjacent cells on demand. The query stores no per-particle adjacency.
/// Owned and ghost particles are both sources. Self is excluded by slot, so a distinct
/// particle at the same position can still be visited. The inclusive cutoff is
/// `d^2 <= (2h)^2` in `real` arithmetic. Operators with strict kernel support apply
/// their own cutoff to these candidates.
class NeighborView3D {
   public:
    /// Read-only host array of local slots or offsets.
    using Indices = Kokkos::View<const LocalIndex*, Kokkos::HostSpace>;
    /// Share the read-only arrays and their reservations.
    NeighborView3D(const NeighborView3D&) = default;
    /// Transfer the query's array handles and reservations.
    NeighborView3D(NeighborView3D&&) = default;
    /// Replace the query, releasing the displaced arrays with their reservations.
    NeighborView3D& operator=(NeighborView3D replacement) {
        swap(replacement);
        return *this;
    }

    /// Return the fixed smoothing length `h` used to build the stage.
    real smoothing_length() const {
        return smoothing_length_;
    }
    /// Return the cell width and geometric support radius `2h`.
    real support_radius() const {
        return 2 * smoothing_length_;
    }

    /// Return the fields indexed by sorted source slot for the lifetime of this query.
    const ParticleFields3D& fields() const {
        return fields_;
    }
    /// Map each owned row to its sorted source slot, in ascending slot order.
    const Indices& owned_slots() const {
        return owned_slots_;
    }
    /// Visit the neighbor candidates for an owned row using `visit(slot, squared_distance)`.
    /// @tparam Callback Callable accepting a `LocalIndex` and a `real`.
    /// @param row Index into owned_slots().
    /// @param visit Callable invoked synchronously for each candidate.
    /// @pre `row < owned_slots().extent(0)`.
    template <class Callback>
    void for_each_neighbor(std::size_t row, Callback&& visit) const {
        for_each_neighbor_of_slot(owned_slots_(row), std::forward<Callback>(visit));
    }

    /// Visit candidates around any sorted source slot, including a ghost density center.
    /// @tparam Callback Callable accepting a `LocalIndex` and a `real` squared distance.
    /// @param self Center slot in fields().
    /// @param visit Callable invoked synchronously for each candidate.
    /// @pre `self < fields().position.extent(0)`.
    template <class Callback>
    void for_each_neighbor_of_slot(LocalIndex self, Callback&& visit) const {
        for_each_neighbor_impl(self,
                               [&](LocalIndex j, real d2, real, real, real) { visit(j, d2); });
    }

    /// Visit the candidates for an owned row using `visit(slot, squared_distance, dx, dy, dz)`.
    /// The displacement is neighbor position minus center position and uses the same
    /// `real` differences as the cutoff.
    /// @tparam Callback Callable accepting a `LocalIndex` and four `real` values.
    /// @param row Index into owned_slots().
    /// @param visit Callable invoked synchronously for each candidate.
    /// @pre `row < owned_slots().extent(0)`.
    template <class Callback>
    void for_each_neighbor_with_displacement(std::size_t row, Callback&& visit) const {
        for_each_neighbor_impl(owned_slots_(row), std::forward<Callback>(visit));
    }

   private:
    /// Traverse the clipped 3-by-3-by-3 cell neighborhood of a validated source slot.
    template <class Callback>
    void for_each_neighbor_impl(LocalIndex self, Callback&& visit) const {
        std::array<real, 3> center{};
        std::array<std::size_t, 3> lo{}, hi{};
        for (int axis = 0; axis < 3; ++axis) {
            center[axis] = fields_.position(self, axis);
            const auto cell = relative_bin(absolute_bin(center[axis]), origin_[axis]);
            lo[axis] = cell == 0 ? cell : cell - 1;
            hi[axis] = cell + 1 < shape_[axis] ? cell + 1 : cell;
        }
        // Contiguous x cells share a single slot range for each (y,z) pair.
        for (auto z = lo[2]; z <= hi[2]; ++z) {
            for (auto y = lo[1]; y <= hi[1]; ++y) {
                const auto base = shape_[0] * (y + shape_[1] * z);
                const auto end = cell_begin_(base + hi[0] + 1);
                for (auto j = cell_begin_(base + lo[0]); j < end; ++j) {
                    if (j == self)
                        continue;
                    const real dx = fields_.position(j, 0) - center[0];
                    const real dy = fields_.position(j, 1) - center[1];
                    const real dz = fields_.position(j, 2) - center[2];
                    // Fix the rounding order for near-cutoff diagonals in every build.
                    const real d2 = Kokkos::fma(dz, dz, Kokkos::fma(dy, dy, dx * dx));
                    if (d2 <= radius_squared_)
                        visit(j, d2, dx, dy, dz);
                }
            }
        }
    }

    /// The grid assembles and replaces validated queries.
    friend class CellGrid;
    /// Create an empty query for grid assembly.
    NeighborView3D() = default;
    /// Exchange each array with its matching geometry metadata and storage reservation.
    void swap(NeighborView3D& other) {
        using std::swap;
        swap(smoothing_length_, other.smoothing_length_);
        swap(radius_squared_, other.radius_squared_);
        swap(field_storage_, other.field_storage_);
        swap(cells_ticket_, other.cells_ticket_);
        swap(fields_, other.fields_);
        swap(owned_slots_, other.owned_slots_);
        swap(cell_begin_, other.cell_begin_);
        swap(origin_, other.origin_);
        swap(shape_, other.shape_);
    }
    /// Compute the floor bin for a coordinate within the grid's validated index range.
    std::int64_t absolute_bin(real x) const;
    /// Convert an absolute bin inside the grid to a zero-based coordinate.
    static std::size_t relative_bin(std::int64_t bin, std::int64_t origin) {
        return static_cast<std::size_t>(bin - origin);
    }

    real smoothing_length_ = 1;  ///< Smoothing length shared by all sources.
    real radius_squared_ = 4;    ///< Squared geometric cutoff in `real` arithmetic.
    /// Reservations for positions, masses, and IDs plus ghost flags, respectively.
    std::array<std::shared_ptr<const void>, 3> field_storage_;
    std::shared_ptr<const void> cells_ticket_;  ///< Reservation for both cell arrays.
    ParticleFields3D fields_;  ///< Sorted source columns, indexed by cell then by stable ID.
    Indices owned_slots_,      ///< Owned-row-to-slot lookup in ascending slot order.
        cell_begin_;  ///< Dense cell offsets with a final sentinel equal to the source count.
    std::array<std::int64_t, 3> origin_{};  ///< Minimum absolute bin along each axis.
    std::array<std::size_t, 3> shape_{};    ///< Dense cell counts per axis, flattened x-fastest.
};
}  // namespace nexora::sph
