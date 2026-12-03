#pragma once

/// @file
/// Read-only neighbor traversal over one sorted SPH geometry stage.

#include <array>
#include <memory>
#include <methods/sph/ParticleFields3D.hpp>
#include <utility>

namespace nexora::sph {

template <class MemorySpace>
class BasicCellGrid;
template <class MemorySpace>
struct CellGridPreparation;
template <class MemorySpace>
class BasicNeighborView3D;

/// Device-callable view of all particles and the immutable cell index for one stage.
template <class MemorySpace>
class NeighborTraversal3D {
   public:
    using Fields = BasicParticleFields3D<MemorySpace>;
    using Indices = Kokkos::View<const LocalIndex*, MemorySpace>;

    KOKKOS_INLINE_FUNCTION real smoothing_length() const {
        return smoothing_length_;
    }

    KOKKOS_INLINE_FUNCTION real support_radius() const {
        return 2 * smoothing_length_;
    }

    KOKKOS_INLINE_FUNCTION const Fields& fields() const {
        return fields_;
    }

    KOKKOS_INLINE_FUNCTION const Indices& owned_slots() const {
        return owned_slots_;
    }

    /// Visit the neighbor candidates of an owned row with visit(slot, squared_distance).
    template <class Callback>
    KOKKOS_INLINE_FUNCTION void for_each_neighbor(std::size_t row, Callback&& visit) const {
        for_each_neighbor_of_slot(owned_slots_(row), static_cast<Callback&&>(visit));
    }

    /// Visit the candidates around any sorted source slot, including a ghost density center.
    template <class Callback>
    KOKKOS_INLINE_FUNCTION void for_each_neighbor_of_slot(LocalIndex self, Callback&& visit) const {
        for_each_neighbor_impl(self,
                               [&](LocalIndex j, real d2, real, real, real) { visit(j, d2); });
    }

    /// Displacement is neighbor minus center and uses the same differences as the cutoff.
    template <class Callback>
    KOKKOS_INLINE_FUNCTION void for_each_neighbor_with_displacement(std::size_t row,
                                                                    Callback&& visit) const {
        for_each_neighbor_impl(owned_slots_(row), static_cast<Callback&&>(visit));
    }

   private:
    friend class BasicCellGrid<MemorySpace>;
    friend struct CellGridPreparation<MemorySpace>;
    friend class BasicNeighborView3D<MemorySpace>;

    template <class View>
    static View borrow(const View& source) {
        if (!source.data())
            return {};
        return View(Kokkos::view_wrap(source.data()), source.layout());
    }

    NeighborTraversal3D borrow() const {
        NeighborTraversal3D result;
        result.smoothing_length_ = smoothing_length_;
        result.radius_squared_ = radius_squared_;
        result.fields_ = {borrow(fields_.position), borrow(fields_.mass), borrow(fields_.ids),
                          borrow(fields_.ghost)};
        result.owned_slots_ = borrow(owned_slots_);
        result.cell_begin_ = borrow(cell_begin_);
        result.origin_ = origin_;
        result.shape_ = shape_;
        return result;
    }

    /// Compute the floor bin for a coordinate within the validated index range.
    KOKKOS_INLINE_FUNCTION std::int64_t absolute_bin(real x) const {
        const real width = support_radius();
        // The quotient can round up at a nonbinary cell boundary, such as 1 / 0.2.
        const real index = Kokkos::floor(x / width);
        return static_cast<std::int64_t>(index) - (Kokkos::fma(-index, width, x) < 0);
    }

    KOKKOS_INLINE_FUNCTION std::size_t relative_bin(real x, int axis) const {
        return static_cast<std::size_t>(absolute_bin(x) - origin_[axis]);
    }

    /// Flatten the validated coordinate of input row i inside the established bounds.
    KOKKOS_INLINE_FUNCTION std::size_t cell_of(const Fields& fields, std::size_t i) const {
        const auto x = relative_bin(fields.position(i, 0), 0);
        const auto y = relative_bin(fields.position(i, 1), 1);
        const auto z = relative_bin(fields.position(i, 2), 2);
        return x + shape_[0] * (y + shape_[1] * z);
    }

    /// Traverse the clipped 3-by-3-by-3 cell neighborhood of a validated source slot.
    template <class Callback>
    KOKKOS_INLINE_FUNCTION void for_each_neighbor_impl(LocalIndex self, Callback&& visit) const {
        real center[3];
        std::size_t lo[3], hi[3];
        for (int axis = 0; axis < 3; ++axis) {
            center[axis] = fields_.position(self, axis);
            const auto cell = relative_bin(center[axis], axis);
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

    real smoothing_length_ = 1;
    real radius_squared_ = 4;
    Fields fields_;
    Indices owned_slots_, cell_begin_;
    Kokkos::Array<std::int64_t, 3> origin_{};
    Kokkos::Array<std::size_t, 3> shape_{};
};

/// @brief Read-only, nonperiodic neighbor query over a single geometry stage.
///
/// Copies retain both the arrays and their storage reservations. Traversal enumerates
/// geometric candidates in increasing sorted slot order. Owned and ghost particles are
/// both sources, and self is excluded by slot. The cutoff is inclusive in real arithmetic.
template <class MemorySpace>
class BasicNeighborView3D {
   public:
    using Indices = typename NeighborTraversal3D<MemorySpace>::Indices;
    using Fields = typename NeighborTraversal3D<MemorySpace>::Fields;

    BasicNeighborView3D(const BasicNeighborView3D&) = default;
    BasicNeighborView3D(BasicNeighborView3D&&) = default;
    BasicNeighborView3D& operator=(BasicNeighborView3D replacement) {
        swap(replacement);
        return *this;
    }

    real smoothing_length() const {
        return traversal_.smoothing_length();
    }

    real support_radius() const {
        return traversal_.support_radius();
    }

    const Fields& fields() const {
        return traversal_.fields();
    }

    const Indices& owned_slots() const {
        return traversal_.owned_slots();
    }

    /// Borrow views for kernels. Keep this query or another owner alive until execution completes.
    NeighborTraversal3D<MemorySpace> device() const {
        return traversal_.borrow();
    }

    template <class Callback>
    void for_each_neighbor(std::size_t row, Callback&& visit) const
        requires(Kokkos::SpaceAccessibility<Kokkos::HostSpace, MemorySpace>::accessible != 0)
    {
        traversal_.for_each_neighbor(row, std::forward<Callback>(visit));
    }

    template <class Callback>
    void for_each_neighbor_of_slot(LocalIndex self, Callback&& visit) const
        requires(Kokkos::SpaceAccessibility<Kokkos::HostSpace, MemorySpace>::accessible != 0)
    {
        traversal_.for_each_neighbor_of_slot(self, std::forward<Callback>(visit));
    }

    template <class Callback>
    void for_each_neighbor_with_displacement(std::size_t row, Callback&& visit) const
        requires(Kokkos::SpaceAccessibility<Kokkos::HostSpace, MemorySpace>::accessible != 0)
    {
        traversal_.for_each_neighbor_with_displacement(row, std::forward<Callback>(visit));
    }

   private:
    friend class BasicCellGrid<MemorySpace>;
    friend struct CellGridPreparation<MemorySpace>;
    BasicNeighborView3D() = default;

    void swap(BasicNeighborView3D& other) {
        using std::swap;
        swap(field_storage_, other.field_storage_);
        swap(cells_ticket_, other.cells_ticket_);
        swap(traversal_, other.traversal_);
    }

    std::array<std::shared_ptr<const void>, 3> field_storage_;
    std::shared_ptr<const void> cells_ticket_;
    NeighborTraversal3D<MemorySpace> traversal_;
};

using NeighborView3D = BasicNeighborView3D<Kokkos::HostSpace>;
}  // namespace nexora::sph
