#pragma once

/// @file
/// Build and update the immutable cell index behind an SPH neighbor query.

#include <functional>
#include <nexora/core/Result.hpp>

#include "NeighborView3D.hpp"

namespace nexora::sph {

/// @brief Immutable snapshot of a nonperiodic geometry stage sorted by cell and stable ID.
///
/// Axis-aligned cells have width `2h`. Their dense bounding box spans all input
/// positions, including ghosts. Every source occupies one sorted slot. The input and sorted
/// orders are related by inverse permutations. A successful update creates a new stage
/// and can share immutable allocations with earlier stages. Copy the grid, or just its
/// NeighborView3D, to keep a stage query and its applicable storage reservations alive.
/// @see @ref sph_maintainer
class CellGrid {
   public:
    /// Read-only host array of local slots or offsets.
    using Indices = NeighborView3D::Indices;
    /// Allocation groups admitted and retained together.
    enum class StorageGroup {
        position,      ///< Sorted coordinates.
        mass,          ///< Sorted particle masses.
        identity,      ///< Sorted stable IDs and ghost flags.
        cells,         ///< Owned-row-to-slot map and dense cell offsets.
        permutations,  ///< Maps between input rows and sorted source slots.
        sort_keys      ///< Temporary keys released once gathering has consumed them.
    };
    /// Optional shared lifetime token returned by the storage budget.
    using Ticket = std::shared_ptr<const void>;
    /// Admit a group's byte count before allocation. A failed result aborts grid preparation.
    using AdmitStorage = std::function<Result<Ticket>(StorageGroup, std::size_t bytes)>;

    /// Share the snapshot and all its reservations.
    CellGrid(const CellGrid&) = default;
    /// Transfer the snapshot's handles and reservations.
    CellGrid(CellGrid&&) = default;
    /// Replace the stage, releasing the displaced arrays and their reservations together.
    CellGrid& operator=(CellGrid replacement) {
        using std::swap;
        query_.swap(replacement.query_);
        swap(permutations_ticket_, replacement.permutations_ticket_);
        swap(sorted_to_input_, replacement.sorted_to_input_);
        swap(input_to_sorted_, replacement.input_to_sorted_);
        swap(input_order_, replacement.input_order_);
        swap(positions_changed_, replacement.positions_changed_);
        return *this;
    }

    /// Build a sorted snapshot and complete its writes on the supplied Serial instance.
    /// Input columns must have equal extents and backing storage for nonempty views.
    /// Source IDs must be unique, masses finite and positive, and ghost flags 0 or 1.
    /// Positions must be finite and lie in the supported absolute bin range. The smoothing
    /// length must be positive with a finite, positive squared support radius.
    /// The coordinate range is `[-2h * 2^digits, 2h * 2^digits)`, where `digits` is
    /// `std::numeric_limits<real>::digits`.
    /// An empty input produces no cells and a single zero offset.
    /// @param exec Active Kokkos Serial execution instance.
    /// @param input Particle fields to gather by cell and stable ID.
    /// @param max_cells Limit on the dense bounding box, including empty cells.
    /// @param admit Optional storage admission callback. Empty permits allocations without tickets.
    /// @param smoothing_length Fixed smoothing length of this grid and its updates.
    /// @return A ready snapshot or failure for invalid input, unsupported bin coordinates,
    /// inactive Kokkos, storage or index capacity, or an allocation or execution error.
    static Result<CellGrid> build(const Kokkos::Serial& exec, const ParticleFields3D& input,
                                  std::size_t max_cells, const AdmitStorage& admit = {},
                                  real smoothing_length = 1);

    /// Refresh all input fields at the current smoothing length, with the checks of build().
    /// Input rows may be reordered, added, or removed. Identical dense bounds and unchanged
    /// cell membership and ownership for every ID allow sharing the old cell arrays and
    /// identity columns. The refreshed stage's permutations refer to the new input order.
    /// @param exec Active Kokkos Serial execution instance.
    /// @param input Complete fields for the refreshed geometry stage.
    /// @param max_cells Limit on the dense bounding box, including empty cells.
    /// @param admit Optional admission callback for newly allocated groups.
    /// @return A ready snapshot or a failure status. The current stage stays valid.
    Result<CellGrid> update(const Kokkos::Serial& exec, const ParticleFields3D& input,
                            std::size_t max_cells, const AdmitStorage& admit = {}) const;

    /// Refresh coordinates provided in this grid's sorted slot order.
    /// The supplied column must have the same source extent and valid position storage.
    /// Mass, identity and ownership come from the current snapshot. When the dense bounds
    /// and memberships stay the same, the new stage shares all unchanged source columns and
    /// cell arrays. Its input order always refers to the preceding grid's sorted slots.
    /// @param exec Active Kokkos Serial execution instance.
    /// @param position New coordinates within the supported absolute bin range.
    /// @param max_cells Limit on the dense bounding box, including empty cells.
    /// @param admit Optional admission callback for newly allocated groups.
    /// @return A ready snapshot or a failure status. The current stage stays valid.
    Result<CellGrid> update_positions(const Kokkos::Serial& exec,
                                      const decltype(ParticleFields3D::position)& position,
                                      std::size_t max_cells, const AdmitStorage& admit = {}) const;

    /// Borrow the stage query. Copy it to retain the query independently of the grid.
    const NeighborView3D& neighbors() const {
        return query_;
    }
    /// Return the fixed smoothing length of the stage.
    real smoothing_length() const {
        return query_.smoothing_length();
    }
    /// Return the geometric support radius and cell width `2h`.
    real support_radius() const {
        return query_.support_radius();
    }
    /// Borrow the reservations for positions, masses, and IDs plus ghost flags, respectively.
    /// Keep the matching tickets when retaining field views separately from the grid.
    const std::array<Ticket, 3>& field_storage() const {
        return query_.field_storage_;
    }
    /// Borrow the stage's particle fields in sorted source order.
    const ParticleFields3D& fields() const {
        return query_.fields();
    }
    /// Borrow the map from owned rows to sorted source slots, in ascending slot order.
    const Indices& owned_slots() const {
        return query_.owned_slots();
    }
    /// Borrow dense cell offsets, flattened x-fastest. Cell `c` spans
    /// `[cell_begin()(c), cell_begin()(c + 1))`. The last offset is the source count.
    const Indices& cell_begin() const {
        return query_.cell_begin_;
    }
    /// Borrow the map from sorted source slots to the input rows used for this stage.
    const Indices& sorted_to_input() const {
        return sorted_to_input_;
    }
    /// Borrow the inverse map from input rows to this stage's sorted source slots.
    const Indices& input_to_sorted() const {
        return input_to_sorted_;
    }

   private:
    /// The step owner supplies assembled initial or previously accepted geometry.
    friend class WcsphStep3D;
    /// Select the validation required by the source of the geometry.
    enum class InputKind {
        external,   ///< Independent caller-supplied fields.
        positions,  ///< New coordinates in previous sorted slots.
        initial,    ///< Solver assembly with established ownership.
        committed   ///< Previously validated immutable solver geometry.
    };
    /// Track whether a solver stage can share fields directly in input order.
    enum class InputOrder {
        unknown,     ///< Ordering is unspecified for this caller path.
        identity,    ///< Each sorted slot equals its input row.
        nonidentity  ///< At least one sorted slot differs from its input row.
    };
    /// Report identity when established by initial assembly, a position update, or rebuild.
    bool input_is_sorted() const {
        return input_order_ == InputOrder::identity;
    }
    /// Build from assembled initial fields with established ownership, checking masses,
    /// positions and uniqueness across the combined fluid and wall IDs.
    static Result<CellGrid> build_initial(const Kokkos::Serial&, const ParticleFields3D&,
                                          std::size_t fluid_count, std::size_t max_cells,
                                          const AdmitStorage&, real smoothing_length);
    /// Reconstruct the cell index from immutable, already validated accepted geometry.
    static Result<CellGrid> rebuild_committed(const Kokkos::Serial&, const ParticleFields3D&,
                                              std::size_t owned_count, std::size_t max_cells,
                                              const AdmitStorage&, real smoothing_length);
    /// Create a private empty candidate before preparation.
    CellGrid() = default;
    /// Validate the selected input contract and either refresh a compatible stage or sort
    /// and gather a complete replacement.
    static Result<CellGrid> prepare(const Kokkos::Serial&, const ParticleFields3D&,
                                    std::size_t max_cells, const CellGrid* previous,
                                    const AdmitStorage&, real smoothing_length,
                                    InputKind = InputKind::external, std::size_t owned_count = 0);
    /// Test membership after the bounds match, and populate this candidate on success.
    /// @return True for a refreshed stage, false when sorting is needed, or a failure status.
    template <bool PositionsOnly>
    Result<bool> try_reuse(const Kokkos::Serial&, const ParticleFields3D&, const CellGrid& previous,
                           const AdmitStorage&);
    /// Flatten the validated coordinate of input row `i` inside the established bounds.
    std::size_t cell_of(const ParticleFields3D&, std::size_t i) const;
    NeighborView3D query_;        ///< Query arrays and metadata carried by the immutable stage.
    Ticket permutations_ticket_;  ///< Budget reservation for both permutation views.
    Indices sorted_to_input_,     ///< Map from sorted source slots to this stage's input rows.
        input_to_sorted_;         ///< Map from this stage's input rows to sorted source slots.
    InputOrder input_order_{InputOrder::unknown};  ///< Established input permutation property.
    bool positions_changed_{};  ///< Position-update comparison in the preceding sorted order.
};
}  // namespace nexora::sph
