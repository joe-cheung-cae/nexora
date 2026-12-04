#include "CellGrid.hpp"

/// @file
/// Validate, sort and reuse dense cell snapshots for local SPH stencils.

#include <Kokkos_Sort.hpp>
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <solver/SolverErrors.hpp>
#include <utility>

namespace nexora::sph {
namespace {
template <class ExecSpace>
using Policy = Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::size_t>>;

/// Scratch key that orders sources by dense cell and stable ID before gathering.
struct SortEntry {
    std::size_t cell;  ///< Flattened cell index in the new bounds.
    std::uint64_t id;  ///< Stable particle ID and tie-breaker within the cell.
    LocalIndex input;  ///< Input row to gather into the resulting sorted slot.
};

struct SortById {
    KOKKOS_INLINE_FUNCTION bool operator()(const SortEntry& a, const SortEntry& b) const {
        return a.id < b.id;
    }
};

struct SortByCell {
    KOKKOS_INLINE_FUNCTION bool operator()(const SortEntry& a, const SortEntry& b) const {
        return a.cell == b.cell ? a.id < b.id : a.cell < b.cell;
    }
};

/// Reserve a group's aggregate bytes before any allocation, checking byte-count overflow.
template <class Admit, class Group>
Result<std::shared_ptr<const void>> reserve_group(
    const Admit& admit, Group group,
    std::initializer_list<std::pair<std::size_t, std::size_t>> arrays) {
    std::size_t bytes = 0;
    for (const auto& [count, stride] : arrays) {
        if (count > (std::numeric_limits<std::size_t>::max() - bytes) / stride)
            return Status{StatusCode::resource_exhausted, "3D SPH grid storage exceeds capacity"};
        bytes += count * stride;
    }
    return admit ? admit(group, bytes)
                 : Result<std::shared_ptr<const void>>{std::shared_ptr<const void>{}};
}

/// Writable staging columns for a candidate snapshot. A position-only refresh can reuse mass.
template <class MemorySpace, bool CaptureMass = true>
struct PackedValues {
    using Fields = BasicParticleFields3D<MemorySpace>;
    typename decltype(Fields::position)::non_const_type position;
    typename decltype(Fields::mass)::non_const_type mass;

    template <class ExecSpace>
    PackedValues(const ExecSpace& exec, std::size_t n)
        : position(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.grid.position"), n),
          mass([&] {
              if constexpr (CaptureMass)
                  return decltype(mass)(
                      Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.grid.mass"), n);
              else
                  return decltype(mass){};
          }()) {}

    KOKKOS_INLINE_FUNCTION void gather(std::size_t slot, const Fields& input, LocalIndex i) const {
        for (int axis = 0; axis < 3; ++axis) position(slot, axis) = input.position(i, axis);
        mass(slot) = input.mass(i);
    }
};
}  // namespace

// nvcc extended lambdas require publicly accessible enclosing functions.
template <class MemorySpace>
struct CellGridPreparation {
    using Grid = BasicCellGrid<MemorySpace>;
    using Fields = typename Grid::Fields;
    using AdmitStorage = typename Grid::AdmitStorage;
    using StorageGroup = typename Grid::StorageGroup;
    using Ticket = typename Grid::Ticket;
    using Indices = typename Grid::Indices;
    using Slots = typename Indices::non_const_type;
    using InputOrder = typename Grid::InputOrder;

    /// Select the validation required by the source of the geometry.
    enum class InputKind {
        external,   ///< Independent caller-supplied fields.
        positions,  ///< New coordinates in previous sorted slots.
        initial,    ///< Solver assembly with established ownership.
        committed   ///< Previously validated immutable solver geometry.
    };

    template <class ExecSpace>
    static Result<Grid> prepare(const ExecSpace&, const Fields&, std::size_t max_cells,
                                const Grid* previous, const AdmitStorage&, real smoothing_length,
                                InputKind = InputKind::external, std::size_t owned_count = 0);

    template <bool PositionsOnly, class ExecSpace>
    static Result<bool> try_reuse(Grid&, const ExecSpace&, const Fields&, const Grid& previous,
                                  const AdmitStorage&);
};

template <class MemorySpace>
template <class ExecSpace>
Result<BasicCellGrid<MemorySpace>> BasicCellGrid<MemorySpace>::build(const ExecSpace& exec,
                                                                     const Fields& input,
                                                                     std::size_t max_cells,
                                                                     const AdmitStorage& admit,
                                                                     real smoothing_length) {
    return CellGridPreparation<MemorySpace>::prepare(exec, input, max_cells, nullptr, admit,
                                                     smoothing_length);
}

template <class MemorySpace>
template <class ExecSpace>
Result<BasicCellGrid<MemorySpace>> BasicCellGrid<MemorySpace>::build_initial(
    const ExecSpace& exec, const Fields& input, std::size_t fluid_count, std::size_t max_cells,
    const AdmitStorage& admit, real smoothing_length) {
    using Preparation = CellGridPreparation<MemorySpace>;
    return Preparation::prepare(exec, input, max_cells, nullptr, admit, smoothing_length,
                                Preparation::InputKind::initial, fluid_count);
}

template <class MemorySpace>
template <class ExecSpace>
Result<BasicCellGrid<MemorySpace>> BasicCellGrid<MemorySpace>::rebuild_committed(
    const ExecSpace& exec, const Fields& input, std::size_t owned_count, std::size_t max_cells,
    const AdmitStorage& admit, real smoothing_length) {
    using Preparation = CellGridPreparation<MemorySpace>;
    return Preparation::prepare(exec, input, max_cells, nullptr, admit, smoothing_length,
                                Preparation::InputKind::committed, owned_count);
}

template <class MemorySpace>
template <class ExecSpace>
Result<BasicCellGrid<MemorySpace>> BasicCellGrid<MemorySpace>::update(
    const ExecSpace& exec, const Fields& input, std::size_t max_cells,
    const AdmitStorage& admit) const {
    return CellGridPreparation<MemorySpace>::prepare(exec, input, max_cells, this, admit,
                                                     smoothing_length());
}

template <class MemorySpace>
template <class ExecSpace>
Result<BasicCellGrid<MemorySpace>> BasicCellGrid<MemorySpace>::update_positions(
    const ExecSpace& exec, const decltype(Fields::position)& position, std::size_t max_cells,
    const AdmitStorage& admit) const {
    const auto& old = fields();
    using Preparation = CellGridPreparation<MemorySpace>;
    return Preparation::prepare(exec, {position, old.mass, old.ids, old.ghost}, max_cells, this,
                                admit, smoothing_length(), Preparation::InputKind::positions);
}

template <class MemorySpace>
template <bool PositionsOnly, class ExecSpace>
Result<bool> CellGridPreparation<MemorySpace>::try_reuse(Grid& candidate, const ExecSpace& exec,
                                                         const Fields& input, const Grid& old,
                                                         const AdmitStorage& admit) {
    const auto n = input.ids.extent(0);
    const Policy<ExecSpace> particles(exec, 0, n);
    const auto geometry = candidate.query_.device();
    const auto old_cells = old.cell_begin();
    const auto old_fields = old.fields();
    enum : unsigned { membership_changed = 1, order_changed = 2 };
    unsigned changes{};
    const bool unknown_order = old.input_order_ == InputOrder::unknown;
    if constexpr (PositionsOnly) {
        // update_positions is defined in this grid's sorted slots. Identity,
        // ownership and mass are the immutable columns of that same snapshot.
        const auto old_order = old.sorted_to_input();
        Kokkos::parallel_reduce(
            "sph.grid.check_membership", particles,
            KOKKOS_LAMBDA(std::size_t slot, unsigned& flags) {
                const auto c = geometry.cell_of(input, slot);
                if (slot < old_cells(c) || slot >= old_cells(c + 1))
                    flags |= membership_changed;
                if (unknown_order && old_order(slot) != slot)
                    flags |= order_changed;
            },
            Kokkos::BOr<unsigned>(changes));
    } else {
        const auto old_order = old.input_to_sorted();
        Kokkos::parallel_reduce(
            "sph.grid.check_membership", particles,
            KOKKOS_LAMBDA(std::size_t i, unsigned& flags) {
                const auto slot = old_order(i);
                if (old_fields.ids(slot) != input.ids(i)) {
                    flags |= order_changed;
                    return;
                }
                const auto c = geometry.cell_of(input, i);
                if (slot < old_cells(c) || slot >= old_cells(c + 1) ||
                    old_fields.ghost(slot) != input.ghost(i))
                    flags |= membership_changed;
            },
            Kokkos::BOr<unsigned>(changes));
    }
    if (changes & membership_changed)
        return false;

    auto permutations_ticket = old.permutations_ticket_;
    Indices to_input = old.sorted_to_input_, from_input = old.input_to_sorted_;
    auto input_order = PositionsOnly ? InputOrder::identity : old.input_order_;
    const bool reordered = (changes & order_changed) != 0;
    const bool existing_identity =
        old.input_order_ == InputOrder::identity || (unknown_order && !reordered);
    if (PositionsOnly && !existing_identity) {
        // The first update from a reordered input needs an identity mapping;
        // subsequent updates share it instead of allocating permutations again.
        auto ticket = reserve_group(admit, StorageGroup::permutations, {{n, sizeof(LocalIndex)}});
        if (!ticket.ok())
            return ticket.status();
        permutations_ticket = std::move(ticket).value();
        Slots identity(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.grid.identity"),
                       n);
        Kokkos::parallel_for(
            "sph.grid.identity", particles,
            KOKKOS_LAMBDA(std::size_t i) { identity(i) = static_cast<LocalIndex>(i); });
        to_input = identity;
        from_input = identity;
    } else if (reordered) {
        // Cell-local IDs are sorted and unique. n is a valid missing marker because
        // particle slots range from zero to n-1, even at full LocalIndex capacity.
        auto ticket =
            reserve_group(admit, StorageGroup::permutations, {{n, 2 * sizeof(LocalIndex)}});
        if (!ticket.ok())
            return ticket.status();
        permutations_ticket = std::move(ticket).value();
        Slots sorted(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.grid.to_input"), n);
        Slots inverse(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.grid.from_input"),
                      n);
        const auto missing = static_cast<LocalIndex>(n);
        Kokkos::deep_copy(exec, sorted, missing);
        std::size_t missing_or_duplicate{};
        Kokkos::parallel_reduce(
            "sph.grid.remap_input", particles,
            KOKKOS_LAMBDA(std::size_t i, std::size_t & failures) {
                const auto c = geometry.cell_of(input, i);
                auto first = old_cells(c);
                const auto end = old_cells(c + 1);
                auto last = end;
                while (first < last) {
                    const auto mid = first + (last - first) / 2;
                    if (old_fields.ids(mid) < input.ids(i))
                        first = mid + 1;
                    else
                        last = mid;
                }
                if (first == end || old_fields.ids(first) != input.ids(i) ||
                    old_fields.ghost(first) != input.ghost(i) ||
                    Kokkos::atomic_compare_exchange(&sorted(first), missing,
                                                    static_cast<LocalIndex>(i)) != missing) {
                    ++failures;
                    return;
                }
                inverse(i) = first;
            },
            missing_or_duplicate);
        if (missing_or_duplicate)
            return false;
        // One unique claim per input covers every old slot because the extents match.
        input_order = InputOrder::unknown;
        to_input = sorted;
        from_input = inverse;
    }

    auto position = reserve_group(admit, StorageGroup::position, {{n, 3 * sizeof(real)}});
    if (!position.ok())
        return position.status();
    Ticket mass;
    if constexpr (PositionsOnly) {
        mass = old.query_.field_storage_[1];
    } else {
        auto ticket = reserve_group(admit, StorageGroup::mass, {{n, sizeof(real)}});
        if (!ticket.ok())
            return ticket.status();
        mass = std::move(ticket).value();
    }

    const PackedValues<MemorySpace, !PositionsOnly> values(exec, n);
    if constexpr (PositionsOnly) {
        Kokkos::parallel_for(
            "sph.grid.refresh_positions", particles, KOKKOS_LAMBDA(std::size_t s) {
                for (int axis = 0; axis < 3; ++axis)
                    values.position(s, axis) = input.position(s, axis);
            });
    } else {
        Kokkos::parallel_for(
            "sph.grid.refresh_values", particles,
            KOKKOS_LAMBDA(std::size_t s) { values.gather(s, input, to_input(s)); });
    }
    exec.fence("sph.grid.updated_snapshot_ready");
    candidate.query_.field_storage_ = {std::move(position).value(), std::move(mass),
                                       old.query_.field_storage_[2]};
    candidate.query_.cells_ticket_ = old.query_.cells_ticket_;
    candidate.permutations_ticket_ = std::move(permutations_ticket);
    candidate.query_.traversal_.fields_ = {
        values.position, PositionsOnly ? old.query_.traversal_.fields_.mass : values.mass,
        old.query_.traversal_.fields_.ids, old.query_.traversal_.fields_.ghost};
    candidate.query_.traversal_.cell_begin_ = old.query_.traversal_.cell_begin_;
    candidate.query_.traversal_.owned_slots_ = old.query_.traversal_.owned_slots_;
    candidate.sorted_to_input_ = to_input;
    candidate.input_to_sorted_ = from_input;
    candidate.input_order_ = input_order;
    return true;
}

template <class MemorySpace>
template <class ExecSpace>
Result<BasicCellGrid<MemorySpace>> CellGridPreparation<MemorySpace>::prepare(
    const ExecSpace& exec, const Fields& input, std::size_t max_cells, const Grid* previous,
    const AdmitStorage& admit, real smoothing_length, InputKind kind, std::size_t owned_count) try {
    static_assert(Kokkos::SpaceAccessibility<ExecSpace, MemorySpace>::accessible);
    if (!Kokkos::is_initialized())
        return Status{StatusCode::invalid_state, "3D SPH grid requires active Kokkos"};
    const auto n = input.position.extent(0);
    if (kind == InputKind::external) {
        if (input.mass.extent(0) != n || input.ids.extent(0) != n || input.ghost.extent(0) != n)
            return Status{StatusCode::invalid_argument, "3D SPH particle field extents disagree"};
        if (n && (!input.position.data() || !input.mass.data() || !input.ids.data() ||
                  !input.ghost.data()))
            return Status{StatusCode::invalid_argument, "3D SPH input has a null particle field"};
        if (n > std::numeric_limits<LocalIndex>::max())
            return Status{StatusCode::resource_exhausted,
                          "3D SPH particle count exceeds index capacity"};
    } else if (kind == InputKind::positions) {
        if (n != previous->fields().position.extent(0) || (n && !input.position.data()))
            return Status{StatusCode::invalid_argument,
                          "3D SPH position update has invalid storage or extent"};
    }

    Grid grid;
    grid.query_.traversal_.smoothing_length_ = smoothing_length;
    const real radius = grid.support_radius();
    if (previous) {
        grid.query_.traversal_.radius_squared_ = previous->query_.traversal_.radius_squared_;
    } else {
        grid.query_.traversal_.radius_squared_ = radius * radius;
        if (kind != InputKind::committed &&
            ((kind == InputKind::external && !(smoothing_length > 0)) ||
             !(grid.query_.traversal_.radius_squared_ > 0) ||
             !std::isfinite(grid.query_.traversal_.radius_squared_)))
            return Status{
                StatusCode::invalid_argument,
                "3D SPH requires positive smoothing length with finite positive squared support"};
    }
    // Adjacent bin indices must be representable for the floor correction.
    const real bin_limit = std::ldexp(radius, std::numeric_limits<real>::digits);
    using Bounds = Kokkos::MinMaxScalar<std::int64_t>;
    std::array<Bounds, 3> bounds{};
    std::size_t counted_owned{};
    enum : unsigned { invalid_field = 1, unsupported_bin = 2, positions_changed = 4 };
    unsigned flags{};
    const Policy<ExecSpace> particles(exec, 0, n);
    const auto previous_positions =
        previous ? previous->fields().position : decltype(Fields::position){};
    const auto scale = grid.query_.device();
    const bool validate_mass = kind == InputKind::external || kind == InputKind::initial;
    const bool count_ownership = kind == InputKind::external;
    const bool validate_bins = kind != InputKind::committed;
    const bool track_positions = kind == InputKind::positions;
    Kokkos::parallel_reduce(
        "sph.grid.validate", particles,
        KOKKOS_LAMBDA(std::size_t i, Bounds & x_bounds, Bounds & y_bounds, Bounds & z_bounds,
                      std::size_t & owned, unsigned& issues) {
            if (validate_mass) {
                const real mass = input.mass(i);
                if (!Kokkos::isfinite(mass) || mass <= 0)
                    issues |= invalid_field;
            }
            if (count_ownership) {
                if (input.ghost(i) > 1)
                    issues |= invalid_field;
                owned += input.ghost(i) == 0;
            }
            Bounds* axis_bounds[] = {&x_bounds, &y_bounds, &z_bounds};
            for (int axis = 0; axis < 3; ++axis) {
                const real x = input.position(i, axis);
                if (validate_bins && !(x >= -bin_limit && x < bin_limit)) {
                    issues |= Kokkos::isfinite(x) ? unsupported_bin : invalid_field;
                    continue;
                }
                if (track_positions && x != previous_positions(i, axis))
                    issues |= positions_changed;
                const auto bin = scale.absolute_bin(x);
                auto& extent = *axis_bounds[axis];
                if (bin < extent.min_val)
                    extent.min_val = bin;
                if (bin > extent.max_val)
                    extent.max_val = bin;
            }
        },
        Kokkos::MinMax<std::int64_t>(bounds[0]), Kokkos::MinMax<std::int64_t>(bounds[1]),
        Kokkos::MinMax<std::int64_t>(bounds[2]), Kokkos::Sum<std::size_t>(counted_owned),
        Kokkos::BOr<unsigned>(flags));
    if (flags & invalid_field)
        return Status{StatusCode::invalid_argument, "invalid 3D SPH position, mass or ghost flag"};
    if (flags & unsupported_bin)
        return Status{StatusCode::unsupported,
                      "3D SPH absolute cell coordinate exceeds the integer precision of real"};

    grid.positions_changed_ = (flags & positions_changed) != 0;
    std::size_t owned = owned_count;
    if (kind == InputKind::external)
        owned = counted_owned;
    else if (kind == InputKind::positions)
        owned = previous->owned_slots().extent(0);
    const auto limit =
        std::min(max_cells, std::numeric_limits<std::size_t>::max() / sizeof(LocalIndex) - 1);
    std::size_t cells = n ? 1 : 0;
    for (int axis = 0; n && axis < 3; ++axis) {
        const auto span = static_cast<std::uint64_t>(bounds[axis].max_val - bounds[axis].min_val);
        if (span >= limit / cells)
            return Status{StatusCode::resource_exhausted,
                          "3D SPH dense cell count exceeds capacity"};
        grid.query_.traversal_.origin_[axis] = bounds[axis].min_val;
        grid.query_.traversal_.shape_[axis] = static_cast<std::size_t>(span) + 1;
        cells *= grid.query_.traversal_.shape_[axis];
    }

    if (previous &&
        (kind == InputKind::positions ||
         (previous->query_.traversal_.fields_.ids.extent(0) == n &&
          previous->query_.traversal_.owned_slots_.extent(0) == owned)) &&
        previous->query_.traversal_.origin_ == grid.query_.traversal_.origin_ &&
        previous->query_.traversal_.shape_ == grid.query_.traversal_.shape_ &&
        previous->query_.traversal_.cell_begin_.extent(0) == cells + 1) {
        auto reuse = kind == InputKind::positions
                         ? try_reuse<true>(grid, exec, input, *previous, admit)
                         : try_reuse<false>(grid, exec, input, *previous, admit);
        if (!reuse.ok())
            return reuse.status();
        if (reuse.value())
            return grid;
    }
    auto position = reserve_group(admit, StorageGroup::position, {{n, 3 * sizeof(real)}});
    if (!position.ok())
        return position.status();
    auto mass = reserve_group(admit, StorageGroup::mass, {{n, sizeof(real)}});
    if (!mass.ok())
        return mass.status();
    auto identity = reserve_group(admit, StorageGroup::identity,
                                  {{n, sizeof(std::uint64_t) + sizeof(std::uint8_t)}});
    if (!identity.ok())
        return identity.status();
    auto cells_ticket = reserve_group(
        admit, StorageGroup::cells, {{owned, sizeof(LocalIndex)}, {cells + 1, sizeof(LocalIndex)}});
    if (!cells_ticket.ok())
        return cells_ticket.status();
    auto permutations =
        reserve_group(admit, StorageGroup::permutations, {{n, 2 * sizeof(LocalIndex)}});
    if (!permutations.ok())
        return permutations.status();
    auto keys_ticket = reserve_group(admit, StorageGroup::sort_keys, {{n, sizeof(SortEntry)}});
    if (!keys_ticket.ok())
        return keys_ticket.status();
    grid.query_.field_storage_ = {std::move(position).value(), std::move(mass).value(),
                                  std::move(identity).value()};
    grid.query_.cells_ticket_ = std::move(cells_ticket).value();
    grid.permutations_ticket_ = std::move(permutations).value();

    Kokkos::View<SortEntry*, MemorySpace> keys(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.grid.keys"), n);
    const auto geometry = grid.query_.device();
    Kokkos::parallel_for(
        "sph.grid.keys", particles, KOKKOS_LAMBDA(std::size_t i) {
            keys(i) = {geometry.cell_of(input, i), input.ids(i), static_cast<LocalIndex>(i)};
        });
    if (n > 1) {
        if (kind == InputKind::external || kind == InputKind::initial) {
            Kokkos::sort(exec, keys, SortById{});
            std::size_t duplicates{};
            Kokkos::parallel_reduce(
                "sph.grid.unique_ids", Policy<ExecSpace>(exec, 1, n),
                KOKKOS_LAMBDA(std::size_t i, std::size_t & count) {
                    count += keys(i - 1).id == keys(i).id;
                },
                duplicates);
            if (duplicates)
                return Status{StatusCode::invalid_argument, "3D SPH particle IDs must be unique"};
        }
        Kokkos::sort(exec, keys, SortByCell{});
    }

    const PackedValues<MemorySpace> values(exec, n);
    typename decltype(Fields::ids)::non_const_type ids(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.grid.ids"), n);
    typename decltype(Fields::ghost)::non_const_type ghost(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.grid.ghost"), n);
    Slots sorted(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.grid.to_input"), n);
    Slots inverse(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.grid.from_input"), n);
    Slots rows(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.grid.owned_slots"),
               owned);
    Slots begin(Kokkos::view_alloc(exec, "sph.grid.cell_begin"), cells + 1);
    {
        const auto gather = KOKKOS_LAMBDA(std::size_t s)->LocalIndex {
            const auto key = keys(s);
            sorted(s) = key.input;
            inverse(key.input) = static_cast<LocalIndex>(s);
            values.gather(s, input, key.input);
            ids(s) = key.id;
            ghost(s) = input.ghost(key.input);
            Kokkos::atomic_add(&begin(key.cell), LocalIndex{1});
            return key.input;
        };
        if (kind == InputKind::external) {
            Kokkos::parallel_for("sph.grid.gather", particles, gather);
        } else {
            std::size_t reordered_slots{};
            Kokkos::parallel_reduce(
                "sph.grid.gather", particles,
                KOKKOS_LAMBDA(std::size_t s, std::size_t & reordered) {
                    reordered += gather(s) != s;
                },
                reordered_slots);
            grid.input_order_ = reordered_slots ? InputOrder::nonidentity : InputOrder::identity;
        }
        // Destroy the functor's View copy before returning the keys reservation.
        exec.fence("sph.grid.keys_consumed");
    }
    keys = {};
    keys_ticket.value().reset();
    Kokkos::parallel_scan(
        "sph.grid.cell_offsets", Policy<ExecSpace>(exec, 0, cells + 1),
        KOKKOS_LAMBDA(std::size_t c, LocalIndex & sum, bool final) {
            const auto count = begin(c);
            if (final)
                begin(c) = sum;
            sum += count;
        });
    Kokkos::parallel_scan(
        "sph.grid.owned_rows", particles,
        KOKKOS_LAMBDA(std::size_t s, LocalIndex & sum, bool final) {
            if (!ghost(s)) {
                if (final)
                    rows(sum) = static_cast<LocalIndex>(s);
                ++sum;
            }
        });
    exec.fence("sph.grid.snapshot_ready");
    grid.query_.traversal_.fields_ = {values.position, values.mass, ids, ghost};
    grid.query_.traversal_.cell_begin_ = begin;
    grid.sorted_to_input_ = sorted;
    grid.input_to_sorted_ = inverse;
    grid.query_.traversal_.owned_slots_ = rows;
    return grid;
}
NEXORA_SOLVER_CATCH("cannot allocate 3D SPH cell grid", "cannot build 3D SPH cell grid")

#define NEXORA_INSTANTIATE_CELL_GRID(ExecSpace, Space)                                         \
    template Result<BasicCellGrid<Space>> BasicCellGrid<Space>::build(                         \
        const ExecSpace&, const Fields&, std::size_t, const AdmitStorage&, real);              \
    template Result<BasicCellGrid<Space>> BasicCellGrid<Space>::build_initial(                 \
        const ExecSpace&, const Fields&, std::size_t, std::size_t, const AdmitStorage&, real); \
    template Result<BasicCellGrid<Space>> BasicCellGrid<Space>::rebuild_committed(             \
        const ExecSpace&, const Fields&, std::size_t, std::size_t, const AdmitStorage&, real); \
    template Result<BasicCellGrid<Space>> BasicCellGrid<Space>::update(                        \
        const ExecSpace&, const Fields&, std::size_t, const AdmitStorage&) const;              \
    template Result<BasicCellGrid<Space>> BasicCellGrid<Space>::update_positions(              \
        const ExecSpace&, const decltype(Fields::position)&, std::size_t, const AdmitStorage&) \
        const;

NEXORA_INSTANTIATE_CELL_GRID(Kokkos::Serial, Kokkos::HostSpace)
#ifdef KOKKOS_ENABLE_OPENMP
NEXORA_INSTANTIATE_CELL_GRID(Kokkos::OpenMP, Kokkos::HostSpace)
#endif
#ifdef KOKKOS_ENABLE_CUDA
NEXORA_INSTANTIATE_CELL_GRID(Kokkos::Cuda, Kokkos::CudaSpace)
#endif
#undef NEXORA_INSTANTIATE_CELL_GRID

}  // namespace nexora::sph
