#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <methods/sph/Continuity3D.hpp>
#include <methods/sph/Density3D.hpp>
#include <methods/sph/Verlet3D.hpp>
#include <methods/sph/neighbors/CellGrid.hpp>
#include <numeric>
#include <optional>
#include <participants/ResourceBudget.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "cell_grid_oracle.hpp"

namespace {
using namespace nexora;
using namespace sph_test;
template <class Destination, class ExecSpace, class View>
auto copy_view_to(const ExecSpace& exec, const View& source) {
    if constexpr (std::is_same_v<Destination, typename View::memory_space>) {
        return source;
    } else {
        auto copy = [&] {
            if constexpr (std::is_same_v<Destination, Kokkos::HostSpace>)
                return Kokkos::create_mirror(Kokkos::WithoutInitializing, Destination{}, source);
            else
                return Kokkos::create_mirror(
                    Kokkos::view_alloc(exec, Destination{}, Kokkos::WithoutInitializing), source);
        }();
        Kokkos::deep_copy(exec, copy, source);
        exec.fence("test.grid.copy_ready");
        return copy;
    }
}

template <class ExecSpace>
auto test_fields(const ExecSpace& exec, const std::vector<Particle>& input) {
    using Space = typename ExecSpace::memory_space;
    const Fields host(input);
    return sph::BasicParticleFields3D<Space>{
        copy_view_to<Space>(exec, host.position), copy_view_to<Space>(exec, host.mass),
        copy_view_to<Space>(exec, host.ids), copy_view_to<Space>(exec, host.ghost)};
}

struct ObservedNeighbor {
    LocalIndex slot;
    real squared_distance;
};

template <class ExecSpace>
void compare(const sph::BasicCellGrid<typename ExecSpace::memory_space>& grid,
             const std::vector<Particle>& input, const ExecSpace& exec) {
    using Host = Kokkos::HostSpace;
    using Space = typename ExecSpace::memory_space;
    const auto oracle = explicit_csr(input);
    const auto source_fields = grid.fields();
    const sph::ParticleFields3D packed{copy_view_to<Host>(exec, source_fields.position),
                                       copy_view_to<Host>(exec, source_fields.mass),
                                       copy_view_to<Host>(exec, source_fields.ids),
                                       copy_view_to<Host>(exec, source_fields.ghost)};
    const auto owned = copy_view_to<Host>(exec, grid.owned_slots());
    const auto forward = copy_view_to<Host>(exec, grid.sorted_to_input());
    const auto inverse = copy_view_to<Host>(exec, grid.input_to_sorted());
    ASSERT_EQ(forward.extent(0), input.size());
    ASSERT_EQ(inverse.extent(0), input.size());
    ASSERT_EQ(owned.extent(0), oracle.density.size());
    const auto begins = copy_view_to<Host>(exec, grid.cell_begin());
    ASSERT_GE(begins.extent(0), 1U);
    EXPECT_EQ(begins(0), 0U);
    EXPECT_EQ(begins(begins.extent(0) - 1), input.size());
    for (std::size_t c = 1; c < begins.extent(0); ++c) EXPECT_LE(begins(c - 1), begins(c));
    for (std::size_t slot = 0; slot < input.size(); ++slot) {
        ASSERT_LT(static_cast<std::size_t>(forward(slot)), input.size());
        EXPECT_EQ(static_cast<std::size_t>(inverse(forward(slot))), slot);
        const auto& source = input[forward(slot)];
        EXPECT_EQ(packed.ids(slot), source.id);
        EXPECT_EQ(packed.mass(slot), source.mass);
        EXPECT_EQ(packed.ghost(slot), source.ghost);
        for (int k = 0; k < 3; ++k) EXPECT_EQ(packed.position(slot, k), source.position[k]);
    }
    const auto density = copy_view_to<Host>(exec, density_values(exec, grid.neighbors()));
    ASSERT_EQ(density.extent(0), owned.extent(0));
    Kokkos::View<ObservedNeighbor**, Kokkos::LayoutRight, Host> observed;
    Kokkos::View<std::size_t*, Host> neighbor_counts;
    if constexpr (!std::is_same_v<Space, Host>) {
        const auto capacity = input.size();
        const auto query = grid.neighbors().device();
        const auto rows = owned.extent(0);
        const auto alloc = Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "test.neighbors");
        Kokkos::View<ObservedNeighbor**, Kokkos::LayoutRight, Space> edges(alloc, rows, capacity);
        Kokkos::View<std::size_t*, Space> counts(alloc, rows);
        using Policy = Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::size_t>>;
        Kokkos::parallel_for(
            "test.collect_neighbors", Policy(exec, 0, rows), KOKKOS_LAMBDA(std::size_t row) {
                std::size_t count{};
                query.for_each_neighbor(row, [&](LocalIndex slot, real r2) {
                    if (count < capacity)
                        edges(row, count) = {slot, r2};
                    ++count;
                });
                counts(row) = count;
            });
        observed = copy_view_to<Host>(exec, edges);
        neighbor_counts = copy_view_to<Host>(exec, counts);
    }
    std::vector<std::uint64_t> seen_owned;
    for (std::size_t row = 0; row < owned.extent(0); ++row) {
        const auto slot = owned(row);
        ASSERT_LT(static_cast<std::size_t>(slot), input.size());
        ASSERT_EQ(packed.ghost(slot), 0);
        if (row != 0)
            EXPECT_GT(slot, owned(row - 1));
        const auto id = packed.ids(slot);
        seen_owned.push_back(id);
        std::vector<std::uint64_t> neighbors;
        std::optional<LocalIndex> previous;
        const auto inspect_neighbor = [&](LocalIndex other, real r2) {
            ASSERT_LT(static_cast<std::size_t>(other), input.size());
            if (previous)
                EXPECT_GT(other, *previous);
            previous = other;
            EXPECT_NE(packed.ids(other), id);
            EXPECT_GE(r2, 0);
            EXPECT_LE(r2, 4);
            neighbors.push_back(packed.ids(other));
        };
        if constexpr (std::is_same_v<Space, Host>) {
            grid.neighbors().for_each_neighbor(row, inspect_neighbor);
        } else {
            ASSERT_LE(neighbor_counts(row), input.size());
            for (std::size_t edge = 0; edge < neighbor_counts(row); ++edge)
                inspect_neighbor(observed(row, edge).slot, observed(row, edge).squared_distance);
        }
        std::sort(neighbors.begin(), neighbors.end());
        EXPECT_EQ(std::adjacent_find(neighbors.begin(), neighbors.end()), neighbors.end());
        ASSERT_TRUE(oracle.row_by_id.contains(id));
        const auto oracle_row = oracle.row_by_id.at(id);
        const std::vector<std::uint64_t> expected_neighbors(
            oracle.ids.begin() + oracle.offsets[oracle_row],
            oracle.ids.begin() + oracle.offsets[oracle_row + 1]);
        EXPECT_EQ(neighbors, expected_neighbors);
        const auto expected = oracle.density.at(id);
        ASSERT_TRUE(std::isfinite(density(row)));
        // Each positive term and the running sum round in the field precision.
        const auto relative_bound = density_relative_tolerance(neighbors.size());
        EXPECT_LE(std::abs(static_cast<long double>(density(row)) - expected),
                  relative_bound * expected)
            << "owned ID " << id;
    }
    std::sort(seen_owned.begin(), seen_owned.end());
    EXPECT_EQ(std::adjacent_find(seen_owned.begin(), seen_owned.end()), seen_owned.end());
}

template <class ExecSpace>
void check_grid_build_and_density(const ExecSpace& exec) {
    using Host = Kokkos::HostSpace;
    using Grid = sph::BasicCellGrid<typename ExecSpace::memory_space>;
    constexpr std::size_t crowded_size = 4096;
    const auto outside = std::nextafter(real{2}, std::numeric_limits<real>::infinity());
    const auto inside = std::nextafter(real{2}, real{0});
    std::vector<Particle> crowded{{{-4, 0, 0}, 1, 1, 1},      {{2, 0, 0}, 2, 2, 1},
                                  {{outside, 0, 0}, 3, 3, 1}, {{inside, 0, 0}, 4, 4, 1},
                                  {{8, 0, 0}, 1, 5, 1},       {{0, 2, 0}, 1, 6, 1},
                                  {{0, 0, 2}, 1, 7, 1}};
    for (std::size_t i = 0; i < crowded_size; ++i)
        crowded.push_back({{0, 0, 0},
                           real(1 + i % 7) / 4,
                           ((std::uint64_t{i} + 1) << 32) | 23,
                           static_cast<std::uint8_t>(i % 1024 != 0)});
    std::mt19937 random(32091);
    std::shuffle(crowded.begin(), crowded.end(), random);
    const auto shuffled = test_fields(exec, crowded);
    std::array<LocalIndex, 28> expected_count{};
    expected_count[0] = expected_count[6] = expected_count[9] = expected_count[16] = 1;
    expected_count[2] = crowded_size + 1;
    expected_count[3] = 2;
    for (int attempt = 0; attempt < 4; ++attempt) {
        SCOPED_TRACE(attempt);
        const auto grid = checked(Grid::build(exec, shuffled, expected_count.size()));
        const auto begin = copy_view_to<Host>(exec, grid.cell_begin());
        const auto ids = copy_view_to<Host>(exec, grid.fields().ids);
        const auto position = copy_view_to<Host>(exec, grid.fields().position);
        ASSERT_EQ(begin.extent(0), expected_count.size() + 1);
        LocalIndex expected_end{};
        ASSERT_EQ(begin(0), expected_end);
        for (std::size_t c = 0; c < expected_count.size(); ++c) {
            expected_end += expected_count[c];
            ASSERT_EQ(begin(c + 1), expected_end);
            for (auto slot = begin(c); slot < begin(c + 1); ++slot) {
                EXPECT_EQ(std::floor(position(slot, 0) / 2), real(c % 7) - 2);
                EXPECT_EQ(std::floor(position(slot, 1) / 2), real(c / 7 % 2));
                EXPECT_EQ(std::floor(position(slot, 2) / 2), real(c / 14));
                if (slot != begin(c))
                    EXPECT_LT(ids(slot - 1), ids(slot));
            }
        }
        ASSERT_NO_FATAL_FAILURE(compare(grid, crowded, exec));
    }

    const auto analytic = checked(Grid::build(exec, test_fields(exec, analytic_density_input()), 1,
                                              {}, analytic_density_smoothing_length));
    const auto density = copy_view_to<Host>(exec, density_values(exec, analytic.neighbors()));
    const long double expected = analytic_density_expected();
    ASSERT_EQ(density.extent(0), 2U);
    for (std::size_t row = 0; row < density.extent(0); ++row) {
        EXPECT_LE(std::abs(static_cast<long double>(density(row)) - expected),
                  density_relative_tolerance(1) * expected);
    }

    const auto empty = checked(Grid::build(exec, test_fields(exec, {}), 0));
    ASSERT_EQ(empty.cell_begin().extent(0), 1U);
    ASSERT_NO_FATAL_FAILURE(compare(empty, {}, exec));

    auto invalid = crowded;
    invalid.front().position[0] = std::numeric_limits<real>::infinity();
    EXPECT_EQ(Grid::build(exec, test_fields(exec, invalid), expected_count.size()).status().code(),
              StatusCode::invalid_argument);

    const real x = static_cast<real>(1.2);
    const real y = static_cast<real>(1.6);
    const std::vector<Particle> diagonal{{{0, 0, 0}, 1, 1, 0},
                                         {{x, y, 0}, 1, 2, 1},
                                         {{std::nextafter(x, real{2}), y, 0}, 1, 3, 1},
                                         {{std::nextafter(x, real{0}), y, 0}, 1, 4, 1}};
    const auto threshold = checked(Grid::build(exec, test_fields(exec, diagonal), 1));
    ASSERT_NO_FATAL_FAILURE(compare(threshold, diagonal, exec));
}

template <class ExecSpace>
void check_grid_updates(const ExecSpace& exec) {
    using Host = Kokkos::HostSpace;
    using Grid = sph::BasicCellGrid<typename ExecSpace::memory_space>;
    std::vector<Particle> initial{{{4.25, 0, 0}, 1, 1000, 1}, {{-2.25, 0, 0}, 1, 1001, 1}};
    for (std::size_t i = 0; i < 257; ++i)
        initial.push_back({{.25, 0, 0}, 1, 10 + i, static_cast<std::uint8_t>(i % 64 != 0)});
    const auto original = checked(Grid::build(exec, test_fields(exec, initial), 5));

    auto reordered = initial;
    std::reverse(reordered.begin(), reordered.end());
    reordered[3].mass = 2;
    // These two ghost inputs claim the same old slot in the reuse path.
    auto duplicate = reordered;
    duplicate[3].id = duplicate[7].id;
    EXPECT_EQ(original.update(exec, test_fields(exec, duplicate), 5).status().code(),
              StatusCode::invalid_argument);
    ASSERT_NO_FATAL_FAILURE(compare(original, initial, exec));

    auto ownership_changed = reordered;
    std::swap(ownership_changed[0].ghost, ownership_changed[3].ghost);
    const auto transferred =
        checked(original.update(exec, test_fields(exec, ownership_changed), 5));
    EXPECT_NE(transferred.cell_begin().data(), original.cell_begin().data());
    ASSERT_NO_FATAL_FAILURE(compare(transferred, ownership_changed, exec));

    const auto remapped = checked(original.update(exec, test_fields(exec, reordered), 5));
    EXPECT_EQ(remapped.cell_begin().data(), original.cell_begin().data());
    EXPECT_NE(remapped.sorted_to_input().data(), original.sorted_to_input().data());
    ASSERT_NO_FATAL_FAILURE(compare(remapped, reordered, exec));

    std::vector<Particle> moved;
    const auto moved_order = copy_view_to<Host>(exec, remapped.sorted_to_input());
    for (std::size_t slot = 0; slot < reordered.size(); ++slot)
        moved.push_back(reordered[moved_order(slot)]);
    moved[1].position[0] = .75;
    const auto nearby =
        checked(remapped.update_positions(exec, test_fields(exec, moved).position, 5));
    EXPECT_EQ(nearby.cell_begin().data(), remapped.cell_begin().data());
    EXPECT_EQ(nearby.fields().mass.data(), remapped.fields().mass.data());
    EXPECT_EQ(nearby.sorted_to_input().data(), nearby.input_to_sorted().data());
    ASSERT_NO_FATAL_FAILURE(compare(nearby, moved, exec));

    moved[1].position[0] = 2.25;
    const auto new_positions = test_fields(exec, moved);
    EXPECT_EQ(nearby.update_positions(exec, new_positions.position, 4).status().code(),
              StatusCode::resource_exhausted);
    const auto crossed = checked(nearby.update_positions(exec, new_positions.position, 5));
    EXPECT_NE(crossed.cell_begin().data(), nearby.cell_begin().data());
    const auto nearby_cells = copy_view_to<Host>(exec, nearby.cell_begin());
    const auto crossed_cells = copy_view_to<Host>(exec, crossed.cell_begin());
    EXPECT_EQ(nearby_cells(3), 258U);
    EXPECT_EQ(crossed_cells(3), 257U);
    EXPECT_EQ(crossed_cells(4), 258U);
    ASSERT_NO_FATAL_FAILURE(compare(crossed, moved, exec));
    moved[1].position[0] = .75;
    ASSERT_NO_FATAL_FAILURE(compare(nearby, moved, exec));
}

TEST(SphCellGrid, CpuBuildUpdateAndDensity) {
#ifdef KOKKOS_ENABLE_OPENMP
    if (const auto* threads = std::getenv("NEXORA_TEST_SPH_GRID_OPENMP_THREADS")) {
        const Kokkos::OpenMP exec;
        std::cout << exec.name() << " threads: " << exec.concurrency() << '\n';
        ASSERT_EQ(std::to_string(exec.concurrency()), threads);
        ASSERT_NO_FATAL_FAILURE(check_grid_build_and_density(exec));
        ASSERT_NO_FATAL_FAILURE(check_grid_updates(exec));
        return;
    }
#endif
    const Kokkos::Serial exec;
    std::cout << exec.name() << " threads: " << exec.concurrency() << '\n';
    ASSERT_EQ(exec.concurrency(), 1);
    ASSERT_NO_FATAL_FAILURE(check_grid_build_and_density(exec));
    ASSERT_NO_FATAL_FAILURE(check_grid_updates(exec));
}

#ifdef KOKKOS_ENABLE_CUDA
TEST(SphCellGrid, CudaBuildUpdateAndDensity) {
    const Kokkos::Cuda exec;
    std::cout << exec.name() << " device: " << exec.cuda_device() << '\n';
    ASSERT_NO_FATAL_FAILURE(check_grid_build_and_density(exec));
    ASSERT_NO_FATAL_FAILURE(check_grid_updates(exec));
}
#endif

// Record actual Serial allocation lifetimes. The selected eight-particle fixture has
// aligned payloads, so Kokkos profiling bytes equal the independently computed sizes.
class GridAllocations {
   public:
    struct Event {
        bool allocated;
        std::string label;
        const void* address;
        std::size_t bytes, controlled;
    };
    explicit GridAllocations(const detail::ResourceBudget& budget)
        : budget_(budget), previous_(Kokkos::Tools::Experimental::get_callbacks()) {
        active_ = this;
        using namespace Kokkos::Tools::Experimental;
        set_allocate_data_callback(record<true>);
        set_deallocate_data_callback(record<false>);
    }
    ~GridAllocations() {
        Kokkos::Tools::Experimental::set_callbacks(previous_);
        active_ = nullptr;
        EXPECT_FALSE(failed_);
    }
    std::size_t count(std::size_t begin, std::string_view label, bool allocated = true) const {
        return std::count_if(events.begin() + begin, events.end(), [&](const auto& e) {
            return e.allocated == allocated && e.label == label;
        });
    }
    std::size_t first(std::size_t begin, std::string_view label, bool allocated) const {
        const auto it = std::find_if(events.begin() + begin, events.end(), [&](const auto& e) {
            return e.allocated == allocated && e.label == label;
        });
        return it - events.begin();
    }
    // Pair each deallocation with its original allocation, even across pointer reuse.
    std::size_t peak_bytes() const {
        std::map<const void*, Event> live;
        std::size_t bytes = 0, peak = 0;
        for (const auto& e : events) {
            if (e.allocated) {
                EXPECT_TRUE(live.emplace(e.address, e).second);
                bytes += e.bytes;
                peak = std::max(peak, bytes);
                EXPECT_LE(bytes, e.controlled);
            } else {
                EXPECT_LE(bytes, e.controlled) << e.label;
                const auto found = live.find(e.address);
                if (found == live.end()) {
                    ADD_FAILURE() << "unmatched deallocation " << e.label;
                    continue;
                }
                EXPECT_EQ(found->second.bytes, e.bytes);
                EXPECT_EQ(found->second.label, e.label);
                bytes -= e.bytes;
                live.erase(found);
            }
        }
        return peak;
    }
    std::vector<Event> events;

   private:
    template <bool Allocate>
    static void record(Kokkos::Tools::SpaceHandle, const char* name, const void* address,
                       std::uint64_t bytes) noexcept {
        const std::string_view label(name);
        if (!label.starts_with("sph.grid.") || label == "sph.grid.density")
            return;
        try {
            active_->events.push_back(
                {Allocate, name, address, bytes, active_->budget_.usage().controlled_bytes});
        } catch (...) {
            active_->failed_ = true;
        }
    }
    inline static GridAllocations* active_{};
    const detail::ResourceBudget& budget_;
    Kokkos::Tools::Experimental::EventSet previous_;
    bool failed_{};
};

std::vector<Particle> budget_particles() {
    std::vector<Particle> result;
    for (std::uint64_t i = 0; i < 8; ++i)
        result.push_back({{real(i) * real{.625}, 0, 0}, real(i + 1), 101 + i, 0});
    return result;
}

TEST(SphCellGrid, AdmissionExceptionCannotPublishAnIncompleteGrid) {
    using Grid = sph::CellGrid;
    struct AdmissionFailure : std::runtime_error, Status {
        AdmissionFailure() : std::runtime_error("could not admit mass storage") {}
    };
    const Fields input({{{0, 0, 0}, 1, 3, 0}});
    detail::ResourceBudget budget;
    for (const bool allocation_failure : {false, true}) {
        const auto admit = [&](Grid::StorageGroup group,
                               std::size_t bytes) -> Result<Grid::Ticket> {
            if (group != Grid::StorageGroup::mass)
                return budget.reserve(bytes);
            if (allocation_failure)
                throw CallbackAllocationFailure("could not allocate mass storage");
            throw AdmissionFailure{};
        };
        const auto result = Grid::build(Kokkos::Serial{}, input.get(), 1, admit);
        EXPECT_FALSE(result.ok());
        EXPECT_EQ(result.status().code(), allocation_failure ? StatusCode::resource_exhausted
                                                             : StatusCode::execution_failure);
        EXPECT_EQ(result.status().message(), allocation_failure ? "cannot allocate 3D SPH cell grid"
                                                                : "cannot build 3D SPH cell grid");
        EXPECT_EQ(budget.usage().controlled_bytes, 0u);
    }
}

TEST(SphCellGrid, AdmissionPrecedesRemapAndFollowsSharedQueryLifetime) {
    using Grid = sph::CellGrid;
    using Group = Grid::StorageGroup;
    using Request = std::pair<Group, std::size_t>;
    constexpr std::size_t limit = 4096, n = 8;
    constexpr std::size_t values = n * 4 * sizeof(real), mappings = n * 2 * sizeof(LocalIndex);
    constexpr std::size_t cells =
        n * (sizeof(std::uint64_t) + sizeof(std::uint8_t) + sizeof(LocalIndex)) +
        4 * sizeof(LocalIndex);
    // Size of the actual (cell, id, input slot) key, including ABI padding.
    struct Key {
        std::size_t cell;
        std::uint64_t id;
        LocalIndex input;
    };
    Kokkos::Serial exec;
    detail::ResourceBudget budget({0, limit});
    GridAllocations trace(budget);
    std::vector<Request> requests;
    const auto admit = [&](Group group, std::size_t bytes) {
        requests.emplace_back(group, bytes);
        return budget.reserve(bytes);
    };
    auto input = budget_particles();
    auto reordered = input;
    std::reverse(reordered.begin(), reordered.end());
    const Fields original(input), permuted(reordered);
    std::optional<sph::NeighborView3D> held_query;
    {
        const auto old = checked(Grid::build(exec, original.get(), 3, admit));
        const std::vector<Request> rebuild{{Group::position, 3 * n * sizeof(real)},
                                           {Group::mass, n * sizeof(real)},
                                           {Group::identity, 9 * n},
                                           {Group::cells, cells - 9 * n},
                                           {Group::permutations, mappings},
                                           {Group::sort_keys, n * sizeof(Key)}};
        EXPECT_EQ(requests, rebuild);
        const auto retained = values + cells + mappings;
        ASSERT_EQ(budget.usage().controlled_bytes, retained);
        EXPECT_EQ(trace.peak_bytes(), retained + n * sizeof(Key));
        held_query = old.neighbors();

        auto occupied = checked(budget.reserve(limit - retained - (mappings - 1)));
        const auto mark = trace.events.size();
        requests.clear();
        EXPECT_EQ(old.update(exec, permuted.get(), 3, admit).status().code(),
                  StatusCode::resource_exhausted);
        EXPECT_EQ(requests, (std::vector<Request>{{Group::permutations, mappings}}));
        EXPECT_EQ(trace.events.size(), mark);
        EXPECT_EQ(limit - budget.usage().controlled_bytes, mappings - 1);
        ASSERT_NO_FATAL_FAILURE(compare(old, input, exec));

        occupied.reset();
        requests.clear();
        const auto remap = checked(old.update(exec, permuted.get(), 3, admit));
        EXPECT_EQ(requests, (std::vector<Request>{{Group::permutations, mappings},
                                                  {Group::position, 3 * n * sizeof(real)},
                                                  {Group::mass, n * sizeof(real)}}));
        EXPECT_EQ(trace.count(mark, "sph.grid.to_input"), 1u);
        EXPECT_EQ(trace.count(mark, "sph.grid.from_input"), 1u);
        EXPECT_EQ(old.cell_begin().data(), remap.cell_begin().data());
        EXPECT_EQ(budget.usage().controlled_bytes, retained + mappings + values);
        requests.clear();
        const auto reuse = checked(remap.update(exec, permuted.get(), 3, admit));
        EXPECT_EQ(requests, (std::vector<Request>{{Group::position, 3 * n * sizeof(real)},
                                                  {Group::mass, n * sizeof(real)}}));
        EXPECT_EQ(remap.sorted_to_input().data(), reuse.sorted_to_input().data());
        EXPECT_EQ(remap.input_to_sorted().data(), reuse.input_to_sorted().data());
        EXPECT_EQ(budget.usage().controlled_bytes, retained + mappings + 2 * values);
        ASSERT_NO_FATAL_FAILURE(compare(reuse, reordered, exec));
    }
    // Stencils retain values and cells. Neither input permutation is needed after grid destruction.
    EXPECT_EQ(budget.usage().controlled_bytes, cells + values);
    const auto rho = density_values(exec, *held_query);
    const auto oracle = explicit_csr(input);
    for (std::size_t r = 0; r < n; ++r) {
        const auto id = held_query->fields().ids(held_query->owned_slots()(r));
        EXPECT_NEAR(rho(r), oracle.density.at(id),
                    4 * std::numeric_limits<real>::epsilon() * rho(r));
    }
    const auto borrowed = held_query->device();
    EXPECT_EQ(borrowed.owned_slots().extent(0), n);
    const auto release = trace.events.size();
    held_query.reset();
    EXPECT_EQ(budget.usage().controlled_bytes, 0u);
    EXPECT_EQ(trace.count(release, "sph.grid.position", false), 1u);
    EXPECT_EQ(trace.peak_bytes(), std::max(cells + values + mappings + n * sizeof(Key),
                                           cells + 3 * values + 2 * mappings));
}

TEST(SphCellGrid, AssignmentKeepsReplacedArraysChargedUntilDeallocation) {
    Kokkos::Serial exec;
    detail::ResourceBudget budget;
    GridAllocations trace(budget);
    const auto admit = [&](sph::CellGrid::StorageGroup, std::size_t bytes) {
        return budget.reserve(bytes);
    };
    const Fields input(budget_particles());
    {
        auto current = checked(sph::CellGrid::build(exec, input.get(), 3, admit));
        auto query = current.neighbors();
        auto replacement = checked(sph::CellGrid::build(exec, input.get(), 3, admit));
        current = std::move(replacement);  // original permutations lose their last holder
        query = current.neighbors();       // original packed values and cells lose theirs
    }
    // Each callback, including deallocation, sees at least its current live payload charged.
    EXPECT_GT(trace.peak_bytes(), 0u);
    EXPECT_EQ(budget.usage().controlled_bytes, 0u);
}

Result<std::shared_ptr<const sph::CellGrid>> budgeted_grid(
    const Kokkos::Serial& exec, const sph::ParticleFields3D& input, std::size_t max_cells,
    const detail::ResourceBudget& budget, real h, const sph::CellGrid* old = nullptr) {
    const auto admit = [&](sph::CellGrid::StorageGroup, std::size_t bytes) {
        return budget.reserve(bytes);
    };
    auto grid = old ? old->update(exec, input, max_cells, admit)
                    : sph::CellGrid::build(exec, input, max_cells, admit, h);
    if (!grid.ok())
        return grid.status();
    return std::make_shared<const sph::CellGrid>(std::move(grid).value());
}

TEST(SphCellGrid, RebuildFallbackRespectsScratchLifetimes) {
    constexpr std::size_t limit = 8192, n = 8;
    struct Key {
        std::size_t cell;
        std::uint64_t id;
        LocalIndex input;
    };
    Kokkos::Serial exec;
    detail::ResourceBudget budget({0, limit});
    GridAllocations trace(budget);
    auto original = budget_particles();
    auto crossing = original;
    std::swap(crossing.front().position, crossing.back().position);
    std::reverse(crossing.begin(), crossing.end());
    const Fields before(original), after(crossing);
    auto initial = checked(budgeted_grid(exec, before.get(), 3, budget, 1));
    const auto retained = budget.usage().controlled_bytes;
    const auto update = [&] {
        return budgeted_grid(exec, after.get(), 3, budget, 1, initial.get());
    };
    // Rebuild outputs fit, but adding its keys would exceed the available bytes by one.
    auto occupied = checked(budget.reserve(limit - 2 * retained - n * sizeof(Key) + 1));
    auto mark = trace.events.size();
    ASSERT_EQ(update().status().code(), StatusCode::resource_exhausted);
    EXPECT_EQ(trace.count(mark, "sph.grid.to_input"), 1u);  // remap probe only
    EXPECT_EQ(trace.count(mark, "sph.grid.from_input"), 1u);
    EXPECT_EQ(trace.count(mark, "sph.grid.keys"), 0u);
    EXPECT_EQ(trace.count(mark, "sph.grid.position"), 0u);
    occupied.reset();
    EXPECT_EQ(budget.usage().controlled_bytes, retained);

    ASSERT_NO_FATAL_FAILURE(compare(*initial, original, exec));
    mark = trace.events.size();
    auto candidate = checked(update());
    ASSERT_EQ(trace.count(mark, "sph.grid.keys"), 1u);
    EXPECT_EQ(trace.count(mark, "sph.grid.to_input"), 2u);
    EXPECT_EQ(trace.count(mark, "sph.grid.from_input"), 2u);
    const auto keys = trace.first(mark, "sph.grid.keys", true);
    EXPECT_LT(trace.first(mark, "sph.grid.to_input", false), keys);
    EXPECT_LT(trace.first(mark, "sph.grid.from_input", false), keys);
    EXPECT_EQ(budget.usage().controlled_bytes, 2 * retained);
    ASSERT_NO_FATAL_FAILURE(compare(*candidate, crossing, exec));
    const auto rebuilt = checked(sph::CellGrid::build(exec, after.get(), 3));
    ASSERT_NO_FATAL_FAILURE(compare(rebuilt, crossing, exec));
    for (std::size_t s = 0; s < n; ++s)
        EXPECT_EQ(candidate->sorted_to_input()(s), rebuilt.sorted_to_input()(s));
    candidate.reset();
    initial.reset();
    EXPECT_EQ(budget.usage().controlled_bytes, 0u);
}

TEST(SphCellGrid, NeighborViewPreservesCallbackOrder) {
    using Neighbors = std::vector<std::pair<std::uint64_t, real>>;
    const Neighbors expected{{90, 1.0 / 16}, {10, 9.0 / 64}};
    enum class Center { fluid, wall, ghost };
    for (auto center : {Center::fluid, Center::wall, Center::ghost}) {
        std::vector<Particle> input{{{.75, 0, 0}, 3, 90, 0},
                                    {{1.375, 0, 0}, 1, 10, 0},
                                    {{1, 0, 0}, 2, 50, std::uint8_t(center != Center::fluid)}};
        if (center == Center::ghost)
            std::rotate(input.begin(), input.end() - 1, input.end());
        for (int permutation = 0; permutation < 2; ++permutation) {
            const auto grid =
                checked(sph::CellGrid::build(Kokkos::Serial{}, Fields(input).get(), 2, {}, .5));
            const auto& query = grid.neighbors();
            const auto index =
                std::find_if(input.begin(), input.end(), [](auto p) { return p.id == 50; }) -
                input.begin();
            const auto slot = grid.input_to_sorted()(index);
            Neighbors actual;
            const auto append = [&](LocalIndex j, real d2) {
                actual.emplace_back(query.fields().ids(j), d2);
            };
            query.for_each_neighbor_of_slot(slot, append);
            EXPECT_EQ(actual, expected);
            if (center == Center::fluid) {
                const auto rows = query.owned_slots();
                const auto row =
                    std::find(rows.data(), rows.data() + rows.extent(0), slot) - rows.data();
                ASSERT_LT(std::size_t(row), rows.extent(0));
                actual.clear();
                query.for_each_neighbor(row, append);
                EXPECT_EQ(actual, expected);
            }
            // Wall input stays behind the fluid prefix.
            std::reverse(input.begin(), center == Center::wall ? input.end() - 1 : input.end());
        }
    }
}

TEST(SphCellGrid, IsolatedMassAndSmoothingLengthSetSelfDensity) {
    Kokkos::Serial exec;
    const auto grid =
        checked(sph::CellGrid::build(exec, Fields({{{.25, 1, 0}, 5, 6, 0}}).get(), 1, {}, .5));
    const auto& query = grid.neighbors();
    std::size_t callbacks = 0;
    query.for_each_neighbor(0, [&](LocalIndex, real) { ++callbacks; });
    EXPECT_EQ(callbacks, 0u);
    const auto rho = density_values(exec, query);
    EXPECT_NEAR(rho(0), 40 / std::numbers::pi, 40 * std::numeric_limits<real>::epsilon());
}

TEST(SphCellGrid, PairMirrorsAndRelativeVelocityReversalMatchAnalyticRatesAndForces) {
    // For h=1 at unit separation W=1/(4*pi) and |dW/dr|=3/(4*pi).
    // Velocities are centered on the same mass-weighted mean of 1.
    Kokkos::Serial exec;
    const double pi = std::numbers::pi;
    const double gradient = 3 / (4 * pi);
    constexpr std::array<std::pair<int, int>, 3> directions{{{1, 1}, {-1, 1}, {1, -1}}};
    for (const auto [mirror, relative] : directions) {
        const std::vector<Particle> pair{{{real(mirror), 0, 0}, 2, 22, 0}, {{0, 0, 0}, 1, 11, 0}};
        const auto grid = checked(sph::CellGrid::build(exec, Fields(pair).get(), 10));
        const auto& query = grid.neighbors();
        sph::Velocity3D velocity("test.velocity", 2);
        for (LocalIndex s = 0; s < 2; ++s)
            velocity(s, 0) = mirror * (1 + relative * (query.fields().ids(s) == 11 ? 2 : -1));
        const auto rho = density_values(exec, query);
        sph::DensityRate3D rate("test.rate", 2);
        ASSERT_TRUE(sph::evaluate_density_rate_3d(exec, query, velocity, {}, rate).ok());
        sph::Values pressure("test.pressure", 2);
        sph::Acceleration3D acceleration("test.acceleration", 2);
        const sph::WcsphParameters parameters{.25, 2, 1};
        ASSERT_TRUE(sph::evaluate_step_pressure_3d(exec, query, sph::TaitEos(parameters), rho,
                                                   pressure, acceleration, {}, {}, true)
                        .ok());
        const double rho_a = real(1.5 / pi), rho_b = real(2.25 / pi);
        const double p_a = real(4 * (rho_a - .25)), p_b = real(4 * (rho_b - .25));
        const double coefficient = p_a / (rho_a * rho_a) + p_b / (rho_b * rho_b);
        for (std::size_t row = 0; row < 2; ++row) {
            const bool a = query.fields().ids(query.owned_slots()(row)) == 11;
            const double neighbor_mass = a ? 2 : 1;
            const double expected_rate = relative * 3 * neighbor_mass * gradient;
            EXPECT_NEAR(rate(row), expected_rate,
                        4 * std::numeric_limits<real>::epsilon() * std::abs(expected_rate));
            const double expected_density = a ? rho_a : rho_b;
            EXPECT_NEAR(rho(row), expected_density,
                        2 * std::numeric_limits<real>::epsilon() * expected_density);
            EXPECT_GT(pressure(row), 0);
            const double force = (a ? -mirror : mirror) * neighbor_mass * gradient * coefficient;
            EXPECT_NEAR(acceleration(row, 0), force,
                        8 * std::numeric_limits<real>::epsilon() * std::abs(force));
            EXPECT_EQ(acceleration(row, 1), 0);
            EXPECT_EQ(acceleration(row, 2), 0);
        }
    }
}

TEST(SphCellGrid, ThreeDimensionalShuffledStableIdsAndGhosts) {
    std::vector<Particle> particles;
    std::mt19937 random(32091);
    std::uniform_int_distribution<int> coordinate(-16, 16);
    for (std::size_t i = 0; i < 137; ++i)
        particles.push_back({{real(coordinate(random)) / 4, real(coordinate(random)) / 4,
                              real(coordinate(random)) / 4},
                             real(1 + i % 9) / 4,
                             (std::uint64_t{1} << 60) + 19 * i,
                             static_cast<std::uint8_t>(i % 7 == 0)});
    std::shuffle(particles.begin(), particles.end(), random);
    Fields fields(particles);
    Kokkos::Serial exec;
    auto grid = checked(sph::CellGrid::build(exec, fields.get(), 100000));
    ASSERT_NO_FATAL_FAILURE(compare(grid, particles, exec));
}
TEST(SphCellGrid, InclusiveSupportBoundaryAndSelfExclusion) {
    const real outside = std::nextafter(real{2}, std::numeric_limits<real>::infinity());
    const real inside = std::nextafter(real{2}, real{0});
    std::vector<Particle> particles{{{0, 0, 0}, 1, 91, 0},
                                    {{2, 0, 0}, 2, 72, 1},
                                    {{outside, 0, 0}, 3, 53, 1},
                                    {{inside, 0, 0}, 4, 34, 1},
                                    {{0, -2, 0}, 1, 15, 1}};
    Fields fields(particles);
    Kokkos::Serial exec;
    auto grid = checked(sph::CellGrid::build(exec, fields.get(), 1000));
    ASSERT_NO_FATAL_FAILURE(compare(grid, particles, exec));
}
TEST(SphCellGrid, EmptySentinelsAndGhostOnly) {
    Kokkos::Serial exec;
    const std::array<std::vector<Particle>, 2> cases{{{}, {{{-1, 2, -3}, 1, 80, 1}}}};
    for (const auto& particles : cases) {
        Fields fields(particles);
        auto grid = checked(sph::CellGrid::build(exec, fields.get(), 100));
        ASSERT_NO_FATAL_FAILURE(compare(grid, particles, exec));
        EXPECT_EQ(grid.owned_slots().extent(0), 0U);
    }
}
TEST(SphCellGrid, RebuildMovesWithinAndAcrossCellsAndPreservesOldIndex) {
    std::vector<Particle> original{
        {{-1.75, 0, 0}, 1, 5, 0}, {{-.25, .5, 0}, 2, 6, 0}, {{2.25, .5, -1}, 3, 7, 1}};
    Fields fields(original);
    Kokkos::Serial exec;
    const auto old = checked(sph::CellGrid::build(exec, fields.get(), 1000));
    auto moved = original;
    moved[0].position[1] += real{.125};
    moved[1].position[0] += real{4};
    moved[0].mass = real{7};
    fields.mass(0) = moved[0].mass;
    for (std::size_t i = 0; i < moved.size(); ++i)
        for (int k = 0; k < 3; ++k) fields.position(i, k) = moved[i].position[k];
    const auto rebuilt = checked(sph::CellGrid::build(exec, fields.get(), 1000));
    ASSERT_NO_FATAL_FAILURE(compare(rebuilt, moved, exec));
    ASSERT_NO_FATAL_FAILURE(compare(old, original, exec));
}
TEST(SphCellGrid, RejectsDuplicateIdsBadExtentsAndCellBudget) {
    Kokkos::Serial exec;
    Fields fields({{{0, 0, 0}, 1, 40, 0}, {{100, 1, 1}, 1, 41, 0}});
    fields.ids(1) = fields.ids(0);
    EXPECT_EQ(sph::CellGrid::build(exec, fields.get(), 1000).status().code(),
              StatusCode::invalid_argument);
    fields.ids(1) = 41;
    auto bad = fields.get();
    bad.mass = Array<real>("bad.mass", 1);
    EXPECT_EQ(sph::CellGrid::build(exec, bad, 1000).status().code(), StatusCode::invalid_argument);
    for (const auto budget : {0u, 1u})
        EXPECT_EQ(sph::CellGrid::build(exec, fields.get(), budget).status().code(),
                  StatusCode::resource_exhausted);
}
TEST(SphCellGrid, HighDegreeHasNoTruncation) {
    constexpr std::size_t degree = 4096;
    std::vector<Particle> particles{{{-.5, .25, -.75}, 1, 9000, 0}};
    for (std::size_t i = 0; i < degree; ++i)
        particles.push_back({{real(i % 7) / 16, real(i % 11) / 32, real(i % 13) / 64},
                             real(1 + i % 3),
                             10000 + i,
                             1});
    Fields fields(particles);
    Kokkos::Serial exec;
    auto grid = checked(sph::CellGrid::build(exec, fields.get(), 1000));
    ASSERT_NO_FATAL_FAILURE(compare(grid, particles, exec));
}
TEST(SphCellGrid, DistinctCoincidentIdsUseAll64BitsAndRetainSelfOnce) {
    // Every ID has identical low 32 bits and every particle occupies the same cell.
    const std::uint64_t low = 23;
    std::vector<Particle> particles{{{-.25, -.25, -.25}, 1, (9ULL << 32) | low, 0},
                                    {{-.25, -.25, -.25}, 2, (1ULL << 32) | low, 1},
                                    {{-.25, -.25, -.25}, 3, (5ULL << 32) | low, 0}};
    Fields fields(particles);
    Kokkos::Serial exec;
    const auto grid = checked(sph::CellGrid::build(exec, fields.get(), 100));
    ASSERT_NO_FATAL_FAILURE(compare(grid, particles, exec));
    EXPECT_EQ(grid.fields().ids(0), particles[1].id);
    EXPECT_EQ(grid.fields().ids(1), particles[2].id);
    EXPECT_EQ(grid.fields().ids(2), particles[0].id);
}
TEST(SphCellGrid, SquaredDistanceContractAtDiagonal) {
    std::vector<Particle> particles{
        {{0, 0, 0}, 1, 1, 0},
        {{static_cast<real>(1.2), static_cast<real>(1.6), 0}, 1, 2, 1},
        {{std::nextafter(static_cast<real>(1.2), real{2}), static_cast<real>(1.6), 0}, 1, 3, 1},
        {{std::nextafter(static_cast<real>(1.2), real{0}), static_cast<real>(1.6), 0}, 1, 4, 1},
        {{-2, 0, 0}, 1, 6, 1}};
    Fields fields(particles);
    Kokkos::Serial exec;
    const auto grid = checked(sph::CellGrid::build(exec, fields.get(), 1000));
    ASSERT_NO_FATAL_FAILURE(compare(grid, particles, exec));
}
TEST(SphCellGrid, CaseSupportControlsCellsPhysicalDistanceAndUpdates) {
    Kokkos::Serial exec;
    Fields fields({{{-1.5, 0, 0}, 1, 1, 0}, {{0, 0, 0}, 1, 2, 1}, {{.25, 0, 0}, 1, 3, 1}});
    const auto grid = checked(sph::CellGrid::build(exec, fields.get(), 2, {}, .75));
    EXPECT_EQ(grid.smoothing_length(), .75);
    EXPECT_EQ(grid.support_radius(), 1.5);
    EXPECT_EQ(grid.cell_begin().extent(0), 3U);
    std::vector<std::uint64_t> ids;
    grid.neighbors().for_each_neighbor(0, [&](LocalIndex slot, real distance_squared) {
        ids.push_back(grid.fields().ids(slot));
        EXPECT_EQ(distance_squared, 2.25);
    });
    EXPECT_EQ(ids, (std::vector<std::uint64_t>{2}));
    fields.position(2, 0) = .5;
    const auto next = checked(grid.update(exec, fields.get(), 2));
    EXPECT_EQ(next.smoothing_length(), .75);
    EXPECT_EQ(grid.cell_begin().data(), next.cell_begin().data());
    fields.position(2, 0) = 1.5;
    EXPECT_FALSE(grid.update(exec, fields.get(), 2).ok());
    const auto rebuilt = checked(grid.update(exec, fields.get(), 3));
    EXPECT_EQ(rebuilt.support_radius(), 1.5);
    EXPECT_EQ(rebuilt.cell_begin().extent(0), 4U);
}

TEST(SphCellGrid, NonbinaryCellWidthUsesExactFloorOnRoundedQuotient) {
    Kokkos::Serial exec;
    Fields fields({{{0, 0, 0}, 1, 1, 0}, {{1, 0, 0}, 1, 2, 1}});
    // The stored width 0.2 exceeds 1/5, although 1/width rounds to five.
    const auto grid = checked(sph::CellGrid::build(exec, fields.get(), 5, {}, .1));
    EXPECT_EQ(grid.cell_begin().extent(0), 6U);
    fields.position(1, 0) = -1;
    EXPECT_EQ(sph::CellGrid::build(exec, fields.get(), 5, {}, .1).status().code(),
              StatusCode::resource_exhausted);
    const auto negative = checked(sph::CellGrid::build(exec, fields.get(), 6, {}, .1));
    EXPECT_EQ(negative.cell_begin().extent(0), 7U);
    EXPECT_EQ(negative.fields().ids(0), 2U);
    EXPECT_EQ(negative.fields().ids(1), 1U);
}

TEST(SphCellGrid, RejectsBinsOutsideTheConsecutiveIntegerRangeOfReal) {
    Kokkos::Serial exec;
    const real limit = std::ldexp(real{1.5}, std::numeric_limits<real>::digits);
    Fields fields({{{0, 0, 0}, 1, 10, 0}, {{0, .5, 0}, 1, 20, 1}});
    for (const real x : {-limit, std::nextafter(-limit, real{0}), std::nextafter(limit, real{0})}) {
        fields.position(0, 0) = fields.position(1, 0) = x;
        const auto grid = checked(sph::CellGrid::build(exec, fields.get(), 1, {}, .75));
        std::vector<std::uint64_t> ids;
        grid.neighbors().for_each_neighbor(0, [&](LocalIndex slot, real d2) {
            ids.push_back(grid.fields().ids(slot));
            EXPECT_EQ(d2, .25);
        });
        EXPECT_EQ(ids, (std::vector<std::uint64_t>{20}));
    }
    for (const real x : {std::nextafter(-limit, -std::numeric_limits<real>::infinity()), limit}) {
        fields.position(0, 0) = x;
        EXPECT_EQ(sph::CellGrid::build(exec, fields.get(), 1, {}, .75).status().code(),
                  StatusCode::unsupported);
    }
}

TEST(SphCellGrid, ValidatesCaseSupport) {
    Kokkos::Serial exec;
    Fields fields({{{0, 0, 0}, 1, 1, 0}});
    for (const real h : {real{0}, std::numeric_limits<real>::infinity()})
        EXPECT_EQ(sph::CellGrid::build(exec, fields.get(), 1, {}, h).status().code(),
                  StatusCode::invalid_argument)
            << h;
}

TEST(SphCellGrid, RejectsInvalidPhysicalFields) {
    Kokkos::Serial exec;
    Fields fields({{{0, 0, 0}, 1, 1, 0}});
    const auto accepted = checked(sph::CellGrid::build(exec, fields.get(), 100));
    for (const real mass : {real{0}, std::numeric_limits<real>::infinity()}) {
        fields.mass(0) = mass;
        EXPECT_EQ(sph::CellGrid::build(exec, fields.get(), 100).status().code(),
                  StatusCode::invalid_argument)
            << mass;
        EXPECT_EQ(accepted.update(exec, fields.get(), 100).status().code(),
                  StatusCode::invalid_argument)
            << mass;
    }
    fields.mass(0) = 1;
    fields.ghost(0) = 2;
    EXPECT_EQ(sph::CellGrid::build(exec, fields.get(), 100).status().code(),
              StatusCode::invalid_argument);
    EXPECT_EQ(accepted.update(exec, fields.get(), 100).status().code(),
              StatusCode::invalid_argument);
    fields.ghost(0) = 0;
    fields.position(0, 0) = std::numeric_limits<real>::quiet_NaN();
    EXPECT_EQ(sph::CellGrid::build(exec, fields.get(), 100).status().code(),
              StatusCode::invalid_argument);
    EXPECT_EQ(accepted.update(exec, fields.get(), 100).status().code(),
              StatusCode::invalid_argument);
}

TEST(SphCellGrid, PositionUpdateRetainsValidatedFieldsAndRejectsInvalidCoordinates) {
    Kokkos::Serial exec;
    const Fields fields({{{0, 0, 0}, 2, 10, 0}, {{1, 0, 0}, 3, 20, 1}});
    const auto grid = checked(sph::CellGrid::build(exec, fields.get(), 4));
    const Fields shifted({{{0, 0, 0}, 2, 10, 0}, {{2.5, 0, 0}, 3, 20, 1}});
    const auto updated = checked(grid.update_positions(exec, shifted.position, 4));
    EXPECT_EQ(updated.cell_begin().extent(0), 3u);
    compare(updated, {{{0, 0, 0}, 2, 10, 0}, {{2.5, 0, 0}, 3, 20, 1}}, exec);
    const auto previous = grid.neighbors();
    std::vector<std::uint64_t> ids;
    previous.for_each_neighbor(
        0, [&](LocalIndex slot, real) { ids.push_back(previous.fields().ids(slot)); });
    EXPECT_EQ(ids, (std::vector<std::uint64_t>{20}));

    const auto limit = real{0x1p64};
    shifted.position(0, 0) = limit;
    EXPECT_EQ(grid.update_positions(exec, shifted.position, 4).status().code(),
              StatusCode::unsupported);
    shifted.position(1, 0) = std::numeric_limits<real>::quiet_NaN();
    EXPECT_EQ(grid.update_positions(exec, shifted.position, 4).status().code(),
              StatusCode::invalid_argument);
}

TEST(SphCellGrid, PositionUpdatesReuseSortedColumnsAndResetNonidentityPermutations) {
    Kokkos::Serial exec;
    const std::vector<Particle> initial{
        {{2.25, .125, 0}, 3, 30, 1}, {{.75, .25, 0}, 2, 20, 0}, {{.25, .125, 0}, 1, 10, 0}};
    const Fields original_source(initial);
    const auto original = checked(sph::CellGrid::build(exec, original_source.get(), 4));
    ASSERT_EQ(original.sorted_to_input()(0), 2u);
    std::vector<Particle> sorted{
        {{.5, .125, 0}, 1, 10, 0}, {{1, .25, 0}, 2, 20, 0}, {{2.5, .125, 0}, 3, 30, 1}};
    std::vector<sph::CellGrid::StorageGroup> admissions;
    const auto admit = [&](sph::CellGrid::StorageGroup group,
                           std::size_t) -> Result<sph::CellGrid::Ticket> {
        admissions.push_back(group);
        return sph::CellGrid::Ticket{};
    };
    const Fields first_source(sorted);
    const auto first = checked(original.update_positions(exec, first_source.position, 4, admit));
    // Const input Views may have writable caller aliases. The accepted grid's
    // copied values, including the newly shared mass column, must not alias them.
    original_source.mass(0) = 99;
    original_source.ids(0) = 999;
    original_source.ghost(0) = 0;
    first_source.position(0, 0) = 100;
    for (std::size_t i = 0; i < sorted.size(); ++i) {
        EXPECT_EQ(first.sorted_to_input()(i), i);
        EXPECT_EQ(first.input_to_sorted()(i), i);
    }
    EXPECT_EQ(first.cell_begin().data(), original.cell_begin().data());
    EXPECT_EQ(first.fields().mass.data(), original.fields().mass.data());
    EXPECT_EQ(first.fields().ids.data(), original.fields().ids.data());
    EXPECT_EQ(first.sorted_to_input().data(), first.input_to_sorted().data());
    EXPECT_EQ(admissions, (std::vector{sph::CellGrid::StorageGroup::permutations,
                                       sph::CellGrid::StorageGroup::position}));
    ASSERT_NO_FATAL_FAILURE(compare(first, sorted, exec));

    for (auto& particle : sorted) particle.position[0] += real{.125};
    admissions.clear();
    const auto second = checked(first.update_positions(exec, Fields(sorted).position, 4, admit));
    EXPECT_EQ(second.cell_begin().data(), first.cell_begin().data());
    EXPECT_EQ(second.fields().mass.data(), first.fields().mass.data());
    EXPECT_EQ(second.sorted_to_input().data(), first.sorted_to_input().data());
    EXPECT_EQ(second.input_to_sorted().data(), first.input_to_sorted().data());
    EXPECT_EQ(admissions, (std::vector{sph::CellGrid::StorageGroup::position}));
    ASSERT_NO_FATAL_FAILURE(compare(second, sorted, exec));

    // Exchange cells without changing the bounding box. Mass and ownership must
    // follow IDs when the positional membership test requires a fresh ordering.
    sorted[0].position[0] = real{2.875};
    sorted[2].position[0] = real{.875};
    const auto crossed = checked(second.update_positions(exec, Fields(sorted).position, 4));
    EXPECT_EQ(crossed.sorted_to_input()(0), 1u);
    EXPECT_EQ(crossed.input_to_sorted()(0), 2u);
    EXPECT_NE(crossed.cell_begin().data(), second.cell_begin().data());
    EXPECT_EQ(crossed.fields().ids(0), 20u);
    EXPECT_EQ(crossed.fields().ids(1), 30u);
    EXPECT_EQ(crossed.fields().ids(2), 10u);
    ASSERT_NO_FATAL_FAILURE(compare(crossed, sorted, exec));
    ASSERT_NO_FATAL_FAILURE(compare(original, initial, exec));
}

TEST(SphCellGrid, PositionUpdatesResolveExternalRemapsWithoutExtraPermutationStorage) {
    Kokkos::Serial exec;
    const std::vector<Particle> sorted{
        {{.25, 0, 0}, 1, 10, 0}, {{.75, 0, 0}, 2, 20, 0}, {{2.25, 0, 0}, 3, 30, 1}};
    auto reversed = sorted;
    std::reverse(reversed.begin(), reversed.end());
    const Fields positions(sorted);
    const auto built = checked(sph::CellGrid::build(exec, positions.get(), 4));
    const auto remapped = checked(built.update(exec, Fields(reversed).get(), 4));
    const auto restored = checked(remapped.update(exec, positions.get(), 4));
    std::vector<sph::CellGrid::StorageGroup> admissions;
    const auto admit = [&](sph::CellGrid::StorageGroup group,
                           std::size_t) -> Result<sph::CellGrid::Ticket> {
        admissions.push_back(group);
        return sph::CellGrid::Ticket{};
    };
    const auto check_identity_reuse = [&](const sph::CellGrid& old) {
        admissions.clear();
        const auto next = checked(old.update_positions(exec, positions.position, 4, admit));
        EXPECT_EQ(admissions, (std::vector{sph::CellGrid::StorageGroup::position}));
        EXPECT_EQ(next.sorted_to_input().data(), old.sorted_to_input().data());
        EXPECT_EQ(next.input_to_sorted().data(), old.input_to_sorted().data());
        EXPECT_EQ(next.fields().mass.data(), old.fields().mass.data());
        for (std::size_t i = 0; i < sorted.size(); ++i) {
            EXPECT_EQ(next.sorted_to_input()(i), i);
            EXPECT_EQ(next.input_to_sorted()(i), i);
        }
        ASSERT_NO_FATAL_FAILURE(compare(next, sorted, exec));
    };
    ASSERT_NO_FATAL_FAILURE(check_identity_reuse(built));
    ASSERT_NO_FATAL_FAILURE(check_identity_reuse(restored));
    admissions.clear();
    const auto next = checked(remapped.update_positions(exec, positions.position, 4, admit));
    EXPECT_EQ(admissions, (std::vector{sph::CellGrid::StorageGroup::permutations,
                                       sph::CellGrid::StorageGroup::position}));
    ASSERT_NO_FATAL_FAILURE(compare(next, sorted, exec));
    ASSERT_NO_FATAL_FAILURE(compare(remapped, reversed, exec));
}

TEST(SphCellGrid, PositionUpdateBudgetRejectsIdentityAndPositionBeforePublishing) {
    constexpr std::size_t limit = 4096, n = 3;
    constexpr std::size_t identity_bytes = n * sizeof(LocalIndex);
    constexpr std::size_t position_bytes = 3 * n * sizeof(real);
    Kokkos::Serial exec;
    detail::ResourceBudget budget({0, limit});
    GridAllocations trace(budget);
    const auto admit = [&](sph::CellGrid::StorageGroup, std::size_t bytes) {
        return budget.reserve(bytes);
    };
    const std::vector<Particle> initial{
        {{2.25, 0, 0}, 3, 30, 1}, {{.75, 0, 0}, 2, 20, 0}, {{.25, 0, 0}, 1, 10, 0}};
    const auto original = checked(sph::CellGrid::build(exec, Fields(initial).get(), 4, admit));
    const auto retained = budget.usage().controlled_bytes;
    const std::vector<Particle> sorted{
        {{.5, 0, 0}, 1, 10, 0}, {{1, 0, 0}, 2, 20, 0}, {{2.5, 0, 0}, 3, 30, 1}};
    const Fields positions(sorted);
    auto occupied = checked(budget.reserve(limit - retained - identity_bytes + 1));
    auto mark = trace.events.size();
    EXPECT_EQ(original.update_positions(exec, positions.position, 4, admit).status().code(),
              StatusCode::resource_exhausted);
    EXPECT_EQ(trace.events.size(), mark);
    occupied.reset();
    EXPECT_EQ(budget.usage().controlled_bytes, retained);

    occupied = checked(budget.reserve(limit - retained - identity_bytes - position_bytes + 1));
    mark = trace.events.size();
    EXPECT_EQ(original.update_positions(exec, positions.position, 4, admit).status().code(),
              StatusCode::resource_exhausted);
    EXPECT_EQ(trace.count(mark, "sph.grid.identity", true), 1u);
    EXPECT_EQ(trace.count(mark, "sph.grid.identity", false), 1u);
    EXPECT_EQ(trace.count(mark, "sph.grid.position"), 0u);
    EXPECT_EQ(trace.count(mark, "sph.grid.mass"), 0u);
    occupied.reset();
    EXPECT_EQ(budget.usage().controlled_bytes, retained);
    ASSERT_NO_FATAL_FAILURE(compare(original, initial, exec));

    {
        const auto first = checked(original.update_positions(exec, positions.position, 4, admit));
        const auto first_retained = retained + identity_bytes + position_bytes;
        EXPECT_EQ(budget.usage().controlled_bytes, first_retained);
        occupied = checked(budget.reserve(limit - first_retained - position_bytes + 1));
        mark = trace.events.size();
        EXPECT_EQ(first.update_positions(exec, positions.position, 4, admit).status().code(),
                  StatusCode::resource_exhausted);
        EXPECT_EQ(trace.events.size(), mark);
        occupied.reset();
        EXPECT_EQ(budget.usage().controlled_bytes, first_retained);
        const auto second = checked(first.update_positions(exec, positions.position, 4, admit));
        EXPECT_EQ(budget.usage().controlled_bytes, first_retained + position_bytes);
        EXPECT_EQ(second.fields().mass.data(), original.fields().mass.data());
        EXPECT_EQ(second.input_to_sorted().data(), first.input_to_sorted().data());
        ASSERT_NO_FATAL_FAILURE(compare(second, sorted, exec));
    }
    EXPECT_EQ(budget.usage().controlled_bytes, retained);
    ASSERT_NO_FATAL_FAILURE(compare(original, initial, exec));
}

TEST(SphCellGrid, RoundedCutoffInBothDirectionsAndInputOrders) {
    // IDs 1 and 2 occupy adjacent cells. Their separation rounds to two.
    // IDs 3 and 4 have the same rounded separation but lie two cells apart.
    std::vector<Particle> particles{{{-2, 0, 0}, 1, 1, 0},
                                    {{std::numeric_limits<real>::epsilon() / 4, 0, 0}, 1, 2, 0},
                                    {{std::nextafter(real{2}, real{0}), 10, 0}, 1, 3, 0},
                                    {{4, 10, 0}, 1, 4, 0}};
    for (int order = 0; order < 2; ++order) {
        const auto grid =
            checked(sph::CellGrid::build(Kokkos::Serial{}, Fields(particles).get(), 100));
        for (std::size_t row = 0; row < particles.size(); ++row) {
            const auto self = grid.fields().ids(grid.owned_slots()(row));
            std::vector<std::uint64_t> ids;
            grid.neighbors().for_each_neighbor(row, [&](LocalIndex slot, real d2) {
                EXPECT_EQ(d2, 4);
                ids.push_back(grid.fields().ids(slot));
            });
            std::vector<std::uint64_t> expected;
            if (self <= 2)
                expected.push_back(3 - self);
            EXPECT_EQ(ids, expected);
        }
        std::reverse(particles.begin(), particles.end());
    }
}
TEST(SphCellGrid, EmptyCellsShareOffsetsBetweenOccupiedRuns) {
    // Three x cells, two y cells. In x-fastest order the occupied cells are 0, 2 and 5.
    std::vector<Particle> particles{
        {{4, 2, 0}, 1, 9, 0}, {{4, 0, 0}, 1, 7, 0}, {{0, 0, 0}, 1, 5, 1}, {{5, 0, 0}, 1, 3, 1}};
    Kokkos::Serial exec;
    Fields fields(particles);
    const auto grid = checked(sph::CellGrid::build(exec, fields.get(), 6));
    const std::array<LocalIndex, 7> expected{0, 1, 1, 3, 3, 3, 4};
    ASSERT_EQ(grid.cell_begin().extent(0), expected.size());
    for (std::size_t c = 0; c < expected.size(); ++c) EXPECT_EQ(grid.cell_begin()(c), expected[c]);
    ASSERT_NO_FATAL_FAILURE(compare(grid, particles, exec));
}
TEST(SphCellGrid, CrossStepReuseAndRebuildMatchesExplicitCsr) {
    Kokkos::Serial exec;
    const std::vector<Particle> initial{{{.25, 0, 0}, 1, 101, 0},
                                        {{2.5, 0, 0}, 2, 202, 0},
                                        {{-.5, 0, 0}, 3, 303, 1},
                                        {{3.75, 0, 0}, 4, 404, 1}};
    Fields original(initial);
    const auto first = checked(sph::CellGrid::build(exec, original.get(), 100));
    const auto advance = [&](const sph::CellGrid& previous, const std::vector<Particle>& state) {
        Fields fields(state);
        return checked(previous.update(exec, fields.get(), 100));
    };
    auto within = initial;
    within[0].position[0] = real{1.75};
    within[1].mass = real{5};
    const auto reused = advance(first, within);
    EXPECT_EQ(first.cell_begin().data(), reused.cell_begin().data());
    EXPECT_EQ(first.owned_slots().data(), reused.owned_slots().data());
    EXPECT_EQ(first.sorted_to_input().data(), reused.sorted_to_input().data());
    EXPECT_EQ(first.input_to_sorted().data(), reused.input_to_sorted().data());
    EXPECT_NE(first.fields().position.data(), reused.fields().position.data());
    ASSERT_NO_FATAL_FAILURE(compare(reused, within, exec));
    const auto before = density_values(exec, first.neighbors());
    const auto after = density_values(exec, reused.neighbors());
    EXPECT_NE(before(0), after(0));
    // Both particles retain their cells, but one support edge enters and another leaves.
    EXPECT_NE(explicit_csr(initial).ids, explicit_csr(within).ids);

    auto ghost_crossing = within;
    std::swap(ghost_crossing[2].position, ghost_crossing[3].position);
    const auto ghost_rebuilt = advance(reused, ghost_crossing);
    // Histogram is unchanged: ghost identities exchange cells and still require rebuild.
    EXPECT_NE(reused.cell_begin().data(), ghost_rebuilt.cell_begin().data());
    ASSERT_NO_FATAL_FAILURE(compare(ghost_rebuilt, ghost_crossing, exec));
    auto owned_crossing = ghost_crossing;
    std::swap(owned_crossing[0].position, owned_crossing[1].position);
    const auto owned_rebuilt = advance(ghost_rebuilt, owned_crossing);
    EXPECT_NE(ghost_rebuilt.cell_begin().data(), owned_rebuilt.cell_begin().data());
    ASSERT_NO_FATAL_FAILURE(compare(owned_rebuilt, owned_crossing, exec));
    auto following = owned_crossing;
    following[0].position[0] += real{.125};
    following[1].position[0] += real{.125};
    const auto subsequent = advance(owned_rebuilt, following);
    EXPECT_EQ(owned_rebuilt.cell_begin().data(), subsequent.cell_begin().data());
    ASSERT_NO_FATAL_FAILURE(compare(subsequent, following, exec));
    // Retained old snapshots survive every reuse/rebuild and input Fields destruction.
    ASSERT_NO_FATAL_FAILURE(compare(first, initial, exec));
    ASSERT_NO_FATAL_FAILURE(compare(reused, within, exec));
    ASSERT_NO_FATAL_FAILURE(compare(ghost_rebuilt, ghost_crossing, exec));
    ASSERT_NO_FATAL_FAILURE(compare(owned_rebuilt, owned_crossing, exec));
}
TEST(SphCellGrid, UpdateReorderedInputSharesCellsWithFreshMappings) {
    Kokkos::Serial exec;
    std::vector<Particle> initial{
        {{-.5, .25, 0}, 1, 44, 0}, {{.5, .25, 0}, 2, 11, 1}, {{2.5, .25, 0}, 3, 77, 0}};
    Fields fields(initial);
    const auto first = checked(sph::CellGrid::build(exec, fields.get(), 100));
    std::reverse(initial.begin(), initial.end());
    Fields reversed(initial);
    const auto updated = checked(first.update(exec, reversed.get(), 100));
    EXPECT_EQ(first.cell_begin().data(), updated.cell_begin().data());
    EXPECT_NE(first.sorted_to_input().data(), updated.sorted_to_input().data());
    ASSERT_NO_FATAL_FAILURE(compare(updated, initial, exec));
    for (std::size_t slot = 0; slot < initial.size(); ++slot)
        EXPECT_EQ(first.fields().ids(slot), updated.fields().ids(slot));
    initial[0].mass += real{1};
    reversed.mass(0) = initial[0].mass;
    const auto next = checked(updated.update(exec, reversed.get(), 100));
    EXPECT_EQ(next.sorted_to_input().data(), updated.sorted_to_input().data());
    EXPECT_EQ(next.input_to_sorted().data(), updated.input_to_sorted().data());
    ASSERT_NO_FATAL_FAILURE(compare(next, initial, exec));
}
TEST(SphCellGrid, ShuffledThreeDimensionalTrajectoryMatchesCsrAtEveryStep) {
    // Two distinct high-bit IDs per cell, spread over a 3 x 3 x 3 box.
    std::vector<std::array<int, 3>> bins;
    for (int i = 0; i < 54; ++i) bins.push_back({i / 2 % 3 - 1, i / 6 % 3 - 1, i / 18 - 1});
    std::mt19937 random(2073);
    std::uniform_int_distribution<int> offset(1, 31);
    auto stage = [&] {
        std::vector<Particle> particles;
        for (std::size_t i = 0; i < bins.size(); ++i) {
            Particle p{{},
                       real(1 + offset(random)) / 8,
                       (std::uint64_t(i) << 32) | 7,
                       static_cast<std::uint8_t>(i % 3 == 0)};
            for (int axis = 0; axis < 3; ++axis)
                p.position[axis] = real(2 * bins[i][axis]) + real(offset(random)) / 16;
            particles.push_back(p);
        }
        std::shuffle(particles.begin(), particles.end(), random);
        return particles;
    };

    Kokkos::Serial exec;
    auto state = stage();
    auto grid = checked(sph::CellGrid::build(exec, Fields(state).get(), 27));
    ASSERT_NO_FATAL_FAILURE(compare(grid, state, exec));
    for (int step = 1; step <= 7; ++step) {
        SCOPED_TRACE(step);
        const bool cross_cell = step % 2 == 0;
        if (cross_cell) {
            // Exchange two IDs' x, then y, then z bins. All cell counts stay fixed.
            const int axis = step / 2 - 1;
            constexpr std::array<int, 3> first{0, 1, 3}, second{2, 7, 21};
            std::swap(bins[first[axis]][axis], bins[second[axis]][axis]);
        }
        state = stage();
        auto next = checked(grid.update(exec, Fields(state).get(), 27));
        EXPECT_EQ(grid.cell_begin().data() == next.cell_begin().data(), !cross_cell);
        ASSERT_NO_FATAL_FAILURE(compare(next, state, exec));
        grid = std::move(next);
    }
}
TEST(SphCellGrid, UpdateOwnershipAndMembershipChangesRebuild) {
    Kokkos::Serial exec;
    std::vector<Particle> initial{{{.25, 0, 0}, 1, 1, 0}, {{.5, 0, 0}, 2, 2, 1}};
    Fields fields(initial);
    const auto first = checked(sph::CellGrid::build(exec, fields.get(), 100));
    auto changed = initial;
    std::swap(changed[0].ghost, changed[1].ghost);
    Fields ownership(changed);
    const auto owner_changed = checked(first.update(exec, ownership.get(), 100));
    EXPECT_NE(first.cell_begin().data(), owner_changed.cell_begin().data());
    ASSERT_NO_FATAL_FAILURE(compare(owner_changed, changed, exec));
    changed[0].id = 900;
    Fields identity(changed);
    const auto member_changed = checked(owner_changed.update(exec, identity.get(), 100));
    EXPECT_NE(owner_changed.cell_begin().data(), member_changed.cell_begin().data());
    ASSERT_NO_FATAL_FAILURE(compare(member_changed, changed, exec));
    changed.push_back({{.75, 0, 0}, 3, 901, 0});
    Fields added(changed);
    const auto grown = checked(member_changed.update(exec, added.get(), 100));
    EXPECT_NE(member_changed.cell_begin().data(), grown.cell_begin().data());
    ASSERT_NO_FATAL_FAILURE(compare(grown, changed, exec));
    ASSERT_NO_FATAL_FAILURE(compare(first, initial, exec));
}
TEST(SphCellGrid, UpdateFailureRetryBudgetAndEmptyTransitions) {
    Kokkos::Serial exec;
    const std::vector<Particle> initial{{{.25, 0, 0}, 1, 10, 0}, {{2.25, 0, 0}, 2, 20, 1}};
    Fields fields(initial);
    const auto first = checked(sph::CellGrid::build(exec, fields.get(), 100));
    EXPECT_FALSE(first.update(exec, fields.get(), 1).ok());
    fields.mass(0) = -1;
    EXPECT_FALSE(first.update(exec, fields.get(), 100).ok());
    fields.mass(0) = 1;
    fields.ids(1) = fields.ids(0);
    EXPECT_FALSE(first.update(exec, fields.get(), 100).ok());
    fields.ids(1) = 20;
    const auto retried = checked(first.update(exec, fields.get(), 100));
    EXPECT_EQ(first.cell_begin().data(), retried.cell_begin().data());
    ASSERT_NO_FATAL_FAILURE(compare(retried, initial, exec));
    ASSERT_NO_FATAL_FAILURE(compare(first, initial, exec));
    Fields empty({});
    const auto cleared = checked(retried.update(exec, empty.get(), 0));
    ASSERT_NO_FATAL_FAILURE(compare(cleared, {}, exec));
    const auto still_empty = checked(cleared.update(exec, empty.get(), 0));
    ASSERT_NO_FATAL_FAILURE(compare(still_empty, {}, exec));
    const auto repopulated = checked(still_empty.update(exec, fields.get(), 100));
    ASSERT_NO_FATAL_FAILURE(compare(repopulated, initial, exec));
}
std::vector<Particle> initial_particles() {
    return {{{.25, -.25, .5}, 1, (9ULL << 32) | 17, 0},
            {{2.5, -.25, .5}, 2, (1ULL << 32) | 17, 0},
            {{-.5, -.25, .5}, 3, (5ULL << 32) | 17, 1},
            {{3.75, -.25, .5}, 4, (3ULL << 32) | 17, 1}};
}
TEST(SphGeometry3D, UpdatesOwnGeometryAndRetainPreviousStates) {
    Kokkos::Serial exec;
    detail::ResourceBudget budget;
    const auto initial = initial_particles();
    Fields input(initial);
    const auto first = checked(budgeted_grid(exec, input.get(), 1000, budget, 1));
    auto same_cell = initial;
    same_cell[0].position[0] = real{1.75};
    same_cell[1].mass = 5;
    Fields fields(same_cell);
    const auto next = checked(budgeted_grid(exec, fields.get(), 1000, budget, 1, first.get()));
    // Geometry owns its values; caller reuse cannot change any retained result.
    fields.position(0, 0) = 100;
    fields.mass(1) = 99;
    ASSERT_NO_FATAL_FAILURE(compare(*next, same_cell, exec));
    auto crossing = same_cell;
    std::swap(crossing[0].position, crossing[1].position);
    std::swap(crossing[2].position, crossing[3].position);
    std::reverse(crossing.begin(), crossing.end());
    const auto latest =
        checked(budgeted_grid(exec, Fields(crossing).get(), 1000, budget, 1, next.get()));
    EXPECT_NE(next->cell_begin().data(), latest->cell_begin().data());
    ASSERT_NO_FATAL_FAILURE(compare(*latest, crossing, exec));
    ASSERT_NO_FATAL_FAILURE(compare(*first, initial, exec));
    ASSERT_NO_FATAL_FAILURE(compare(*next, same_cell, exec));
}
TEST(SphGeometry3D, ThreeAxisCrossingAndInputReorderPreserveNeighbors) {
    std::vector<Particle> state;
    for (int i = 0; i < 27; ++i)
        state.push_back({{real(i % 3 - 1) * real{1.25}, real(i / 3 % 3 - 1) * real{1.25},
                          real(i / 9 - 1) * real{1.25}},
                         real(1 + i % 5),
                         (std::uint64_t(i) << 32) | 7,
                         static_cast<std::uint8_t>(i % 4 == 0)});
    Kokkos::Serial exec;
    detail::ResourceBudget budget;
    const auto first = checked(budgeted_grid(exec, Fields(state).get(), 64, budget, 1));
    auto crossing = state;
    std::swap(crossing.front().position, crossing.back().position);
    std::reverse(crossing.begin(), crossing.end());
    const auto next =
        checked(budgeted_grid(exec, Fields(crossing).get(), 64, budget, 1, first.get()));
    ASSERT_NO_FATAL_FAILURE(compare(*next, crossing, exec));
    ASSERT_NO_FATAL_FAILURE(compare(*first, state, exec));
    std::reverse(crossing.begin(), crossing.end());
    const auto reordered =
        checked(budgeted_grid(exec, Fields(crossing).get(), 64, budget, 1, next.get()));
    ASSERT_NO_FATAL_FAILURE(compare(*reordered, crossing, exec));
}
}  // namespace
