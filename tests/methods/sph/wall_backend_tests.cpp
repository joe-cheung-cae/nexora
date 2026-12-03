#include <gtest/gtest.h>

#include <limits>
#include <methods/sph/Continuity3D.hpp>
#include <methods/sph/PrescribedMovingWall3D.hpp>
#include <numbers>

#include "cell_grid_oracle.hpp"

namespace {
using namespace nexora;
using namespace sph_test;

template <class Exec, class View>
auto host_copy(const Exec& exec, const View& input) {
    auto host = Kokkos::create_mirror(Kokkos::WithoutInitializing, input);
    Kokkos::deep_copy(exec, host, input);
    exec.fence("wall_backend.host_copy_ready");
    return host;
}

template <class Exec, class View>
auto input_copy(const Exec& exec, const View& input) {
    using Output = Kokkos::View<typename View::data_type, typename View::array_layout,
                                typename Exec::memory_space>;
    Output output(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "wall_backend.input"),
                  input.extent(0));
    Kokkos::deep_copy(exec, output, input);
    return output;
}

// Every fluid row shares both contributing slots. The other wall group has invalid
// velocity and acceleration, but only coincident, cutoff and detached sources.
template <class ExecutionSpace>
void shared_wall_slots(bool contributing) {
    const ExecutionSpace exec;
    using Space = typename ExecutionSpace::memory_space;
    ::testing::Test::RecordProperty("execution_space", exec.name());
    ::testing::Test::RecordProperty("execution_concurrency", exec.concurrency());
    constexpr std::size_t count = 96;
    constexpr real h = .5;
    std::vector<Particle> input;
    for (std::size_t row = 0; row < count; ++row) input.push_back({{0, 0, 0}, 1, 100 + row, 0});
    if (contributing) {
        input.push_back({{real{.5} * h, 0, 0}, 2, 10, 1});
        input.push_back({{real{-.75} * h, 0, 0}, 3, 20, 1});
    }
    input.push_back({{0, 0, 0}, 4, 30, 1});
    input.push_back({{2 * h, 0, 0}, 5, 40, 1});
    input.push_back({{6 * h, 0, 0}, 6, 50, 1});
    // Give the grid an input order unrelated to the stable ID order.
    std::reverse(input.begin(), input.end());
    const Fields fields(input);
    const auto grid = checked(sph::BasicCellGrid<Space>::build(
        exec,
        {input_copy(exec, fields.position), input_copy(exec, fields.mass),
         input_copy(exec, fields.ids), input_copy(exec, fields.ghost)},
        256, {}, h));
    const auto& query = grid.neighbors();
    const auto device_sources = grid.fields();
    const sph::ParticleFields3D sources{
        host_copy(exec, device_sources.position), host_copy(exec, device_sources.mass),
        host_copy(exec, device_sources.ids), host_copy(exec, device_sources.ghost)};
    const auto owned_slots = host_copy(exec, grid.owned_slots());
    const auto n = input.size();
    typename sph::BasicNeighborView3D<Space>::Indices::non_const_type row_of_slot(
        "wall_backend.rows", n);
    sph::BasicVelocity3D<Space> velocity("wall_backend.fluid_velocity", count);
    sph::BasicValues<Space> density("wall_backend.density", count),
        pressure("wall_backend.pressure", count);
    sph::BasicDensityRate3D<Space> rate("wall_backend.rate", count);
    sph::BasicAcceleration3D<Space> acceleration("wall_backend.acceleration", count);
    sph::Velocity3D sampled_velocity("wall_backend.wall_velocity", n);
    sph::BasicStageVelocityReady3D<Space> needed("wall_backend.needed", n);
    Array<unsigned> velocity_calls("wall_backend.velocity_calls", n);
    Array<unsigned> acceleration_calls("wall_backend.acceleration_calls", n);
    auto host_rows = Kokkos::create_mirror(Kokkos::WithoutInitializing, row_of_slot);
    auto host_velocity = Kokkos::create_mirror(velocity);
    auto host_density = Kokkos::create_mirror(Kokkos::WithoutInitializing, density);
    for (std::size_t row = 0; row < count; ++row) {
        const auto slot = owned_slots(row);
        const auto id = sources.ids(slot);
        host_rows(slot) = static_cast<LocalIndex>(row);
        host_velocity(row, 0) = real(id % 7) * real{.125};
        host_density(row) = real{1.125} + real(id % 3) * real{.125};
    }
    Kokkos::deep_copy(exec, row_of_slot, host_rows);
    Kokkos::deep_copy(exec, velocity, host_velocity);
    Kokkos::deep_copy(exec, density, host_density);
    // The closed geometric cutoff must remain a neighbor despite its zero physical gradient.
    const auto traversal = query.device();
    std::size_t cutoff_edges{}, invalid_cutoff{};
    Kokkos::parallel_reduce(
        "wall_backend.cutoff_edges", Kokkos::RangePolicy<ExecutionSpace>(exec, 0, count),
        KOKKOS_LAMBDA(std::size_t row, std::size_t & edges, std::size_t & errors) {
            traversal.for_each_neighbor(row, [&](LocalIndex slot, real d2) {
                if (device_sources.ids(slot) == 40) {
                    ++edges;
                    errors += d2 != real{4} * h * h;
                }
            });
        },
        Kokkos::Sum<std::size_t>(cutoff_edges), Kokkos::Sum<std::size_t>(invalid_cutoff));
    ASSERT_EQ(cutoff_edges, count);
    ASSERT_EQ(invalid_cutoff, 0u);

    sph::SphBoundary::RigidWallMotion3D active_motion{}, dry_motion{};
    active_motion.velocity = {.25, .5, -.125};
    const real bad = std::numeric_limits<real>::infinity();
    dry_motion.velocity = {bad, bad, bad};
    sph::SphBoundary::SampledWallMotion3D active(active_motion,
                                                 sph::SphBoundary::WallMotionUse3D::full);
    sph::SphBoundary::SampledWallMotion3D dry(dry_motion, sph::SphBoundary::WallMotionUse3D::full);
    const sph::WriteWallVelocity3D write_velocity = [&](LocalIndex slot) {
        ++velocity_calls(slot);
        auto& sample = sources.ids(slot) < 30 ? active : dry;
        const auto value = sample.velocity({sources.position(slot, 0), 0, 0});
        if (!value)
            return false;
        for (int axis = 0; axis < 3; ++axis) sampled_velocity(slot, axis) = (*value)[axis];
        return true;
    };
    const sph::TaitEos eos({1, 2, 1});
    constexpr std::array<real, 3> wall_acceleration{.25, -.125, .5};
    constexpr std::array<real, 3> gravity{-.5, .25, -.125};
    const sph::WallAccelerationAt3D read_acceleration = [&](LocalIndex slot) {
        Kokkos::atomic_add(&acceleration_calls(slot), 1u);
        return sources.ids(slot) < 30 ? wall_acceleration : std::array<real, 3>{bad, bad, bad};
    };
    // Repeated shared-slot marking catches lost flags and repeated per-row preparation.
    for (int repeat = 0; repeat < 12; ++repeat) {
        Kokkos::deep_copy(exec, sampled_velocity, real{77});
        Kokkos::deep_copy(exec, velocity_calls, 0u);
        Kokkos::deep_copy(exec, acceleration_calls, 0u);
        ASSERT_TRUE(sph::evaluate_density_rate_3d(exec, query, velocity, row_of_slot, rate,
                                                  sampled_velocity, needed, write_velocity)
                        .ok());
        ASSERT_TRUE(sph::evaluate_step_pressure_3d(exec, query, eos, density, pressure,
                                                   acceleration, read_acceleration, gravity, true)
                        .ok());
        const auto host_rate = host_copy(exec, rate);
        const auto host_pressure = host_copy(exec, pressure);
        const auto host_acceleration = host_copy(exec, acceleration);
        const auto host_needed = host_copy(exec, needed);
        for (std::size_t slot = 0; slot < n; ++slot) {
            const bool contributes = sources.ghost(slot) && sources.ids(slot) < 30;
            EXPECT_EQ(velocity_calls(slot), contributes ? 1u : 0u);
            EXPECT_EQ(acceleration_calls(slot), contributes ? 1u : 0u);
            EXPECT_EQ(host_needed(slot), contributes ? 1u : 0u);
            EXPECT_EQ(sampled_velocity(slot, 0), contributes ? real{.25} : real{77});
        }
        // Independent all-pairs formulas: gamma=1 gives p=4*(rho-1), and all fluid
        // positions coincide, so their mutual pressure and continuity terms vanish.
        const long double pi = std::numbers::pi_v<long double>;
        const long double inverse_h5 = 1 / std::pow(static_cast<long double>(h), 5);
        for (std::size_t row = 0; row < count; ++row) {
            const long double rho = host_density(row);
            const long double p = 4 * (rho - 1);
            long double expected_rate{}, expected_acceleration{};
            for (const auto& wall : input) {
                if (!wall.ghost || wall.id >= 30)
                    continue;
                const long double dx = wall.position[0];
                const long double q = std::abs(dx) / h;
                const long double gradient = (3 - 2.25L * q) / pi;
                long double wall_pressure{};
                for (std::size_t other = 0; other < count; ++other) {
                    const long double other_rho = host_density(other);
                    wall_pressure +=
                        4 * (other_rho - 1) + other_rho * (gravity[0] - wall_acceleration[0]) * dx;
                }
                wall_pressure /= count;
                const long double wall_rho = 1 + wall_pressure / 4;
                expected_acceleration -= wall.mass *
                                         (p / (rho * rho) + wall_pressure / (wall_rho * wall_rho)) *
                                         gradient * inverse_h5 * dx;
                expected_rate +=
                    wall.mass * (host_velocity(row, 0) - .25L) * dx * gradient * inverse_h5;
            }
            const long double tolerance = 128 * (count + 1) * std::numeric_limits<real>::epsilon();
            EXPECT_NEAR(host_pressure(row), p, tolerance * std::max(1.L, std::abs(p)));
            EXPECT_NEAR(host_rate(row), expected_rate,
                        tolerance * std::max(1.L, std::abs(expected_rate)));
            EXPECT_NEAR(host_acceleration(row, 0), expected_acceleration,
                        tolerance * std::max(1.L, std::abs(expected_acceleration)));
            EXPECT_EQ(host_acceleration(row, 1), 0);
            EXPECT_EQ(host_acceleration(row, 2), 0);
        }
    }
    if (contributing) {
        const sph::WriteWallVelocity3D failed_velocity = [](LocalIndex) { return false; };
        EXPECT_EQ(sph::evaluate_density_rate_3d(exec, query, velocity, row_of_slot, rate,
                                                sampled_velocity, needed, failed_velocity)
                      .code(),
                  StatusCode::numerical_failure);
        const sph::WallAccelerationAt3D failed_acceleration = [&](LocalIndex) {
            return std::array<real, 3>{bad, bad, bad};
        };
        EXPECT_EQ(sph::evaluate_step_pressure_3d(exec, query, eos, density, pressure, acceleration,
                                                 failed_acceleration, gravity, true)
                      .code(),
                  StatusCode::numerical_failure);
        const sph::WallAccelerationAt3D allocation_failure = [](LocalIndex) -> std::array<real, 3> {
            throw CallbackAllocationFailure("wall staging callback");
        };
        EXPECT_EQ(sph::evaluate_step_pressure_3d(exec, query, eos, density, pressure, acceleration,
                                                 allocation_failure, gravity, true)
                      .code(),
                  StatusCode::resource_exhausted);
        // A failed preparation leaves no cache to poison a fresh evaluation.
        ASSERT_TRUE(sph::evaluate_step_pressure_3d(exec, query, eos, density, pressure,
                                                   acceleration, read_acceleration, gravity, true)
                        .ok());
    }
}

TEST(SphWallBackend, SerialSharedSlotsAndGroupCache) {
    shared_wall_slots<Kokkos::Serial>(true);
}
TEST(SphWallBackend, SerialNoContributingGroup) {
    shared_wall_slots<Kokkos::Serial>(false);
}
#ifdef KOKKOS_ENABLE_OPENMP
TEST(SphWallBackend, OpenMPSharedSlotsAndGroupCache) {
    shared_wall_slots<Kokkos::OpenMP>(true);
}
TEST(SphWallBackend, OpenMPNoContributingGroup) {
    shared_wall_slots<Kokkos::OpenMP>(false);
}
#endif
#ifdef KOKKOS_ENABLE_CUDA
TEST(SphWallBackend, CudaSharedSlotsAndGroupCache) {
    shared_wall_slots<Kokkos::Cuda>(true);
}
TEST(SphWallBackend, CudaNoContributingGroup) {
    shared_wall_slots<Kokkos::Cuda>(false);
}
#endif
}  // namespace
