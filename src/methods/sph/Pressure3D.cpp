#include "Pressure3D.hpp"

#include <array>
#include <functional>
#include <optional>
#include <solver/SolverErrors.hpp>

#include "AdamiWallPressure3D.hpp"

namespace nexora::sph {
namespace {

/// Sized Serial range for owned rows and source slots.
using Policy = Kokkos::RangePolicy<Kokkos::Serial, Kokkos::IndexType<std::size_t>>;

/// Test whether two nonempty view storage spans intersect, including strided padding.
template <class A, class B>
bool overlaps(const A& a, const B& b) {
    if (!a.data() || !b.data() || !a.span() || !b.span())
        return false;
    const auto before = std::less<const void*>{};
    return before(a.data(), b.data() + b.span()) && before(b.data(), a.data() + a.span());
}

/// Store a finite Tait pressure and its force coefficient. Force accumulation checks the outcome
/// of coefficient arithmetic when the source participates in a pair.
bool prepare_source(const TaitEos& eos, real rho, real& pressure, real& coefficient) {
    const real value = eos.pressure(rho);
    if (!Kokkos::isfinite(value))
        return false;
    pressure = value;
    coefficient = pressure / (rho * rho);
    return true;
}

/// Recover a contributing ghost's Tait coefficient from a local M4 mass summation.
std::optional<real> ghost_source_coefficient(const NeighborView3D& grid, LocalIndex slot,
                                             const TaitEos& eos) {
    const real density = density_at_slot_3d(grid, slot);
    real pressure{};
    real coefficient{};
    if (!(density > 0 && Kokkos::isfinite(density)) ||
        !prepare_source(eos, density, pressure, coefficient))
        return std::nullopt;
    return coefficient;
}

/// Accumulate the symmetric pair force with displacement from center to neighbor.
/// Invoke `prepare` only for a pair with nonzero separation inside the M4 support.
template <class Prepare>
std::array<real, 3> acceleration_at_row(
    const NeighborView3D& grid, std::size_t row,
    const Kokkos::View<const real*, Kokkos::HostSpace>& force_coefficient, real inverse_h5,
    const Prepare& prepare) {
    const auto i = grid.owned_slots()(row);
    const auto& mass = grid.fields().mass;
    const real h = grid.smoothing_length();
    std::array<real, 3> a{};
    grid.for_each_neighbor_with_displacement(
        row, [&](LocalIndex j, real d2, real dx, real dy, real dz) {
            const real q = Kokkos::sqrt(d2) / h;
            if (q == 0 || q >= 2 || !prepare(j))
                return;
            const real gradient = m4_negative_radial_derivative_over_q_inside_support_3d(q);
            const real pair =
                (force_coefficient(i) + force_coefficient(j)) * (gradient * inverse_h5) * mass(j);
            a[0] -= pair * dx;
            a[1] -= pair * dy;
            a[2] -= pair * dz;
        });
    return a;
}

/// First evaluate all owned pressures so Adami reconstruction can read a complete fluid stencil.
/// Standalone callers can alias wall input with acceleration output and require a separate ghost
/// pass. The participant supplies independent wall motion and can cache samples in the force loop.
template <bool from_step, bool check_density = !from_step, class WallAcceleration>
Status evaluate(const Kokkos::Serial& exec, const NeighborView3D& grid, const TaitEos& eos,
                const Values::const_type& density, const Values& pressure,
                const Acceleration3D& acceleration, const WallAcceleration& wall_acceleration,
                const std::array<real, 3>* gravity) {
    const auto& rows = grid.owned_slots();
    const auto count = rows.extent(0);
    if constexpr (!from_step) {
        if (auto s = eos.validate(); !s.ok())
            return s;
        if (density.extent(0) != count || pressure.extent(0) != count ||
            acceleration.extent(0) != count ||
            (count && (!density.data() || !pressure.data() || !acceleration.data())) ||
            overlaps(density, pressure) || overlaps(density, acceleration) ||
            overlaps(pressure, acceleration))
            return {StatusCode::invalid_argument,
                    "WCSPH requires three disjoint fields over the owned rows"};
    }
    if (!count)
        return {};
    const auto n = grid.fields().ids.extent(0);
    const auto& ghost = grid.fields().ghost;
    const real h = grid.smoothing_length();
    const real inverse_h5 = 1 / (h * h * h * h * h);
    try {
        Kokkos::View<real*, Kokkos::HostSpace> coefficient(
            Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                               "sph.pressure_over_density_squared"),
            n);
        Kokkos::View<std::uint8_t*, Kokkos::HostSpace> needed;
        Kokkos::View<LocalIndex*, Kokkos::HostSpace> fluid_row;
        const Policy owned(exec, 0, count);
        // Grid construction admits only counts representable by LocalIndex. The
        // count itself is distinct from every slot and every owned row, even at capacity.
        const auto missing = static_cast<LocalIndex>(n);
        if (n != count) {
            if (gravity)
                fluid_row = decltype(fluid_row)(
                    Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.wall.fluid_row"), n);
            if constexpr (from_step) {
                Kokkos::deep_copy(exec, fluid_row, missing);
            } else {
                // Standalone wall acceleration can alias the acceleration output.
                // Finish reading all contributing wall inputs before force writes.
                needed = decltype(needed)(Kokkos::view_alloc(exec, "sph.pressure.needed_ghost"), n);
                Kokkos::parallel_for("sph.pressure.mark_ghosts", owned, [&](std::size_t row) {
                    const auto i = rows(row);
                    if (gravity)
                        fluid_row(i) = static_cast<LocalIndex>(row);
                    grid.for_each_neighbor(row, [&](LocalIndex j, real d2) {
                        if (ghost(j)) {
                            const real q = Kokkos::sqrt(d2) / h;
                            if (q > 0 && q < 2)
                                needed(j) = 1;
                        }
                    });
                });
            }
        }
        std::size_t invalid{};
        Kokkos::parallel_reduce(
            "sph.pressure.owned_eos", owned,
            [&](std::size_t row, std::size_t& errors) {
                const auto rho = density(row);
                if constexpr (check_density) {
                    if (!(rho > 0)) {
                        ++errors;
                        return;
                    }
                }
                const auto slot = rows(row);
                if constexpr (from_step) {
                    if (n != count)
                        fluid_row(slot) = static_cast<LocalIndex>(row);
                }
                if (!prepare_source(eos, rho, pressure(row), coefficient(slot)))
                    ++errors;
            },
            invalid);
        if (invalid)
            return {StatusCode::numerical_failure,
                    "invalid owned WCSPH density or pressure exceeds real range"};
        if (!from_step && n != count) {
            const NeighborView3D::Indices row_of_slot = fluid_row;
            const Values::const_type owned_pressure = pressure;
            Kokkos::parallel_reduce(
                "sph.pressure.ghost_eos", Policy(exec, 0, n),
                [&](std::size_t slot, std::size_t& errors) {
                    if (!needed(slot))
                        return;
                    const auto j = static_cast<LocalIndex>(slot);
                    const auto source =
                        gravity ? wall_coefficient(grid, j, row_of_slot, density, owned_pressure,
                                                   wall_acceleration(j), *gravity, eos)
                                : ghost_source_coefficient(grid, j, eos);
                    if (source)
                        coefficient(j) = *source;
                    else
                        ++errors;
                },
                invalid);
            if (invalid)
                return {StatusCode::numerical_failure,
                        gravity ? "invalid Adami wall pressure or inverse Tait density"
                                : "invalid reconstructed ghost WCSPH density or pressure "
                                  "exceeds real range"};
        }
        const decltype(coefficient)::const_type force_coefficient = coefficient;
        const auto evaluate_forces = [&](const auto& prepare) {
            Kokkos::parallel_reduce(
                "sph.pressure.acceleration", owned,
                [&](std::size_t row, std::size_t& errors) {
                    const auto a =
                        acceleration_at_row(grid, row, force_coefficient, inverse_h5, prepare);
                    for (int axis = 0; axis < 3; ++axis) {
                        if (Kokkos::isfinite(a[axis]))
                            acceleration(row, axis) = a[axis];
                        else
                            ++errors;
                    }
                },
                invalid);
        };
        if (from_step && n != count) {
            const NeighborView3D::Indices row_of_slot = fluid_row;
            const Values::const_type owned_pressure = pressure;
            bool invalid_wall = false;
            evaluate_forces([&](LocalIndex j) {
                if (fluid_row(j) != missing)
                    return true;
                if (invalid_wall)
                    return false;
                const auto source = wall_coefficient(grid, j, row_of_slot, density, owned_pressure,
                                                     wall_acceleration(j), *gravity, eos);
                if (!source) {
                    invalid_wall = true;
                    return false;
                }
                coefficient(j) = *source;
                // Only owned entries serve as row indices in Adami reconstruction.
                // For a wall, any nonsentinel value marks its coefficient ready
                // for subsequent neighbors in this Serial force evaluation.
                fluid_row(j) = 0;
                return true;
            });
            if (invalid_wall)
                return {StatusCode::numerical_failure,
                        "invalid Adami wall pressure or inverse Tait density"};
        } else {
            evaluate_forces([](LocalIndex) { return true; });
        }
        if (invalid)
            return {StatusCode::numerical_failure,
                    "WCSPH pressure acceleration exceeds real range"};
        return {};
    }
    NEXORA_SOLVER_CATCH("cannot allocate WCSPH pressure scratch",
                        "cannot evaluate WCSPH pressure acceleration")
}
}  // namespace

std::size_t step_pressure_workspace_bytes_per_source(bool has_walls) {
    return sizeof(real) + (has_walls ? sizeof(LocalIndex) : 0);
}

Status evaluate_pressure_3d(const Kokkos::Serial& exec, const NeighborView3D& grid,
                            const TaitEos& eos, const Values::const_type& density,
                            const Values& pressure, const Acceleration3D& acceleration) {
    return evaluate<false>(
        exec, grid, eos, density, pressure, acceleration,
        [](LocalIndex) { return std::array<real, 3>{}; }, nullptr);
}

Status evaluate_pressure_3d(const Kokkos::Serial& exec, const NeighborView3D& grid,
                            const TaitEos& eos, const Values::const_type& density,
                            const Values& pressure, const Acceleration3D& acceleration,
                            const WallAcceleration3D::const_type& wall_acceleration,
                            const std::array<real, 3>& gravity) {
    const auto rows = grid.owned_slots().extent(0), n = grid.fields().ids.extent(0);
    if (rows && n != rows && (wall_acceleration.extent(0) != n || !wall_acceleration.data()))
        return {StatusCode::invalid_argument, "Adami wall acceleration must follow source slots"};
    if (overlaps(pressure, wall_acceleration))
        return {StatusCode::invalid_argument, "Adami wall acceleration overlaps owned pressure"};
    const auto at_slot = [&](LocalIndex j) {
        return std::array{wall_acceleration(j, 0), wall_acceleration(j, 1),
                          wall_acceleration(j, 2)};
    };
    return evaluate<false>(exec, grid, eos, density, pressure, acceleration, at_slot, &gravity);
}

Status evaluate_step_pressure_3d(const Kokkos::Serial& exec, const NeighborView3D& grid,
                                 const TaitEos& eos, const Values::const_type& density,
                                 const Values& pressure, const Acceleration3D& acceleration,
                                 const WallAccelerationAt3D& wall_acceleration,
                                 const std::array<real, 3>& gravity, bool initial_density) {
    if (initial_density)
        return evaluate<true, true>(exec, grid, eos, density, pressure, acceleration,
                                    wall_acceleration, &gravity);
    return evaluate<true>(exec, grid, eos, density, pressure, acceleration, wall_acceleration,
                          &gravity);
}

}  // namespace nexora::sph
