#include "Pressure3D.hpp"

#include <array>
#include <functional>
#include <solver/SolverErrors.hpp>
#include <type_traits>

#include "AdamiWallPressure3D.hpp"

namespace nexora::sph {
namespace {

/// Sized CPU range for owned rows and source slots.
template <class ExecutionSpace>
using Policy = Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>;

/// Test whether two nonempty view storage spans intersect, including strided padding.
template <class A, class B>
bool overlaps(const A& a, const B& b) {
    if (!a.data() || !b.data() || !a.span() || !b.span())
        return false;
    const auto before = std::less<const void*>{};
    return before(a.data(), b.data() + b.span()) && before(b.data(), a.data() + a.span());
}

/// Store a finite Tait pressure and its force coefficient.
KOKKOS_INLINE_FUNCTION bool prepare_source(const TaitEos& eos, real rho, real& pressure,
                                           real& coefficient) {
    const real value = eos.pressure(rho);
    if (!Kokkos::isfinite(value))
        return false;
    pressure = value;
    coefficient = pressure / (rho * rho);
    return true;
}

/// Prepare all sources before independent owned rows read their force coefficients.
template <bool from_step, bool check_density = !from_step, class ExecutionSpace>
Status evaluate(
    const ExecutionSpace& exec,
    const BasicNeighborView3D<typename ExecutionSpace::memory_space>& grid, const TaitEos& eos,
    const typename BasicValues<typename ExecutionSpace::memory_space>::const_type& density,
    const BasicValues<typename ExecutionSpace::memory_space>& pressure,
    const BasicAcceleration3D<typename ExecutionSpace::memory_space>& acceleration,
    const WallAccelerationAt3D& wall_acceleration, const std::array<real, 3>* gravity) {
    using Space = typename ExecutionSpace::memory_space;
    const auto query = grid.device();
    const auto rows = query.owned_slots();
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
    const auto n = query.fields().ids.extent(0);
    const auto fields = query.fields();
    const real h = query.smoothing_length();
    const real inverse_h5 = 1 / (h * h * h * h * h);
    const bool adami = gravity != nullptr;
    const Kokkos::Array<real, 3> body =
        adami ? Kokkos::Array<real, 3>{(*gravity)[0], (*gravity)[1], (*gravity)[2]}
              : Kokkos::Array<real, 3>{};
    try {
        BasicValues<Space> coefficient(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                                                          "sph.pressure_over_density_squared"),
                                       n);
        Kokkos::View<std::uint8_t*, Space> needed;
        Kokkos::View<LocalIndex*, Space> fluid_row;
        BasicAcceleration3D<Space> wall_samples;
        const Policy<ExecutionSpace> owned(exec, 0, count);
        if (n != count) {
            if (adami)
                fluid_row = decltype(fluid_row)(
                    Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.wall.fluid_row"), n);
            needed = decltype(needed)(Kokkos::view_alloc(exec, "sph.pressure.needed_ghost"), n);
            Kokkos::parallel_for(
                "sph.pressure.mark_ghosts", owned, KOKKOS_LAMBDA(std::size_t row) {
                    query.for_each_neighbor(row, [&](LocalIndex j, real d2) {
                        const real q = Kokkos::sqrt(d2) / h;
                        if (fields.ghost(j) && q > 0 && q < 2)
                            Kokkos::atomic_exchange(&needed(j), std::uint8_t{1});
                    });
                });
        }
        std::size_t invalid{};
        Kokkos::parallel_reduce(
            "sph.pressure.owned_eos", owned,
            KOKKOS_LAMBDA(std::size_t row, std::size_t & errors) {
                const auto rho = density(row);
                if constexpr (check_density) {
                    if (!(rho > 0)) {
                        ++errors;
                        return;
                    }
                }
                const auto slot = rows(row);
                if (adami && n != count)
                    fluid_row(slot) = static_cast<LocalIndex>(row);
                if (!prepare_source(eos, rho, pressure(row), coefficient(slot)))
                    ++errors;
            },
            invalid);
        if (invalid)
            return {StatusCode::numerical_failure,
                    "invalid owned WCSPH density or pressure exceeds real range"};
        if (n != count) {
            if (adami) {
                auto host_needed = Kokkos::create_mirror_view(Kokkos::WithoutInitializing,
                                                              Kokkos::HostSpace{}, needed);
                Kokkos::deep_copy(exec, host_needed, needed);
                exec.fence("sph.pressure.wall_sampling_ready");
                WallAcceleration3D host_samples(
                    Kokkos::view_alloc(Kokkos::WithoutInitializing,
                                       "sph.pressure.host_wall_acceleration"),
                    n);
                for (std::size_t slot = 0; slot < n; ++slot) {
                    if (!host_needed(slot))
                        continue;
                    const auto sampled = wall_acceleration(static_cast<LocalIndex>(slot));
                    for (int axis = 0; axis < 3; ++axis) host_samples(slot, axis) = sampled[axis];
                }
                if constexpr (std::is_same_v<Space, Kokkos::HostSpace>) {
                    wall_samples = host_samples;
                } else {
                    wall_samples = BasicAcceleration3D<Space>(
                        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                                           "sph.pressure.uploaded_wall_acceleration"),
                        n);
                    Kokkos::deep_copy(exec, wall_samples, host_samples);
                    // Keep the host staging allocation alive until its upload completes.
                    exec.fence("sph.pressure.wall_acceleration_uploaded");
                }
            }
            Kokkos::parallel_reduce(
                "sph.pressure.ghost_eos", Policy<ExecutionSpace>(exec, 0, n),
                KOKKOS_LAMBDA(std::size_t slot, std::size_t & errors) {
                    if (!needed(slot))
                        return;
                    const auto j = static_cast<LocalIndex>(slot);
                    real value{};
                    bool valid;
                    if (adami) {
                        const Kokkos::Array<real, 3> sampled{wall_samples(j, 0), wall_samples(j, 1),
                                                             wall_samples(j, 2)};
                        valid = try_wall_coefficient(query, j, fluid_row, density, pressure,
                                                     sampled, body, eos, value);
                    } else {
                        const real rho = density_at_slot_3d(query, j);
                        real p{};
                        valid =
                            rho > 0 && Kokkos::isfinite(rho) && prepare_source(eos, rho, p, value);
                    }
                    if (valid)
                        coefficient(j) = value;
                    else
                        ++errors;
                },
                invalid);
            if (invalid)
                return {StatusCode::numerical_failure,
                        adami ? "invalid Adami wall pressure or inverse Tait density"
                              : "invalid reconstructed ghost WCSPH density or pressure exceeds "
                                "real range"};
        }
        Kokkos::parallel_reduce(
            "sph.pressure.acceleration", owned,
            KOKKOS_LAMBDA(std::size_t row, std::size_t & errors) {
                const auto i = rows(row);
                Kokkos::Array<real, 3> a{};
                query.for_each_neighbor_with_displacement(row, [&](LocalIndex j, real d2, real dx,
                                                                   real dy, real dz) {
                    const real q = Kokkos::sqrt(d2) / h;
                    if (q == 0 || q >= 2)
                        return;
                    const real gradient = m4_negative_radial_derivative_over_q_inside_support_3d(q);
                    const real pair = (coefficient(i) + coefficient(j)) * (gradient * inverse_h5) *
                                      fields.mass(j);
                    a[0] -= pair * dx;
                    a[1] -= pair * dy;
                    a[2] -= pair * dz;
                });
                for (int axis = 0; axis < 3; ++axis) {
                    if (Kokkos::isfinite(a[axis]))
                        acceleration(row, axis) = a[axis];
                    else
                        ++errors;
                }
            },
            invalid);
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
    return step_pressure_workspace_bytes_per_source<Kokkos::Serial>(has_walls);
}

template <class ExecutionSpace>
Status evaluate_pressure_3d(
    const ExecutionSpace& exec,
    const BasicNeighborView3D<typename ExecutionSpace::memory_space>& grid, const TaitEos& eos,
    const typename BasicValues<typename ExecutionSpace::memory_space>::const_type& density,
    const BasicValues<typename ExecutionSpace::memory_space>& pressure,
    const BasicAcceleration3D<typename ExecutionSpace::memory_space>& acceleration) {
    return evaluate<false>(
        exec, grid, eos, density, pressure, acceleration,
        [](LocalIndex) { return std::array<real, 3>{}; }, nullptr);
}

template <class ExecutionSpace>
Status evaluate_pressure_3d(
    const ExecutionSpace& exec,
    const BasicNeighborView3D<typename ExecutionSpace::memory_space>& grid, const TaitEos& eos,
    const typename BasicValues<typename ExecutionSpace::memory_space>::const_type& density,
    const BasicValues<typename ExecutionSpace::memory_space>& pressure,
    const BasicAcceleration3D<typename ExecutionSpace::memory_space>& acceleration,
    const WallAcceleration3D::const_type& wall_acceleration, const std::array<real, 3>& gravity) {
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

template <class ExecutionSpace>
Status evaluate_step_pressure_3d(
    const ExecutionSpace& exec,
    const BasicNeighborView3D<typename ExecutionSpace::memory_space>& grid, const TaitEos& eos,
    const typename BasicValues<typename ExecutionSpace::memory_space>::const_type& density,
    const BasicValues<typename ExecutionSpace::memory_space>& pressure,
    const BasicAcceleration3D<typename ExecutionSpace::memory_space>& acceleration,
    const WallAccelerationAt3D& wall_acceleration, const std::array<real, 3>& gravity,
    bool initial_density) {
    if (initial_density)
        return evaluate<true, true>(exec, grid, eos, density, pressure, acceleration,
                                    wall_acceleration, &gravity);
    return evaluate<true>(exec, grid, eos, density, pressure, acceleration, wall_acceleration,
                          &gravity);
}

//! @cond
#define NEXORA_INSTANTIATE_PRESSURE(ExecSpace, Space)                                        \
    template Status evaluate_pressure_3d(                                                    \
        const ExecSpace& exec, const BasicNeighborView3D<Space>& grid, const TaitEos& eos,   \
        const typename BasicValues<Space>::const_type& density,                              \
        const BasicValues<Space>& pressure, const BasicAcceleration3D<Space>& acceleration); \
    template Status evaluate_pressure_3d(                                                    \
        const ExecSpace& exec, const BasicNeighborView3D<Space>& grid, const TaitEos& eos,   \
        const typename BasicValues<Space>::const_type& density,                              \
        const BasicValues<Space>& pressure, const BasicAcceleration3D<Space>& acceleration,  \
        const WallAcceleration3D::const_type& wall_acceleration,                             \
        const std::array<real, 3>& gravity);                                                 \
    template Status evaluate_step_pressure_3d(                                               \
        const ExecSpace& exec, const BasicNeighborView3D<Space>& grid, const TaitEos& eos,   \
        const typename BasicValues<Space>::const_type& density,                              \
        const BasicValues<Space>& pressure, const BasicAcceleration3D<Space>& acceleration,  \
        const WallAccelerationAt3D& wall_acceleration, const std::array<real, 3>& gravity,   \
        bool initial_density);

NEXORA_INSTANTIATE_PRESSURE(Kokkos::Serial, Kokkos::HostSpace)
#ifdef KOKKOS_ENABLE_OPENMP
NEXORA_INSTANTIATE_PRESSURE(Kokkos::OpenMP, Kokkos::HostSpace)
#endif
#ifdef KOKKOS_ENABLE_CUDA
NEXORA_INSTANTIATE_PRESSURE(Kokkos::Cuda, Kokkos::CudaSpace)
#endif
#undef NEXORA_INSTANTIATE_PRESSURE
//! @endcond

}  // namespace nexora::sph
