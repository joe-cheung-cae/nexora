#include "Continuity3D.hpp"

#include <array>
#include <type_traits>

namespace nexora::sph {
namespace {
/// Sized CPU range for the owned-row continuity reduction.
template <class ExecutionSpace>
using Policy = Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>;

/// Gather a Cartesian velocity by value from the specified row of a fluid or wall field.
template <class View>
KOKKOS_INLINE_FUNCTION Kokkos::Array<real, 3> read_components(const View& velocity,
                                                              std::size_t row) {
    return {velocity(row, 0), velocity(row, 1), velocity(row, 2)};
}
}  // namespace

template <class ExecutionSpace>
Status evaluate_density_rate_3d(
    const ExecutionSpace& exec,
    const BasicNeighborView3D<typename ExecutionSpace::memory_space>& grid,
    const typename BasicVelocity3D<typename ExecutionSpace::memory_space>::const_type&
        owned_velocity,
    const typename BasicNeighborView3D<typename ExecutionSpace::memory_space>::Indices&
        slot_to_owned_row,
    const BasicDensityRate3D<typename ExecutionSpace::memory_space>& rate,
    const Velocity3D& wall_velocity,
    const BasicStageVelocityReady3D<typename ExecutionSpace::memory_space>& wall_ready,
    const WriteWallVelocity3D& write_wall) {
    const auto rows = grid.owned_slots().extent(0);
    if (!rows)
        return {};
    const real h = grid.smoothing_length();
    const real inverse_h5 = 1 / (h * h * h * h * h);
    using Space = typename ExecutionSpace::memory_space;
    const auto query = grid.device();
    const auto fields = query.fields();
    BasicVelocity3D<Space> sampled_wall_velocity;
    const bool moving_wall = bool(write_wall);
    if (write_wall) {
        Kokkos::deep_copy(exec, wall_ready, std::uint8_t{0});
        Kokkos::parallel_for(
            "sph.continuity.mark_walls", Policy<ExecutionSpace>(exec, 0, rows),
            KOKKOS_LAMBDA(std::size_t row) {
                query.for_each_neighbor(row, [&](LocalIndex slot, real d2) {
                    const real q = Kokkos::sqrt(d2) / h;
                    if (fields.ghost(slot) && q > 0 && q < 2)
                        Kokkos::atomic_exchange(&wall_ready(slot), std::uint8_t{1});
                });
            });
        // The host sampler can share a translation cache across a wall group.
        // Serialize that preparation; the fluid reduction only reads its completed values.
        auto host_needed = Kokkos::create_mirror_view(Kokkos::WithoutInitializing,
                                                      Kokkos::HostSpace{}, wall_ready);
        Kokkos::deep_copy(exec, host_needed, wall_ready);
        exec.fence("sph.continuity.wall_sampling_ready");
        for (std::size_t slot = 0; slot < wall_ready.extent(0); ++slot)
            if (host_needed(slot) && !write_wall(static_cast<LocalIndex>(slot)))
                return {StatusCode::numerical_failure,
                        "unrepresentable WCSPH moving wall velocity"};
        if constexpr (std::is_same_v<Space, Kokkos::HostSpace>) {
            sampled_wall_velocity = wall_velocity;
        } else {
            sampled_wall_velocity =
                BasicVelocity3D<Space>(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing,
                                                          "sph.continuity.uploaded_velocity"),
                                       wall_velocity.extent(0));
            Kokkos::deep_copy(exec, sampled_wall_velocity, wall_velocity);
        }
    }
    std::size_t invalid{};
    Kokkos::parallel_reduce(
        "sph.continuity.evaluate_density_rate", Policy<ExecutionSpace>(exec, 0, rows),
        KOKKOS_LAMBDA(std::size_t row, std::size_t & errors) {
            const auto center_velocity = read_components(owned_velocity, row);
            real value = 0;
            query.for_each_neighbor_with_displacement(row, [&](LocalIndex slot, real d2, real dx,
                                                               real dy, real dz) {
                const real q = Kokkos::sqrt(d2) / h;
                if (q == 0 || q >= 2)
                    return;
                Kokkos::Array<real, 3> neighbor_velocity{};
                if (!slot_to_owned_row.extent(0))
                    neighbor_velocity = read_components(owned_velocity, slot);
                else if (!fields.ghost(slot))
                    neighbor_velocity = read_components(owned_velocity, slot_to_owned_row(slot));
                else if (moving_wall)
                    neighbor_velocity = read_components(sampled_wall_velocity, slot);
                const Kokkos::Array<real, 3> displacement{dx, dy, dz};
                real dot = 0;
                for (int axis = 0; axis < 3; ++axis)
                    dot += (center_velocity[axis] - neighbor_velocity[axis]) * displacement[axis];
                const real gradient = m4_negative_radial_derivative_over_q_inside_support_3d(q);
                value += (dot * fields.mass(slot)) * gradient * inverse_h5;
            });
            rate(row) = value;
            errors += !Kokkos::isfinite(value);
        },
        invalid);
    if (invalid)
        return {StatusCode::numerical_failure, "WCSPH density rate exceeds real range"};
    return {};
}

//! @cond
#define NEXORA_INSTANTIATE_CONTINUITY(ExecSpace, Space)                         \
    template Status evaluate_density_rate_3d(                                   \
        const ExecSpace& exec, const BasicNeighborView3D<Space>& grid,          \
        const typename BasicVelocity3D<Space>::const_type& owned_velocity,      \
        const typename BasicNeighborView3D<Space>::Indices& slot_to_owned_row,  \
        const BasicDensityRate3D<Space>& rate, const Velocity3D& wall_velocity, \
        const BasicStageVelocityReady3D<Space>& wall_ready,                     \
        const WriteWallVelocity3D& write_wall);

NEXORA_INSTANTIATE_CONTINUITY(Kokkos::Serial, Kokkos::HostSpace)
#ifdef KOKKOS_ENABLE_OPENMP
NEXORA_INSTANTIATE_CONTINUITY(Kokkos::OpenMP, Kokkos::HostSpace)
#endif
#ifdef KOKKOS_ENABLE_CUDA
NEXORA_INSTANTIATE_CONTINUITY(Kokkos::Cuda, Kokkos::CudaSpace)
#endif
#undef NEXORA_INSTANTIATE_CONTINUITY
//! @endcond

}  // namespace nexora::sph
