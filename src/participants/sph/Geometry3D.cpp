#include "Geometry3D.hpp"

namespace nexora::sph {

template <class ExecSpace>
Status establish_owned_rows(
    const ExecSpace& exec, BasicGeometry3D<typename ExecSpace::memory_space>& geometry,
    const Kokkos::View<const LocalIndex*, typename ExecSpace::memory_space>& owned_slots,
    const Kokkos::View<const LocalIndex*, typename ExecSpace::memory_space>& sorted_to_input,
    const std::function<Result<Geometry3D::Ticket>(std::size_t)>& reserve) {
    const auto n = owned_slots.extent(0);
    auto ticket = reserve(n * sizeof(LocalIndex));
    if (!ticket.ok())
        return ticket.status();
    Kokkos::View<LocalIndex*, typename ExecSpace::memory_space> rows(
        Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, "sph.geometry.owned_row_to_input"),
        n);
    using Policy = Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::size_t>>;
    Kokkos::parallel_for(
        "sph.geometry.map_owned_rows", Policy(exec, 0, n),
        KOKKOS_LAMBDA(std::size_t row) { rows(row) = sorted_to_input(owned_slots(row)); });
    exec.fence("sph.geometry.owned_rows_ready");
    // Publish the reservation and immutable map only after every composed entry is ready.
    geometry.row_storage = std::move(ticket).value();
    geometry.owned_row_to_input = rows;
    return {};
}

template Status establish_owned_rows(const Kokkos::DefaultHostExecutionSpace&,
                                     BasicGeometry3D<Kokkos::HostSpace>&,
                                     const Kokkos::View<const LocalIndex*, Kokkos::HostSpace>&,
                                     const Kokkos::View<const LocalIndex*, Kokkos::HostSpace>&,
                                     const std::function<Result<Geometry3D::Ticket>(std::size_t)>&);

#ifdef KOKKOS_ENABLE_OPENMP
template Status establish_owned_rows(const Kokkos::Serial&, BasicGeometry3D<Kokkos::HostSpace>&,
                                     const Kokkos::View<const LocalIndex*, Kokkos::HostSpace>&,
                                     const Kokkos::View<const LocalIndex*, Kokkos::HostSpace>&,
                                     const std::function<Result<Geometry3D::Ticket>(std::size_t)>&);
#endif
#ifdef KOKKOS_ENABLE_CUDA
template Status establish_owned_rows(const Kokkos::Cuda&, BasicGeometry3D<Kokkos::CudaSpace>&,
                                     const Kokkos::View<const LocalIndex*, Kokkos::CudaSpace>&,
                                     const Kokkos::View<const LocalIndex*, Kokkos::CudaSpace>&,
                                     const std::function<Result<Geometry3D::Ticket>(std::size_t)>&);
#endif

}  // namespace nexora::sph
