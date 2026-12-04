#include "Density3D.hpp"

#include <solver/SolverErrors.hpp>

namespace nexora::sph {
template <class ExecSpace>
Status evaluate_density_3d(const ExecSpace& exec,
                           const BasicNeighborView3D<typename ExecSpace::memory_space>& grid,
                           const BasicValues<typename ExecSpace::memory_space>& density) {
    if (grid.owned_slots().extent(0) != density.extent(0))
        return {StatusCode::invalid_argument, "3D SPH density must have one value per owned row"};
    using Policy = Kokkos::RangePolicy<ExecSpace, Kokkos::IndexType<std::size_t>>;
    try {
        const auto rows = grid.owned_slots();
        const auto traversal = grid.device();
        std::size_t invalid = 0;
        Kokkos::parallel_reduce(
            "sph.grid.density_3d", Policy(exec, 0, rows.extent(0)),
            KOKKOS_LAMBDA(std::size_t row, std::size_t & failures) {
                const real sum = density_at_slot_3d(traversal, rows(row));
                if (Kokkos::isfinite(sum))
                    density(row) = sum;
                else
                    ++failures;
            },
            invalid);
        if (invalid != 0)
            return Status{StatusCode::numerical_failure, "3D SPH density exceeds real range"};
        return {};
    }
    NEXORA_SOLVER_CATCH("cannot allocate 3D SPH density", "cannot evaluate 3D SPH density")
}

template Status evaluate_density_3d(const Kokkos::Serial&, const NeighborView3D&, const Values&);
#ifdef KOKKOS_ENABLE_OPENMP
template Status evaluate_density_3d(const Kokkos::OpenMP&, const NeighborView3D&, const Values&);
#endif
#ifdef KOKKOS_ENABLE_CUDA
template Status evaluate_density_3d(const Kokkos::Cuda&,
                                    const BasicNeighborView3D<Kokkos::CudaSpace>&,
                                    const BasicValues<Kokkos::CudaSpace>&);
#endif

}  // namespace nexora::sph
