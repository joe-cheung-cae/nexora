#include "AdamiWallPressure3D.hpp"

namespace nexora::sph {
namespace {
Kokkos::Array<real, 3> components(const std::array<real, 3>& v) {
    return {v[0], v[1], v[2]};
}
}  // namespace

real wall_pressure(const NeighborView3D& grid, LocalIndex wall,
                   const NeighborView3D::Indices& row_of_slot, const Values::const_type& density,
                   const Values::const_type& pressure, const std::array<real, 3>& wall_acceleration,
                   const std::array<real, 3>& gravity) {
    return wall_pressure(grid.device(), wall, row_of_slot, density, pressure,
                         components(wall_acceleration), components(gravity));
}

std::optional<real> wall_coefficient(const NeighborView3D& grid, LocalIndex wall,
                                     const NeighborView3D::Indices& row_of_slot,
                                     const Values::const_type& density,
                                     const Values::const_type& pressure,
                                     const std::array<real, 3>& wall_acceleration,
                                     const std::array<real, 3>& gravity, const TaitEos& eos) {
    real coefficient{};
    if (!try_wall_coefficient(grid.device(), wall, row_of_slot, density, pressure,
                              components(wall_acceleration), components(gravity), eos, coefficient))
        return std::nullopt;
    return coefficient;
}

}  // namespace nexora::sph
