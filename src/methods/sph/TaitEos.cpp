#include "TaitEos.hpp"

#include <Kokkos_MathematicalFunctions.hpp>
#include <cmath>

namespace nexora::sph {

Status WcsphParameters::validate() const {
    if (!std::isfinite(reference_density) || reference_density <= 0 ||
        !std::isfinite(sound_speed) || sound_speed <= 0 || !std::isfinite(gamma) || gamma <= 0)
        return {StatusCode::invalid_argument,
                "WCSPH reference density, sound speed and gamma must be finite and positive"};
    return {};
}

TaitEos::TaitEos(WcsphParameters parameters)
    : parameters_(parameters),
      bulk_modulus_(parameters.reference_density * parameters.sound_speed * parameters.sound_speed /
                    parameters.gamma) {}

Status TaitEos::validate() const {
    return parameters_.validate();
}

}  // namespace nexora::sph
