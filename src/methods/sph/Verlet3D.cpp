#include "Verlet3D.hpp"

#include <Kokkos_NumericTraits.hpp>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <type_traits>

namespace nexora::sph {
namespace {
/// Sized execution-space range for fluid integration and speed reductions.
template <class ExecutionSpace>
using Policy = Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<std::size_t>>;

/// Admit a finite positive uniform smoothing length.
Status validate_length(real h) {
    if (!std::isfinite(h) || h <= 0)
        return {StatusCode::invalid_argument, "WCSPH smoothing length must be finite and positive"};
    return {};
}

/// Admit an acoustic safety factor in (0, 1].
Status validate_cfl(real cfl) {
    if (!(cfl > 0 && cfl <= 1))
        return {StatusCode::invalid_argument, "WCSPH CFL safety factor must be in (0,1]"};
    return {};
}

/// Detect intersecting nonempty view spans before a standalone drift writes either output.
template <class A, class B>
bool overlaps(const A& a, const B& b) {
    if (!a.span() || !b.span())
        return false;
    const auto before = std::less<const void*>{};
    return before(a.data(), b.data() + b.span()) && before(b.data(), a.data() + a.span());
}

/// Check the shared row extent and require storage only when a row will be accessed.
template <class... Views>
bool valid_fields(std::size_t n, const Views&... views) {
    return ((views.extent(0) == n && (!n || views.data() != nullptr)) && ...);
}

/// Check all Cartesian components before accepting gravity as a constant body acceleration.
Status validate_gravity(const std::array<real, 3>& gravity) {
    for (const real component : gravity)
        if (!std::isfinite(component))
            return {StatusCode::invalid_argument, "WCSPH gravity must be finite"};
    return {};
}

/// Check standalone kick-drift time and gravity before writing any trial component.
Status check_step(real dt, const std::array<real, 3>& gravity) {
    if (!std::isfinite(dt) || dt <= 0)
        return {StatusCode::invalid_argument, "Verlet step must be finite and positive"};
    return validate_gravity(gravity);
}

/// Store each representable half kick and drift on owned slots and reduce component failures.
template <class ExecutionSpace>
Status write_kick_drift(
    const ExecutionSpace& exec,
    const BasicCellGrid<typename ExecutionSpace::memory_space>& accepted,
    const typename BasicVelocity3D<typename ExecutionSpace::memory_space>::const_type& velocity,
    const typename BasicAcceleration3D<typename ExecutionSpace::memory_space>::const_type&
        acceleration,
    real dt, const BasicVelocity3D<typename ExecutionSpace::memory_space>& staged_position,
    const BasicVelocity3D<typename ExecutionSpace::memory_space>& half_velocity,
    const std::array<real, 3>& gravity) {
    const auto& position = accepted.fields().position;
    const auto owned = accepted.owned_slots();
    const Policy<ExecutionSpace> rows(exec, 0, owned.extent(0));
    // Standalone callers receive validated outputs here.
    std::size_t invalid{};
    const Kokkos::Array<real, 3> body{gravity[0], gravity[1], gravity[2]};
    Kokkos::parallel_reduce(
        "sph.verlet.kick_drift", rows,
        KOKKOS_LAMBDA(std::size_t i, std::size_t & errors) {
            const auto slot = owned(i);
            for (int axis = 0; axis < 3; ++axis) {
                const real half = Kokkos::fma(real{.5} * dt, acceleration(i, axis) + body[axis],
                                              velocity(i, axis));
                if (!Kokkos::isfinite(half)) {
                    ++errors;
                    continue;
                }
                const real drifted = Kokkos::fma(dt, half, position(slot, axis));
                half_velocity(slot, axis) = half;
                if (Kokkos::isfinite(drifted))
                    staged_position(slot, axis) = drifted;
                else
                    ++errors;
            }
        },
        invalid);
    if (invalid)
        return {StatusCode::numerical_failure,
                "Verlet half velocity or drifted position exceeds real range"};
    return {};
}

/// Square the three stored real components for the acoustic-limit reduction.
template <class View>
KOKKOS_INLINE_FUNCTION real speed_squared(const View& velocity, std::size_t row) {
    const real x = velocity(row, 0), y = velocity(row, 1), z = velocity(row, 2);
    return x * x + y * y + z * z;
}

/// Translate an owned row between adjacent time layers, taking an empty map as identity.
template <class RowMap>
KOKKOS_INLINE_FUNCTION std::size_t mapped_row(const RowMap& rows, std::size_t row) {
    return rows.extent(0) ? rows(row) : row;
}

/// Scale the AB2 correction `dt^2 * rate_change / (2*previous_dt)` by binary exponents
/// when its coefficient alone would overflow or lose precision through underflow.
KOKKOS_INLINE_FUNCTION real slope_increment(real dt, real previous_dt, real rate_change) {
    if (!Kokkos::isfinite(rate_change))
        return rate_change;
    int dt_exponent, previous_exponent, rate_exponent;
    const real fraction = Kokkos::frexp(dt, &dt_exponent);
    const real previous = Kokkos::frexp(previous_dt, &previous_exponent);
    const real change = Kokkos::frexp(rate_change, &rate_exponent);
    return Kokkos::ldexp(fraction * fraction * change / previous,
                         2 * dt_exponent - previous_exponent + rate_exponent - 1);
}

/// Apply the selected time formula to one real density or Cartesian velocity component.
struct IntegrateQuantity3D {
    /// Same scheme choice for every component and owned row in one step.
    using TimeScheme = central_difference_step::TimeScheme3D;

    /// Precompute only the factors used by the active integration formula.
    explicit IntegrateQuantity3D(central_difference_step::TimeWeights3D time)
        : scheme(time.scheme),
          dt(time.dt),
          previous_dt(time.previous_dt),
          centered_duration(scheme == TimeScheme::centered ? time.dt + time.dt : real{0}),
          slope_weight(scheme == TimeScheme::adams_bashforth
                           ? dt * (real{.5} * (dt / time.previous_dt))
                           : real{0}) {}

    /// Read previous-layer fields lazily so startup needs neither, centered needs only the
    /// previous value, and AB2 needs only the previous rate. A constant body term cancels
    /// out of the AB2 rate difference.
    template <class PreviousValue, class PreviousRate>
    KOKKOS_INLINE_FUNCTION real operator()(real value, real rate,
                                           const PreviousValue& previous_value,
                                           const PreviousRate& previous_rate,
                                           real constant_rate = 0) const {
        const real total_rate = rate + constant_rate;
        if (scheme == TimeScheme::centered) {
            if (Kokkos::isfinite(centered_duration))
                return Kokkos::fma(centered_duration, total_rate, previous_value());
            return Kokkos::fma(dt, total_rate, Kokkos::fma(dt, total_rate, previous_value()));
        }
        const real euler = Kokkos::fma(dt, total_rate, value);
        if (scheme == TimeScheme::adams_bashforth) {
            const real rate_change = rate - previous_rate();
            // A constant derivative needs no extrapolation, even after extreme step growth.
            if (rate_change != 0) {
                if (Kokkos::isfinite(slope_weight) && slope_weight >= Kokkos::norm_min_v<real>)
                    return Kokkos::fma(slope_weight, rate_change, euler);
                return euler + slope_increment(dt, previous_dt, rate_change);
            }
        }
        return euler;
    }

    TimeScheme scheme;       ///< Selected update formula.
    real dt;                 ///< Admitted duration in real precision.
    real previous_dt;        ///< Previous duration used by the AB2 correction.
    real centered_duration;  ///< Twice the equal step, with a two-increment fallback on overflow.
    real slope_weight;       ///< AB2 rate-difference factor, with an exponent-scaled fallback.
};

}  // namespace

Status WcsphVerletParameters::validate() const {
    if (auto status = eos.validate(); !status.ok())
        return status;
    if (auto status = validate_gravity(gravity); !status.ok())
        return status;
    if (auto status = validate_length(smoothing_length); !status.ok())
        return status;
    return validate_cfl(cfl);
}

template <class ExecutionSpace>
Status kick_drift_3d(
    const ExecutionSpace& exec,
    const BasicCellGrid<typename ExecutionSpace::memory_space>& accepted,
    const typename BasicVelocity3D<typename ExecutionSpace::memory_space>::const_type& velocity,
    const typename BasicAcceleration3D<typename ExecutionSpace::memory_space>::const_type&
        acceleration,
    real dt, const BasicVelocity3D<typename ExecutionSpace::memory_space>& staged_position,
    const BasicVelocity3D<typename ExecutionSpace::memory_space>& half_velocity,
    const std::array<real, 3>& gravity) {
    if (auto s = check_step(dt, gravity); !s.ok())
        return s;
    const auto& position = accepted.fields().position;
    const auto n = position.extent(0);
    const auto owned = accepted.owned_slots();
    if (!valid_fields(owned.extent(0), velocity, acceleration) ||
        !valid_fields(n, staged_position, half_velocity) ||
        overlaps(staged_position, half_velocity) || overlaps(staged_position, position) ||
        overlaps(staged_position, velocity) || overlaps(staged_position, acceleration) ||
        overlaps(half_velocity, position) || overlaps(half_velocity, velocity) ||
        overlaps(half_velocity, acceleration))
        return {StatusCode::invalid_argument,
                "Verlet drift fields have invalid extents, storage or output overlap"};
    return write_kick_drift(exec, accepted, velocity, acceleration, dt, staged_position,
                            half_velocity, gravity);
}

template <class ExecutionSpace>
void central_difference_step::drift_positions(
    const ExecutionSpace& exec,
    const BasicCellGrid<typename ExecutionSpace::memory_space>& accepted,
    const typename BasicVelocity3D<typename ExecutionSpace::memory_space>::const_type& velocity,
    const typename BasicAcceleration3D<typename ExecutionSpace::memory_space>::const_type&
        pressure_acceleration,
    real dt, const BasicVelocity3D<typename ExecutionSpace::memory_space>& staged_position,
    const std::array<real, 3>& gravity) {
    const auto& position = accepted.fields().position;
    const auto owned = accepted.owned_slots();
    const Kokkos::Array<real, 3> body{gravity[0], gravity[1], gravity[2]};
    Kokkos::parallel_for(
        "sph.central_difference.drift_positions", Policy<ExecutionSpace>(exec, 0, owned.extent(0)),
        KOKKOS_LAMBDA(std::size_t row) {
            const auto slot = owned(row);
            for (int axis = 0; axis < 3; ++axis) {
                const real acceleration = pressure_acceleration(row, axis) + body[axis];
                const real midpoint_velocity =
                    Kokkos::fma(real{.5} * dt, acceleration, velocity(row, axis));
                staged_position(slot, axis) =
                    Kokkos::fma(dt, midpoint_velocity, position(slot, axis));
            }
        });
}

template <class ExecutionSpace>
Result<real> central_difference_step::advance_velocity(
    const ExecutionSpace& exec,
    const typename BasicNeighborView3D<typename ExecutionSpace::memory_space>::Indices&
        next_to_current,
    const typename BasicNeighborView3D<typename ExecutionSpace::memory_space>::Indices&
        current_to_previous,
    const typename BasicVelocity3D<typename ExecutionSpace::memory_space>::const_type& velocity,
    const typename BasicAcceleration3D<typename ExecutionSpace::memory_space>::const_type&
        pressure_acceleration,
    const typename BasicVelocity3D<typename ExecutionSpace::memory_space>::const_type&
        previous_velocity,
    const typename BasicAcceleration3D<typename ExecutionSpace::memory_space>::const_type&
        previous_pressure_acceleration,
    TimeWeights3D time, const BasicVelocity3D<typename ExecutionSpace::memory_space>& next_velocity,
    const std::array<real, 3>& gravity) {
    if (!next_velocity.extent(0))
        return real{0};
    const IntegrateQuantity3D integrate(time);
    real largest_square{};
    std::size_t invalid{};
    const Kokkos::Array<real, 3> body{gravity[0], gravity[1], gravity[2]};
    Kokkos::parallel_reduce(
        "sph.central_difference.advance_velocity",
        Policy<ExecutionSpace>(exec, 0, next_velocity.extent(0)),
        KOKKOS_LAMBDA(std::size_t next, real & maximum, std::size_t & errors) {
            const auto current = mapped_row(next_to_current, next);
            const auto previous = mapped_row(current_to_previous, current);
            for (int axis = 0; axis < 3; ++axis) {
                next_velocity(next, axis) = integrate(
                    velocity(current, axis), pressure_acceleration(current, axis),
                    [&] { return previous_velocity(previous, axis); },
                    [&] { return previous_pressure_acceleration(previous, axis); }, body[axis]);
            }
            const real square = speed_squared(next_velocity, next);
            if (Kokkos::isfinite(square))
                maximum = Kokkos::max(maximum, square);
            else
                ++errors;
        },
        Kokkos::Max<real>(largest_square), Kokkos::Sum<std::size_t>(invalid));
    if (invalid)
        return Status{StatusCode::numerical_failure, "WCSPH final squared speed must be finite"};
    return largest_square;
}

template <class ExecutionSpace>
Status central_difference_step::advance_density(
    const ExecutionSpace& exec,
    const typename BasicNeighborView3D<typename ExecutionSpace::memory_space>::Indices&
        next_to_current,
    const typename BasicNeighborView3D<typename ExecutionSpace::memory_space>::Indices&
        current_to_previous,
    const typename BasicValues<typename ExecutionSpace::memory_space>::const_type& density,
    const typename BasicValues<typename ExecutionSpace::memory_space>::const_type& density_rate,
    const typename BasicValues<typename ExecutionSpace::memory_space>::const_type& previous_density,
    const typename BasicValues<typename ExecutionSpace::memory_space>::const_type&
        previous_density_rate,
    TimeWeights3D time, const BasicValues<typename ExecutionSpace::memory_space>& next_density) {
    const IntegrateQuantity3D integrate(time);
    std::size_t invalid{};
    Kokkos::parallel_reduce(
        "sph.central_difference.advance_density",
        Policy<ExecutionSpace>(exec, 0, next_density.extent(0)),
        KOKKOS_LAMBDA(std::size_t next, std::size_t & errors) {
            const auto current = mapped_row(next_to_current, next);
            const auto previous = mapped_row(current_to_previous, current);
            const real value = integrate(
                density(current), density_rate(current), [&] { return previous_density(previous); },
                [&] { return previous_density_rate(previous); });
            errors += !store_positive_density(value, next_density(next));
        },
        invalid);
    if (invalid)
        return {StatusCode::numerical_failure,
                "advanced owned WCSPH density is outside positive real range"};
    return {};
}

template <class ExecutionSpace>
Result<real> central_difference_step::capture_velocity(
    const ExecutionSpace& exec,
    const typename BasicNeighborView3D<typename ExecutionSpace::memory_space>::Indices& rows,
    const typename BasicVelocity3D<typename ExecutionSpace::memory_space>::const_type& input,
    const BasicVelocity3D<typename ExecutionSpace::memory_space>& output) {
    if (!rows.extent(0))
        return real{0};
    real largest_square{};
    std::size_t invalid{};
    Kokkos::parallel_reduce(
        "sph.central_difference.initial_velocity", Policy<ExecutionSpace>(exec, 0, rows.extent(0)),
        KOKKOS_LAMBDA(std::size_t row, real & maximum, std::size_t & errors) {
            const auto slot = rows(row);
            for (int axis = 0; axis < 3; ++axis) output(row, axis) = input(slot, axis);
            const real square = speed_squared(output, row);
            if (Kokkos::isfinite(square))
                maximum = Kokkos::max(maximum, square);
            else
                ++errors;
        },
        Kokkos::Max<real>(largest_square), Kokkos::Sum<std::size_t>(invalid));
    if (invalid)
        return Status{StatusCode::invalid_argument, "WCSPH initial squared speed must be finite"};
    return largest_square;
}

Result<double> central_difference_step::acoustic_step(real largest_square, real sound_speed,
                                                      real cfl_coefficient, real smoothing_length) {
    const real vmax = Kokkos::sqrt(largest_square);
    double step = double(cfl_coefficient) * smoothing_length / (double(sound_speed) + vmax);
    constexpr auto invalid_step = "invalid WCSPH CFL step";
    if (!std::isfinite(step) || step <= 0)
        return Status{StatusCode::numerical_failure, invalid_step};
    if constexpr (std::is_same_v<real, float>) {
        if (step < std::numeric_limits<real>::denorm_min())
            return Status{StatusCode::numerical_failure, invalid_step};
        step = std::min(step, static_cast<double>(std::numeric_limits<real>::max()));
        const auto rounded = static_cast<real>(step);
        // An admitted duration must remain within the CFL limit after narrowing.
        if (rounded > step)
            step = std::nextafter(rounded, real{0});
    }
    return step;
}

//! @cond
#define NEXORA_INSTANTIATE_VERLET(ExecSpace, Space)                                               \
    template Status kick_drift_3d(                                                                \
        const ExecSpace& exec, const BasicCellGrid<Space>& accepted,                              \
        const typename BasicVelocity3D<Space>::const_type& velocity,                              \
        const typename BasicAcceleration3D<Space>::const_type& acceleration, real dt,             \
        const BasicVelocity3D<Space>& staged_position,                                            \
        const BasicVelocity3D<Space>& half_velocity, const std::array<real, 3>& gravity);         \
    template void central_difference_step::drift_positions(                                       \
        const ExecSpace& exec, const BasicCellGrid<Space>& accepted,                              \
        const typename BasicVelocity3D<Space>::const_type& velocity,                              \
        const typename BasicAcceleration3D<Space>::const_type& pressure_acceleration, real dt,    \
        const BasicVelocity3D<Space>& staged_position, const std::array<real, 3>& gravity);       \
    template Result<real> central_difference_step::advance_velocity(                              \
        const ExecSpace& exec,                                                                    \
        const typename BasicNeighborView3D<Space>::Indices& next_to_current,                      \
        const typename BasicNeighborView3D<Space>::Indices& current_to_previous,                  \
        const typename BasicVelocity3D<Space>::const_type& velocity,                              \
        const typename BasicAcceleration3D<Space>::const_type& pressure_acceleration,             \
        const typename BasicVelocity3D<Space>::const_type& previous_velocity,                     \
        const typename BasicAcceleration3D<Space>::const_type& previous_pressure_acceleration,    \
        TimeWeights3D time, const BasicVelocity3D<Space>& next_velocity,                          \
        const std::array<real, 3>& gravity);                                                      \
    template Status central_difference_step::advance_density(                                     \
        const ExecSpace& exec,                                                                    \
        const typename BasicNeighborView3D<Space>::Indices& next_to_current,                      \
        const typename BasicNeighborView3D<Space>::Indices& current_to_previous,                  \
        const typename BasicValues<Space>::const_type& density,                                   \
        const typename BasicValues<Space>::const_type& density_rate,                              \
        const typename BasicValues<Space>::const_type& previous_density,                          \
        const typename BasicValues<Space>::const_type& previous_density_rate, TimeWeights3D time, \
        const BasicValues<Space>& next_density);                                                  \
    template Result<real> central_difference_step::capture_velocity(                              \
        const ExecSpace& exec, const typename BasicNeighborView3D<Space>::Indices& rows,          \
        const typename BasicVelocity3D<Space>::const_type& input,                                 \
        const BasicVelocity3D<Space>& output);

NEXORA_INSTANTIATE_VERLET(Kokkos::Serial, Kokkos::HostSpace)
#ifdef KOKKOS_ENABLE_OPENMP
NEXORA_INSTANTIATE_VERLET(Kokkos::OpenMP, Kokkos::HostSpace)
#endif
#ifdef KOKKOS_ENABLE_CUDA
NEXORA_INSTANTIATE_VERLET(Kokkos::Cuda, Kokkos::CudaSpace)
#endif
#undef NEXORA_INSTANTIATE_VERLET
//! @endcond

}  // namespace nexora::sph
