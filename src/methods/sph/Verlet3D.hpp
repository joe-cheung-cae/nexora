#pragma once

/// @file
/// WCSPH position, velocity and density advancement and the acoustic step bound.

#include <array>

#include "Pressure3D.hpp"
#include "neighbors/CellGrid.hpp"

namespace nexora::sph {

/// Three Cartesian velocity components in m/s per row, in the order specified by the operator.
template <class MemorySpace>
using BasicVelocity3D = BasicAcceleration3D<MemorySpace>;
using Velocity3D = BasicVelocity3D<Kokkos::HostSpace>;

/// Fixed material, gravity, smoothing length and time-step controls for a WCSPH run.
struct WcsphVerletParameters {
    /// Material constants used by the Tait equation of state.
    WcsphParameters eos;
    /// Acoustic CFL safety factor in the interval (0, 1].
    real cfl{};
    /// Constant gravitational acceleration in m/s^2, in the coordinate frame of the particles.
    std::array<real, 3> gravity{};
    /// Uniform smoothing length h in metres. The M4 support radius is 2h.
    real smoothing_length{1};
    /// @brief Check the fixed material and integration inputs before stepping.
    /// @return Success for valid material parameters, finite gravity, positive finite h
    /// and an admissible CFL factor. Invalid parameters return `invalid_argument`.
    Status validate() const;
};

/// @brief Half-kick fluid velocity and drift positions using the rounded half-step velocity.
///
/// For each owned component, store `v_half = v + dt*(a + gravity)/2` and
/// `x_next = x + dt*v_half`. Both outputs are separate from each other and from all inputs.
/// @param exec execution instance.
/// @param accepted Starting geometry and owned-row to sorted-slot map.
/// @param velocity Initial velocity in owned-row order.
/// @param acceleration Initial pressure acceleration in owned-row order.
/// @param dt Positive finite duration in seconds.
/// @param[out] staged_position Trial positions with the full sorted source extent.
/// @param[out] half_velocity Trial half-step velocities with the same source extent.
/// @param gravity Finite body acceleration added to the pressure acceleration.
/// @return Success, `invalid_argument` for invalid duration, gravity or storage, or
/// `numerical_failure` for a nonfinite half kick or drift. Ghost slots are untouched.
/// Discard both trial outputs after a numerical failure because valid components may be written.
template <class ExecutionSpace>
Status kick_drift_3d(
    const ExecutionSpace& exec,
    const BasicCellGrid<typename ExecutionSpace::memory_space>& accepted,
    const typename BasicVelocity3D<typename ExecutionSpace::memory_space>::const_type& velocity,
    const typename BasicAcceleration3D<typename ExecutionSpace::memory_space>::const_type&
        acceleration,
    real dt, const BasicVelocity3D<typename ExecutionSpace::memory_space>& staged_position,
    const BasicVelocity3D<typename ExecutionSpace::memory_space>& half_velocity,
    const std::array<real, 3>& gravity = {});

/// Fluid integration operators on time layers matched by stable particle identity.
namespace central_difference_step {
/// Integration formula for a field y with its derivative f, from layer n to layer n+1.
enum class TimeScheme3D {
    /// Forward Euler, `y_next = y_n + dt*f_n`. Requires only the current layer.
    startup,
    /// Equal steps, `y_next = y_prev + 2*dt*f_n`.
    centered,
    /// Two-step extrapolation, `y_next = y_n + dt*f_n + dt^2*(f_n-f_prev)/(2*previous_dt)`.
    adams_bashforth
};
/// Durations in real precision for the scheme selected by the step owner.
struct TimeWeights3D {
    /// Integration formula for both velocity and density.
    TimeScheme3D scheme;
    /// Current admitted positive finite step duration in seconds.
    real dt;
    /// Previous positive duration for two-step integration. Startup may supply zero.
    real previous_dt;
};

/// @brief Drift the fluid using velocity at the midpoint of a constant-acceleration step.
/// @param exec Participant's execution instance.
/// @param accepted Geometry at the start of the admitted step.
/// @param velocity Accepted velocity in owned-row order.
/// @param pressure_acceleration Accepted pressure acceleration in the same order.
/// @param dt Admitted step duration in seconds, narrowed to positive finite real.
/// @param[out] position Disjoint trial storage in accepted sorted-slot order. Only owned slots
/// receive `x + dt*(v + dt*(pressure_acceleration + gravity)/2)` using a real midpoint velocity.
/// @param gravity Validated body acceleration in m/s^2.
/// @note The caller supplies wall positions and submits the trial geometry for grid validation.
template <class ExecutionSpace>
void drift_positions(
    const ExecutionSpace& exec,
    const BasicCellGrid<typename ExecutionSpace::memory_space>& accepted,
    const typename BasicVelocity3D<typename ExecutionSpace::memory_space>::const_type& velocity,
    const typename BasicAcceleration3D<typename ExecutionSpace::memory_space>::const_type&
        pressure_acceleration,
    real dt, const BasicVelocity3D<typename ExecutionSpace::memory_space>& position,
    const std::array<real, 3>& gravity);

/// @brief Advance owned velocity and reduce the maximum squared speed of the stored results.
/// @param exec Participant's execution instance.
/// @param next_to_current Map from next to current owned rows. An empty map denotes identity.
/// @param current_to_previous Map from current to previous owned rows, or empty for identity.
/// @param velocity Current velocity in current owned-row order.
/// @param pressure_acceleration Acceleration from pressure forces in current owned-row order.
/// @param previous_velocity Previous-layer velocity used by the centered formula.
/// @param previous_pressure_acceleration Previous-layer pressure acceleration used by AB2.
/// @param time Selected scheme and its admitted durations. Startup reads neither previous field.
/// @param[out] next_velocity Disjoint trial field in next owned-row order.
/// @param gravity Constant body acceleration added to the pressure acceleration.
/// @return Maximum squared speed in m^2/s^2, zero for no rows, or `numerical_failure` if a
/// squared speed is nonfinite. Trial velocities have been written before this check.
template <class ExecutionSpace>
Result<real> advance_velocity(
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
    const std::array<real, 3>& gravity);

/// @brief Advance owned density from the material continuity derivative.
/// @param exec Participant's execution instance.
/// @param next_to_current Map from next to current owned rows. An empty map denotes identity.
/// @param current_to_previous Map from current to previous owned rows, or empty for identity.
/// @param density Current fluid density in current owned-row order.
/// @param density_rate Current material density derivative in the same order.
/// @param previous_density Previous-layer density used by the centered formula.
/// @param previous_density_rate Previous-layer density derivative used by Adams–Bashforth.
/// @param time Selected scheme and its admitted durations. Startup reads neither previous field.
/// @param[out] next_density Disjoint trial field in next owned-row order.
/// @return Success or `numerical_failure` if any candidate is nonpositive or nonfinite.
/// Valid rows may already have been written when a candidate fails.
template <class ExecutionSpace>
Status advance_density(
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
    TimeWeights3D time, const BasicValues<typename ExecutionSpace::memory_space>& next_density);

/// @brief Gather the initial fluid velocities and reduce their maximum squared speed.
/// @param exec Participant's execution instance.
/// @param row_to_input Explicit input index per owned row. An empty map means zero rows.
/// @param input Initial velocities in caller order.
/// @param[out] output Disjoint destination in initial owned-row order.
/// @return Maximum squared speed in m^2/s^2, zero for an empty map, or `invalid_argument` if
/// any squared speed is nonfinite. Discard the captured field on failure.
template <class ExecutionSpace>
Result<real> capture_velocity(
    const ExecutionSpace& exec,
    const typename BasicNeighborView3D<typename ExecutionSpace::memory_space>::Indices&
        row_to_input,
    const typename BasicVelocity3D<typename ExecutionSpace::memory_space>::const_type& input,
    const BasicVelocity3D<typename ExecutionSpace::memory_space>& output);
/// @brief Compute the upper duration bound `C*h/(c0 + sqrt(maximum_speed_squared))`.
/// @param maximum_speed_squared Maximum squared fluid speed in real precision, zero for no rows.
/// @param sound_speed Positive reference sound speed c0 in m/s.
/// @param cfl_coefficient Acoustic safety factor C in (0, 1].
/// @param smoothing_length Uniform smoothing length h in metres.
/// @return Positive limit in seconds, or `numerical_failure` if the computed limit is
/// nonfinite, nonpositive or smaller than the least positive real. For float builds the limit
/// is capped and, where needed, rounded down to avoid exceeding the acoustic bound.
Result<double> acoustic_step(real maximum_speed_squared, real sound_speed, real cfl_coefficient,
                             real smoothing_length);
}  // namespace central_difference_step

}  // namespace nexora::sph
