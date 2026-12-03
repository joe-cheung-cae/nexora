#pragma once

#include <array>
#include <memory>
#include <methods/sph/PrescribedMovingWall3D.hpp>
#include <string>

namespace nexora::app {

/// Selects whether expressions prescribe a pose or its rates of change.
enum class MotionMode { pose, velocity };

/// Expression inputs for one rigid wall group rotating about a fixed axis.
struct MotionConfig {
    MotionMode mode{MotionMode::pose};
    /// The x, y, z translations and angle in radians, or their respective rates.
    /// The sole variable `t` is physical time, including across periodic phase wraps.
    /// Pose expressions must be twice differentiable and rates once differentiable.
    std::array<std::string, 4> expressions{"0", "0", "0", "0"};
    /// Starting translation and angle for velocity mode. Pose mode requires zeros.
    std::array<double, 4> initial_pose{};
    /// Center of rotation and nonzero axis in the reference frame.
    std::array<double, 3> center{}, axis{1, 0, 0};
    /// Physical simulation time at zero group elapsed time.
    double initial_time{};
};

/// Owns a wall group's accepted motion and its prepared endpoint on the host.
/// Pose mode evaluates position and its first two derivatives at the endpoint.
/// Velocity mode advances the pose with forward Euler using the accepted rates,
/// then samples the prescribed rates and their derivatives at the endpoint.
class PrescribedMotion {
   public:
    /// Parse and differentiate the Lepton expressions, then sample at the initial physical time.
    static Result<std::unique_ptr<PrescribedMotion>> create(const MotionConfig&);
    ~PrescribedMotion();

    /// Return a trajectory with the caller's finite positive sampling step limit.
    /// The owner must outlive every copy of the trajectory. Its callback accepts
    /// the accepted or prepared elapsed time and can read either sample repeatedly.
    sph::SphBoundary::PrescribedWallTrajectory3D trajectory(double sample_step_limit) const;
    /// Stage an endpoint before the SPH trial. Add dt independently to the accepted
    /// physical time and group elapsed time. Failure clears any previous trial.
    Status prepare(double dt);
    /// Publish the prepared endpoint after all participants accept the step.
    void commit() noexcept;
    /// Drop the prepared endpoint after a failed trial so a retry starts at the accepted pose.
    void discard() noexcept;

   private:
    struct Impl;
    explicit PrescribedMotion(std::unique_ptr<Impl>);
    std::unique_ptr<Impl> impl_;
};

}  // namespace nexora::app
