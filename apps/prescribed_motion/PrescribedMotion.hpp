#pragma once

/// @file
/// Expression-driven rigid wall motion and its application-side transaction.

#include <array>
#include <memory>
#include <methods/sph/PrescribedMovingWall3D.hpp>
#include <string>

namespace nexora::app {

/// Selects whether expressions prescribe a pose or its rates of change.
enum class MotionMode {
    pose,  ///< Translation/angle expressions. Obtain velocity and acceleration by differentiation.
    velocity  ///< Rate expressions. Advance accepted pose with start-of-step forward Euler.
};

/// Expression inputs for one rigid wall group rotating about a fixed axis.
struct MotionConfig {
    /// Select the meaning of the four expressions. Unsupported enum values are rejected.
    MotionMode mode{MotionMode::pose};
    /// The x, y, z translations and angle in radians, or their respective rates.
    /// The sole variable `t` is physical time, including across periodic phase wraps.
    /// Pose expressions must be twice differentiable and rates once differentiable.
    /// Components 0..2 use m (pose) or m/s (velocity). Component 3 uses rad or rad/s.
    /// Values and required symbolic derivatives must evaluate finitely in nexora::real.
    /// Lepton parses the expressions as host scalars.
    std::array<std::string, 4> expressions{"0", "0", "0", "0"};
    /// Starting translation in m and angle in rad for velocity mode. Pose mode requires zeros.
    std::array<double, 4> initial_pose{};
    std::array<double, 3> center{},  ///< Center of rotation in m in the reference frame.
        axis{1, 0, 0};  ///< Fixed nonzero reference axis normalized when rotation is used.
    /// Finite physical simulation time in seconds at zero group elapsed time.
    double initial_time{};
};

/// Owns a wall group's accepted motion and its prepared endpoint on the host.
/// Pose mode evaluates position and its first two derivatives at the endpoint.
/// Velocity mode advances the pose with forward Euler using the accepted rates,
/// then samples the prescribed rates and their derivatives at the endpoint.
///
/// This helper belongs to application assembly and remains outside the installed API.
/// It evaluates host expressions in double physical time, then checks/narrows samples
/// to nexora::real. Velocity-mode Euler updates use that real precision. The caller
/// serializes prepare/trajectory sampling/commit and owns acceptance coordination.
/// Prepare all owners before the SPH trial. Commit only after all participants accept,
/// and discard prepared samples after failure. A prepared trial may be replaced for retry.
class PrescribedMotion {
   public:
    /** @brief Parse and differentiate expressions, then sample initial physical time.
     * @param config Mode, four expressions, reference frame and starting pose/time.
     * @return Owned motion, resource_exhausted for allocation failure, or invalid_argument
     * for parsing, unsupported variables/mode, frame, initial-pose or initial-sample errors.
     * @note Creation checks the initial sample. Later samples can still fail numerically.
     */
    static Result<std::unique_ptr<PrescribedMotion>> create(const MotionConfig& config);
    /// Destroy parsed expressions and samples after all borrowed trajectories are released.
    ~PrescribedMotion();

    /// Return a trajectory with the caller's finite positive sampling step limit.
    /// The owner must outlive every copy of the trajectory. Its callback accepts
    /// the accepted or prepared elapsed time and can read either sample repeatedly.
    /// Matching uses exact unwrapped elapsed time. The callback ignores the starting
    /// phase and folded scalar phase. Unknown elapsed times return invalid_state.
    /// @param sample_step_limit Finite positive wall sampling bound in seconds. Validated
    /// by the prescribed boundary when the returned trajectory is consumed.
    /// @return A default nonperiodic trajectory borrowing this object through its callback.
    sph::SphBoundary::PrescribedWallTrajectory3D trajectory(double sample_step_limit) const;
    /// Stage an endpoint before the SPH trial. Add dt independently to the accepted
    /// physical time and group elapsed time. Failure clears any previous trial.
    /// @param dt Finite positive requested duration in seconds, producing advancing finite
    /// physical and elapsed endpoints. Velocity mode also requires positivity after narrowing.
    /// @return Success, invalid_argument for invalid/nonadvancing time, resource_exhausted
    /// for allocation failure, or numerical_failure for endpoint evaluation/narrowing failure.
    Status prepare(double dt);
    /// Publish the prepared endpoint after all participants accept the step.
    /// With no prepared endpoint this is a no-op. Publication never evaluates expressions.
    void commit() noexcept;
    /// Drop the prepared endpoint after a failed trial so a retry starts at the accepted pose.
    void discard() noexcept;

   private:
    /// Private expression trees and accepted/prepared host samples.
    struct Impl;
    /// Take ownership only after create() has validated and sampled the configuration.
    explicit PrescribedMotion(std::unique_ptr<Impl> impl);
    /// Sole owner of expression state. Trajectories borrow the enclosing object.
    std::unique_ptr<Impl> impl_;
};

}  // namespace nexora::app
