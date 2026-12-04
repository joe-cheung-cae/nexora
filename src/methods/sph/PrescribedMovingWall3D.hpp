#pragma once

/// @file
/// Prescribed rigid wall trajectories, sampling limits and per-particle kinematics.

#include <limits>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

#include "SphBoundary.hpp"

namespace nexora::sph::SphBoundary {

/// Absolute rigid displacement from reference geometry, with physical-time derivatives.
struct RigidWallMotion3D {
    std::array<real, 3> translation{},  ///< Translation applied after rotation.
        velocity{},                     ///< First physical-time derivative of translation.
        acceleration{},                 ///< Second physical-time derivative of translation.
        center{},                       ///< Fixed pivot in reference coordinates.
        axis{1, 0, 0};           ///< Finite nonzero fixed axis, normalized when rotation is used.
    real angle{},                ///< Right-handed rotation in radians.
        angular_speed{},         ///< Physical angular speed in radians per unit time.
        angular_acceleration{};  ///< Physical angular acceleration in radians per time squared.
};

/// Specify which quantities will be consumed from a stage sample.
enum class WallMotionUse3D {
    position,  ///< Geometry only. A zero angle needs no rotation preparation.
    full       ///< Geometry and derivatives. Angular derivatives can matter at a zero angle.
};

/// @brief One group's prepared rigid motion at a single geometry stage.
/// Let `r = R(x0 - c)` be the rotated arm about pivot `c`, and `u` the unit axis.
/// For translation `T`, angular speed `omega` and angular acceleration `alpha`,
/// the position is `c + r + T`. Velocity adds `omega * cross(u, r)` to the
/// translational velocity. Acceleration adds `alpha * cross(u, r)` and
/// `omega^2 * cross(u, cross(u, r))` to the translational acceleration.
/// Per-particle quantities are evaluated when consumed.
class SampledWallMotion3D {
   public:
    /// Construct a zero-motion sample.
    SampledWallMotion3D() = default;
    /// Store the supplied sample and precompute any rotation needed by `use`.
    /// @param sampled Absolute pose and physical derivatives provided by the trajectory owner.
    /// @param use Select geometry only or geometry with derivatives.
    SampledWallMotion3D(RigidWallMotion3D sampled, WallMotionUse3D use);
    /// Transform an undeformed reference position. The caller validates the resulting coordinates.
    std::array<real, 3> position(const std::array<real, 3>& reference) const;
    /// Evaluate velocity at the reference point, returning an empty optional for a nonfinite
    /// result.
    /// @pre Supplied motion was prepared for WallMotionUse3D::full.
    /// @note The host preparation pass serializes this call across contributing wall slots.
    /// The shared sample checks pure translation once per contributing group and can mutate.
    std::optional<std::array<real, 3>> velocity(const std::array<real, 3>& reference);
    /// Evaluate translational, tangential and centripetal acceleration at the reference point.
    /// The consuming operator checks the acceleration when it needs it.
    /// @pre Supplied motion was prepared for WallMotionUse3D::full.
    std::array<real, 3> acceleration(const std::array<real, 3>& reference) const;

   private:
    RigidWallMotion3D motion;  ///< Stage data, with the axis normalized if needed.
    real sine{},               ///< Sine of the sampled angle.
        one_minus_cosine{};    ///< Cancellation-resistant value computed from the half-angle.
    bool checked_translation_velocity_{};  ///< Whether the shared translation velocity was checked.
    std::optional<std::array<real, 3>> translation_velocity_;  ///< Cached finite velocity, if any.
    /// Return the change in the supplied arm due to rotation.
    std::array<real, 3> displacement(const std::array<real, 3>& arm) const;
    /// Return the cross product of the unit axis and the rotated reference arm.
    std::array<real, 3> direction(const std::array<real, 3>& reference) const;
};

/// @brief Own a copy of a const-invocable, trivially copyable trajectory callback.
/// Callable parameters can be captured by value. Any borrowed parameters must outlive all
/// copies of the trajectory. The retained size covers the callable's allocation only.
/// @tparam R Callback result type.
/// @tparam Args Callback argument types.
template <class R, class... Args>
class WallTrajectoryFunction {
    /// Type-erased interface for a callable stored by value.
    struct Target {
        /// Destroy the type-erased allocation through its base pointer.
        virtual ~Target() = default;
        /// Invoke the stored callable.
        virtual R call(Args... args) const = 0;
        /// Return the size of the concrete retained allocation.
        virtual std::size_t bytes() const = 0;
        /// Allocate and copy an equivalent target.
        virtual std::unique_ptr<Target> clone() const = 0;
    };
    /// Owned allocation for one concrete callable type.
    template <class F>
    struct Stored final : Target {
        F function;  ///< Callable stored directly in this allocation.
        /// Initialize from a copy of the input callable.
        explicit Stored(F f) : function(f) {}
        /// Invoke the callable from a const target.
        R call(Args... args) const override {
            return function(args...);
        }
        /// Return the size of this type-erased allocation for budget admission.
        std::size_t bytes() const override {
            return sizeof(Stored);
        }
        /// Copy the callable value into an independent allocation.
        std::unique_ptr<Target> clone() const override {
            return std::make_unique<Stored>(function);
        }
    };
    std::unique_ptr<Target> target_;  ///< Owned callable allocation, or empty.

   public:
    /// Construct an empty callback.
    WallTrajectoryFunction() = default;
    /// Copy a callable into owned storage. A null function pointer yields an empty callback.
    /// @tparam F Trivially copyable callable type that can be invoked as `const F&`.
    template <class F>
        requires(std::is_trivially_copyable_v<F> && std::is_invocable_r_v<R, const F&, Args...>)
    WallTrajectoryFunction(F function) {
        if constexpr (std::is_pointer_v<F>) {
            if (!function)
                return;
        }
        target_ = std::make_unique<Stored<F>>(function);
    }
    /// Deep-copy the other callback's callable allocation, if present.
    WallTrajectoryFunction(const WallTrajectoryFunction& other)
        : target_(other.target_ ? other.target_->clone() : nullptr) {}
    /// Transfer ownership of the callable allocation.
    WallTrajectoryFunction(WallTrajectoryFunction&&) noexcept = default;
    /// Replace the target with the callable owned by the argument.
    WallTrajectoryFunction& operator=(WallTrajectoryFunction other) noexcept {
        target_.swap(other.target_);
        return *this;
    }
    /// Report whether a callable is present.
    explicit operator bool() const {
        return bool(target_);
    }
    /// Count retained callable storage, excluding borrowed state and this wrapper.
    std::size_t retained_bytes() const {
        return target_ ? target_->bytes() : 0;
    }
    /// Invoke the callable and propagate its return value or exception.
    /// @pre The callback is present.
    R operator()(Args... args) const {
        return target_->call(args...);
    }
};

/// @brief Configuration for sampling externally owned wall motion over a phase domain.
/// Bounds, resolution and advance limits are in double-precision physical time.
/// The period affects only the scalar phase supplied to the motion callback.
struct PrescribedWallTrajectory3D {
    double initial_phase{},  ///< Finite starting phase inside the inclusive domain.
        period{};  ///< Finite nonnegative period. Zero supplies an unwrapped scalar phase.
    /// Inclusive minimum unwrapped phase, unbounded below by default.
    double first_phase = -std::numeric_limits<double>::infinity();
    /// Inclusive maximum unwrapped phase, unbounded above by default.
    double last_phase = std::numeric_limits<double>::infinity();
    /// Finite nonnegative tolerance for the change in elapsed time versus the requested duration.
    double time_resolution{};
    /// Return the owner's absolute pose and physical-time derivatives. The arguments contain
    /// the separate starting phase and elapsed duration, and the scalar phase used for sampling.
    /// The scalar is capped at last_phase before optional periodic folding. Repeated samples
    /// at the same arguments must agree, including across a retried step.
    WallTrajectoryFunction<Result<RigidWallMotion3D>, WallTrajectoryTime3D, double> motion;
    /// Caller-certified finite positive sampling step bound valid throughout the trajectory.
    double sample_step_limit{};
};

/// Input to assemble one fixed or moving wall group for the solver.
struct WallGroupInput3D {
    std::uint64_t id;                ///< Stable wall group ID, unique within the solver.
    FixedWallParticles3D particles;  ///< Particle columns captured during initialization.
    std::optional<PrescribedWallTrajectory3D> trajectory;  ///< Empty for a fixed wall.
};

/// @brief Sample an externally supplied rigid trajectory over immutable reference geometry.
/// Production assembly samples each nonempty moving group once per geometry stage.
/// The step owner keeps certified time and its next step limit together and publishes them
/// with the matching geometry. The boundary stores trajectory configuration and reference
/// particles. Each sampling call returns a separate stage value.
/// @see @ref sph_maintainer
class PrescribedMovingWall3D final : public SolidWallBoundary3D {
   public:
    /// Retain the ID-sorted reference particles and the supplied trajectory configuration.
    /// Call initial_step_limit() to validate the configuration before use.
    /// @pre Reference particle records stay immutable with unique IDs in ascending order.
    PrescribedMovingWall3D(ParticleView particles, PrescribedWallTrajectory3D trajectory);
    /// Return the configured initial phase paired with zero elapsed time.
    WallTrajectoryTime3D initial_time() const {
        return {trajectory_.initial_phase, 0};
    }
    /// Reconstruct the phase and cap it at the declared endpoint before folding or readback.
    /// The cap accounts for rounding when reconstructing the phase from elapsed time.
    double unwrapped_phase(WallTrajectoryTime3D time) const;
    /// Validate the callback, phase domain, period, resolution and sampling bound.
    /// @return The smaller of the sampling bound and remaining domain duration at initial_time(),
    /// or `StatusCode::invalid_argument` for an invalid configuration.
    Result<double> initial_step_limit() const;
    /// Advance elapsed wall time and certify the resulting endpoint and next step limit.
    /// Reaching the represented domain end (`last_phase - initial_phase`) yields a zero next limit.
    /// @param start The initialized or previously certified time from this trajectory.
    /// @param dt Requested physical duration.
    /// @param limit The step limit paired with `start`.
    /// @return Endpoint and next limit, or `StatusCode::numerical_failure` if the represented
    /// duration fails to increase, exceeds the limit or domain, differs from `dt` by more than
    /// the configured resolution, or produces a nonfinite reconstructed phase.
    Result<std::pair<WallTrajectoryTime3D, double>> advance_certified_time(
        WallTrajectoryTime3D start, double dt, double limit) const;

    /// Sample the callback at a certified time before evaluating per-particle kinematics.
    /// For a positive period, reduce the capped unwrapped phase modulo the period and shift a
    /// negative remainder by one period. The separate elapsed duration goes to the callback intact.
    /// @param time Initialized or previously certified time from this trajectory.
    /// @param use Quantities consumers need from the sample.
    /// @return Prepared motion or the callback's failure status. A thrown allocation failure
    /// becomes `StatusCode::resource_exhausted` and other exceptions become
    /// `StatusCode::execution_failure`.
    Result<SampledWallMotion3D> motion_at_certified_time(WallTrajectoryTime3D time,
                                                         WallMotionUse3D use) const;

   private:
    PrescribedWallTrajectory3D trajectory_;  ///< Captured configuration and motion callback.
    double last_elapsed_;  ///< Domain end relative to the configured initial phase.
    /// Bound a certified time's next increment by the sampling limit and remaining domain.
    double step_limit_in_domain(WallTrajectoryTime3D time) const;
};

}  // namespace nexora::sph::SphBoundary
