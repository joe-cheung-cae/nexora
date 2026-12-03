#pragma once

/// @file
/// WCSPH participant lifecycle, accepted state and by-value readback.

#include <array>
#include <functional>
#include <memory>
#include <nexora/participant/ParticipantIF.hpp>
#include <optional>

#include "WcsphStep3D.hpp"

namespace nexora::sph {

/// A by-value sample of one owned fluid particle from the latest accepted state.
struct CommittedRow3D {
    /// Stable particle identifier, independent of current grid ordering.
    std::uint64_t id;
    /// Particle mass in kg.
    real mass;
    /// Cartesian position in m.
    std::array<real, 3> position;
    /// Fluid density in kg/m^3.
    real density;
    /// Gauge pressure in Pa.
    real pressure;
    /// Acceleration from pressure forces in m/s^2. Gravity is applied separately in integration.
    std::array<real, 3> pressure_acceleration;
    /// Cartesian fluid velocity in m/s.
    std::array<real, 3> velocity;

    /// Compare every sampled value exactly.
    friend bool operator==(const CommittedRow3D&, const CommittedRow3D&) = default;
};

/// A by-value sample of one wall particle from the latest accepted state.
struct WallValue3D {
    /// Stable particle identifier, independent of current grid ordering.
    std::uint64_t id;
    /// Particle mass in kg.
    real mass;
    /// Cartesian position in m.
    std::array<real, 3> position;
    /// Stamp of the accepted state that supplies the wall position.
    FieldStamp stamp;
    /// Unwrapped trajectory phase at that state, or zero for a fixed wall.
    double phase;

    /// Compare every sampled value exactly.
    friend bool operator==(const WallValue3D&, const WallValue3D&) = default;
};

/** @brief Synchronous participant that owns and publishes accepted 3D WCSPH state.
 *
 * Initialization captures all-owned host inputs into the execution space of the participant.
 * Prescribed wall groups retain their host reference records. A trial builds independent geometry,
 * fields, wall phases and integration history. Only a complete success replaces the accepted state.
 * Pressure acceleration excludes the constant gravity added during integration. There are no
 * coupling ports.
 *
 * Kokkos must be initialized before initialize() and remain active until cleanup.
 * Callers must serialize operations. The active flag rejects synchronous callback
 * reentry. Concurrent access requires external synchronization.
 * This internal participant exposes by-value readback. Persistent snapshots
 * and checkpoint/restart remain unsupported.
 * @see @ref sph_maintainer
 */
template <class ExecSpace>
class BasicWcsphParticipant3D final : public ParticipantIF {
    using Space = typename ExecSpace::memory_space;
    using WcsphState3D = BasicWcsphState3D<Space>;
    using BindFields3D = BasicBindFields3D<Space>;

   public:
    /// Admission limits for controlled state, wall, history and workspace storage.
    using ResourceLimits = detail::ResourceBudget::Limits;

    /** @brief Retain fluid inputs for initialization without walls.
     * @param fluid All-owned host particle fields with unique stable IDs.
     * @param max_cells Maximum dense grid cell count admitted by the participant.
     * @param parameters Fixed smoothing length, EOS, gravity and CFL configuration.
     * @param initial_velocity Velocity in all-owned fluid input order, in m/s.
     * @param initial_density Density in the same input order, in kg/m^3.
     * @param id Participant identity returned by id().
     * @param limits Controlled-storage budget limits.
     * @note View handles are retained until successful initialization or finalize().
     * Callers must keep the input values unchanged until initialization completes.
     * Validation is deferred to initialize().
     */
    BasicWcsphParticipant3D(ParticleFields3D fluid, std::size_t max_cells,
                            WcsphVerletParameters parameters,
                            Velocity3D::const_type initial_velocity,
                            Values::const_type initial_density, ParticipantId id = ParticipantId{1},
                            ResourceLimits limits = {});
    /// Construct with fixed particle inputs `walls` in group zero.
    /// Other inputs match the fluid-only constructor.
    BasicWcsphParticipant3D(ParticleFields3D fluid, std::size_t max_cells,
                            WcsphVerletParameters parameters,
                            Velocity3D::const_type initial_velocity,
                            Values::const_type initial_density, FixedWallParticles3D walls,
                            ParticipantId id = ParticipantId{1}, ResourceLimits limits = {});
    /// Construct with fixed or prescribed `walls` with unique group and particle IDs.
    /// Other inputs match the fluid-only constructor.
    BasicWcsphParticipant3D(ParticleFields3D fluid, std::size_t max_cells,
                            WcsphVerletParameters parameters,
                            Velocity3D::const_type initial_velocity,
                            Values::const_type initial_density,
                            std::vector<SphBoundary::WallGroupInput3D> walls,
                            ParticipantId id = ParticipantId{1}, ResourceLimits limits = {});
    /// State ownership and borrowed execution references prohibit copying.
    BasicWcsphParticipant3D(const BasicWcsphParticipant3D&) = delete;
    /// State ownership and borrowed execution references prohibit copy assignment.
    BasicWcsphParticipant3D& operator=(const BasicWcsphParticipant3D&) = delete;

    /// Return the constructor-supplied participant identity.
    ParticipantId id() const noexcept override {
        return id_;
    }
    /// Return an empty list. This participant implements no coupling ports.
    std::vector<PortDescriptor> ports() const override {
        return {};
    }

    /// Return the accepted acoustic/wall step bound without invoking callbacks.
    /// Before initialization or after cleanup the constraint is unavailable. A finite
    /// wall trajectory at its right endpoint publishes a zero maximum step.
    TimeConstraint time_constraint() const override;
    /** @brief Validate and capture inputs, then publish one complete initial state.
     * @param initial_time Finite absolute physical time in seconds.
     * @return Success, invalid_argument for invalid inputs/time, unsupported for ghost
     * fluid inputs, invalid_state for a used/active participant or inactive Kokkos,
     * or the numerical/resource/execution failure from initial evaluation.
     * Failure releases partial workspace and preserves inputs for a retry.
     */
    Status initialize(double initial_time) override;
    /// Release accepted state, history, wall captures, workspace and retained inputs.
    /// May close a new or failed-initialization participant. Closing is irreversible.
    /// Returns invalid_state during an active operation or after a previous close.
    Status finalize() override;

    /// @brief Visit each owned fluid particle in the latest accepted state.
    ///
    /// Rows follow the current owned layout. Use particle IDs to match rows across steps.
    /// The visit blocks stepping, committed readback, workspace release and finalization.
    /// @param visit Synchronous callback that receives each row by value.
    /// @return Success, `invalid_state` if the participant lacks an accepted state or is
    /// active, or `execution_failure` if the callback throws and stops traversal.
    Status visit_committed_rows(const std::function<void(CommittedRow3D)>& visit) const;

    /// @brief Read a wall particle from the accepted geometry and stored trajectory state.
    /// @param id Stable ID of the wall particle.
    /// @return A wall value, `invalid_argument` for an unknown wall ID, or `invalid_state`
    /// if the participant lacks an accepted state or is active.
    Result<WallValue3D> read_committed_wall(std::uint64_t id) const;

    /// @brief Release reusable position storage and the cached grid, preserving accepted state.
    ///
    /// The next step can rebuild the grid from the accepted geometry.
    /// @return Success, or `invalid_state` if the participant lacks an accepted state or is active.
    Status release_workspace();
    /// Return current admitted storage, including shared history and reusable workspace.
    /// Reports the byte reservations tracked by the participant budget.
    detail::ResourceBudget::Usage resource_usage() const {
        return budget_.usage();
    }

   private:
    /// Internal validation access to accepted state and workspace invariants.
    friend struct WcsphTestAccess;

    /// Share initialization with Simulation after its finite-clock validation.
    Status initialize_at_finite_time(double time) override;
    /// Evaluate an admitted interval beginning at accepted time. Publish only on success.
    /// Move old fluid leases into history only after the stepper finishes every trial operation.
    Status do_step(const TimeInterval& interval) override;
    /// Allocate budgeted outputs under overwrite leases, invoke the writer synchronously,
    /// then release writes and install accepted read leases in the unpublished candidate.
    BindFields3D bind_fields(WcsphState3D& candidate) const;
    /// Test for an accepted state outside a guarded synchronous operation.
    bool idle_with_state() const;

    /// Retained input View handles released after publication of the initial state or at cleanup.
    ParticleFields3D initial_;
    /// Dense-grid cell admission limit retained across cache rebuilds.
    std::size_t max_cells_;
    /// Immutable numerical configuration copied into the stepper.
    WcsphVerletParameters parameters_;
    /// Initial velocity in owned-fluid input order, retained with the other inputs.
    Velocity3D::const_type initial_velocity_;
    /// Initial density in owned-fluid input order, retained with the other inputs.
    Values::const_type initial_density_;
    /// Wall input groups retained until initial publication or cleanup.
    std::vector<SphBoundary::WallGroupInput3D> initial_walls_;
    /// Stable participant identity, unrelated to particle or wall group IDs.
    ParticipantId id_;
    /// Tracks admitted storage for accepted data, candidates and stepping workspace.
    detail::ResourceBudget budget_;
    /// Participant-owned execution instance that outlives the stepper borrowing it.
    std::optional<ExecSpace> exec_;
    /// Owns wall groups and reusable workspace. Borrows the execution instance and budget.
    std::optional<WcsphStep3D<ExecSpace>> step_;
    /// @brief Sole owner of the latest accepted state and its read bindings.
    ///
    /// Replaced after successful evaluation and released at cleanup.
    std::unique_ptr<WcsphState3D> accepted_;
    /// Irreversible close marker, including closure before initialization.
    bool finalized_{};
    /// Synchronous reentry guard for evaluation and readback, requiring serialized callers.
    mutable bool active_{};
};

/// WCSPH on the configured CPU execution space.
using WcsphParticipant3D = BasicWcsphParticipant3D<Kokkos::DefaultHostExecutionSpace>;

}  // namespace nexora::sph
