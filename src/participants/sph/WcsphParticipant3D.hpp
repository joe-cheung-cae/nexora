#pragma once

#include <array>
#include <functional>
#include <memory>
#include <nexora/participant/ParticipantIF.hpp>
#include <optional>

#include "WcsphStep3D.hpp"

namespace nexora::sph {

/// A by-value sample of one owned fluid particle from the latest accepted state.
struct CommittedRow3D {
    std::uint64_t id;
    real mass;
    std::array<real, 3> position;
    real density;
    /// Gauge pressure in Pa.
    real pressure;
    /// Acceleration from pressure forces in m/s^2. Gravity is applied separately in integration.
    std::array<real, 3> pressure_acceleration;
    std::array<real, 3> velocity;

    friend bool operator==(const CommittedRow3D&, const CommittedRow3D&) = default;
};

/// A by-value sample of one wall particle from the latest accepted state.
struct WallValue3D {
    std::uint64_t id;
    real mass;
    std::array<real, 3> position;
    /// Stamp of the accepted state that supplies the wall position.
    FieldStamp stamp;
    /// Unwrapped trajectory phase at that state, or zero for a fixed wall.
    double phase;

    friend bool operator==(const WallValue3D&, const WallValue3D&) = default;
};

/// Synchronous participant that owns and publishes accepted 3D WCSPH state.
class WcsphParticipant3D final : public ParticipantIF {
   public:
    using ResourceLimits = detail::ResourceBudget::Limits;

    // Initial velocity and density follow the all-owned fluid input order.
    WcsphParticipant3D(ParticleFields3D fluid, std::size_t max_cells,
                       WcsphVerletParameters parameters, Velocity3D::const_type initial_velocity,
                       Values::const_type initial_density, ParticipantId id = ParticipantId{1},
                       ResourceLimits limits = {});
    WcsphParticipant3D(ParticleFields3D fluid, std::size_t max_cells,
                       WcsphVerletParameters parameters, Velocity3D::const_type initial_velocity,
                       Values::const_type initial_density, FixedWallParticles3D walls,
                       ParticipantId id = ParticipantId{1}, ResourceLimits limits = {});
    WcsphParticipant3D(ParticleFields3D fluid, std::size_t max_cells,
                       WcsphVerletParameters parameters, Velocity3D::const_type initial_velocity,
                       Values::const_type initial_density,
                       std::vector<SphBoundary::WallGroupInput3D> walls,
                       ParticipantId id = ParticipantId{1}, ResourceLimits limits = {});
    WcsphParticipant3D(const WcsphParticipant3D&) = delete;
    WcsphParticipant3D& operator=(const WcsphParticipant3D&) = delete;

    ParticipantId id() const noexcept override {
        return id_;
    }
    std::vector<PortDescriptor> ports() const override {
        return {};
    }

    TimeConstraint time_constraint() const override;
    Status initialize(double initial_time) override;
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
    detail::ResourceBudget::Usage resource_usage() const {
        return budget_.usage();
    }

   private:
    friend struct WcsphTestAccess;

    Status initialize_at_finite_time(double time) override;
    Status do_step(const TimeInterval& interval) override;
    BindFields3D bind_fields(WcsphState3D& candidate) const;
    bool idle_with_state() const;

    /// Retained input View handles released after publication of the initial state or at cleanup.
    ParticleFields3D initial_;
    std::size_t max_cells_;
    WcsphVerletParameters parameters_;
    /// Initial velocity in owned-fluid input order, retained with the other inputs.
    Velocity3D::const_type initial_velocity_;
    /// Initial density in owned-fluid input order, retained with the other inputs.
    Values::const_type initial_density_;
    /// Wall input groups retained until initial publication or cleanup.
    std::vector<SphBoundary::WallGroupInput3D> initial_walls_;
    ParticipantId id_;
    /// Tracks admitted storage for accepted data, candidates and stepping workspace.
    detail::ResourceBudget budget_;
    /// Participant-owned execution instance that outlives the stepper borrowing it.
    std::optional<Kokkos::Serial> exec_;
    /// Owns wall groups and reusable workspace. Borrows the execution instance and budget.
    std::optional<WcsphStep3D> step_;
    /// @brief Sole owner of the latest accepted state and its read bindings.
    ///
    /// Replaced after successful evaluation and released at cleanup.
    std::unique_ptr<WcsphState3D> accepted_;
    bool finalized_{};
    mutable bool active_{};
};

}  // namespace nexora::sph
