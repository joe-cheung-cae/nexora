#pragma once

/// @file
/// WCSPH trial evaluation, accepted state, integration history and workspace.

#include <functional>
#include <methods/sph/Continuity3D.hpp>
#include <methods/sph/PrescribedMovingWall3D.hpp>
#include <methods/sph/Verlet3D.hpp>
#include <nexora/core/Time.hpp>
#include <nexora/data/FieldBinding.hpp>
#include <optional>
#include <variant>
#include <vector>

#include "Geometry3D.hpp"

namespace nexora::sph {

/// Accepted clock and next-step bound for one prescribed moving group.
struct WallPhase3D {
    /// Stable group identity supplied at construction.
    std::uint64_t group_id{};
    /// Separate starting phase and unwrapped group elapsed time. Periodic folding occurs at
    /// sampling.
    SphBoundary::WallTrajectoryTime3D time;
    /// Upper bound on the next requested duration in seconds. Zero at a finite endpoint.
    double maximum_step{};
};
/// Read-only host state for moving groups. Fixed groups need no phase entry.
using WallPhases3D = Kokkos::View<const WallPhase3D*, Kokkos::HostSpace>;

/// Owns the fluid read leases and storage reservations transferred to history on commit.
template <class Space>
struct BasicFluidTimeLevel3D {
    detail::ResourceBudget::Ticket density_storage,  ///< Reservation for the density array.
        velocity_storage,                            ///< Reservation for the velocity array.
        acceleration_storage,  ///< Reservation for the pressure acceleration array.
        rate_storage;          ///< Reservation for the continuity derivative array.
    /// Density read lease in owned-fluid row order.
    std::optional<ReadField<typename BasicValues<Space>::const_type>> density;
    std::optional<ReadField<typename BasicVelocity3D<Space>::const_type>>
        velocity,      ///< Velocity read lease.
        acceleration;  ///< Pressure acceleration read lease in the same owned-fluid order.
};

/// One preceding accepted time level. Its row map follows stable IDs across grid reordering.
template <class Space>
struct BasicIntegrationHistory3D : BasicFluidTimeLevel3D<Space> {
    /// Continuity derivative d(rho)/dt in this time level's owned-fluid order.
    typename BasicDensityRate3D<Space>::const_type density_rate;
    /// Reservation for the optional preceding-row permutation.
    detail::ResourceBudget::Ticket row_storage;
    /// Current owned row -> same ID at the preceding level. Empty means identity.
    typename BasicGeometry3D<Space>::Indices previous_row;
    /// Requested double duration connecting this level to the next. Zero means no history.
    double step_duration{};
    /// Consecutive centered advances since startup or the last AB2 resynchronization.
    unsigned centered_steps{};
};

/** @brief Complete accepted or unpublished candidate state.
 *
 * The participant initializes the stamp and supplies field read leases. The stepper supplies
 * geometry, derivatives, phases, integration metadata and the next bound. At commit the participant
 * moves the former FluidTimeLevel3D into history without changing the accepted arrays.
 * Destruction releases leases, View ownership and shared reservations together.
 */
template <class Space>
struct BasicWcsphState3D : BasicFluidTimeLevel3D<Space> {
    /// Continuity derivative d(rho)/dt in this time level's owned-fluid order.
    typename BasicDensityRate3D<Space>::const_type density_rate;
    detail::ResourceBudget::Ticket phase_storage,  ///< Reservation for moving group clocks.
        pressure_storage;                          ///< Reservation for gauge pressure.
    /// Accepted endpoint times. All moving groups participate in the same publication.
    WallPhases3D wall_phases;
    /// Source geometry retained independently of the cached grid.
    BasicGeometry3D<Space> geometry;
    /// Physical time and accepted/topology/geometry/layout versions for the fields.
    FieldStamp stamp;
    /// Upper bound on the next requested duration in seconds. Zero at a finite endpoint.
    double maximum_step{};
    /// Gauge-pressure read lease owned only by the current state.
    std::optional<ReadField<typename BasicValues<Space>::const_type>> pressure;
    /// Preceding fluid level plus row maps and the last time-integration decision.
    BasicIntegrationHistory3D<Space> history;
};

/// Output allocation groups requested synchronously by the stepper.
enum class FieldGroup3D {
    density,   ///< Density only.
    pressure,  ///< Gauge pressure and pressure acceleration, allocated together.
    velocity   ///< Fluid velocity only.
};
/// Writable candidate Views valid only inside a FieldWrite3D callback. Other groups are empty.
template <class Space>
struct BasicStepOutputs3D {
    BasicValues<Space> density,  ///< Density output supplied with the density group.
        pressure;                ///< Gauge pressure output supplied with the pressure group.
    /// Pressure-only acceleration supplied with the pressure group.
    BasicAcceleration3D<Space> acceleration;
    /// Velocity output supplied with the velocity group.
    BasicVelocity3D<Space> velocity;
};
/// Synchronous writer. Failure prevents installation of the group's read leases.
template <class Space>
using BasicFieldWrite3D = std::function<Status(const BasicStepOutputs3D<Space>&)>;
/// Participant-owned allocator and lease handoff receiving a group, writer and optional eviction
/// callback. The binder reserves storage, acquires overwrite leases, runs the writer, releases
/// write access and retains read leases in the candidate. It may call evict_unused
/// once before retrying a failed reservation. Writable Views are valid within the writer call.
template <class Space>
using BasicBindFields3D = std::function<Status(FieldGroup3D, const BasicFieldWrite3D<Space>&,
                                               const std::function<bool()>& evict_unused)>;

using WcsphState3D = BasicWcsphState3D<Kokkos::HostSpace>;

/** @brief WCSPH trial evaluator borrowing execution and budget from its participant.
 *
 * Owns captured wall definitions and evictable grid and position workspace. Fluid fields and
 * geometry live in the execution space's memory space. Wall clocks and callbacks live on the host.
 * The participant owns the accepted state and handles reentry and publication. Evaluation is
 * synchronous. A failed trial can evict workspace while preserving the accepted geometry, fields
 * and derivatives.
 */
template <class ExecSpace>
class WcsphStep3D {
    using Space = typename ExecSpace::memory_space;
    using ParticleFields3D = BasicParticleFields3D<Space>;
    using Geometry3D = BasicGeometry3D<Space>;
    using CellGrid = BasicCellGrid<Space>;
    using Velocity3D = BasicVelocity3D<Space>;
    using WcsphState3D = BasicWcsphState3D<Space>;
    using BindFields3D = BasicBindFields3D<Space>;
    using StepOutputs3D = BasicStepOutputs3D<Space>;
    using Values = BasicValues<Space>;
    using DensityRate3D = BasicDensityRate3D<Space>;
    using Acceleration3D = BasicAcceleration3D<Space>;
    using StageVelocityReady3D = BasicStageVelocityReady3D<Space>;

   public:
    /// Borrow a live execution instance and budget. Both must outlive this stepper.
    WcsphStep3D(const ExecSpace& exec, const detail::ResourceBudget& budget, std::size_t max_cells,
                WcsphVerletParameters parameters);
    /** @brief Capture fluid/walls and evaluate the complete initial endpoint.
     * @param fluid All-owned fluid input geometry.
     * @param velocity Initial velocity in fluid input order.
     * @param density Initial density in fluid input order.
     * @param initial_walls Fixed and prescribed groups. Wall particles become ghost sources.
     * @param candidate Fresh destination with a participant-supplied initial stamp.
     * @param bind Synchronous participant field allocation and lease callback.
     * @return Success or input, unsupported-ownership, numerical, resource or execution failure.
     * @note The owner discards this stepper on failure, including partially captured groups.
     */
    Status initialize_state(const sph::ParticleFields3D& fluid,
                            const sph::Velocity3D::const_type& velocity,
                            const sph::Values::const_type& density,
                            const std::vector<SphBoundary::WallGroupInput3D>& initial_walls,
                            WcsphState3D& candidate, const BindFields3D& bind);
    /** @brief Build a complete endpoint without mutating the current accepted state.
     * @param interval Interval already admitted by ParticipantIF::step.
     * @param current Latest accepted state, including endpoint forces and continuity rate.
     * @param candidate Fresh destination carrying the participant's next accepted stamp.
     * @param bind Synchronous allocator/lease callback for candidate fields.
     * @return Success or the original failing stage's status. A failed trial drops position
     * workspace.
     * @pre Duration is finite, positive and within the published CFL/wall limit.
     * Interval begins at current time and its endpoint is the rounded begin + duration.
     *
     * Advance wall clocks and drift geometry, choose startup/centered/AB2 density and
     * velocity updates, then evaluate endpoint continuity and pressure acceleration.
     * Commit the new cached grid only after all stages and the next bound succeed.
     * The caller must then move old fluid leases into history and publish the candidate
     * through nonthrowing ownership moves, without further fallible work.
     */
    Status try_step(const TimeInterval& interval, const WcsphState3D& current,
                    WcsphState3D& candidate, const BindFields3D& bind);
    /// Drop reusable positions and the cached grid. Accepted geometry can rebuild them.
    void release_workspace() noexcept;

   private:
    /// Internal validation access to workspace and phase state.
    friend struct WcsphTestAccess;
    /// Owner coordinates the final nonthrowing publication and wall readback.
    template <class>
    friend class BasicWcsphParticipant3D;
    /// Shared byte reservation retained with its allocation.
    using Ticket = detail::ResourceBudget::Ticket;
    /// Pair reusable Kokkos storage with its admission lifetime.
    template <class V>
    struct Buffer {
        /// Storage reservation shared with every allocation owner.
        Ticket ticket;
        /// Managed numerical or stage storage.
        V values;
    };
    /// Reusable position storage. A reordered candidate may take ownership until its geometry is
    /// released.
    std::optional<Buffer<Velocity3D>> trial_positions_;
    /// Evict unused reusable positions. Report whether any buffer was present.
    bool release_position_buffer() noexcept;
    /// Reserve bytes, evicting unused positions and retrying once on budget exhaustion.
    Result<Ticket> reserve_storage(std::size_t bytes);

    /// Borrowed synchronous execution instance.
    const ExecSpace& exec_;
    /// Borrowed account. State and workspace allocations carry its shared tickets.
    const detail::ResourceBudget& budget_;
    /// Dense-cell capacity enforced for initial, updated and rebuilt grids.
    std::size_t max_cells_;
    /// Numerical parameters validated when the initial state is built.
    WcsphVerletParameters parameters_;
    /// Reservation for captured wall particles/groups and reported callback storage.
    Ticket wall_storage_;
    /// Captured wall ownership plus the index of its moving-group clock, if applicable.
    struct WallGroup {
        /// Stable application-supplied wall group ID.
        std::uint64_t id;
        /// Index in state wall phases for moving groups. Unused for fixed groups.
        std::size_t phase_index;
        /// Captured fixed or prescribed boundary, including reference geometry.
        std::variant<SphBoundary::FixedWall3D, SphBoundary::PrescribedMovingWall3D> boundary;
        /// Access captured reference particles for either boundary kind.
        const SphBoundary::SolidWallBoundary3D& source() const;
        /// Return the moving boundary, or null for a fixed group.
        const SphBoundary::PrescribedMovingWall3D* moving() const;
    };
    /// Budgeted stage samples indexed by moving-group phase index.
    using WallMotions = Buffer<Kokkos::View<SphBoundary::SampledWallMotion3D*, Kokkos::HostSpace>>;
    /// Captured groups with unique group IDs. Stable throughout stepping.
    std::vector<WallGroup> walls_;
    std::size_t wall_count_{},  ///< Total count of captured wall particles.
        moving_groups_{};       ///< Count of groups with a prescribed trajectory.
    /// Validate/capture wall sources and reserve group, particle and callback bytes.
    void capture_groups(const std::vector<SphBoundary::WallGroupInput3D>&);
    /// Allocate budgeted phase storage in the supplied candidate.
    WallPhases3D::non_const_type phase_storage(WcsphState3D&);
    /// Sample only nonempty moving groups at candidate clocks for the requested derivative use.
    WallMotions sample_wall_motion(const WcsphState3D& candidate, SphBoundary::WallMotionUse3D);
    /// Publish the minimum acoustic and per-group wall limit into the candidate.
    void set_next_step(WcsphState3D&, real largest_speed_squared) const;
    /// Borrowed reference-particle lookup. Valid while captured groups live.
    struct MovingWallParticle {
        /// Index of this particle's moving group in state wall phases.
        std::size_t phase_index;
        /// Reference coordinate transformed by the sampled rigid motion.
        const std::array<real, 3>& reference_position;
        /// Owning captured moving boundary.
        const SphBoundary::PrescribedMovingWall3D& boundary;
    };
    /// Find a stable wall ID in moving groups. Fixed or unknown IDs return no value.
    std::optional<MovingWallParticle> moving_wall_particle(std::uint64_t particle_id) const;
    /// Fill wall ghost positions using rigid reference transforms or unchanged fixed positions.
    void write_wall_positions(const ParticleFields3D&, const WallMotions&,
                              const Velocity3D& output) const;
    /// Read stored unwrapped moving phase by particle ID. Fixed walls report zero.
    double committed_wall_phase(std::uint64_t particle_id, const WallPhases3D&) const;

    /// Evictable neighbor cache for accepted geometry. Swapped only after a successful trial.
    std::unique_ptr<CellGrid> committed_grid_;

    /// Advance certified group clocks into candidate phases and sample their endpoint motion.
    WallMotions advance_wall_motion(const WcsphState3D&, double duration, WcsphState3D&);
    /// Drift fluid positions, set endpoint walls and update neighbors and history row mappings.
    std::unique_ptr<CellGrid> advance_positions_and_update_neighbors(const WcsphState3D&, real dt,
                                                                     const WallMotions&,
                                                                     WcsphState3D&);
    /// Select startup Euler, then up to 39 equal-step centered advances before AB2
    /// resynchronization. Return the largest candidate speed squared for the acoustic bound.
    real advance_density_and_velocity(const WcsphState3D&, double duration, WcsphState3D&,
                                      const BindFields3D&);
    /// Build a grid-slot -> owned-fluid-row map. Ghost entries are deliberately uninitialized.
    Buffer<typename Geometry3D::Indices::non_const_type> fluid_rows_by_slot(const CellGrid&);
    /// Compute endpoint continuity using fluid velocity and lazily sampled wall velocity.
    void evaluate_density_rate(WcsphState3D&, const CellGrid&, const WallMotions&);
    /// Bind endpoint gauge pressure and pressure acceleration using Adami wall sources.
    /// The initial-density flag requests initial-density validation in the pressure stage.
    void evaluate_pressure_acceleration(WcsphState3D&, const CellGrid&, const BindFields3D&,
                                        const WallMotions&, bool initial_density = false);
};
}  // namespace nexora::sph
