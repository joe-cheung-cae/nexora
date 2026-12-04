@page sph_maintainer Three-dimensional WCSPH

@tableofcontents

The single-process Kokkos WCSPH solver advances a three-dimensional fluid with
a fixed smoothing length, a Tait equation of state, constant gravity and
optional fixed or prescribed moving walls. The solver and its C++ assembly
interfaces belong to the build tree. The installed
[Simulation](@ref nexora::Simulation) and [ParticipantIF](@ref nexora::ParticipantIF)
contracts govern the synchronous lifecycle.

@section sph_particle_storage Particle storage and neighbor traversal

[ParticleFields3D](@ref nexora::sph::BasicParticleFields3D) carries aligned views of
positions, masses, stable IDs and ownership flags. Supply the
[participant](@ref nexora::sph::BasicWcsphParticipant3D) with all-owned fluid input
and initial velocity and density in that input order. Wall groups supply their
reference particles separately. The initial grid admits a single source set in
which every fluid and wall particle has a unique ID. Keep the inputs and all
solver-owned views within the Kokkos runtime lifetime.

| Index | Meaning and mapping |
| --- | --- |
| Input row | Index into the geometric fields retained by [Geometry3D](@ref nexora::sph::BasicGeometry3D) and used to rebuild the grid. |
| Sorted source slot | Index into the [CellGrid fields](@ref nexora::sph::BasicCellGrid::fields), including both fluid and wall particles. Use [sorted_to_input](@ref nexora::sph::BasicCellGrid::sorted_to_input) or [input_to_sorted](@ref nexora::sph::BasicCellGrid::input_to_sorted) to translate. |
| Owned row | Index into the stage's fluid density, rate, velocity, pressure and acceleration arrays. Map to the matching [source slot](@ref nexora::sph::BasicCellGrid::owned_slots) or [geometry input row](@ref nexora::sph::BasicGeometry3D::owned_row_to_input). |

[CellGrid](@ref nexora::sph::BasicCellGrid) uses nonperiodic cells of width `2h`,
where `h` is the configured smoothing length. A cell occupies the sorted slot
interval `[cell_begin[c], cell_begin[c + 1])`. Its immutable
[NeighborView3D](@ref nexora::sph::BasicNeighborView3D) walks nearby cells in sorted
order, excludes the center slot and reports candidates within the squared
support cutoff. Density summation adds the self term explicitly. Gradient
operators skip `q = 0` and `q >= 2` using the computed `q = r/h`.
[update_positions](@ref nexora::sph::BasicCellGrid::update_positions) takes coordinates
in the old sorted order and can reuse cell intervals when the old assignment
still holds. Use stable IDs to follow particles across a change in row order.

@section sph_spatial_operators Density, pressure and walls

The [M4 weight](@ref nexora::sph::m4_weight_3d) is dimensionless. The physical
kernel is `W = w(q)/h^3`. The
[radial derivative factor](@ref nexora::sph::m4_negative_radial_derivative_over_q_inside_support_3d)
`-(dw/dq)/q` multiplies the neighbor-minus-center displacement and `h^-5` to form
`grad_i W_ij`. Operators take geometry and values from the same stage. Each
operator documents its output order and storage requirements.

- [evaluate_density_3d](@ref nexora::sph::evaluate_density_3d) sums `m_j W_ij`
  over sources, including self, for each owned row. This is the standalone
  summation operator. The participant starts from the supplied density and
  subsequently evolves it through continuity.
- [evaluate_density_rate_3d](@ref nexora::sph::evaluate_density_rate_3d) computes
  the sum of `m_j (v_i - v_j) dot grad_i W_ij`. Fixed walls contribute zero
  velocity. Moving wall velocity is evaluated on demand in sorted slots and
  prepared once per contributing slot before the fluid rows read it.
- [TaitEos](@ref nexora::sph::TaitEos) maps fluid density `rho` to gauge pressure
  `p = B ((rho / rho0)^gamma - 1)` with `B = rho0 c0^2 / gamma`. Its inverse
  recovers wall density from a valid wall pressure.
- [wall_pressure](@ref nexora::sph::wall_pressure) computes the Adami weighted
  average of `p_j + rho_j (g - a_b) dot (x_b - x_j)` over fluid neighbors of
  wall particle `b`. [wall_coefficient](@ref nexora::sph::wall_coefficient)
  uses the inverse Tait relation for `rho_b` and supplies `p_b/rho_b^2`.
  The same stage's wall acceleration `a_b` is zero for a fixed wall.
- [evaluate_step_pressure_3d](@ref nexora::sph::evaluate_step_pressure_3d)
  writes the owned pressure and sums the symmetric pressure acceleration
  `-sum_j m_j (p_i/rho_i^2 + p_j/rho_j^2) grad_i W_ij`. The state stores the
  pressure contribution. The time integrator adds gravity separately.
  The standalone [evaluate_pressure_3d](@ref nexora::sph::evaluate_pressure_3d)
  overloads support local ghost-density reconstruction or Adami walls.

@section sph_step_publication Time integration and publication

[initialize](@ref nexora::sph::BasicWcsphParticipant3D::initialize) assembles the
initial geometry and evaluates the continuity and pressure derivatives before
publishing the first [WcsphState3D](@ref nexora::sph::BasicWcsphState3D).
[ParticipantIF::step](@ref nexora::ParticipantIF::step) admits a finite positive
request within the current constraint and checks the rounded absolute endpoint.
The interval must start at the accepted time. The solver uses the requested
duration, narrowed to `real` for particle integration, and checks wall elapsed
time in `double`.

1. [WcsphStep3D](@ref nexora::sph::WcsphStep3D) samples end-time walls and
   [drifts](@ref nexora::sph::central_difference_step::drift_positions) fluid
   positions with `x_next = x + dt * (v + 0.5 * dt * (a_p + g))` from the
   accepted fields. It updates the grid using the trial positions.
2. [IntegrationHistory3D](@ref nexora::sph::BasicIntegrationHistory3D) maps rows at
   adjacent time levels by stable ID. The [velocity](@ref nexora::sph::central_difference_step::advance_velocity)
   and [density](@ref nexora::sph::central_difference_step::advance_density)
   writers produce values in the new owned order from accepted derivatives.
3. The step recomputes the derivatives on the endpoint grid. The next bound
   is the minimum of the [acoustic CFL bound](@ref nexora::sph::central_difference_step::acoustic_step)
   `C h / (c0 + vmax)` and all moving wall limits. Empty fluid gives `vmax = 0`.
4. The participant publishes geometry, fields, history, wall phase and the next
   bound together. It transfers the preceding level's read leases and storage
   reservations to history. [Simulation::run](@ref nexora::Simulation::run)
   advances its clock and count after the participant succeeds.

For either velocity or density `Q`, let `F` be its derivative (`a_p + g` or the
density rate), `dt` the requested duration and `dt0` the previous duration.

| Step selection | Value at the next time level |
| --- | --- |
| First step (forward Euler) | `Q[n] + dt * F[n]` |
| Equal duration and fewer than 39 consecutive centered steps | `Q[n-1] + 2 * dt * F[n]` |
| Changed duration or 39 consecutive centered steps (two-step Adams–Bashforth) | `Q[n] + dt * (F[n] + dt/(2*dt0) * (F[n] - F[n-1]))` |

A failed trial preserves the accepted fields, history and time constraint.
Trial outputs may have been partly written and are discarded. Direct callers
can retry a failed step from the accepted state with an admissible duration.
[Simulation](@ref nexora::Simulation) stops on the first failed step and
retains its last accepted clock. Inspect accepted fluid rows by value with
[visit_committed_rows](@ref nexora::sph::BasicWcsphParticipant3D::visit_committed_rows)
and wall particles by stable ID with
[read_committed_wall](@ref nexora::sph::BasicWcsphParticipant3D::read_committed_wall).
[release_workspace](@ref nexora::sph::BasicWcsphParticipant3D::release_workspace)
evicts reusable position storage and the derived grid cache. The next trial
can rebuild from the accepted geometry. Close the participant with
[finalize](@ref nexora::sph::BasicWcsphParticipant3D::finalize) while Kokkos is active.

@section sph_prescribed_walls Prescribed wall motion

[WallGroupInput3D](@ref nexora::sph::SphBoundary::WallGroupInput3D) pairs wall
reference particles with an optional trajectory. A group without a trajectory
is [fixed](@ref nexora::sph::SphBoundary::FixedWall3D).
[PrescribedWallTrajectory3D](@ref nexora::sph::SphBoundary::PrescribedWallTrajectory3D)
provides a finite positive sampling limit and a repeatable callback for the
absolute translation, fixed-axis rotation and physical time derivatives of a
group. The solver samples each nonempty moving group once per stage and
[transforms the reference particles](@ref nexora::sph::SphBoundary::SampledWallMotion3D).
The stage uses positions for geometry, velocities for continuity, and
accelerations for Adami pressure. Wall-only stages consume geometry alone.

Each accepted moving group retains its elapsed time and certified next limit.
[Advancing the elapsed time](@ref nexora::sph::SphBoundary::PrescribedMovingWall3D::advance_certified_time)
checks the actual rounded increment against the accepted limit and the
declared time resolution. For a finite trajectory the closed right endpoint
may be accepted, leaving a zero next bound. The callback's scalar phase is
periodic when configured. The elapsed time remains unwrapped, and committed
readback returns the unwrapped phase.

[PrescribedMotion](@ref nexora::app::PrescribedMotion) is the application-side
expression adapter. Pose mode uses the first and second derivatives of the
pose. Velocity mode advances pose with the accepted rates by forward Euler
and evaluates the rates and their derivatives at the endpoint. Expressions
use physical time `t`. Keep the adapter alive for every copy of its trajectory
and synchronize its initial physical time and requested durations with SPH.

1. Obtain a [trajectory](@ref nexora::app::PrescribedMotion::trajectory) and
   include it in the wall group before participant initialization.
2. For each attempted step, [prepare](@ref nexora::app::PrescribedMotion::prepare)
   the motion with the same requested duration before stepping the participant.
3. After successful SPH publication, [commit](@ref nexora::app::PrescribedMotion::commit)
   the prepared motion. On a failed step, [discard](@ref nexora::app::PrescribedMotion::discard)
   the prepared endpoint and retain the accepted motion for a possible retry.

The repository's `docs/theory/wcsph.pdf` derives the numerical schemes.
`validation/sph/` records per-profile validation and measured errors.
