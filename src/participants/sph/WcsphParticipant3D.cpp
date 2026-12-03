#include "WcsphParticipant3D.hpp"

#include <cmath>
#include <data/EntityCapacity.hpp>
#include <data/FieldIssuer.hpp>
#include <exception>
#include <new>
#include <solver/SolverErrors.hpp>
#include <string>
#include <type_traits>
#include <utility>

namespace nexora::sph {
namespace {

using solver::require;

constexpr auto allocation_message = "cannot allocate 3D SPH participant state";
constexpr auto execution_message = "3D SPH participant operation failed";

FieldDescriptor particle_field(FieldId id, const char* name, const char* units,
                               std::size_t components, FieldAccess access) {
    FieldDescriptor field;
    field.id = id;
    field.name = name;
    field.domain_id = DomainId{1};
    field.association = Association::particle;
    field.entity_set = "sph_owned";
    field.units = units;
    field.components = components;
    field.ownership = FieldOwnership::owned;
    field.access = access;
    return field;
}

FieldDescriptor density_field(FieldAccess access) {
    auto field = particle_field(FieldId{3}, "density", "kg/m^3", 1, access);
    field.measure = MeasureSemantics::density;
    return field;
}

FieldDescriptor pressure_field(FieldAccess access) {
    auto field = particle_field(FieldId{4}, "pressure", "Pa", 1, access);
    field.pressure_convention = "gauge";
    return field;
}

FieldDescriptor acceleration_field(FieldAccess access) {
    auto field = particle_field(FieldId{5}, "pressure_acceleration", "m/s^2", 3, access);
    field.reference_frame = "grid_cartesian";
    field.tensor_interpretation = "vector";
    return field;
}

FieldDescriptor velocity_field(FieldAccess access) {
    auto field = particle_field(FieldId{6}, "velocity", "m/s", 3, access);
    field.reference_frame = "grid_cartesian";
    field.tensor_interpretation = "vector";
    return field;
}

template <class View>
auto owned_axes(const View& values) {
    if constexpr (View::rank() == 1)
        return std::array{detail::FieldAxis{values.extent(0)}};
    else
        return std::array{detail::FieldAxis{values.extent(0)}, detail::FieldAxis{3, true}};
}

template <class ExecSpace, class View>
auto read_field(const View& values, FieldDescriptor descriptor, const FieldStamp& stamp) {
    auto issuer = require(detail::FieldIssuer::create_at_validated_time<ExecSpace>(values, stamp));
    const auto axes = owned_axes(values);
    const detail::FieldBindingSpec spec{Association::particle, descriptor.units, axes};
    return require(issuer.template read<ExecSpace>(values, descriptor, issuer.stamp(), spec));
}

template <class ExecSpace, class View>
auto write_field(const View& values, FieldDescriptor descriptor, FieldStamp stamp) {
    stamp.accepted = false;
    auto issuer = require(detail::FieldIssuer::create_at_validated_time<ExecSpace>(values, stamp));
    const auto axes = owned_axes(values);
    const detail::FieldBindingSpec spec{Association::particle, descriptor.units, axes};
    return require(issuer.template write<ExecSpace>(values, descriptor, issuer.stamp(), spec,
                                                    FieldAccess::overwrite));
}

template <class View, class ExecSpace>
View allocate(const ExecSpace& exec, const char* label, std::size_t rows) {
    return View(Kokkos::view_alloc(exec, Kokkos::WithoutInitializing, std::string(label)), rows);
}

// Reject callback reentry until scope exit, including failure exits. Callers serialize threads.
struct ActiveScope {
    explicit ActiveScope(bool& active) : active(active) {
        active = true;
    }
    ~ActiveScope() {
        active = false;
    }
    bool& active;
};

template <class View>
std::array<real, 3> vector_at(const View& values, std::size_t row) {
    return {values(row, 0), values(row, 1), values(row, 2)};
}

}  // namespace

template <class ExecSpace>
BasicWcsphParticipant3D<ExecSpace>::BasicWcsphParticipant3D(ParticleFields3D fluid,
                                                            std::size_t max_cells,
                                                            WcsphVerletParameters parameters,
                                                            Velocity3D::const_type velocity,
                                                            Values::const_type density,
                                                            ParticipantId id, ResourceLimits limits)
    : initial_(std::move(fluid)),
      max_cells_(max_cells),
      parameters_(parameters),
      initial_velocity_(std::move(velocity)),
      initial_density_(std::move(density)),
      id_(id),
      budget_(limits) {}

template <class ExecSpace>
BasicWcsphParticipant3D<ExecSpace>::BasicWcsphParticipant3D(
    ParticleFields3D fluid, std::size_t max_cells, WcsphVerletParameters parameters,
    Velocity3D::const_type velocity, Values::const_type density, FixedWallParticles3D walls,
    ParticipantId id, ResourceLimits limits)
    : BasicWcsphParticipant3D(std::move(fluid), max_cells, parameters, std::move(velocity),
                              std::move(density), id, limits) {
    initial_walls_.push_back({0, std::move(walls), std::nullopt});
}

template <class ExecSpace>
BasicWcsphParticipant3D<ExecSpace>::BasicWcsphParticipant3D(
    ParticleFields3D fluid, std::size_t max_cells, WcsphVerletParameters parameters,
    Velocity3D::const_type velocity, Values::const_type density,
    std::vector<SphBoundary::WallGroupInput3D> walls, ParticipantId id, ResourceLimits limits)
    : BasicWcsphParticipant3D(std::move(fluid), max_cells, parameters, std::move(velocity),
                              std::move(density), id, limits) {
    initial_walls_ = std::move(walls);
}

template <class ExecSpace>
auto BasicWcsphParticipant3D<ExecSpace>::bind_fields(WcsphState3D& candidate) const
    -> BindFields3D {
    using Values = BasicValues<Space>;
    using Velocity3D = BasicVelocity3D<Space>;
    using Acceleration3D = BasicAcceleration3D<Space>;
    using FieldWrite3D = BasicFieldWrite3D<Space>;
    using StepOutputs3D = BasicStepOutputs3D<Space>;
    return [this, &candidate](FieldGroup3D group, const FieldWrite3D& write,
                              const std::function<bool()>& evict_unused) -> Status {
        try {
            const auto rows = candidate.geometry.owned_row_to_input.extent(0);
            const auto& stamp = candidate.stamp;
            const auto reserve = [&](std::size_t components) {
                const auto bytes = rows * components * sizeof(real);
                auto storage = budget_.reserve(bytes);
                if (!storage.ok() && evict_unused && evict_unused())
                    storage = budget_.reserve(bytes);
                return require(std::move(storage));
            };
            const auto write_fields = [&](const StepOutputs3D& outputs) {
                auto status = write(outputs);
                exec_->fence("sph.participant3d.field_write_complete");
                return status;
            };
            switch (group) {
                case FieldGroup3D::density: {
                    auto storage = reserve(1);
                    const auto values = allocate<Values>(*exec_, "sph.participant3d.density", rows);
                    {
                        const auto grant = write_field<ExecSpace>(
                            values, density_field(FieldAccess::overwrite), stamp);
                        StepOutputs3D outputs;
                        outputs.density = grant.view();
                        if (auto status = write_fields(outputs); !status.ok())
                            return status;
                    }
                    // End overwrite access before issuing the candidate's persistent read lease.
                    auto field = read_field<ExecSpace>(typename Values::const_type(values),
                                                       density_field(FieldAccess::read), stamp);
                    candidate.density_storage = std::move(storage);
                    candidate.density.emplace(std::move(field));
                    return {};
                }
                case FieldGroup3D::pressure: {
                    auto pressure_storage = reserve(1);
                    auto acceleration_storage = reserve(3);
                    const auto values =
                        allocate<Values>(*exec_, "sph.participant3d.pressure", rows);
                    const auto force = allocate<Acceleration3D>(
                        *exec_, "sph.participant3d.pressure_acceleration", rows);
                    {
                        const auto pressure = write_field<ExecSpace>(
                            values, pressure_field(FieldAccess::overwrite), stamp);
                        const auto acceleration = write_field<ExecSpace>(
                            force, acceleration_field(FieldAccess::overwrite), stamp);
                        StepOutputs3D outputs;
                        outputs.pressure = pressure.view();
                        outputs.acceleration = acceleration.view();
                        if (auto status = write_fields(outputs); !status.ok())
                            return status;
                    }
                    auto pressure = read_field<ExecSpace>(typename Values::const_type(values),
                                                          pressure_field(FieldAccess::read), stamp);
                    auto acceleration =
                        read_field<ExecSpace>(typename Acceleration3D::const_type(force),
                                              acceleration_field(FieldAccess::read), stamp);
                    candidate.pressure_storage = std::move(pressure_storage);
                    candidate.acceleration_storage = std::move(acceleration_storage);
                    candidate.pressure.emplace(std::move(pressure));
                    candidate.acceleration.emplace(std::move(acceleration));
                    return {};
                }
                case FieldGroup3D::velocity:
                    break;
            }
            auto storage = reserve(3);
            const auto values = allocate<Velocity3D>(*exec_, "sph.participant3d.velocity", rows);
            {
                const auto grant =
                    write_field<ExecSpace>(values, velocity_field(FieldAccess::overwrite), stamp);
                StepOutputs3D outputs;
                outputs.velocity = grant.view();
                if (auto status = write_fields(outputs); !status.ok())
                    return status;
            }
            auto velocity = read_field<ExecSpace>(typename Velocity3D::const_type(values),
                                                  velocity_field(FieldAccess::read), stamp);
            candidate.velocity_storage = std::move(storage);
            candidate.velocity.emplace(std::move(velocity));
            return {};
        } catch (const std::bad_alloc&) {
            return {StatusCode::resource_exhausted, allocation_message};
        } catch (const std::exception&) {
            return {StatusCode::execution_failure, execution_message};
        }
    };
}

template <class ExecSpace>
TimeConstraint BasicWcsphParticipant3D<ExecSpace>::time_constraint() const {
    if (!accepted_)
        return {.available = false};
    return {.maximum_step = accepted_->maximum_step};
}

template <class ExecSpace>
Status BasicWcsphParticipant3D<ExecSpace>::initialize(double time) {
    if (!std::isfinite(time))
        return {StatusCode::invalid_argument, "invalid 3D SPH initial time"};
    return initialize_at_finite_time(time);
}

template <class ExecSpace>
Status BasicWcsphParticipant3D<ExecSpace>::initialize_at_finite_time(double time) {
    if (finalized_ || accepted_ || active_ || !Kokkos::is_initialized())
        return {StatusCode::invalid_state,
                "3D SPH initialization requires a new participant and active Kokkos"};

    const ActiveScope evaluation(active_);
    const auto result = [&]() -> Status {
        try {
            step_.emplace(exec_.emplace(), budget_, max_cells_, parameters_);
            auto candidate = std::make_unique<WcsphState3D>();
            auto& stamp = candidate->stamp;
            stamp.accepted = true;
            stamp.time.physical_time = stamp.valid_from = stamp.valid_until = time;
            if (auto status =
                    step_->initialize_state(initial_, initial_velocity_, initial_density_,
                                            initial_walls_, *candidate, bind_fields(*candidate));
                !status.ok())
                return status;
            accepted_ = std::move(candidate);
            initial_ = {};
            initial_velocity_ = {};
            initial_density_ = {};
            decltype(initial_walls_){}.swap(initial_walls_);
            return {};
        }
        NEXORA_SOLVER_CATCH(allocation_message, execution_message)
    }();
    // Inputs remain retained on failure, allowing initialization to be retried with a fresh
    // stepper.
    if (!result.ok()) {
        step_.reset();
        exec_.reset();
    }
    return result;
}

template <class ExecSpace>
Status BasicWcsphParticipant3D<ExecSpace>::do_step(const TimeInterval& interval) {
    if (!idle_with_state())
        return {StatusCode::invalid_state, "3D SPH step requires an idle initialized participant"};
    if (interval.begin != accepted_->stamp.time.physical_time)
        return {StatusCode::invalid_argument, "3D SPH step must begin at the accepted time"};

    const ActiveScope evaluation(active_);
    try {
        auto candidate = std::make_unique<WcsphState3D>();
        auto& stamp = candidate->stamp;
        stamp.accepted = true;
        stamp.accepted_version =
            require(detail::checked_next_version(accepted_->stamp.accepted_version));
        stamp.time = {interval.end, stamp.accepted_version.value(), 0, 0};
        stamp.valid_from = stamp.valid_until = interval.end;
        if (auto status =
                step_->try_step(interval, *accepted_, *candidate, bind_fields(*candidate));
            !status.ok())
            return status;
        // Transfer the old read leases with their allocations only after every trial operation
        // succeeds.
        static_assert(std::is_nothrow_move_assignable_v<BasicFluidTimeLevel3D<Space>>);
        static_cast<BasicFluidTimeLevel3D<Space>&>(candidate->history) = std::move(*accepted_);
        accepted_ = std::move(candidate);
        return {};
    }
    NEXORA_SOLVER_CATCH(allocation_message, execution_message)
}

template <class ExecSpace>
Status BasicWcsphParticipant3D<ExecSpace>::finalize() {
    if (finalized_ || active_)
        return {StatusCode::invalid_state,
                "3D SPH cannot finalize during an active operation or after closing"};
    accepted_.reset();
    step_.reset();
    initial_ = {};
    initial_velocity_ = {};
    initial_density_ = {};
    decltype(initial_walls_){}.swap(initial_walls_);
    exec_.reset();
    finalized_ = true;
    return {};
}

template <class ExecSpace>
Status BasicWcsphParticipant3D<ExecSpace>::visit_committed_rows(
    const std::function<void(CommittedRow3D)>& visit) const {
    if (!idle_with_state())
        return {StatusCode::invalid_state, "3D SPH committed rows are unavailable"};
    const ActiveScope access(active_);
    try {
        const auto& state = *accepted_;
        const auto& geometry = state.geometry;
        const auto& fields = geometry.fields();
        const auto host = [&](const auto& source) {
            return require(stage_copy<Kokkos::HostSpace>(*exec_, source, budget_));
        };
        const auto ids = host(fields.ids);
        const auto mass = host(fields.mass);
        const auto position = host(fields.position);
        const auto density = host(state.density->view());
        const auto pressure = host(state.pressure->view());
        const auto acceleration = host(state.acceleration->view());
        const auto velocity = host(state.velocity->view());
        const auto rows = host(geometry.owned_row_to_input);
        try {
            for (std::size_t row = 0; row < rows.view.extent(0); ++row) {
                const auto slot = rows.view(row);
                visit({ids.view(slot), mass.view(slot), vector_at(position.view, slot),
                       density.view(row), pressure.view(row), vector_at(acceleration.view, row),
                       vector_at(velocity.view, row)});
            }
        } catch (...) {
            return {StatusCode::execution_failure, "3D SPH committed row callback failed"};
        }
        return {};
    }
    NEXORA_SOLVER_CATCH(allocation_message, execution_message)
}

template <class ExecSpace>
Result<WallValue3D> BasicWcsphParticipant3D<ExecSpace>::read_committed_wall(
    std::uint64_t id) const {
    if (!idle_with_state())
        return Status{StatusCode::invalid_state, "3D SPH committed wall is unavailable"};
    const ActiveScope access(active_);
    const auto& state = *accepted_;
    const auto& fields = state.geometry.fields();
    try {
        const auto ids = require(stage_copy<Kokkos::HostSpace>(*exec_, fields.ids, budget_));
        const auto ghost = require(stage_copy<Kokkos::HostSpace>(*exec_, fields.ghost, budget_));
        for (std::size_t slot = 0; slot < ids.view.extent(0); ++slot) {
            if (ghost.view(slot) && ids.view(slot) == id) {
                const auto mass =
                    require(stage_copy<Kokkos::HostSpace>(*exec_, fields.mass, budget_));
                const auto position =
                    require(stage_copy<Kokkos::HostSpace>(*exec_, fields.position, budget_));
                return WallValue3D{id, mass.view(slot), vector_at(position.view, slot), state.stamp,
                                   step_->committed_wall_phase(id, state.wall_phases)};
            }
        }
        return Status{StatusCode::invalid_argument, "3D SPH wall ID is unknown"};
    }
    NEXORA_SOLVER_CATCH(allocation_message, execution_message)
}

template <class ExecSpace>
Status BasicWcsphParticipant3D<ExecSpace>::release_workspace() {
    if (!idle_with_state())
        return {StatusCode::invalid_state, "3D SPH workspace release requires an idle participant"};
    step_->release_workspace();
    return {};
}

template <class ExecSpace>
bool BasicWcsphParticipant3D<ExecSpace>::idle_with_state() const {
    return accepted_ && !active_;
}

template class BasicWcsphParticipant3D<Kokkos::DefaultHostExecutionSpace>;
#ifdef KOKKOS_ENABLE_OPENMP
template class BasicWcsphParticipant3D<Kokkos::Serial>;
#endif
#ifdef KOKKOS_ENABLE_CUDA
template class BasicWcsphParticipant3D<Kokkos::Cuda>;
#endif

}  // namespace nexora::sph
