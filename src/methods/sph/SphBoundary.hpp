#pragma once

/// @file
/// Particle input and immutable reference data for SPH solid boundaries.

#include <array>
#include <nexora/core/Result.hpp>

#include "ParticleFields3D.hpp"

namespace nexora::sph {

template <class ExecutionSpace>
class WcsphStep3D;

/// @brief Same-length host input columns for one fixed or moving wall group.
/// The step owner captures these views into its own sorted reference records.
struct FixedWallParticles3D {
    /// Static coordinates for a fixed wall, or undeformed reference coordinates for a moving wall.
    decltype(ParticleFields3D::position) position;
    /// Finite positive mass of each wall source in input order.
    decltype(ParticleFields3D::mass) mass;
    /// Stable IDs in input order, unique across the assembled fluid and wall geometry.
    decltype(ParticleFields3D::ids) ids;
};

/// Solid wall reference data and prescribed motion used by the SPH step owner.
namespace SphBoundary {

/// Original geometry of one wall particle, indexed by stable ID within its group.
struct WallParticle3D {
    std::uint64_t id;  ///< Stable source identity, preserved through grid sorting.
    std::array<real, 3> reference_position;  ///< Fixed or undeformed coordinates.
    real mass;                               ///< Source mass, invariant under prescribed motion.
};

/// @brief Wall trajectory time stored in double precision.
/// Separate origin and duration let elapsed time advance even with a large phase origin.
/// Phase reconstruction and optional folding happen at sampling.
struct WallTrajectoryTime3D {
    double initial_phase{},  ///< Unwrapped phase at initialization.
        elapsed{};           ///< Elapsed physical time since initialization.
};

/// Immutable host reference records shared by fixed and moving solid walls.
class SolidWallBoundary3D {
   public:
    /// Read-only host storage for reference records sorted by unique stable ID.
    using ParticleView = Kokkos::View<const WallParticle3D*, Kokkos::HostSpace>;

    /// Borrow the boundary's ID-sorted reference view.
    const ParticleView& particles() const {
        return particles_;
    }
    /// Look up a stable ID by binary search. Return null when the ID is absent.
    /// A returned pointer is valid while the reference allocation is retained.
    const WallParticle3D* find(std::uint64_t id) const;

   protected:
    /// Retain a pre-sorted, read-only particle view by handle.
    /// @pre The records have unique IDs in ascending order and stay immutable.
    explicit SolidWallBoundary3D(ParticleView sorted_particles);

   private:
    /// Only the step owner constructs reference records from caller input.
    template <class>
    friend class ::nexora::sph::WcsphStep3D;
    /// Capture ID-sorted reference records from the input views on the CPU instance.
    /// Reject mismatched extents, missing storage and nonfinite moving reference coordinates.
    /// The initial grid validates masses, fixed coordinates and uniqueness across all groups.
    /// Moving coordinates are checked here because they enter trajectory arithmetic first.
    /// @param exec Active Kokkos CPU execution instance, completed before host reference access.
    /// @param input Reference particle columns captured for solver assembly.
    /// @param moving Whether to check the reference coordinates before trajectory use.
    /// @return The captured reference view, or `StatusCode::invalid_argument` for invalid input.
    template <class ExecutionSpace>
    static Result<ParticleView> capture_for_grid(const ExecutionSpace& exec,
                                                 const FixedWallParticles3D& input, bool moving);
    ParticleView particles_;  ///< Retained reference records in ascending ID order.
};

/// Boundary whose reference particles remain at their supplied coordinates.
class FixedWall3D final : public SolidWallBoundary3D {
   public:
    /// Retain reference records with unique IDs in ascending order.
    explicit FixedWall3D(ParticleView sorted_particles);
};

}  // namespace SphBoundary
}  // namespace nexora::sph
