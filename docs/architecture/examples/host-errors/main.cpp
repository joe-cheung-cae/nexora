#include <cmath>
#include <solver/SolverErrors.hpp>
#include <utility>

namespace {
using namespace nexora;

Status publish_density(double& accepted, Result<double> candidate, solver::StepContext step) {
    try {
        const double density = solver::require(std::move(candidate));
        if (!(density > 0 && std::isfinite(density)))
            solver::raise(
                {StatusCode::numerical_failure, "trial density must be finite and positive"});
        accepted = density;
        return {};
    }
    NEXORA_SOLVER_CATCH("cannot allocate density", "cannot publish density", step)
}
}  // namespace

int main() {
    using namespace nexora;
    double accepted = 1000;
    if (!publish_density(accepted, 1050., {1, 0.25}).ok() || accepted != 1050)
        return 1;

    auto invalid = publish_density(accepted, -1., {2, 0.5});
    if (invalid.code() != StatusCode::numerical_failure || accepted != 1050)
        return 1;

    Status unavailable{StatusCode::invalid_state, "density field is read-only"};
    auto refused = publish_density(accepted, unavailable, {2, 0.5});
    return refused.code() == unavailable.code() && refused.message() == unavailable.message() &&
                   accepted == 1050
               ? 0
               : 1;
}
