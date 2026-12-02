#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <solver/SolverErrors.hpp>
#include <stdexcept>
#include <string>

namespace nexora {
namespace {

TEST(SolverErrors, PreservesReturnedStatusAndMoveOnlyValue) {
    const auto compute = [](bool available) -> Result<std::unique_ptr<int>> {
        try {
            if (!available)
                return Status{StatusCode::unsupported, "unavailable"};
            return std::make_unique<int>(7);
        }
        NEXORA_SOLVER_CATCH("allocation failed", "execution failed")
    };
    auto value = compute(true);
    ASSERT_TRUE(value.ok());
    EXPECT_EQ(*solver::require(std::move(value)), 7);
    const auto failure = compute(false);
    EXPECT_EQ(failure.status().code(), StatusCode::unsupported);
    EXPECT_EQ(failure.status().message(), "unavailable");
}

TEST(SolverErrors, ReportsTheThrowAndRequireCallSitesInDiagnosticBuilds) {
    int throw_line = 0, require_line = 0;
    const auto bind = [&]() -> Status {
        try {
            require_line = __LINE__ + 1;
            solver::require(Result<int>{Status{StatusCode::invalid_state, "cannot bind density"}});
            return {};
        } catch (const std::exception&) {
            return {StatusCode::execution_failure, "native binding failure"};
        }
    };
    const auto step = [&](bool invalid_density) -> Status {
        try {
            if (invalid_density) {
                throw_line = __LINE__ + 1;
                solver::raise({StatusCode::numerical_failure, "invalid trial density"});
            }
            return bind();
        }
        NEXORA_SOLVER_CATCH("allocation failed", "step failed", solver::StepContext{7, 0.25})
    };

    ::testing::internal::CaptureStderr();
    const auto density = step(true);
    const auto binding = step(false);
    const auto diagnostics = ::testing::internal::GetCapturedStderr();
    EXPECT_EQ(density.code(), StatusCode::numerical_failure);
    EXPECT_EQ(density.message(), "invalid trial density");
    EXPECT_EQ(binding.code(), StatusCode::invalid_state);
    EXPECT_EQ(binding.message(), "cannot bind density");
    if (NEXORA_TEST_DETAILED_ERRORS) {
        EXPECT_EQ(std::count(diagnostics.begin(), diagnostics.end(), '\n'), 2);
        for (int line : {throw_line, require_line})
            EXPECT_NE(diagnostics.find("solver_error_tests.cpp:" + std::to_string(line) + ":"),
                      std::string::npos)
                << diagnostics;
        EXPECT_NE(diagnostics.find("step=7 time=0.25: invalid trial density"), std::string::npos);
        EXPECT_NE(diagnostics.find("step=7 time=0.25: cannot bind density"), std::string::npos);
    } else {
        EXPECT_TRUE(diagnostics.empty()) << diagnostics;
    }
}

TEST(SolverErrors, MapsNativeExceptionsAndPropagatesUnmatchedTypes) {
    const auto run = [](auto operation, const char* execution_message) -> Result<int> {
        try {
            return operation();
        }
        NEXORA_SOLVER_CATCH("no storage", execution_message)
    };
    const auto allocation = run([]() -> int { throw std::bad_alloc{}; }, "solver failed");
    EXPECT_EQ(allocation.status().code(), StatusCode::resource_exhausted);
    EXPECT_EQ(allocation.status().message(), "no storage");
    const auto failed = []() -> int { throw std::runtime_error("original detail"); };
    const auto execution = run(failed, "solver failed");
    EXPECT_EQ(execution.status().code(), StatusCode::execution_failure);
    EXPECT_EQ(execution.status().message(), "solver failed");
    EXPECT_EQ(run(failed, nullptr).status().message(), "original detail");
    EXPECT_THROW(run([]() -> int { throw 7; }, nullptr), int);
}

TEST(SolverErrors, RejectsSuccessfulStatusAtTheThrowSite) {
    EXPECT_THROW(solver::raise(Status{}), std::invalid_argument);
}

}  // namespace
}  // namespace nexora
