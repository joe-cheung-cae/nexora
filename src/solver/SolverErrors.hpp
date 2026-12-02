#pragma once

#include <cinttypes>
#include <cstdio>
#include <exception>
#include <new>
#include <nexora/core/Result.hpp>
#include <optional>
#include <source_location>
#include <stdexcept>
#include <utility>

namespace nexora::solver {

struct StepContext {
    std::uint64_t number;
    double end_time;
};

namespace detail {
// A field binding can catch native exceptions and let a domain failure reach the step boundary.
struct Failure {
    Status status;
    std::source_location origin;

    Status take_status([[maybe_unused]] std::optional<StepContext> step = {}) {
#if NEXORA_SOLVER_DIAGNOSTICS
        if (step)
            std::fprintf(stderr, "%s:%" PRIuLEAST32 ": %s: step=%" PRIu64 " time=%.17g: %s\n",
                         origin.file_name(), origin.line(), origin.function_name(), step->number,
                         step->end_time, status.message().c_str());
        else
            std::fprintf(stderr, "%s:%" PRIuLEAST32 ": %s: %s\n", origin.file_name(), origin.line(),
                         origin.function_name(), status.message().c_str());
#endif
        return std::move(status);
    }
};
}  // namespace detail

#if NEXORA_SOLVER_DIAGNOSTICS
#define NEXORA_SOLVER_CALL_SITE ::std::source_location::current()
#else
#define NEXORA_SOLVER_CALL_SITE \
    ::std::source_location {}
#endif

[[noreturn]] inline void raise(Status status,
                               std::source_location origin = NEXORA_SOLVER_CALL_SITE) {
    if (status.ok())
        throw std::invalid_argument("cannot raise a successful Status");
    throw detail::Failure{std::move(status), origin};
}

inline void require(Status status, std::source_location origin = NEXORA_SOLVER_CALL_SITE) {
    if (!status.ok())
        raise(std::move(status), origin);
}

template <class T>
T require(Result<T> result, std::source_location origin = NEXORA_SOLVER_CALL_SITE) {
    if (!result.ok())
        raise(result.status(), origin);
    return std::move(result).value();
}

#undef NEXORA_SOLVER_CALL_SITE

}  // namespace nexora::solver

// Append to a native try block in a function returning Status or Result<T>.
#define NEXORA_SOLVER_CATCH(allocation_message, execution_message, ...)                          \
    catch (::nexora::solver::detail::Failure & nexora_failure) {                                 \
        return nexora_failure.take_status(__VA_ARGS__);                                          \
    }                                                                                            \
    catch (const ::std::bad_alloc&) {                                                            \
        return ::nexora::Status{::nexora::StatusCode::resource_exhausted, (allocation_message)}; \
    }                                                                                            \
    catch (const ::std::exception& nexora_exception) {                                           \
        const char* const nexora_message = (execution_message);                                  \
        return ::nexora::Status{::nexora::StatusCode::execution_failure,                         \
                                nexora_message ? nexora_message : nexora_exception.what()};      \
    }
