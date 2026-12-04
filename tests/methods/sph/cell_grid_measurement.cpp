#include <Kokkos_Core.hpp>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <participants/ResourceBudget.hpp>
#include <random>
#include <set>
#include <string_view>
#include <type_traits>

#include "cell_grid_oracle.hpp"

#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

#ifdef NEXORA_GRID_MEASUREMENT_NVTX
#include <nvtx3/nvToolsExt.h>
#endif

namespace {
using namespace nexora;
using namespace sph_test;

constexpr std::size_t side = 16;
constexpr std::size_t particle_count = side * side * side;
constexpr std::size_t particle_stride =
    4 * sizeof(real) + sizeof(std::uint64_t) + sizeof(std::uint8_t);
constexpr int samples = 5;

void reset_host_rss_peak() {
#ifdef __linux__
    const auto handle = ::open("/proc/self/clear_refs", O_WRONLY | O_CLOEXEC);
    if (handle >= 0) {
        const auto written = ::write(handle, "5\n", 2);
        ::close(handle);
        if (written == 2)
            return;
    }
    throw std::runtime_error("cannot reset the process VmHWM via /proc/self/clear_refs");
#else
    throw std::runtime_error("per-sample host RSS requires Linux procfs");
#endif
}

std::size_t host_rss_peak_kib() {
#ifdef __linux__
    constexpr std::string_view key = "\nVmHWM:";
    constexpr auto error = "cannot read the process VmHWM from /proc/self/status";
    const auto handle = ::open("/proc/self/status", O_RDONLY | O_CLOEXEC);
    if (handle < 0)
        throw std::runtime_error(error);
    char buffer[4096];
    const auto count = ::read(handle, buffer, sizeof(buffer));
    ::close(handle);
    if (count <= 0)
        throw std::runtime_error(error);
    const std::string_view status(buffer, static_cast<std::size_t>(count));
    const auto line = status.find(key);
    if (line == std::string_view::npos)
        throw std::runtime_error(error);
    const auto start = status.find_first_not_of(" \t", line + key.size());
    if (start == std::string_view::npos)
        throw std::runtime_error(error);
    std::size_t peak{};
    const auto last = status.data() + status.size();
    const auto result = std::from_chars(status.data() + start, last, peak);
    if (result.ec != std::errc{} || !std::string_view(result.ptr, last).starts_with(" kB\n"))
        throw std::runtime_error(error);
    return peak;
#else
    throw std::runtime_error("per-sample host RSS requires Linux procfs");
#endif
}

std::vector<Particle> make_input() {
    std::vector<Particle> particles(particle_count);
    for (std::size_t i = 0; i < particle_count; ++i) {
        particles[i] = {{real(i % side) / 4 - 2, real(i / side % side) / 4 - 2,
                         real(i / (side * side)) / 4 - 2},
                        real(1 + i % 7) / 4,
                        (static_cast<std::uint64_t>(i) + 1) * (std::uint64_t{1} << 32) + 23,
                        static_cast<std::uint8_t>(i % 31 != 0)};
    }
    std::mt19937 random(32091);
    std::shuffle(particles.begin(), particles.end(), random);
    return particles;
}

template <class TargetSpace, class ExecSpace, class View>
auto copy_to(const ExecSpace& exec, const View& source) {
    if constexpr (std::is_same_v<TargetSpace, typename View::memory_space>) {
        return source;
    } else {
        auto destination = [&] {
            if constexpr (std::is_same_v<TargetSpace, Kokkos::HostSpace>)
                return Kokkos::create_mirror(Kokkos::WithoutInitializing, TargetSpace{}, source);
            else
                return Kokkos::create_mirror(
                    Kokkos::view_alloc(exec, TargetSpace{}, Kokkos::WithoutInitializing), source);
        }();
        Kokkos::deep_copy(exec, destination, source);
        return destination;
    }
}

template <class ExecSpace>
auto place_fields(const ExecSpace& exec, const Fields& host) {
    using Space = typename ExecSpace::memory_space;
    return sph::BasicParticleFields3D<Space>{
        copy_to<Space>(exec, host.position), copy_to<Space>(exec, host.mass),
        copy_to<Space>(exec, host.ids), copy_to<Space>(exec, host.ghost)};
}

template <class ExecSpace>
void report_analytic_density(const ExecSpace& exec) {
    using Host = Kokkos::HostSpace;
    using Grid = sph::BasicCellGrid<typename ExecSpace::memory_space>;
    const auto particles = analytic_density_input();
    const Fields host(particles);
    const auto input = place_fields(exec, host);
    const auto grid = checked(Grid::build(exec, input, 1, {}, analytic_density_smoothing_length));
    const auto density = density_values(exec, grid.neighbors());
    const auto ids = copy_to<Host>(exec, grid.fields().ids);
    const auto slots = copy_to<Host>(exec, grid.owned_slots());
    const auto rho = copy_to<Host>(exec, density);
    exec.fence("measurement.analytic_results_ready");

    const auto expected = analytic_density_expected();
    std::cout << "analytic_expected_density=" << expected
              << " analytic_relative_bound=" << density_relative_tolerance(1) << '\n';
    if (slots.extent(0) != particles.size())
        throw std::runtime_error("analytic density has an unexpected owned row count");
    for (std::size_t row = 0; row < slots.extent(0); ++row) {
        if (slots(row) >= ids.extent(0))
            throw std::runtime_error("analytic owned row maps outside the source slots");
        const auto deviation = static_cast<long double>(rho(row)) - expected;
        if (!std::isfinite(rho(row)) ||
            std::abs(deviation) > density_relative_tolerance(1) * expected)
            throw std::runtime_error("analytic density differs from 10/pi");
        std::cout << "analytic_id=" << ids(slots(row)) << " density=" << rho(row)
                  << " signed_error=" << deviation
                  << " relative_error=" << std::abs(deviation) / expected << '\n';
    }
}

template <class ExecSpace>
int run(const ExecSpace& exec, bool measure_host_rss) {
    using Space = typename ExecSpace::memory_space;
    using Host = Kokkos::HostSpace;
    using Grid = sph::BasicCellGrid<Space>;
    using Clock = std::chrono::steady_clock;
    constexpr bool copy_required = !std::is_same_v<Space, Host>;
    const auto oracle = explicit_csr(make_input());
    const auto owned_count = oracle.density.size();
    std::cout << "execution=" << exec.name()
              << " precision=" << (sizeof(real) == sizeof(double) ? "double" : "float")
              << " particles=" << particle_count << " owned=" << owned_count;
#ifdef KOKKOS_ENABLE_CUDA
    if constexpr (copy_required)
        std::cout << " device=" << exec.cuda_device();
    else
#endif
        std::cout << " threads=" << exec.concurrency();
    std::cout << "\nsample,elapsed_ms,peak_controlled_bytes";
    if (measure_host_rss)
        std::cout << ",host_peak_rss_kib";
    std::cout << '\n';

    long double max_relative_error{};
    for (int sample = 0; sample <= samples; ++sample) {
        detail::ResourceBudget budget;
        std::size_t peak{};
        const auto reserve = [&](std::size_t bytes) {
            auto ticket = budget.reserve(bytes);
            peak = std::max(peak, budget.usage().controlled_bytes);
            return ticket;
        };
        const auto admit = [&](typename Grid::StorageGroup, std::size_t bytes) {
            return reserve(bytes);
        };

        if (measure_host_rss)
            reset_host_rss_peak();
#ifdef NEXORA_GRID_MEASUREMENT_NVTX
        if constexpr (copy_required)
            nvtxRangePushA(sample == 0 ? "nexora.sph.grid.warmup" : "nexora.sph.grid.sample");
#endif
        const auto start = Clock::now();
        const auto host_ticket = checked(reserve(particle_count * particle_stride));
        const auto host = [&] {
            const auto particle_ticket = checked(reserve(particle_count * sizeof(Particle)));
            return Fields(make_input());
        }();
        const auto upload_ticket = copy_required
                                       ? checked(reserve(particle_count * particle_stride))
                                       : detail::ResourceBudget::Ticket{};
        const auto input = place_fields(exec, host);
        const auto grid = checked(Grid::build(exec, input, particle_count, admit));
        if (grid.owned_slots().extent(0) != owned_count)
            throw std::runtime_error(
                "measured owned row count differs from the independent oracle");
        const auto density_ticket = checked(reserve(owned_count * sizeof(real)));
        const auto density = density_values(exec, grid.neighbors());
        const auto download_ticket =
            copy_required ? checked(reserve(particle_count * sizeof(std::uint64_t) +
                                            owned_count * (sizeof(LocalIndex) + sizeof(real))))
                          : detail::ResourceBudget::Ticket{};
        const auto ids = copy_to<Host>(exec, grid.fields().ids);
        const auto slots = copy_to<Host>(exec, grid.owned_slots());
        const auto rho = copy_to<Host>(exec, density);
        exec.fence("measurement.grid_results_ready");
        const auto elapsed =
            std::chrono::duration<double, std::milli>(Clock::now() - start).count();
#ifdef NEXORA_GRID_MEASUREMENT_NVTX
        if constexpr (copy_required)
            nvtxRangePop();
#endif
        const auto peak_host_rss = measure_host_rss ? host_rss_peak_kib() : std::size_t{};

        std::set<std::uint64_t> seen;
        for (std::size_t i = 0; i < slots.extent(0); ++i) {
            if (slots(i) >= ids.extent(0))
                throw std::runtime_error("measured owned row maps outside the source slots");
            const auto id = ids(slots(i));
            const auto expected = oracle.density.at(id);
            const auto row = oracle.row_by_id.at(id);
            const auto degree = oracle.offsets[row + 1] - oracle.offsets[row];
            const auto tolerance = density_relative_tolerance(degree) * expected;
            const auto absolute_error = std::abs(static_cast<long double>(rho(i)) - expected);
            if (!seen.insert(id).second || !std::isfinite(rho(i)) || absolute_error > tolerance)
                throw std::runtime_error("measured density differs from the independent oracle");
            if (sample != 0)
                max_relative_error = std::max(max_relative_error, absolute_error / expected);
        }
        if (seen.size() != owned_count)
            throw std::runtime_error("measured owned row set differs from the independent oracle");
        if (sample != 0) {
            std::cout << sample << ',' << std::fixed << std::setprecision(3) << elapsed << ','
                      << peak;
            if (measure_host_rss)
                std::cout << ',' << peak_host_rss;
            std::cout << '\n';
        }
    }
    std::cout << std::scientific
              << std::setprecision(std::numeric_limits<long double>::max_digits10)
              << "max_row_relative_error=" << max_relative_error << '\n';
    report_analytic_density(exec);
    return 0;
}
}  // namespace

int main(int argc, char** argv) try {
    Kokkos::ScopeGuard runtime(argc, argv);
    const bool measure_host_rss = argc == 3 && std::string_view(argv[2]) == "--host-rss";
    const std::string_view mode = argc == 2 || measure_host_rss ? argv[1] : "";
    if (mode == "serial")
        return run(Kokkos::Serial{}, measure_host_rss);
#ifdef KOKKOS_ENABLE_OPENMP
    if (mode == "openmp")
        return run(Kokkos::OpenMP{}, measure_host_rss);
#endif
#ifdef KOKKOS_ENABLE_CUDA
    if (mode == "cuda")
        return run(Kokkos::Cuda{}, measure_host_rss);
#endif
    std::cerr << "Usage: nexora_sph_cell_grid_measurement serial|openmp|cuda [--host-rss]\n";
    return 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
