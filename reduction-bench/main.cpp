#include "benchmark.hpp"

#include <charconv>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace {

constexpr unsigned kMaxElements = 1u << 30;
constexpr unsigned kMaxSamples = 10'000;
constexpr unsigned kSeed = 42;
static_assert(static_cast<Sum>(kMaxElements) * std::numeric_limits<Value>::max()
              <= std::numeric_limits<Sum>::max());

struct Options {
    unsigned elements = (1u << 24) + 13;
    unsigned samples = 50;
    unsigned device = 0;
    bool cpu_only = false;
};

void usage(std::ostream& out) {
    out << "Usage: reduction_bench [--elements N] [--samples N] [--device N] [--cpu-only]\n"
        << "  Elements: 1 to " << kMaxElements << " (default 16777229)\n"
        << "  Samples per kernel: 1 to " << kMaxSamples << " (default 50)\n"
        << "  CUDA device ordinal: default 0\n"
        << "  CPU-only mode generates the reference sum without running CUDA.\n";
}

unsigned parse_number(std::string_view name, std::string_view text,
                      unsigned min, unsigned max) {
    unsigned value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size()
        || value < min || value > max) {
        throw std::invalid_argument(std::string(name) + " is out of range or invalid");
    }
    return value;
}

Options parse_options(int argc, char* argv[]) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--cpu-only") {
            options.cpu_only = true;
            continue;
        }
        if (flag != "--elements" && flag != "--samples" && flag != "--device") {
            throw std::invalid_argument("Unknown option: " + std::string(flag));
        }
        if (++i == argc) {
            throw std::invalid_argument("Missing value for " + std::string(flag));
        }
        if (flag == "--elements") {
            options.elements = parse_number(flag, argv[i], 1, kMaxElements);
        } else if (flag == "--samples") {
            options.samples = parse_number(flag, argv[i], 1, kMaxSamples);
        } else {
            options.device = parse_number(flag, argv[i], 0, std::numeric_limits<int>::max());
        }
    }
    return options;
}

#ifdef REDUCTION_WITH_CUDA
void print_timing(std::string_view name, Timing timing, std::size_t input_bytes) {
    std::cout << name << ',' << timing.median_ms << ',' << timing.p95_ms << ',';
    if (timing.median_ms > 0) {
        std::cout << static_cast<double>(input_bytes) / (timing.median_ms * 1e6);
    } else {
        std::cout << "NA";
    }
    std::cout << '\n';
}
#endif

}  // namespace

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        usage(std::cout);
        return 0;
    }

    try {
        const auto options = parse_options(argc, argv);
#ifndef REDUCTION_WITH_CUDA
        if (!options.cpu_only) {
            throw std::invalid_argument("This build supports --cpu-only");
        }
#endif
        std::mt19937 generator(kSeed);
        std::vector<Value> input(options.elements);
        for (auto& value : input) {
            value = static_cast<Value>(generator());
        }
        const Sum expected = std::accumulate(input.begin(), input.end(), Sum{0});
        std::cerr << "Elements: " << options.elements << " | Seed: " << kSeed
                  << " | CPU reference sum: " << expected << '\n';

        if (options.cpu_only) {
            return 0;
        }
#ifdef REDUCTION_WITH_CUDA
        const auto report = benchmark_gpu(input, expected, options.samples, options.device);
        std::cerr << "Device " << options.device << ": " << report.device
                  << " | CUDA runtime: " << report.runtime_version
                  << " | Samples per variant: " << options.samples
                  << " | Both variants matched the CPU reference\n";
        std::cout << std::fixed << std::setprecision(6)
                  << "variant,median_ms,p95_ms,effective_input_gb_per_s\n";
        print_timing("shared_tree", report.shared_tree, input.size() * sizeof(Value));
        print_timing("warp_shuffle", report.warp_shuffle, input.size() * sizeof(Value));
#endif
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "reduction_bench: " << error.what() << '\n';
        return 1;
    }
}
