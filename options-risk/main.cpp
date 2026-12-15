#include "risk.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using Clock = std::chrono::steady_clock;
using namespace risk;

struct Scenario {
    const char* name;
    double spot_multiplier, volatility_shift;
};

constexpr std::array<Scenario, 3> kScenarios{{
    {"base", 1.0, 0.0}, {"spot_down_5pct", 0.95, 0.0}, {"vol_up_5pt", 1.0, 0.05},
}};

unsigned parse(std::string_view arg, unsigned min, unsigned max) {
    unsigned value = 0;
    const auto end = arg.data() + arg.size();
    const auto result = std::from_chars(arg.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < min || value > max) {
        throw std::invalid_argument("Invalid size or sample count: " + std::string(arg));
    }
    return value;
}

std::vector<Market> scenario_book(unsigned contracts) {
    std::vector<Market> markets;
    markets.reserve(contracts * kScenarios.size());
    for (const auto scenario : kScenarios) {
        for (unsigned i = 0; i < contracts; ++i) {
            const double strike = i == 0 ? 100.0 : 85.0 + i % 31;
            const double maturity = i == 0 ? 1.0 : 0.25 + 0.25 * (i % 8);
            const double volatility = i == 0 ? 0.20 : 0.15 + 0.025 * (i % 7);
            markets.push_back({100.0 * scenario.spot_multiplier, strike, maturity,
                               volatility + scenario.volatility_shift, 0.02});
        }
    }
    return markets;
}

struct CpuReport {
    std::vector<Moments> output;
    std::vector<double> compute_us;
};

CpuReport benchmark_cpu(const std::vector<Input>& inputs, unsigned pairs, unsigned samples) {
    CpuReport report{std::vector<Moments>(inputs.size()), {}};
    report.compute_us.reserve(samples);
    std::vector<double> normals(pairs);
    for (unsigned sample = 0; sample <= samples; ++sample) {
        const auto start = Clock::now();
        // Generate the common draws once and reuse them across the book.
        for (unsigned j = 0; j < pairs; ++j) {
            normals[j] = normal(j);
        }
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            Moments value{};
            for (const double z : normals) {
                value.merge(simulate_pair(inputs[i].payoff, inputs[i].inverse_spot, z));
            }
            report.output[i] = value;
        }
        const auto end = Clock::now();
        if (sample > 0) {
            report.compute_us.push_back(std::chrono::duration<double, std::micro>(end - start).count());
        }
    }
    return report;
}

void timing_row(const char* mode, std::vector<double>& samples, std::size_t valuations) {
    std::sort(samples.begin(), samples.end());
    const auto n = samples.size();
    const double p50 = (samples[(n - 1) / 2] + samples[n / 2]) / 2.0;
    const double p95 = samples[(95 * n + 99) / 100 - 1];
    std::cout << mode << ',' << p50 << ',' << p95 << ',';
    if (p50 > 0) {
        std::cout << static_cast<double>(valuations) * 1e6 / p50;
    } else {
        std::cout << "NA";
    }
    std::cout << '\n';
}

#ifdef RISK_WITH_CUDA
void validate_gpu(const std::vector<Moments>& cpu, const std::vector<Moments>& gpu, unsigned pairs) {
    const auto close = [](double a, double b) {
        return std::isfinite(a) && std::isfinite(b)
            && std::abs(a - b) <= 1e-8 + 1e-7 * std::abs(a);
    };
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        const auto a = estimate(cpu[i], pairs);
        const auto b = estimate(gpu[i], pairs);
        if (!close(a.price, b.price) || !close(a.delta, b.delta)
            || !close(a.price_se, b.price_se) || !close(a.delta_se, b.delta_se)) {
            throw std::runtime_error("CPU/GPU estimate mismatch at valuation " + std::to_string(i));
        }
    }
}
#endif

void report_risk(const std::vector<Market>& markets, const std::vector<Moments>& output,
                 unsigned contracts, unsigned pairs) {
    std::array<double, kScenarios.size()> mc_values{}, exact_values{}, deltas{};
    double max_price_z = 0.0, max_delta_z = 0.0;
    for (std::size_t s = 0; s < kScenarios.size(); ++s) {
        for (unsigned i = 0; i < contracts; ++i) {
            const auto index = s * contracts + i;
            const auto mc = estimate(output[index], pairs);
            const auto exact = black_scholes(markets[index]);
            const int quantity = i % 3 == 0 ? -2 : 3;
            mc_values[s] += quantity * mc.price;
            exact_values[s] += quantity * exact.price;
            deltas[s] += quantity * mc.delta;
            if (mc.price_se > 0) {
                max_price_z = std::max(max_price_z, std::abs(mc.price - exact.price) / mc.price_se);
            }
            if (mc.delta_se > 0) {
                max_delta_z = std::max(max_delta_z, std::abs(mc.delta - exact.delta) / mc.delta_se);
            }
        }
    }
    const auto atm = estimate(output.front(), pairs);
    const auto exact_atm = black_scholes(markets.front());
    // Only the central fixture is a pass/fail statistical check. A whole
    // book contains correlated comparisons and some low-probability payoffs.
    if (pairs >= 4096
        && (!(std::abs(atm.price - exact_atm.price) <= 6.0 * atm.price_se)
            || !(std::abs(atm.delta - exact_atm.delta) <= 6.0 * atm.delta_se))) {
        throw std::runtime_error("Base ATM estimate exceeded six standard errors");
    }
    std::cerr << std::fixed << std::setprecision(6)
              << "Base ATM price " << atm.price << " +/- " << 1.96 * atm.price_se
              << " (analytic " << exact_atm.price << ")\n"
              << "Base ATM delta " << atm.delta << " +/- " << 1.96 * atm.delta_se
              << " (analytic " << exact_atm.delta << ")\n"
              << "Largest absolute per-valuation error in standard errors: price "
              << max_price_z << ", delta " << max_delta_z << '\n'
              << "scenario,mc_value,analytic_value,mc_pnl,analytic_pnl,mc_delta\n";
    for (std::size_t s = 0; s < kScenarios.size(); ++s) {
        std::cerr << kScenarios[s].name << ',' << mc_values[s] << ',' << exact_values[s]
                  << ',' << mc_values[s] - mc_values[0] << ',' << exact_values[s] - exact_values[0]
                  << ',' << deltas[s] << '\n';
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    constexpr const char* usage = "Usage: options_risk [--cpu-only] [contracts [pairs [samples]]]\n";
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    try {
        const bool cpu_only = argc > 1 && std::string_view(argv[1]) == "--cpu-only";
#ifndef RISK_WITH_CUDA
        if (!cpu_only) {
            throw std::invalid_argument("This build supports --cpu-only");
        }
#endif
        const int first = cpu_only ? 2 : 1;
        if (argc > first + 3) {
            throw std::invalid_argument("Too many arguments");
        }
        const unsigned contracts = argc > first ? parse(argv[first], 1, 4096) : 32;
        const unsigned pairs = argc > first + 1 ? parse(argv[first + 1], 2, 1u << 22) : 16384;
        const unsigned samples = argc > first + 2 ? parse(argv[first + 2], 1, 1000) : 25;

        const auto markets = scenario_book(contracts);
        std::vector<Input> inputs;
        inputs.reserve(markets.size());
        for (const auto m : markets) {
            inputs.push_back({prepare(m), 1.0 / m.spot});
        }
        std::cerr << "Contracts " << contracts << ", scenarios " << kScenarios.size()
                  << ", antithetic pairs per valuation " << pairs << ", samples " << samples << '\n';
        auto cpu = benchmark_cpu(inputs, pairs, samples);
        report_risk(markets, cpu.output, contracts, pairs);

#ifdef RISK_WITH_CUDA
        GpuReport gpu;
        if (!cpu_only) {
            gpu = benchmark_gpu(inputs, pairs, samples);
            validate_gpu(cpu.output, gpu.output, pairs);
            std::cerr << "Device: " << gpu.device << " | CPU/GPU parity passed\n";
        }
#endif
        std::cout << std::fixed << std::setprecision(3)
                  << "mode,p50_us,p95_us,scenario_valuations_per_second\n";
        timing_row("cpu_compute", cpu.compute_us, inputs.size());
#ifdef RISK_WITH_CUDA
        if (!cpu_only) {
            timing_row("gpu_compute", gpu.compute_us, inputs.size());
            timing_row("gpu_round_trip", gpu.round_trip_us, inputs.size());
        }
#endif
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "options_risk: " << error.what() << '\n' << usage;
        return 1;
    }
}
