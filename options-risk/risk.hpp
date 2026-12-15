#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#ifdef __CUDACC__
#define RISK_HD __host__ __device__
#else
#define RISK_HD
#endif

namespace risk {

struct Market {
    double spot, strike, maturity, volatility, rate;
};

struct Payoff {
    double strike, discount, forward_scale, sigma_sqrt_t;
};

inline Payoff prepare(Market m) {
    return {m.strike, std::exp(-m.rate * m.maturity),
            m.spot * std::exp((m.rate - 0.5 * m.volatility * m.volatility) * m.maturity),
            m.volatility * std::sqrt(m.maturity)};
}

struct Moments {
    double payoff = 0, payoff_sq = 0, delta = 0, delta_sq = 0;

    RISK_HD void merge(Moments other) {
        payoff += other.payoff;
        payoff_sq += other.payoff_sq;
        delta += other.delta;
        delta_sq += other.delta_sq;
    }
};

RISK_HD inline std::uint64_t mixed_bits(std::uint64_t word) {
    word = (word ^ (word >> 30)) * 0xbf58476d1ce4e5b9ULL;
    word = (word ^ (word >> 27)) * 0x94d049bb133111ebULL;
    return word ^ (word >> 31);
}

RISK_HD inline double open_uniform(std::uint64_t bits) {
    return (static_cast<double>(bits >> 12) + 0.5) * 0x1p-52;
}

// Counter-based draws keep samples stable when work is split differently.
RISK_HD inline double normal(unsigned pair_index) {
    constexpr std::uint64_t stride = 0x9e3779b97f4a7c15ULL;
    const std::uint64_t counter = 42 + stride * (2ULL * pair_index + 1);
    const double u = open_uniform(mixed_bits(counter));
    const double angle = 6.283185307179586 * open_uniform(mixed_bits(counter + stride));
    return ::sqrt(-2.0 * ::log(u)) * ::cos(angle);
}

RISK_HD inline Moments simulate_pair(Payoff p, double inverse_spot, double z) {
    const double up = p.forward_scale * ::exp(p.sigma_sqrt_t * z);
    const double down = p.forward_scale * ::exp(-p.sigma_sqrt_t * z);
    const double exercised_up = up > p.strike ? up : 0.0;
    const double exercised_down = down > p.strike ? down : 0.0;
    const double price = 0.5 * p.discount
        * ((exercised_up > 0 ? up - p.strike : 0.0)
           + (exercised_down > 0 ? down - p.strike : 0.0));
    const double delta = 0.5 * p.discount * (exercised_up + exercised_down) * inverse_spot;
    return {price, price * price, delta, delta * delta};
}

struct Estimate {
    double price, delta, price_se, delta_se;
};

inline Estimate estimate(Moments m, unsigned pairs) {
    const double n = pairs;
    const auto se = [n](double sum, double squares) {
        return std::sqrt(std::fmax(0.0, squares - sum * (sum / n)) / (n * (n - 1.0)));
    };
    return {m.payoff / n, m.delta / n, se(m.payoff, m.payoff_sq), se(m.delta, m.delta_sq)};
}

struct ClosedForm {
    double price, delta;
};

inline ClosedForm black_scholes(Market m) {
    const double vol_time = m.volatility * std::sqrt(m.maturity);
    const double d1 = (std::log(m.spot / m.strike) + m.rate * m.maturity) / vol_time
                      + 0.5 * vol_time;
    const auto cdf = [](double z) { return 0.5 * std::erfc(-z * 0.7071067811865475); };
    const double delta = cdf(d1);
    return {m.spot * delta - m.strike * std::exp(-m.rate * m.maturity) * cdf(d1 - vol_time), delta};
}

struct Input {
    Payoff payoff;
    double inverse_spot;
};

struct GpuReport {
    std::string device;
    std::vector<Moments> output;
    std::vector<double> compute_us, round_trip_us;
};

GpuReport benchmark_gpu(const std::vector<Input>& inputs, unsigned pairs, unsigned samples);

}  // namespace risk

#undef RISK_HD
