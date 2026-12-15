#pragma once

#include <cstdint>
#include <string>
#include <vector>

using Value = std::uint32_t;
using Sum = unsigned long long;

struct Timing {
    double median_ms;
    double p95_ms;
};

struct GpuReport {
    std::string device;
    int runtime_version;
    Timing shared_tree;
    Timing warp_shuffle;
};

GpuReport benchmark_gpu(const std::vector<Value>& input, Sum expected,
                        unsigned samples, unsigned device);
