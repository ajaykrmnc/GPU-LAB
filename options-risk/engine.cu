#include "risk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace risk {
namespace {

constexpr unsigned kThreads = 256;
constexpr unsigned kWarp = 32;
constexpr unsigned kWarps = kThreads / kWarp;
using Clock = std::chrono::steady_clock;

void check(cudaError_t result, const char* action) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(result));
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        void* raw = nullptr;
        check(cudaMalloc(&raw, count * sizeof(T)), "Allocate CUDA buffer");
        ptr = static_cast<T*>(raw);
    }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* ptr = nullptr;
};

class Event {
public:
    Event() { check(cudaEventCreate(&handle), "Create CUDA event"); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t handle = nullptr;
};

__device__ Moments sum_warp(Moments value) {
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        value.merge({__shfl_down_sync(0xffffffffu, value.payoff, offset),
                     __shfl_down_sync(0xffffffffu, value.payoff_sq, offset),
                     __shfl_down_sync(0xffffffffu, value.delta, offset),
                     __shfl_down_sync(0xffffffffu, value.delta_sq, offset)});
    }
    return value;
}

__global__ void simulate(const Input* inputs, unsigned pairs, Moments* partials) {
    const auto input = inputs[blockIdx.x];
    const unsigned lane = threadIdx.x % kWarp;
    const unsigned warp = threadIdx.x / kWarp;
    Moments local{};
    for (unsigned i = blockIdx.y * kThreads + threadIdx.x; i < pairs;
         i += gridDim.y * kThreads) {
        local.merge(simulate_pair(input.payoff, input.inverse_spot, normal(i)));
    }

    // Shared arrays avoid dynamic initialization of class types in shared memory.
    __shared__ double payoff[kWarps], payoff_sq[kWarps], delta[kWarps], delta_sq[kWarps];
    local = sum_warp(local);
    if (lane == 0) {
        payoff[warp] = local.payoff;
        payoff_sq[warp] = local.payoff_sq;
        delta[warp] = local.delta;
        delta_sq[warp] = local.delta_sq;
    }
    __syncthreads();
    if (warp == 0) {
        local = lane < kWarps
            ? Moments{payoff[lane], payoff_sq[lane], delta[lane], delta_sq[lane]} : Moments{};
        local = sum_warp(local);
        if (lane == 0) {
            partials[blockIdx.x * gridDim.y + blockIdx.y] = local;
        }
    }
}

__global__ void combine(const Moments* partials, unsigned tiles, Moments* output) {
    const unsigned lane = threadIdx.x;
    Moments local = lane < tiles ? partials[blockIdx.x * tiles + lane] : Moments{};
    local = sum_warp(local);
    if (lane == 0) {
        output[blockIdx.x] = local;
    }
}

}  // namespace

GpuReport benchmark_gpu(const std::vector<Input>& inputs, unsigned pairs, unsigned samples) {
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, 0), "Read CUDA device 0");
    const unsigned contracts = static_cast<unsigned>(inputs.size());
    const unsigned tiles = std::min(kWarp, (pairs + kThreads - 1) / kThreads);
    const DeviceBuffer<Input> device_input(contracts);
    const DeviceBuffer<Moments> partials(contracts * tiles), device_output(contracts);
    const Event start, stop;
    GpuReport report{props.name, std::vector<Moments>(contracts), {}, {}};
    report.compute_us.reserve(samples);
    report.round_trip_us.reserve(samples);

    for (unsigned sample = 0; sample <= samples; ++sample) {
        const auto host_start = Clock::now();
        check(cudaMemcpy(device_input.ptr, inputs.data(), contracts * sizeof(Input),
                         cudaMemcpyHostToDevice), "Upload option inputs");
        check(cudaEventRecord(start.handle), "Record GPU start");
        simulate<<<dim3(contracts, tiles), kThreads>>>(device_input.ptr, pairs, partials.ptr);
        check(cudaGetLastError(), "Launch path sampling");
        combine<<<contracts, kWarp>>>(partials.ptr, tiles, device_output.ptr);
        check(cudaGetLastError(), "Launch moment aggregation");
        check(cudaEventRecord(stop.handle), "Record GPU stop");
        check(cudaMemcpy(report.output.data(), device_output.ptr, contracts * sizeof(Moments),
                         cudaMemcpyDeviceToHost), "Download simulated moments");
        const auto host_stop = Clock::now();
        check(cudaEventSynchronize(stop.handle), "Synchronize timing event");
        float milliseconds = 0.0f;
        check(cudaEventElapsedTime(&milliseconds, start.handle, stop.handle), "Read GPU time");

        if (sample > 0) {
            report.compute_us.push_back(milliseconds * 1000.0);
            report.round_trip_us.push_back(
                std::chrono::duration<double, std::micro>(host_stop - host_start).count());
        }
    }
    return report;
}

}  // namespace risk
