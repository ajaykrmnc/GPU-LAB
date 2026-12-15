#include "benchmark.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace {

constexpr unsigned kBlock = 256;
constexpr unsigned kWarp = 32;
constexpr unsigned kWarpsPerBlock = kBlock / kWarp;
constexpr unsigned kValuesPerBlock = 2 * kBlock;
constexpr unsigned kWarmups = 5;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        void* address = nullptr;
        check(cudaMalloc(&address, count * sizeof(T)), "Allocate device buffer");
        data = static_cast<T*>(address);
    }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* data = nullptr;
};

class Event {
public:
    Event() { check(cudaEventCreate(&handle), "Create CUDA event"); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t handle = nullptr;
};

unsigned blocks_for(std::size_t count) {
    return static_cast<unsigned>((count + kValuesPerBlock - 1) / kValuesPerBlock);
}

__device__ Sum sum_warp(Sum value) {
    for (unsigned delta = kWarp / 2; delta > 0; delta /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, delta);
    }
    return value;
}

template <bool Shuffle, typename T>
__global__ void reduce_blocks(const T* input, Sum* output, std::size_t count) {
    const unsigned tid = threadIdx.x;
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * kValuesPerBlock + tid;
    Sum value = i < count ? input[i] : 0;
    if (i + kBlock < count) {
        value += input[i + kBlock];
    }

    if constexpr (Shuffle) {
        __shared__ Sum warp_totals[kWarpsPerBlock];
        const unsigned lane = tid % kWarp;
        const unsigned warp = tid / kWarp;
        value = sum_warp(value);
        if (lane == 0) {
            warp_totals[warp] = value;
        }
        __syncthreads();

        if (warp == 0) {
            // The whole warp participates. Unused lanes contribute zero.
            value = sum_warp(lane < kWarpsPerBlock ? warp_totals[lane] : 0);
            if (lane == 0) {
                output[blockIdx.x] = value;
            }
        }
    } else {
        __shared__ Sum partial[kBlock];
        partial[tid] = value;
        __syncthreads();
        for (unsigned stride = kBlock / 2; stride > 0; stride /= 2) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            __syncthreads();
        }
        if (tid == 0) {
            output[blockIdx.x] = partial[0];
        }
    }
}

template <bool Shuffle>
const Sum* reduce(const Value* input, std::size_t count, Sum* first, Sum* second) {
    unsigned blocks = blocks_for(count);
    reduce_blocks<Shuffle><<<blocks, kBlock>>>(input, first, count);
    check(cudaGetLastError(), "Launch input reduction");

    while (blocks > 1) {
        const unsigned next = blocks_for(blocks);
        reduce_blocks<Shuffle><<<next, kBlock>>>(first, second, blocks);
        check(cudaGetLastError(), "Launch partial sum reduction");
        std::swap(first, second);
        blocks = next;
    }
    return first;
}

template <bool Shuffle>
void warm_up(const Value* input, std::size_t count, Sum* first, Sum* second, Sum expected) {
    const Sum* result = nullptr;
    for (unsigned i = 0; i < kWarmups; ++i) {
        result = reduce<Shuffle>(input, count, first, second);
    }

    Sum actual = 0;
    check(cudaMemcpy(&actual, result, sizeof(actual), cudaMemcpyDeviceToHost),
          "Read reduction result");
    if (actual != expected) {
        const std::string variant = Shuffle ? "warp_shuffle" : "shared_tree";
        throw std::runtime_error(variant + " sum mismatch: expected "
                                 + std::to_string(expected) + ", got " + std::to_string(actual));
    }
}

template <bool Shuffle>
float measure(const Value* input, std::size_t count, Sum* first, Sum* second,
              const Event& start, const Event& stop) {
    check(cudaEventRecord(start.handle), "Record timing start");
    reduce<Shuffle>(input, count, first, second);
    check(cudaEventRecord(stop.handle), "Record timing stop");
    check(cudaEventSynchronize(stop.handle), "Wait for reduction");
    float elapsed = 0;
    check(cudaEventElapsedTime(&elapsed, start.handle, stop.handle), "Read elapsed time");
    return elapsed;
}

Timing summarize(std::vector<float>& timings) {
    std::sort(timings.begin(), timings.end());
    const std::size_t count = timings.size();
    const double median = (static_cast<double>(timings[(count - 1) / 2])
                         + timings[count / 2]) / 2.0;
    const std::size_t p95_rank = (95 * count + 99) / 100;
    return {median, timings[p95_rank - 1]};
}

}  // namespace

GpuReport benchmark_gpu(const std::vector<Value>& input, Sum expected,
                        unsigned samples, unsigned device) {
    check(cudaSetDevice(static_cast<int>(device)), "Select CUDA device");
    cudaDeviceProp props{};
    int runtime_version = 0;
    check(cudaGetDeviceProperties(&props, static_cast<int>(device)), "Read device properties");
    check(cudaRuntimeGetVersion(&runtime_version), "Read CUDA runtime version");

    const std::size_t count = input.size();
    const unsigned blocks = blocks_for(count);
    if (blocks > static_cast<unsigned>(props.maxGridSize[0])) {
        throw std::runtime_error("Input needs more blocks than this device supports");
    }
    const DeviceBuffer<Value> device_input(count);
    const DeviceBuffer<Sum> first(blocks), second(blocks);
    check(cudaMemcpy(device_input.data, input.data(), count * sizeof(Value),
                     cudaMemcpyHostToDevice), "Upload input");

    warm_up<false>(device_input.data, count, first.data, second.data, expected);
    warm_up<true>(device_input.data, count, first.data, second.data, expected);

    const Event start, stop;
    std::vector<float> shared, shuffle;
    shared.reserve(samples);
    shuffle.reserve(samples);
    const auto run_shared = [&] {
        shared.push_back(measure<false>(device_input.data, count, first.data, second.data, start, stop));
    };
    const auto run_shuffle = [&] {
        shuffle.push_back(measure<true>(device_input.data, count, first.data, second.data, start, stop));
    };
    for (unsigned sample = 0; sample < samples; ++sample) {
        if (sample % 2 == 0) {
            run_shared();
            run_shuffle();
        } else {
            run_shuffle();
            run_shared();
        }
    }

    return {props.name, runtime_version, summarize(shared), summarize(shuffle)};
}
