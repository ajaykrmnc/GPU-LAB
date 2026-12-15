# CUDA Reduction Benchmark

Compare two CUDA implementations of the same task: reduce an array of unsigned 32-bit values to one 64-bit sum.

- **Shared tree** stores one partial sum per thread in shared memory and synchronizes the block at each step of a binary reduction.
- **Warp shuffle** reduces each warp through register shuffles, writes one partial per warp to shared memory, and uses the first warp to combine them.

Both variants use 256 threads per block. Each thread loads up to two values from contiguous spans, and out-of-range lanes contribute zero. Every pass emits one sum per block. Later passes alternate between two scratch buffers until a single result remains on the device. The input, launch geometry, and scratch allocations are identical across variants.

## Build and run

Use CMake 3.22 or later, a C++17 compiler supported by your CUDA Toolkit, and an NVIDIA GPU with a matching driver. Run the following from the repository root. Set the CUDA architecture to match the intended GPU if building on another machine.

~~~sh
cmake -S reduction-bench -B reduction-bench/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build reduction-bench/build --parallel
./reduction-bench/build/reduction_bench --elements 16777229 --samples 100
~~~

The command writes the CSV to stdout, so it can be redirected directly. Device information, sample count, and the reference sum go to stderr. Use `--device N` to select a CUDA device, or `--help` to list arguments. For a cross build use an explicit architecture such as `80`. The `native` example requires CMake 3.24 or later.

Run small, unaligned, and multi-pass cases to exercise different reduction boundaries. The program exits with an error if either GPU sum differs from the CPU reference.

~~~sh
for n in 1 31 32 511 512 513 262145; do
  ./reduction-bench/build/reduction_bench --elements "$n" --samples 3 || exit 1
done
~~~

### CPU reference build

The input generator, command line, and CPU sum work without the CUDA Toolkit.

~~~sh
cmake -S reduction-bench -B reduction-bench/build-cpu \
  -DCMAKE_BUILD_TYPE=Release -DREDUCTION_ENABLE_CUDA=OFF
cmake --build reduction-bench/build-cpu --parallel
./reduction-bench/build-cpu/reduction_bench --cpu-only --elements 513
~~~

## Measurement

Each run uses the same deterministic input and five warm-up reductions per variant. After warming up, the program reads back both sums and checks them against a 64-bit CPU accumulation. The supported input limit keeps the largest possible sum within 64 bits.

CUDA events measure the interval covering **all reduction passes** on the GPU stream. Allocation, upload, result readback, and CPU computation happen outside that interval. Each sample pair alternates the order of the variants to reduce systematic ordering effects.

The CSV reports median and nearest-rank p95 time in milliseconds. Effective input bandwidth is original input bytes divided by median time. It excludes scratch and cache traffic, so it is a throughput proxy rather than a hardware DRAM counter. Very small inputs are sensitive to kernel launches and event resolution. Compare the variants on the same GPU with the same input size, CUDA build, and sample count.

GitHub Actions builds the CUDA target and runs the CPU reference path. GPU correctness and performance measurements require an NVIDIA device.

- [NVIDIA CUDA warp shuffle functions](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#warp-shuffle-functions)
- [NVIDIA CUDA stream and event timing](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)
