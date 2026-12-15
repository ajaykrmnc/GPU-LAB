# GPU Options Risk Lab

Reprice a book of European calls at the base market, after a 5% spot drop, and after a five-point increase in implied volatility. Compare Monte Carlo price and pathwise delta to Black–Scholes, aggregate signed positions into scenario P&L, and measure when GPU batching can compensate for launch and transfer costs.

## Build and reproduce

With an NVIDIA GPU, a CUDA Toolkit, and CMake 3.24 or later, run from the repository root:

~~~sh
cmake -S options-risk -B options-risk/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build options-risk/build --parallel

for contracts in 1 32 256; do
  options-risk/build/options_risk "$contracts" 16384 25 \
    > "timings-$contracts.csv" 2> "risk-$contracts.txt" || break
done
~~~

The three arguments are book size, antithetic pairs per valuation, and timing samples. Each contract produces three valuations. For compile-only environments, set an explicit CUDA architecture such as 80. The CPU reference also builds without CUDA:

~~~sh
cmake -S options-risk -B options-risk/build-cpu -DCMAKE_BUILD_TYPE=Release -DRISK_ENABLE_CUDA=OFF
cmake --build options-risk/build-cpu --parallel
options-risk/build-cpu/options_risk --cpu-only 32 16384 25
~~~

## Quant model and validation

- The synthetic portfolio holds long and short European calls on a single non-dividend-paying underlying. Strike, maturity, and volatility vary across contracts. Scenarios share the same seeded normal draws so repricing changes are paired.
- Each draw uses both Z and −Z. The discounted payoff gives the price estimate. Differentiating the payoff along each path gives delta. Standard errors use antithetic **pair averages** as observations because the two paths within a pair are dependent.
- The report gives approximate 95% intervals for the base at-the-money call, analytical portfolio values, and spot and volatility stress P&L. It does not combine per-contract standard errors into a portfolio interval because the estimates share draws.
- For at least 4,096 pairs the executable checks the central ATM price and delta against the analytical fixture. It reports error diagnostics for the whole book. GPU runs additionally require all CPU/GPU price, delta, and standard error estimates to agree within floating-point tolerances.

## GPU pipeline and timing

Each option and scenario maps to several CUDA blocks. Threads generate draws by path index and accumulate payoff and delta moments in registers. Warp shuffles and a short shared memory stage reduce each block. A second kernel merges the partials into one result per valuation. Only prepared inputs and the final moments cross between host and device.

The single-thread CPU baseline generates the normal draws once per batch and reuses them throughout the book. CUDA generates draws in the kernel. Both paths preallocate their buffers and execute one warm-up batch. The CSV reports median and p95 latency and scenario valuations per second for three scopes:

| Mode | Measured work |
| --- | --- |
| CPU compute | Generate the shared draws and compute all moments |
| GPU compute | CUDA event interval across the two kernels |
| GPU round trip | Host wall clock from input transfer through result readback, including launches and synchronization |

Book construction, allocation, and host reporting are outside the timed intervals. GPU round-trip timing uses synchronous copies from ordinary host memory. Compare the CPU and round-trip rows to study the batch crossover. Compare the GPU rows to see how transfers and launches affect small batches. For a European vanilla call the analytical formula is the practical fast path. This workload demonstrates a simulation and stress-repricing pipeline, with Black–Scholes providing the validation oracle.

[Recorded CPU reference results](results.md) include the hardware, input sizes, numerical checks, and timing data. GitHub Actions compiles the CUDA engine and exercises the CPU reference. GPU hardware measurements require an NVIDIA device.

- [MIT OpenCourseWare on the European call formula](https://ocw.mit.edu/courses/15-433-investments-spring-2003/8a208eb589a86bf1bc8d4bffda560900_1543310equityoption1.pdf#page=20)
- [NVIDIA guidance on host and device transfers](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
