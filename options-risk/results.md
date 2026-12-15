# Recorded CPU Reference

Release build on an Apple Silicon Mac (arm64), AppleClang 21.0.0. Each run used the same synthetic market shocks and 16,384 antithetic pairs per valuation. The timing rows use 25 samples after one warm-up and report a single local run.

## Accuracy

The base at-the-money option has spot and strike of 100, one year to expiration, volatility of 20%, and a rate of 2%.

| Measure | Monte Carlo | Black–Scholes | Approximate 95% interval |
| --- | ---: | ---: | ---: |
| Price | 8.939962 | 8.916037 | 8.826651 to 9.053273 |
| Delta | 0.579499 | 0.579260 | 0.578366 to 0.580632 |

Across all 96 valuations in the 32-contract book, the largest absolute discrepancy was 0.468 standard errors for price and 1.857 for delta. The corresponding portfolio reprice was:

| Scenario | Monte Carlo P&L | Analytical P&L |
| --- | ---: | ---: |
| Spot down 5% | −118.985694 | −118.920323 |
| Volatility up 5 points | 73.472236 | 73.248230 |

## CPU scaling

| Contracts | Valuations per batch | Median (ms) | p95 (ms) | Valuations/s at median |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 1.484 | 2.247 | 2,022 |
| 32 | 96 | 17.085 | 17.724 | 5,619 |
| 256 | 768 | 131.833 | 134.411 | 5,826 |

Normal generation is included once per batch. The per-valuation rate rises as more contracts reuse the same draws. These timings describe the scalar CPU reference on this host. The GPU crossover requires the same sweep on a machine with an NVIDIA GPU.
