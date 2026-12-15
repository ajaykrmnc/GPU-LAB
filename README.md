# GPU-LAB

CUDA projects for options risk and parallel reduction, alongside the original IIT (ISM) Dhanbad GPU computing labs.

## GPU Options Risk Lab

The [options risk lab](options-risk/) reprices a synthetic book of European calls across spot and volatility shocks. The CUDA Monte Carlo engine estimates price and delta, checks them against CPU simulation and Black–Scholes, and reports how compute and transfer costs scale with the batch size.

## CUDA Reduction Benchmark

The [reduction benchmark](reduction-bench/) compares shared memory and warp shuffle implementations of a parallel sum. It validates both against a CPU reference and reports the median, p95, and effective input bandwidth.

### About the Assignments
The assignments deal with several fundamental aspects of GPU Computing and CUDA Programming


### Lab Topics and Descriptions

| Lab No | Topic                                              | Description                                                                                                                                                       |
|--------|----------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1      | Basic Programming and CUDA Implementation        | Write basic CUDA programs.                                                                                                                                        |
| 2      | Programs - Hello World, a Kernel Call, and Passing Parameters | Understand host, device, and global functions.                                                                                                                    |
| 3      | Vector Sum and Dot Product                         | Write CUDA programs for vector addition and dot product.                                                                                                          |
| 4      | Matrix-Matrix Multiplication                      | Develop skills for writing matrix-matrix multiplication programs.                                                                                                  |
| 5      | Use of Shared Memory to Reduce Global Memory Traffic | Write tiled matrix-matrix multiplication programs. Understand memory management.                                                                                |
| 6      | Program on Warp Divergence Issue                   | Understand warp divergence through CUDA programs.                                                                                                                  |
| 7      | Implementation of Min/Max/Sum Reduction Algorithm  | Write CUDA programs for reduction algorithms and warp divergence.                                                                                                  |
| 8      | General Purpose GPU Computing with PyCUDA and PyOpenCL | Understand CUDA, PyCUDA, and OpenCL programming structures.                                                                                                      |
| 9      | An Overview of OpenCL, Important OpenCL Concepts, and Basic Program Structure, NumbaPro | Write basic OpenCL programs. Use NumbaPro.                                                                                                                     |
| 10     | GPU Computing Applications - A Case Study in Machine Learning | Case study using GPU programming.                                                                                                                                |


### How to Use

Each lab manual is provided as a separate document in this repository. To access a specific lab, navigate to the corresponding directory.

### Additional Resources

- [CUDA Toolkit Documentation](https://docs.nvidia.com/cuda/)
- [PyCUDA Documentation](https://documen.tician.de/pycuda/)
- [OpenCL Specification](https://www.khronos.org/registry/OpenCL/)
