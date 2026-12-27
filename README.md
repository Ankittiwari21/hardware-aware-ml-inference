# Hardware-Aware ML Inference Engine

## Overview

A multi-backend neural network inference engine built
using Python, C++, PyTorch and OpenCL. The project
explores CPU cache optimization, GPU parallel computing,
cross-vendor hardware portability and ML inference
performance.

## Key Achievements

- Achieved up to 6.26x matrix multiplication speedup
  using cache-aware C++ loop reordering.
- Achieved up to 1.96x neural network inference speedup
  over naive C++ in the CPU-only benchmark.
- Achieved 98.33% classification accuracy.
- Verified 100% prediction agreement with PyTorch
  across five computational backends.
- Implemented tiled OpenCL matrix multiplication
  and validated execution on AMD and NVIDIA GPUs.

## Architecture

PyTorch Model Training
|
Export Model Weights
|
Custom Inference Engine
|
+-- NumPy
+-- Naive C++
+-- Cache-Optimized C++
+-- NVIDIA OpenCL
+-- AMD OpenCL
|
Prediction and Performance Benchmarking

## Technology Stack

- Python
- C++
- PyTorch
- NumPy
- OpenCL / PyOpenCL
- ctypes
- Scikit-learn
- Git

## Hardware and Environment

- Operating System: Windows
- CPU: AMD Ryzen
- GPU 1: AMD gfx90c
- GPU 2: NVIDIA GeForce RTX 3050 Laptop GPU
- Python: 3.11.9
- Compiler: MinGW-w64 GCC (64-bit)

## Neural Network

- Dataset: Scikit-learn Handwritten Digits
- Architecture: 64 -> 128 -> 10
- Activation: ReLU
- Optimizer: Adam
- Loss: Cross-Entropy
- Training epochs: 50
- Training samples: 1437
- Test samples: 360

## CPU Matrix Multiplication Benchmark

Median execution time in milliseconds.

| Size    | Naive C++ | Optimized C++ |  NumPy | Speedup |
| ------- | --------: | ------------: | -----: | ------: |
| 64x64   |    0.2065 |        0.0921 | 0.0088 |   2.24x |
| 128x128 |    2.6333 |        1.2416 | 0.0577 |   2.12x |
| 256x256 |   23.1057 |        8.5850 | 0.5889 |   2.69x |
| 512x512 |  327.3154 |       52.2708 | 2.7759 |   6.26x |

## Multi-Backend Inference Accuracy

| Backend       | Accuracy | PyTorch Agreement |
| ------------- | -------: | ----------------: |
| NumPy         |   98.33% |              100% |
| Naive C++     |   98.33% |              100% |
| Optimized C++ |   98.33% |              100% |
| NVIDIA OpenCL |   98.33% |              100% |
| AMD OpenCL    |   98.33% |              100% |

Maximum absolute numerical error: 0.00000954.

## Multi-Backend Inference Benchmark

Median latency in milliseconds.

| Batch |  NumPy | Naive C++ | Optimized C++ | NVIDIA |    AMD |
| ----: | -----: | --------: | ------------: | -----: | -----: |
|     1 | 0.0085 |    0.0285 |        0.0282 | 1.6626 | 0.8938 |
|    16 | 0.0188 |    0.1072 |        0.0744 | 1.2960 | 1.0477 |
|    64 | 0.0353 |    0.5361 |        0.3096 | 2.3034 | 1.4240 |
|   256 | 0.1326 |    1.7084 |        1.0912 | 1.6415 | 1.3988 |

## Performance Analysis

CPU loop reordering improves spatial locality by
accessing row-major matrices sequentially.

The OpenCL backend implements 16x16 tiled matrix
multiplication using local memory and work-group
synchronization.

For this small neural network, GPU acceleration is
limited by memory allocation, data transfer and
kernel dispatch overhead.

NumPy remains the fastest backend for the tested
workloads.

GPU matrix multiplication runs on the device.
Bias addition, ReLU and prediction selection
remain on the host.

## Benchmark Methodology

- Identical inputs across computational backends
- FP32 matrix computations
- Numerical correctness verification
- Single-threaded NumPy BLAS baseline
- Matrix benchmark: 2 warm-ups and 5 timed runs
- Inference benchmark: 5 warm-ups and 30 timed runs
- Median latency, P95 latency and throughput
- GPU timing includes allocation and data transfers

## Installation

Requires Python 3.11, a 64-bit MinGW-w64 compiler,
and compatible OpenCL drivers for GPU execution.

Create a virtual environment:

python -m venv .venv

Activate the environment in PowerShell:

.\.venv\Scripts\Activate.ps1

Install CPU PyTorch:

python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

Install remaining dependencies:

python -m pip install -r requirements.txt

## Build Native C++ Library

g++ -O2 -shared src/matmul_lib.cpp -o src/matmul64.dll

## Train Model

python src/train_model.py

## Run CPU Benchmark

python -m benchmarks.benchmark_cpu

## Test OpenCL Devices

python -m src.gpu_backend --device NVIDIA

python -m src.gpu_backend --device AMD

## Run Inference Verification

python -m src.inference_engine

## Run Inference Benchmark

python -m benchmarks.benchmark_inference

The default multi-backend test and benchmark
expect both supported GPU devices. On systems
with different hardware, adjust the backend list.

## Performance graph

![Inference Performance](results/inference_comparison.png)

## Future Enhancements

- Device-resident weights and intermediate tensors
- Reduced CPU-GPU data transfer overhead
- SIMD and multithreaded CPU implementation
- INT8 and FP16 quantization
- OpenCL kernel-level profiling
- Larger neural network architectures
