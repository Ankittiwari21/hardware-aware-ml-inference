# Hardware-Aware ML Inference Engine

## Overview

A learning project focused on implementing and optimizing
neural network inference using Python, C++ and OpenCL.

## Objectives

- Implement matrix multiplication from scratch.
- Optimize CPU computations using cache-aware techniques.
- Train a neural network using PyTorch.
- Implement GPU computations using OpenCL.
- Compare inference latency, throughput and accuracy.

## Technology Stack

- Python
- C++
- NumPy
- PyTorch (planned)
- OpenCL (planned)
- Git

## Development Environment

- OS: Windows
- CPU: AMD Ryzen
- GPU: NVIDIA RTX 3050 (4 GB)
- IDE: VS Code
- Python: 3.11.9

## Project Progress

- [x] Development environment setup
- [x] Project structure
- [x] Virtual environment and dependencies
- [x] Python matrix multiplication
- [x] C++ matrix multiplication
- [x] Flat matrix representation and row-major indexing
- [x] Python–C++ integration using ctypes
- [x] Numerical correctness verification against NumPy
- [x] Cache-aware matrix multiplication (i-k-j)
- [x] CPU cache optimization
- [x] CPU performance benchmarking
- [x] Neural network training
- [x] Export trained model weights
- [x] Custom multi-backend neural network inference
- [ ] OpenCL GPU implementation
- [ ] Performance benchmarking

## CPU Performance Benchmark

Benchmarks executed on AMD Ryzen using single-threaded
implementations and median execution time over five runs.

| Matrix Size | Naive C++ (ms) | Optimized C++ (ms) | NumPy (ms) | Speedup |
| ----------- | -------------: | -----------------: | ---------: | ------: |
| 64x64       |         0.2065 |             0.0921 |     0.0088 |   2.24x |
| 128x128     |         2.6333 |             1.2416 |     0.0577 |   2.12x |
| 256x256     |        23.1057 |             8.5850 |     0.5889 |   2.69x |
| 512x512     |       327.3154 |            52.2708 |     2.7759 |   6.26x |

Achieved up to 6.26x speedup through cache-aware
loop reordering while maintaining numerical agreement
with NumPy.

## Neural Network Inference Results

Architecture: 64 → 128 → 10
Dataset: Scikit-learn Handwritten Digits
Training framework: PyTorch
Training samples: 1437
Test samples: 360
Epochs: 50

| Backend       | Accuracy | PyTorch Agreement |
| ------------- | -------: | ----------------: |
| PyTorch       |   98.33% |         Reference |
| NumPy         |   98.33% |              100% |
| Naive C++     |   98.33% |              100% |
| Optimized C++ |   98.33% |              100% |

Maximum absolute numerical error: 0.00000954.

The custom inference engine executes neural network
matrix operations through native C++ implementations,
without requiring PyTorch for inference.

## Project Status

Under active development.
