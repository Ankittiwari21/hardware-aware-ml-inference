
import time
import csv
import statistics
import numpy as np

from pathlib import Path
from threadpoolctl import threadpool_limits
from src.cpu_backend import matmul_cpp


def measure_time(function, A, B, repeats=5):

    # Warm-up runs
    for _ in range(2):
        function(A, B)

    timings = []

    for _ in range(repeats):
        start = time.perf_counter()
        function(A, B)
        end = time.perf_counter()

        timings.append((end - start) * 1000)

    return statistics.median(timings)


def benchmark():

    sizes = [64, 128, 256, 512]
    results = []

    rng = np.random.default_rng(42)

    print("\nCPU MATRIX MULTIPLICATION BENCHMARK\n")

    print(
        f"{'Size':<12}"
        f"{'Naive(ms)':<15}"
        f"{'Optimized(ms)':<18}"
        f"{'NumPy(ms)':<15}"
        f"{'Speedup':<12}"
    )

    print("-" * 72)

    # Restrict NumPy BLAS to one thread for comparison.
    with threadpool_limits(limits=1):

        for size in sizes:

            A = rng.random(
                (size, size), dtype=np.float32
            )

            B = rng.random(
                (size, size), dtype=np.float32
            )

            reference = A @ B

            # Validate correctness before benchmarking.
            np.testing.assert_allclose(
                matmul_cpp(A, B),
                reference,
                rtol=1e-4,
                atol=1e-4
            )

            np.testing.assert_allclose(
                matmul_cpp(A, B, optimized=True),
                reference,
                rtol=1e-4,
                atol=1e-4
            )

            naive_time = measure_time(
                lambda a, b: matmul_cpp(a, b),
                A, B
            )

            optimized_time = measure_time(
                lambda a, b: matmul_cpp(
                    a, b, optimized=True
                ),
                A, B
            )

            numpy_time = measure_time(
                np.matmul,
                A, B
            )

            speedup = naive_time / optimized_time

            print(
                f"{size:<12}"
                f"{naive_time:<15.4f}"
                f"{optimized_time:<18.4f}"
                f"{numpy_time:<15.4f}"
                f"{speedup:<12.2f}x"
            )

            results.append([
                size,
                naive_time,
                optimized_time,
                numpy_time,
                speedup
            ])

    # Save benchmark results.
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "results"
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "cpu_benchmark.csv"

    with open(output_file, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Matrix_Size",
            "Naive_CPP_ms",
            "Optimized_CPP_ms",
            "NumPy_ms",
            "Speedup"
        ])

        writer.writerows(results)

    print("\nResults saved to:", output_file)
    print("All correctness tests passed!")


if __name__ == "__main__":
    benchmark()
