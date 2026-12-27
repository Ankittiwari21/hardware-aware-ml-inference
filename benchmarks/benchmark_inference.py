
import time
import csv
import statistics
import numpy as np

from pathlib import Path
from threadpoolctl import threadpool_limits
from src.inference_engine import InferenceEngine


def measure_inference(
    engine, X, backend, repeats=30
):

    # Warm-up runs
    for _ in range(5):
        engine.predict(X, backend)

    timings = []

    for _ in range(repeats):

        start = time.perf_counter()

        engine.predict(X, backend)

        end = time.perf_counter()

        timings.append((end - start) * 1000)

    median_ms = statistics.median(timings)

    p95_ms = float(np.percentile(timings, 95))

    throughput = len(X) * 1000 / median_ms

    return median_ms, p95_ms, throughput


def benchmark():

    root = Path(__file__).resolve().parents[1]

    engine = InferenceEngine(
        root / "models/model_weights.npz"
    )

    with np.load(
        root / "models/test_data.npz"
    ) as data:

        X_test = data["X_test"]
        y_test = data["y_test"]

    batch_sizes = [1, 16, 64, 256]

    backends = [
        "numpy",
        "cpp_naive",
       "cpp_optimized",
       "opencl_nvidia",
       "opencl_amd"
    ]

    results = []

    print("\nMULTI-BACKEND INFERENCE BENCHMARK\n")

    print(
        f"{'Batch':<10}"
        f"{'Backend':<20}"
        f"{'Median(ms)':<15}"
        f"{'P95(ms)':<15}"
        f"{'Images/sec':<15}"
    )

    print("-" * 75)

    with threadpool_limits(limits=1):

        for batch_size in batch_sizes:

            X = X_test[:batch_size]

            reference = engine.predict(X, "numpy")

            for backend in backends:

                predictions = engine.predict(
                    X, backend
                )

                np.testing.assert_array_equal(
                    predictions, reference
                )

                median, p95, throughput = (
                    measure_inference(
                        engine, X, backend
                    )
                )

                print(
                    f"{batch_size:<10}"
                    f"{backend:<20}"
                    f"{median:<15.4f}"
                    f"{p95:<15.4f}"
                    f"{throughput:<15.2f}"
                )

                results.append([
                    batch_size,
                    backend,
                    median,
                    p95,
                    throughput
                ])

    results_dir = root / "results"
    results_dir.mkdir(exist_ok=True)

    output_file = (
    results_dir / "multi_backend_inference_benchmark.csv"
)

    with open(
        output_file, "w", newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Batch_Size",
            "Backend",
            "Median_Latency_ms",
            "P95_Latency_ms",
            "Images_Per_Second"
        ])

        writer.writerows(results)

    print("\nResults saved to:", output_file)
    print("All prediction checks passed!")


if __name__ == "__main__":
    benchmark()
