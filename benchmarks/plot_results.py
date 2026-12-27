import csv
import matplotlib.pyplot as plt

from pathlib import Path

root = Path(__file__).resolve().parents[1]

file = (
    root / "results"
    / "multi_backend_inference_benchmark.csv"
)

with open(file) as f:
    rows = list(csv.DictReader(f))

backends = list(dict.fromkeys(
    row["Backend"] for row in rows
))

plt.figure(figsize=(10, 6))

for backend in backends:

    selected = [
        r for r in rows
        if r["Backend"] == backend
    ]

    batches = [
        int(r["Batch_Size"])
        for r in selected
    ]

    latency = [
        float(r["Median_Latency_ms"])
        for r in selected
    ]

    plt.plot(
        batches,
        latency,
        marker="o",
        label=backend
    )

plt.xlabel("Batch Size")
plt.ylabel("Median Latency (ms)")
plt.title("Multi-Backend Neural Network Inference")
plt.xscale("log", base=2)
plt.yscale("log")
plt.xticks([1, 16, 64, 256], [1, 16, 64, 256])
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    root / "results/inference_comparison.png",
    dpi=200
)

plt.show()