

import numpy as np

from pathlib import Path
from src.cpu_backend import matmul_cpp


class InferenceEngine:

    def __init__(self, weights_path):

        with np.load(weights_path) as weights:

            self.W1 = weights["W1"]
            self.b1 = weights["b1"]

            self.W2 = weights["W2"]
            self.b2 = weights["b2"]

        # Store initialized GPU backends.
        self.gpu_backends = {}

    def matmul(self, A, B, backend):

        if backend == "numpy":

            return np.matmul(A, B)

        elif backend == "cpp_naive":

            return matmul_cpp(A, B)

        elif backend == "cpp_optimized":

            return matmul_cpp(
                A, B, optimized=True
            )

        elif backend in [
            "opencl_nvidia",
            "opencl_amd"
        ]:

            # Import only when GPU inference is requested.
            from src.gpu_backend import GPUBackend

            if backend not in self.gpu_backends:

                device = (
                    "NVIDIA"
                    if backend == "opencl_nvidia"
                    else "AMD"
                )

                self.gpu_backends[backend] = (
                    GPUBackend(device)
                )

            return self.gpu_backends[
                backend
            ].matmul(A, B)

        else:

            raise ValueError(
                f"Unknown backend: {backend}"
            )

    def forward(
        self, X, backend="cpp_optimized"
    ):

        X = np.ascontiguousarray(
            X, dtype=np.float32
        )

        if X.ndim != 2 or X.shape[1] != 64:

            raise ValueError(
                "Input must have shape (batch_size, 64)"
            )

        # First fully connected layer
        Z1 = self.matmul(
            X, self.W1, backend
        ) + self.b1

        # ReLU activation
        A1 = np.maximum(Z1, 0)

        # Output layer
        Z2 = self.matmul(
            A1, self.W2, backend
        ) + self.b2

        return Z2

    def predict(
        self, X, backend="cpp_optimized"
    ):

        logits = self.forward(X, backend)

        return np.argmax(logits, axis=1)


if __name__ == "__main__":

    import torch
    from src.train_model import DigitClassifier

    root = Path(__file__).resolve().parents[1]

    engine = InferenceEngine(
        root / "models/model_weights.npz"
    )

    with np.load(
        root / "models/test_data.npz"
    ) as data:

        X_test = data["X_test"]
        y_test = data["y_test"]

    model = DigitClassifier()

    model.load_state_dict(
        torch.load(
            root / "models/digit_classifier.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    with torch.no_grad():

        reference_logits = model(
            torch.from_numpy(X_test)
        ).numpy()

    reference_predictions = np.argmax(
        reference_logits, axis=1
    )

    backends = [
        "numpy",
        "cpp_naive",
        "cpp_optimized",
        "opencl_nvidia",
        "opencl_amd"
    ]

    print("\nMULTI-BACKEND NEURAL NETWORK INFERENCE\n")

    for backend in backends:

        logits = engine.forward(
            X_test, backend
        )

        predictions = np.argmax(
            logits, axis=1
        )

        accuracy = np.mean(
            predictions == y_test
        ) * 100

        agreement = np.mean(
            predictions == reference_predictions
        ) * 100

        max_error = np.max(
            np.abs(logits - reference_logits)
        )

        np.testing.assert_allclose(
            logits,
            reference_logits,
            rtol=1e-4,
            atol=1e-4
        )

        np.testing.assert_array_equal(
            predictions,
            reference_predictions
        )

        print(f"\nBackend: {backend}")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"PyTorch agreement: {agreement:.2f}%")
        print(f"Maximum numerical error: {max_error:.8f}")
        print("Correctness test: PASSED")

    print("\nAll inference backends passed!")

