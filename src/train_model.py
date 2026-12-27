
import torch
import torch.nn as nn
import numpy as np
import json

from pathlib import Path
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader


# Reproducibility
torch.manual_seed(42)
np.random.seed(42)


def load_data():

    digits = load_digits()

    X = digits.data.astype(np.float32) / 16.0
    y = digits.target.astype(np.int64)

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


class DigitClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        self.fc1 = nn.Linear(64, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):

        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x


def train_model():

    torch.set_num_threads(1)

    X_train, X_test, y_train, y_test = load_data()

    train_dataset = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(y_train)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True
    )

    model = DigitClassifier()

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.003
    )

    epochs = 50

    model.train()

    for epoch in range(epochs):

        total_loss = 0

        for X_batch, y_batch in train_loader:

            optimizer.zero_grad()

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:

            avg_loss = total_loss / len(train_loader)

            print(
                f"Epoch {epoch + 1}/{epochs}, "
                f"Loss: {avg_loss:.4f}"
            )

    # Evaluate on unseen test data
    model.eval()

    with torch.no_grad():

        outputs = model(torch.from_numpy(X_test))

        predictions = outputs.argmax(dim=1)

        accuracy = (
            predictions.numpy() == y_test
        ).mean()

    print(f"\nTest accuracy: {accuracy * 100:.2f}%")

    # Project directories
    root = Path(__file__).resolve().parents[1]

    models_dir = root / "models"
    results_dir = root / "results"

    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    # Save PyTorch model
    torch.save(
        model.state_dict(),
        models_dir / "digit_classifier.pth"
    )

    # Export weights for custom inference engine
    np.savez(
        models_dir / "model_weights.npz",

        W1=model.fc1.weight.detach().numpy().T.copy(),
        b1=model.fc1.bias.detach().numpy(),

        W2=model.fc2.weight.detach().numpy().T.copy(),
        b2=model.fc2.bias.detach().numpy()
    )

    # Save test data for backend validation
    np.savez(
        models_dir / "test_data.npz",
        X_test=X_test,
        y_test=y_test
    )

    report = {
        "framework": "PyTorch",
        "architecture": [64, 128, 10],
        "epochs": epochs,
        "training_samples": len(X_train),
        "test_samples": len(X_test),
        "test_accuracy": float(accuracy)
    }

    with open(
        results_dir / "training_results.json", "w"
    ) as file:

        json.dump(report, file, indent=4)

    print("PyTorch model saved.")
    print("Model weights exported.")
    print("Test dataset saved.")
    print("Training results saved.")


if __name__ == "__main__":
    train_model()
