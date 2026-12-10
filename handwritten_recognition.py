
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).parent
TRAIN_FILE = BASE_DIR / "data" / "mnist_train.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

print("Loading Training Dataset...")

train_data = np.loadtxt(
    TRAIN_FILE,
    delimiter=",",
    dtype=np.uint8
)

X_train = train_data[:, 1:].astype(np.float32) / 255.0
y_train = train_data[:, 0].astype(np.int64)

# Add bias term
X_train = np.concatenate(
    [X_train, np.ones((X_train.shape[0], 1), dtype=np.float32)],
    axis=1
)

# One-hot encoding
Y_train = np.eye(10, dtype=np.float32)[y_train]

# Initialize weights
np.random.seed(42)
weights = np.random.normal(
    0, 0.01, (785, 10)
).astype(np.float32)

learning_rate = 0.5
epochs = 10
batch_size = 256

print("\nStarting Model Training...")

for epoch in range(epochs):
    indices = np.random.permutation(len(X_train))
    X_shuffled = X_train[indices]
    Y_shuffled = Y_train[indices]

    total_loss = 0

    for start in range(0, len(X_train), batch_size):
        end = start + batch_size

        X_batch = X_shuffled[start:end]
        Y_batch = Y_shuffled[start:end]

        logits = X_batch @ weights
        logits -= np.max(logits, axis=1, keepdims=True)

        exp_values = np.exp(logits)
        probabilities = exp_values / np.sum(
            exp_values, axis=1, keepdims=True
        )

        loss = -np.mean(
            np.sum(Y_batch * np.log(probabilities + 1e-8), axis=1)
        )

        gradient = X_batch.T @ (
            probabilities - Y_batch
        ) / len(X_batch)

        weights -= learning_rate * gradient
        total_loss += loss

    print(
        f"Epoch {epoch + 1}/{epochs} - "
        f"Average Loss: {total_loss / (len(X_train) // batch_size + 1):.4f}"
    )

# Save trained model
np.savez(
    MODEL_DIR / "handwritten_model.npz",
    weights=weights
)

print("\nMODEL TRAINING COMPLETED!")
print("Model saved successfully!")
